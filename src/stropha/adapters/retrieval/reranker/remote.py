"""Reranker that scores candidates on another machine, usually one with a spare GPU.

Talks to ``POST /v1/rerank`` of ``contrib/gpu-embedding-server``. The cross-encoder
rank is fused with the retrieval rank, which beat either one alone. Reranking only
improves the order, so any failure keeps the retrieval order.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from ....logging import get_logger
from ....models import SearchHit
from ....pipeline.base import StageHealth
from ....pipeline.registry import register_adapter

log = get_logger(__name__)

_RETRY_AFTER_S = 30.0
_FUSION_K = 10  # small, because at most ``max_files`` ranks are fused


class RemoteRerankerConfig(BaseModel):
    url: str = Field(description="Base URL of the server, e.g. http://192.168.122.203:9742")
    model: str = Field(
        default="jinaai/jina-reranker-v1-turbo-en",
        description="Reranker model the server must be running.",
    )
    max_files: int = Field(
        default=20, ge=2, le=64, description="Files to score: the best hit of each one."
    )
    weight: float = Field(
        default=1.0, gt=0, description="Weight of the model's rank against the retrieval rank."
    )
    timeout_s: float = Field(
        default=2.0, gt=0, description="Keep the retrieval order when scoring takes longer."
    )


@register_adapter(stage="reranker", name="remote")
class RemoteReranker:
    """Reranks the best hit of each file on a remote GPU server."""

    Config = RemoteRerankerConfig

    def __init__(
        self, config: RemoteRerankerConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._config = config
        self._client = httpx.Client(
            base_url=config.url.rstrip("/"),
            timeout=httpx.Timeout(config.timeout_s, connect=min(1.0, config.timeout_s)),
            transport=transport,
            trust_env=False,
        )
        self._down_until = 0.0

    @property
    def stage_name(self) -> str:
        return "reranker"

    @property
    def adapter_name(self) -> str:
        return "remote"

    @property
    def adapter_id(self) -> str:
        c = self._config
        return f"reranker:remote:{c.model}:files={c.max_files}:w={c.weight:g}"

    @property
    def config_schema(self) -> type[BaseModel]:
        return RemoteRerankerConfig

    def health(self) -> StageHealth:
        detail = {"model": self._config.model, "url": self._config.url}
        if time.monotonic() < self._down_until:
            return StageHealth(
                status="warning", message="reranker unavailable: retrieval order", detail=detail
            )
        return StageHealth(status="ready", message="remote reranker", detail=detail)

    def rerank(self, query: str, hits: list[SearchHit], *, top_k: int = 10) -> list[SearchHit]:
        scored: list[int] = []
        files: set[tuple[Any, str]] = set()
        for index, hit in enumerate(hits):
            key = (hit.repo.normalized_key if hit.repo else None, hit.rel_path)
            if key not in files:
                files.add(key)
                scored.append(index)
        scored = scored[: self._config.max_files]
        if len(scored) < 2 or time.monotonic() < self._down_until:
            return hits[:top_k]

        documents = [
            f"{hits[i].rel_path} {hits[i].symbol or ''}\n{hits[i].snippet}" for i in scored
        ]
        try:
            scores = self._score(query, documents)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._down_until = time.monotonic() + _RETRY_AFTER_S
            log.warning(
                "remote_reranker.unavailable",
                url=self._config.url,
                error=str(exc) or type(exc).__name__,
            )
            return hits[:top_k]

        by_model = sorted(range(len(scored)), key=lambda i: -scores[i])
        fused = {
            position: 1.0 / (_FUSION_K + position) + self._config.weight / (_FUSION_K + rank)
            for rank, position in enumerate(by_model)
        }
        first = [scored[p] for p in sorted(fused, key=lambda p: (-fused[p], p))]
        chosen = set(first)
        order = first + [i for i in range(len(hits)) if i not in chosen]
        return [hits[i] for i in order[:top_k]]

    def _score(self, query: str, documents: list[str]) -> list[float]:
        response = self._client.post(
            "/v1/rerank",
            json={"model": self._config.model, "query": query, "documents": documents},
        )
        response.raise_for_status()
        rows = {int(r["index"]): float(r["relevance_score"]) for r in response.json()["results"]}
        if sorted(rows) != list(range(len(documents))):
            raise ValueError("reranker sent the wrong number of scores")
        return [rows[i] for i in range(len(documents))]
