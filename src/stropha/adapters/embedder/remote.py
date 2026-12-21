"""Embedder that runs the model on another machine, usually one with a spare GPU.

Talks to ``contrib/gpu-embedding-server``. When that server is unreachable the
same weights run locally on the CPU, so both paths fill one vector space. The
local model is loaded only when needed.
"""

from __future__ import annotations

import base64
import struct
import threading
import time
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, Field, field_validator

from ...errors import EmbeddingError
from ...logging import get_logger
from ...pipeline.registry import register_adapter
from .composed import ComposedEmbedder
from .local import CPU_EXECUTION, EXTRA_MODELS, FastEmbedEngine

log = get_logger(__name__)

_RETRY_AFTER_S = 30.0


class RemoteEmbedderConfig(BaseModel):
    """Config schema for the remote embedder. Only ``model`` changes vectors."""

    url: str = Field(description="Base URL of the server, e.g. http://192.168.122.203:9742")
    model: str = Field(
        default="jinaai/jina-embeddings-v2-base-code-fp32",
        description="Model the server must be running: " + ", ".join(EXTRA_MODELS) + ".",
    )
    batch_size: int = Field(default=32, ge=1, le=512)
    timeout_s: float = Field(default=60.0, gt=0)
    connect_timeout_s: float = Field(default=1.0, gt=0)
    fallback_local: bool = Field(
        default=True,
        description="Run the same model on this CPU while the server is unreachable.",
    )
    threads: int | None = Field(default=None, ge=1, description="CPU threads of the fallback.")
    idle_unload_s: float | None = Field(
        default=300.0, gt=0, description="Unload the fallback model after this idle time."
    )

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        if value not in EXTRA_MODELS:
            raise ValueError(f"unknown model {value!r}; use one of {', '.join(EXTRA_MODELS)}")
        return value


class RemoteEngine:
    def __init__(
        self, config: RemoteEmbedderConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._config = config
        self._client = httpx.Client(
            base_url=config.url.rstrip("/"),
            timeout=httpx.Timeout(config.timeout_s, connect=config.connect_timeout_s),
            transport=transport,
            trust_env=False,
        )
        self._lock = threading.Lock()
        self._down_until = 0.0
        self._local: FastEmbedEngine | None = None

    @property
    def name(self) -> str:
        return "Remote GPU"

    @property
    def model_name(self) -> str:
        return self._config.model

    @property
    def dim(self) -> int:
        return EXTRA_MODELS[self._config.model].dim

    @property
    def health_detail(self) -> dict[str, str]:
        down = time.monotonic() < self._down_until
        return {
            "model": self.model_name,
            "dim": str(self.dim),
            "url": self._config.url,
            "using": "local CPU fallback" if down else "remote",
        }

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if time.monotonic() >= self._down_until:
            try:
                return self._request(list(texts))
            except httpx.TransportError as exc:
                self._down_until = time.monotonic() + _RETRY_AFTER_S
                log.warning(
                    "remote_embedder.unreachable",
                    url=self._config.url,
                    error=str(exc) or type(exc).__name__,
                    fallback=self._config.fallback_local,
                )
                if not self._config.fallback_local:
                    raise EmbeddingError(f"Embedding server unreachable: {exc}") from exc
        elif not self._config.fallback_local:
            raise EmbeddingError(f"Embedding server {self._config.url} is unreachable")
        return self._fallback().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _request(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(
            "/v1/embeddings",
            json={"model": self.model_name, "input": texts, "encoding_format": "base64"},
        )
        # An answering server with an error is a real fault, not an outage.
        if response.status_code != 200:
            raise EmbeddingError(
                f"Embedding server returned {response.status_code}: {response.text[:300]}"
            )
        try:
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            raw = [base64.b64decode(row["embedding"]) for row in rows]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"Embedding server sent an invalid response: {exc}") from exc
        if len(raw) != len(texts) or any(len(item) != 4 * self.dim for item in raw):
            raise EmbeddingError("Embedding server sent the wrong number or size of vectors")
        return [list(struct.unpack(f"<{self.dim}f", item)) for item in raw]

    def _fallback(self) -> FastEmbedEngine:
        with self._lock:
            if self._local is None:
                self._local = FastEmbedEngine(
                    self._config.model,
                    CPU_EXECUTION,
                    threads=self._config.threads,
                    memory_arena=False,
                    idle_unload_s=self._config.idle_unload_s,
                )
            return self._local


@register_adapter(stage="embedder", name="remote")
class RemoteEmbedder(ComposedEmbedder):
    """Embeds on a remote GPU server, with a same-model CPU fallback."""

    Config = RemoteEmbedderConfig

    def __init__(
        self, config: RemoteEmbedderConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        super().__init__(
            adapter="remote",
            config=config,
            batch_size=config.batch_size,
            engine=RemoteEngine(config, transport=transport),
        )
