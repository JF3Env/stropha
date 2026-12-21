"""Tests for the remote reranker adapter."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from stropha.adapters.retrieval.reranker.remote import RemoteReranker, RemoteRerankerConfig
from stropha.models import SearchHit


def _hit(index: int, path: str) -> SearchHit:
    return SearchHit(
        rank=index, score=1.0, rel_path=path, language="python", kind="function",
        symbol=f"s{index}", start_line=1, end_line=2, snippet=f"body {index}",
        chunk_id=f"c{index}",
    )


def _reranker(
    handler: Callable[[httpx.Request], httpx.Response], **config: object
) -> RemoteReranker:
    return RemoteReranker(
        RemoteRerankerConfig(url="http://gpu:9742", **config),  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )


def _prefer_last(request: httpx.Request) -> httpx.Response:
    docs = json.loads(request.content)["documents"]
    return httpx.Response(
        200, json={"results": [{"index": i, "relevance_score": i} for i in range(len(docs))]}
    )


def test_model_rank_is_fused_with_retrieval_rank() -> None:
    hits = [_hit(1, "a.py"), _hit(2, "b.py"), _hit(3, "c.py")]
    even = _reranker(_prefer_last).rerank("q", hits)
    assert [h.chunk_id for h in even] == ["c1", "c3", "c2"]  # opposite ranks tie
    heavy = _reranker(_prefer_last, weight=50.0).rerank("q", hits)
    assert [h.chunk_id for h in heavy] == ["c3", "c2", "c1"]


def test_only_the_best_hit_of_each_file_is_scored_and_none_is_lost() -> None:
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["documents"])
        return _prefer_last(request)

    hits = [_hit(1, "a.py"), _hit(2, "a.py"), _hit(3, "b.py"), _hit(4, "c.py")]
    ranked = _reranker(handler, max_files=2, weight=50.0).rerank("q", hits)
    assert sent == [["a.py s1\nbody 1", "b.py s3\nbody 3"]]
    assert [h.chunk_id for h in ranked] == ["c3", "c1", "c2", "c4"]


def test_failure_keeps_retrieval_order_and_pauses_requests() -> None:
    calls: list[int] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused", request=request)

    hits = [_hit(1, "a.py"), _hit(2, "b.py"), _hit(3, "c.py")]
    reranker = _reranker(refuse)
    assert reranker.rerank("q", hits, top_k=2) == hits[:2]
    assert reranker.rerank("q", hits, top_k=2) == hits[:2]
    assert len(calls) == 1
    assert reranker.health().status == "warning"


def test_wrong_model_or_incomplete_answer_keeps_retrieval_order() -> None:
    hits = [_hit(1, "a.py"), _hit(2, "b.py")]
    for response in (
        httpx.Response(409, json={"error": "other model"}),
        httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}]}),
        httpx.Response(200, text="not json"),
    ):
        assert _reranker(lambda _request, r=response: r).rerank("q", hits) == hits
