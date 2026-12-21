"""Small embedding server for a spare GPU. Serves the `remote` embedder adapter
and, when started with --rerank-onnx, the `remote` reranker adapter.

Standalone on purpose: the GPU machine needs only onnxruntime-gpu, numpy and
tokenizers. POST /v1/embeddings follows the OpenAI request and response shape
(`encoding_format: base64` = little-endian float32). POST /v1/rerank takes `query`
and `documents` and returns `results` with `index` and `relevance_score`. GET /health
names the models.
There is no authentication: bind it to a private network only.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_BODY = 64 * 1024 * 1024
MAX_INPUTS = 512
MAX_RERANK_DOCUMENTS = 64


class GpuTurns:
    """Hand the GPU out one batch at a time, small requests first.

    A query waits for the batch that is running, not for a whole indexing
    request of many batches, so search stays fast while a repository indexes.
    """

    def __init__(self) -> None:
        self._free = threading.Condition()
        self._busy = False
        self._urgent = 0

    @contextmanager
    def turn(self, urgent: bool) -> Iterator[None]:
        with self._free:
            self._urgent += urgent
            try:
                while self._busy or (not urgent and self._urgent):
                    self._free.wait()
            finally:
                self._urgent -= urgent
            self._busy = True
        try:
            yield
        finally:
            with self._free:
                self._busy = False
                self._free.notify_all()


# Requests this small come from a search, not from indexing.
URGENT_INPUTS = 4
TURNS = GpuTurns()


def cuda_session(onnx: str, vram_mb: int) -> ort.InferenceSession:
    cuda = {"gpu_mem_limit": vram_mb * 1024 * 1024, "arena_extend_strategy": "kSameAsRequested"}
    session = ort.InferenceSession(onnx, providers=[("CUDAExecutionProvider", cuda)])
    if "CUDAExecutionProvider" not in session.get_providers():
        raise SystemExit("CUDA is not available; refusing to serve from the CPU.")
    return session


class Model:
    def __init__(self, onnx: str, tokenizer: str, max_tokens: int, batch: int, vram_mb: int):
        self.session = cuda_session(onnx, vram_mb)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("<pad>") or 0
        self.batch = batch
        self.dim = self.embed(["probe"]).shape[1]

    def embed(self, texts: list[str]) -> np.ndarray:
        ids = [e.ids for e in self.tokenizer.encode_batch(texts)]
        out: list[np.ndarray | None] = [None] * len(ids)
        for part, feed in padded_batches(ids, self.batch, self.pad):
            with TURNS.turn(urgent=len(texts) <= URGENT_INPUTS):
                hidden = self.session.run(["last_hidden_state"], feed)[0]
            mask = feed["attention_mask"]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            for row, i in enumerate(part):
                out[i] = pooled[row]
        return np.asarray(out, dtype="<f4")


class Reranker:
    def __init__(self, onnx: str, tokenizer: str, max_tokens: int, batch: int, vram_mb: int):
        self.session = cuda_session(onnx, vram_mb)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("<pad>") or 0
        self.batch = batch
        self.score("probe", ["probe"])

    def score(self, query: str, documents: list[str]) -> list[float]:
        ids = [e.ids for e in self.tokenizer.encode_batch([(query, d) for d in documents])]
        out = [0.0] * len(ids)
        # Reranking runs inside a search: it goes first and keeps the GPU until done.
        with TURNS.turn(urgent=True):
            for part, feed in padded_batches(ids, self.batch, self.pad):
                logits = self.session.run(None, feed)[0].reshape(-1)
                for row, i in enumerate(part):
                    out[i] = float(logits[row])
        return out


def padded_batches(
    ids: list[list[int]], size: int, pad: int
) -> Iterator[tuple[list[int], dict[str, np.ndarray]]]:
    """Yield batches of similar length, with the input positions they came from."""
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for start in range(0, len(order), size):
        part = order[start : start + size]
        width = max(len(ids[i]) for i in part)
        tokens = np.full((len(part), width), pad, np.int64)
        mask = np.zeros((len(part), width), np.int64)
        for row, i in enumerate(part):
            tokens[row, : len(ids[i])] = ids[i]
            mask[row, : len(ids[i])] = 1
        yield part, {"input_ids": tokens, "attention_mask": mask}


def make_handler(
    model: Model, name: str, reranker: Reranker | None = None, rerank_name: str | None = None
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                health = {"model": name, "dim": model.dim, "reranker": rerank_name}
                self.reply(200, {"status": "ok", **health})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length") or 0)
            known = self.path == "/v1/embeddings" or (self.path == "/v1/rerank" and reranker)
            if not known or not 0 < size <= MAX_BODY:
                self.close_connection = True
                return self.reply(400, {"error": "bad request"})
            if self.path == "/v1/rerank":
                return self.rerank(size)
            try:
                request = json.loads(self.rfile.read(size))
                texts = request["input"]
                texts = [texts] if isinstance(texts, str) else texts
                valid = 0 < len(texts) <= MAX_INPUTS and all(isinstance(t, str) for t in texts)
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                return self.reply(400, {"error": "input must be 1-512 strings"})
            if request.get("model") != name:
                return self.reply(409, {"error": f"this server runs {name}"})
            try:
                vectors = model.embed(texts)
            except Exception as exc:
                return self.reply(500, {"error": f"inference failed: {exc}"})
            as_base64 = request.get("encoding_format") == "base64"
            data = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": base64.b64encode(v.tobytes()).decode()
                    if as_base64
                    else v.tolist(),
                }
                for i, v in enumerate(vectors)
            ]
            return self.reply(200, {"object": "list", "model": name, "data": data})

        def rerank(self, size: int) -> None:
            try:
                request = json.loads(self.rfile.read(size))
                query, docs = request["query"], request["documents"]
                valid = isinstance(query, str) and 0 < len(docs) <= MAX_RERANK_DOCUMENTS
                valid = valid and all(isinstance(d, str) for d in docs)
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                return self.reply(400, {"error": "need a query and 1-64 document strings"})
            if request.get("model") != rerank_name:
                return self.reply(409, {"error": f"this server reranks with {rerank_name}"})
            try:
                scores = reranker.score(query, docs)
            except Exception as exc:
                return self.reply(500, {"error": f"inference failed: {exc}"})
            results = [{"index": i, "relevance_score": x} for i, x in enumerate(scores)]
            return self.reply(200, {"model": rerank_name, "results": results})

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9742)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--vram-mb", type=int, default=3300)
    p.add_argument("--rerank-onnx")
    p.add_argument("--rerank-tokenizer")
    p.add_argument("--rerank-model-name")
    p.add_argument("--rerank-max-tokens", type=int, default=256)
    p.add_argument("--rerank-batch", type=int, default=10)
    p.add_argument("--rerank-vram-mb", type=int, default=1000)
    a = p.parse_args()
    loaded = Model(a.onnx, a.tokenizer, a.max_tokens, a.batch, a.vram_mb)
    ranker = None
    if a.rerank_onnx:
        ranker = Reranker(
            a.rerank_onnx,
            a.rerank_tokenizer,
            a.rerank_max_tokens,
            a.rerank_batch,
            a.rerank_vram_mb,
        )
    print(f"serving {a.model_name} dim={loaded.dim} on {a.host}:{a.port}", flush=True)
    handler = make_handler(loaded, a.model_name, ranker, a.rerank_model_name)
    ThreadingHTTPServer((a.host, a.port), handler).serve_forever()
