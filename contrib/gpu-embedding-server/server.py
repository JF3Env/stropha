"""Small embedding server for a spare GPU. Serves the `remote` embedder adapter.

Standalone on purpose: the GPU machine needs only onnxruntime-gpu, numpy and
tokenizers. POST /v1/embeddings follows the OpenAI request and response shape
(`encoding_format: base64` = little-endian float32). GET /health names the model.
There is no authentication: bind it to a private network only.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_BODY = 64 * 1024 * 1024
MAX_INPUTS = 512


class Model:
    def __init__(self, onnx: str, tokenizer: str, max_tokens: int, batch: int, vram_mb: int):
        cuda = {"gpu_mem_limit": vram_mb * 1024 * 1024, "arena_extend_strategy": "kSameAsRequested"}
        self.session = ort.InferenceSession(onnx, providers=[("CUDAExecutionProvider", cuda)])
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise SystemExit("CUDA is not available; refusing to serve from the CPU.")
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("<pad>") or 0
        self.batch = batch
        self.lock = threading.Lock()
        self.dim = self.embed(["probe"]).shape[1]

    def embed(self, texts: list[str]) -> np.ndarray:
        ids = [e.ids for e in self.tokenizer.encode_batch(texts)]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out: list[np.ndarray | None] = [None] * len(ids)
        with self.lock:
            for start in range(0, len(order), self.batch):
                part = order[start : start + self.batch]
                width = max(len(ids[i]) for i in part)
                tokens = np.full((len(part), width), self.pad, np.int64)
                mask = np.zeros((len(part), width), np.int64)
                for row, i in enumerate(part):
                    tokens[row, : len(ids[i])] = ids[i]
                    mask[row, : len(ids[i])] = 1
                feed = {"input_ids": tokens, "attention_mask": mask}
                hidden = self.session.run(["last_hidden_state"], feed)[0]
                pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
                pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
                for row, i in enumerate(part):
                    out[i] = pooled[row]
        return np.asarray(out, dtype="<f4")


def make_handler(model: Model, name: str) -> type[BaseHTTPRequestHandler]:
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
                self.reply(200, {"status": "ok", "model": name, "dim": model.dim})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/v1/embeddings" or not 0 < size <= MAX_BODY:
                self.close_connection = True
                return self.reply(400, {"error": "bad request"})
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
    a = p.parse_args()
    loaded = Model(a.onnx, a.tokenizer, a.max_tokens, a.batch, a.vram_mb)
    print(f"serving {a.model_name} dim={loaded.dim} on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(loaded, a.model_name)).serve_forever()
