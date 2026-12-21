# GPU embedding server

Serves one ONNX embedding model over HTTP from a machine with an NVIDIA GPU, for
stropha's `remote` embedder. It needs only `onnxruntime-gpu`, `tokenizers` and
`numpy`. There is no authentication: bind it to a private network only.

- `POST /v1/embeddings`: OpenAI request shape, base64 float32 vectors. A request
  for a model other than the one loaded gets a 409.
- `POST /v1/rerank`: scores `documents` against `query`, for stropha's `remote`
  reranker. Only with `--rerank-onnx`, `--rerank-tokenizer`, `--rerank-model-name`.
- `GET /health`: model names and dimension.

It refuses to start without the CUDA provider instead of falling back to the CPU.

## Maxwell cards (GTX 9xx)

Newer ONNX Runtime builds ship no kernels for them (1.23.2 fails). This set works
on a GTX 970: Python 3.12, `onnxruntime-gpu==1.19.2`, `numpy==1.26.4`,
`nvidia-cudnn-cu12==9.1.1.17`, plus the `nvidia-cublas-cu12`,
`nvidia-cuda-runtime-cu12`, `nvidia-cufft-cu12` and `nvidia-curand-cu12` wheels.

## Install

1. In `~/embed-server`, create `.venv` with the packages above and copy in
   `server.py`, `model.onnx` and `tokenizer.json` (from
   `jinaai/jina-embeddings-v2-base-code`, file `onnx/model.onnx`).
2. Link the NVIDIA libraries into `~/embed-server/cuda-libs`:
   `ln -s "$PWD"/.venv/lib/python3.12/site-packages/nvidia/*/lib/*.so* cuda-libs/`
3. For the reranker, copy `onnx/model.onnx` and `tokenizer.json` of
   `jinaai/jina-reranker-v1-turbo-en` into `~/embed-server/reranker`, or remove the
   `--rerank-*` options from the unit. Both models fit in 4 GB.
4. Install `stropha-embed.service` in `/etc/systemd/system` (adjust the user and
   paths) and run `systemctl enable --now stropha-embed`.

Then point `~/.stropha/config.yaml` at it:

```yaml
pipeline:
  embedder:
    adapter: remote
    config:
      url: http://<host>:9742
      model: jinaai/jina-embeddings-v2-base-code-fp32
  retrieval:
    adapter: hybrid-rrf
    config:
      reranker:
        adapter: remote
        config:
          url: http://<host>:9742
```

If the server is unreachable, the embedder runs the same weights on the local CPU
and the reranker leaves the retrieval order as it is.

## Search while indexing

The GPU is handed out one batch at a time. Requests of up to four texts (search
queries) and reranking go before indexing batches, and reranking keeps the GPU
until it is done. Under a full indexing load this took query embedding from
2.7 s to 0.25 s and reranking p95 from 0.99 s to 0.68 s, for 11% fewer indexing
batches per minute (8-block ABBA).

