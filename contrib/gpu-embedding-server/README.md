# GPU embedding server

Serves one ONNX embedding model over HTTP from a machine with an NVIDIA GPU, for
stropha's `remote` embedder. It needs only `onnxruntime-gpu`, `tokenizers` and
`numpy`. There is no authentication: bind it to a private network only.

- `POST /v1/embeddings`: OpenAI request shape, base64 float32 vectors. A request
  for a model other than the one loaded gets a 409.
- `GET /health`: model name and dimension.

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
3. Install `stropha-embed.service` in `/etc/systemd/system` (adjust the user and
   paths) and run `systemctl enable --now stropha-embed`.

Then point `~/.stropha/config.yaml` at it:

```yaml
pipeline:
  embedder:
    adapter: remote
    config:
      url: http://<host>:9742
      model: jinaai/jina-embeddings-v2-base-code-fp32
```

If the server is unreachable, the adapter runs the same weights on the local CPU.
