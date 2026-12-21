"""Local fastembed embedder (ONNX, no torch, no network).

Default model per ADR-008 of ``docs/architecture/stropha-graphify-integration.md``:
``mixedbread-ai/mxbai-embed-large-v1`` — top open-source English MTEB at
the ~1 GB scale, 1024-dim, stable on macOS aarch64.

Avoid ``jinaai/jina-embeddings-v2-base-code`` here — it has an ONNX-runtime
instability on aarch64 that hangs the process on the second consecutive
embed call.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ...cpu import available_cpus
from ...errors import EmbeddingError
from ...logging import get_logger
from ...memory import release_free_memory
from ...pipeline.registry import register_adapter
from .composed import ComposedEmbedder

log = get_logger(__name__)

OnnxProvider = str | tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class OnnxExecutionProvider:
    """Replaceable hardware component for the shared FastEmbed implementation."""

    name: str
    providers: tuple[OnnxProvider, ...]
    install_hint: str

    @property
    def required_provider(self) -> str:
        provider = self.providers[0]
        return provider[0] if isinstance(provider, tuple) else provider

    def ensure_available(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - FastEmbed normally provides it
            raise EmbeddingError(
                "ONNX Runtime is not installed. Run `uv sync --extra local`."
            ) from exc
        available = ort.get_available_providers()
        if self.required_provider not in available:
            raise EmbeddingError(
                f"{self.name} execution requires {self.required_provider}, but ONNX Runtime "
                f"only exposes {', '.join(available) or 'no providers'}. {self.install_hint}"
            )


CPU_EXECUTION = OnnxExecutionProvider(
    name="CPU",
    providers=("CPUExecutionProvider",),
    install_hint="Install the standard ONNX Runtime package.",
)


@dataclass(frozen=True)
class ExtraModel:
    """ONNX model FastEmbed can run but does not list, under our own name.

    ``max_tokens`` and ``run_batch`` change the embeddings, so they are fixed
    per name (and the name is part of ``adapter_id``) instead of being config.
    """

    hf_repo: str
    model_file: str
    dim: int
    max_tokens: int
    # Texts per ONNX run. Dynamic int8 quantization scales activations over the
    # whole padded batch, so with more than 1 a vector depends on its neighbours.
    # On CPU, 1 is also faster: no padding is computed.
    run_batch: int
    license: str


EXTRA_MODELS: dict[str, ExtraModel] = {
    # The model accepts 8192 tokens, but one padded batch of texts that long
    # needs tens of GB. 512 matches the previous default model's window.
    "jinaai/jina-embeddings-v2-base-code-int8": ExtraModel(
        hf_repo="jinaai/jina-embeddings-v2-base-code",
        model_file="onnx/model_quantized.onnx",
        dim=768,
        max_tokens=512,
        run_batch=1,
        license="apache-2.0",
    ),
    # Full-precision weights of the same model: what a GPU server runs (int8
    # kernels are CPU-only) and what its CPU fallback must match.
    "jinaai/jina-embeddings-v2-base-code-fp32": ExtraModel(
        hf_repo="jinaai/jina-embeddings-v2-base-code",
        model_file="onnx/model.onnx",
        dim=768,
        max_tokens=512,
        run_batch=1,
        license="apache-2.0",
    ),
}


def _register_extra_model(name: str, extra: ExtraModel) -> None:
    """Teach FastEmbed about ``name``. Safe to call again on model reload."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    if any(m["model"].lower() == name.lower() for m in TextEmbedding.list_supported_models()):
        return
    TextEmbedding.add_custom_model(
        model=name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=extra.hf_repo),
        dim=extra.dim,
        model_file=extra.model_file,
        license=extra.license,
    )


def _extra_model_dir(extra: ExtraModel) -> str:
    """Return the local directory of an extra model, downloading it once.

    FastEmbed treats a repo as cached when any of its files are, so two weight
    files of one repo would shadow each other; check for the exact file here.
    """
    from huggingface_hub import snapshot_download

    options: dict[str, Any] = {
        "repo_id": extra.hf_repo,
        "allow_patterns": [extra.model_file, "*.json"],
        "cache_dir": Path.home() / ".cache" / "stropha" / "models",
    }
    try:
        path = str(snapshot_download(**options, local_files_only=True))
        if (Path(path) / extra.model_file).is_file():
            return path
    except OSError:
        pass  # not cached yet
    return str(snapshot_download(**options))


class FastEmbedEngine:
    """FastEmbed engine parameterized by one ONNX execution provider.

    With ``idle_unload_s`` set, the ONNX session is dropped after that many
    seconds without an embedding call and reloaded by the next one.
    """

    def __init__(
        self,
        model: str,
        execution: OnnxExecutionProvider,
        *,
        threads: int | None = None,
        memory_arena: bool = True,
        idle_unload_s: float | None = None,
    ) -> None:
        self._model_name = model
        self._execution = execution
        # ONNX Runtime defaults to one thread per host core, which inside a
        # container oversubscribes the CPU quota and spends most time throttled.
        self._threads = threads if threads is not None else available_cpus()
        self._memory_arena = memory_arena
        self._idle_unload_s = idle_unload_s
        # Guards the four fields below. Inference itself runs outside the lock.
        self._lock = threading.Lock()
        self._model: Any = None
        self._active = 0
        self._last_used = time.monotonic()
        self._timer: threading.Timer | None = None
        try:
            import fastembed  # type: ignore[import-untyped]  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError("fastembed package is not installed. Run `uv sync`.") from exc
        execution.ensure_available()
        with self._session() as session:
            probe = next(iter(session.embed(["probe"])))
        self._dim = len(list(probe))
        log.info(
            "fastembed.ready",
            model=model,
            dim=self._dim,
            execution=execution.name,
            threads=self._threads,
        )

    def _load(self) -> Any:
        from fastembed import TextEmbedding

        extra = EXTRA_MODELS.get(self._model_name)
        options: dict[str, Any] = {}
        try:
            if extra is not None:
                _register_extra_model(self._model_name, extra)
                options["specific_model_path"] = _extra_model_dir(extra)
            model: Any = TextEmbedding(
                model_name=self._model_name,
                providers=list(self._execution.providers),
                threads=self._threads,
                enable_cpu_mem_arena=self._memory_arena,
                **options,
            )
            if extra is not None:
                model.model.tokenizer.enable_truncation(max_length=extra.max_tokens)
            return model
        except Exception as exc:
            raise EmbeddingError(f"fastembed failed to load {self._model_name!r}: {exc}") from exc

    @contextmanager
    def _session(self) -> Iterator[Any]:
        """Yield the loaded model and keep it loaded until the block exits."""
        with self._lock:
            if self._model is None:
                self._model = self._load()
            model = self._model
            self._active += 1
        try:
            yield model
        finally:
            with self._lock:
                self._active -= 1
                self._last_used = time.monotonic()
                if self._idle_unload_s is not None and self._timer is None:
                    self._schedule_unload(self._idle_unload_s)

    def _schedule_unload(self, delay: float) -> None:
        """Arm the single idle timer. Caller holds the lock."""
        self._timer = threading.Timer(delay, self._unload_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _unload_if_idle(self) -> None:
        with self._lock:
            self._timer = None
            if self._idle_unload_s is None or self._model is None or self._active:
                return  # an active call re-arms the timer when it finishes
            remaining = self._last_used + self._idle_unload_s - time.monotonic()
            if remaining > 0:
                self._schedule_unload(remaining)
                return
            self._model = None
        release_free_memory()
        log.info("fastembed.unloaded", model=self._model_name, idle_s=self._idle_unload_s)

    @property
    def name(self) -> str:
        return f"FastEmbed / {self._execution.name}"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def health_detail(self) -> dict[str, str]:
        return {
            "model": self.model_name,
            "dim": str(self.dim),
            "execution": self._execution.name,
            "provider": self._execution.required_provider,
            "threads": str(self._threads),
            "loaded": str(self._model is not None).lower(),
        }

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            with self._session() as session:
                extra = EXTRA_MODELS.get(self._model_name)
                options = {} if extra is None else {"batch_size": extra.run_batch}
                return [list(v) for v in session.embed(list(texts), **options)]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"FastEmbed document embedding failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            with self._session() as session:
                return list(next(iter(session.query_embed([text]))))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"FastEmbed query embedding failed: {exc}") from exc


class LocalEmbedderConfig(BaseModel):
    """Config schema for the local fastembed adapter."""

    model: str = Field(
        default="mixedbread-ai/mxbai-embed-large-v1",
        description=(
            "HuggingFace model id supported by fastembed, or one of the extra "
            "models: " + ", ".join(EXTRA_MODELS) + "."
        ),
    )
    batch_size: int = Field(default=32, ge=1, le=512)
    threads: int | None = Field(
        default=None,
        ge=1,
        description=(
            "ONNX Runtime threads. Default: the CPUs this process may use "
            "(cgroup quota and affinity), not every core of the host. "
            "Does not change the embeddings, so it is not part of adapter_id."
        ),
    )
    memory_arena: bool = Field(
        default=True,
        description=(
            "Keep ONNX Runtime's CPU memory arena, which holds on to its peak "
            "size while the model is loaded. False returns working memory after "
            "each batch. Not part of adapter_id."
        ),
    )
    idle_unload_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Unload the model after this many seconds without an embedding "
            "call; the next call reloads it. Default: keep it loaded. "
            "Not part of adapter_id."
        ),
    )


@register_adapter(stage="embedder", name="local")
class LocalEmbedder(ComposedEmbedder):
    """ONNX-based embedder, runs on CPU."""

    Config = LocalEmbedderConfig

    def __init__(
        self,
        config: LocalEmbedderConfig | None = None,
        *,
        model: str | None = None,
        execution: OnnxExecutionProvider = CPU_EXECUTION,
        adapter: str = "local",
    ) -> None:
        # Allow legacy keyword form ``LocalEmbedder(model="...")`` for back-compat
        # with code that hasn't migrated to passing a Config yet.
        if config is None:
            config = LocalEmbedderConfig(
                model=model or LocalEmbedderConfig.model_fields["model"].default
            )
        elif model is not None:
            raise TypeError("Pass either config= or model=, not both")
        super().__init__(
            adapter=adapter,
            config=config,
            batch_size=config.batch_size,
            engine=FastEmbedEngine(
                config.model,
                execution,
                threads=config.threads,
                memory_arena=config.memory_arena,
                idle_unload_s=config.idle_unload_s,
            ),
        )
