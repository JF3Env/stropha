"""Tests for ONNX models FastEmbed does not list itself."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastembed import TextEmbedding

from stropha.adapters.embedder.local import (
    EXTRA_MODELS,
    LocalEmbedder,
    LocalEmbedderConfig,
    _extra_model_dir,
    _register_extra_model,
)

JINA_INT8 = "jinaai/jina-embeddings-v2-base-code-int8"


def test_registration_is_idempotent_and_uses_the_quantized_file() -> None:
    for _ in range(2):
        _register_extra_model(JINA_INT8, EXTRA_MODELS[JINA_INT8])
    entries = [m for m in TextEmbedding.list_supported_models() if m["model"] == JINA_INT8]
    assert len(entries) == 1
    assert entries[0]["model_file"] == "onnx/model_quantized.onnx"
    assert entries[0]["dim"] == 768


def test_missing_weight_file_is_downloaded_even_if_repo_is_cached(tmp_path: Path) -> None:
    extra = EXTRA_MODELS[JINA_INT8]
    with patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as download:
        _extra_model_dir(extra)
        assert download.call_count == 2  # cached repo lacks the file: fetch it
        (tmp_path / "onnx").mkdir()
        (tmp_path / extra.model_file).touch()
        _extra_model_dir(extra)
        assert download.call_count == 3
        assert download.call_args.kwargs["local_files_only"] is True


def test_extra_model_caps_tokens_and_has_its_own_identity() -> None:
    model = MagicMock()
    model.embed.side_effect = lambda texts, **_: iter([[0.0] * 768 for _ in texts])
    with (
        patch("fastembed.TextEmbedding", return_value=model) as ctor,
        patch("stropha.adapters.embedder.local._register_extra_model"),
        patch("stropha.adapters.embedder.local._extra_model_dir", return_value="/m"),
    ):
        embedder = LocalEmbedder(LocalEmbedderConfig(model=JINA_INT8))
    assert ctor.call_args.kwargs["model_name"] == JINA_INT8
    model.model.tokenizer.enable_truncation.assert_called_once_with(max_length=512)
    assert embedder.adapter_id == f"local:{JINA_INT8}:768"
    embedder.embed_documents(["a", "b"])
    assert model.embed.call_args.kwargs == {"batch_size": 1}
