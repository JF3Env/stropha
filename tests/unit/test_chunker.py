"""Tests for the chunker dispatcher and per-language chunkers."""

from __future__ import annotations

import itertools
from pathlib import Path

from stropha.ingest.chunker import Chunker
from stropha.ingest.chunkers.ast_generic import AstGenericChunker
from stropha.ingest.chunkers.base import MAX_CHARS_PER_CHUNK
from stropha.ingest.chunkers.fallback import FallbackChunker
from stropha.models import Chunk, SourceFile


def _make_file(tmp_path: Path, name: str, content: str, language: str = "python") -> SourceFile:
    p = tmp_path / name
    p.write_text(content)
    return SourceFile(
        path=p,
        rel_path=name,
        language=language,
        size_bytes=len(content.encode()),
    )


# ---- fallback (file-level) ----

def test_fallback_small_file_yields_single_chunk(tmp_path: Path) -> None:
    sf = _make_file(tmp_path, "x.txt", "tiny content here lorem ipsum\n", language="text")
    chunks = list(FallbackChunker().chunk(sf, sf.path.read_text()))
    assert len(chunks) == 1
    assert chunks[0].kind == "file"
    assert chunks[0].start_line == 1


def test_fallback_oversized_splits(tmp_path: Path) -> None:
    line = "x = 1\n"
    content = line * (MAX_CHARS_PER_CHUNK // len(line) + 100)
    sf = _make_file(tmp_path, "big.txt", content, language="text")
    chunks = list(FallbackChunker().chunk(sf, content))
    assert len(chunks) >= 2
    assert all(c.kind == "file_part" for c in chunks)
    for prev, cur in itertools.pairwise(chunks):
        assert cur.start_line == prev.end_line + 1


def test_fallback_empty_is_skipped(tmp_path: Path) -> None:
    sf = _make_file(tmp_path, "empty.txt", "   \n\n", language="text")
    assert list(FallbackChunker().chunk(sf, "   \n\n")) == []


# ---- dispatcher (Chunker) ----

def test_chunker_python_function(tmp_path: Path) -> None:
    # Needs to exceed SIMPLE_FILE_LINES threshold to trigger AST split.
    src = (
        '"""Module docstring."""\n'
        "from __future__ import annotations\n"
        "\n"
        "\n"
        "def alpha(x: int) -> int:\n"
        "    \"\"\"Add one.\"\"\"\n"
        "    return x + 1\n"
        "\n"
        "\n"
        "def beta(x: int) -> int:\n"
        "    \"\"\"Double.\"\"\"\n"
        "    return x * 2\n"
        "\n"
        "\n"
        "class Foo:\n"
        "    def bar(self) -> int:\n"
        "        \"\"\"Return 42.\"\"\"\n"
        "        return 42\n"
        "\n"
        "    def baz(self) -> str:\n"
        "        \"\"\"Return greeting.\"\"\"\n"
        "        return 'hello'\n"
    )
    sf = _make_file(tmp_path, "x.py", src, language="python")
    chunks = list(Chunker().chunk([sf]))
    kinds = {c.kind for c in chunks}
    assert "function" in kinds or "method" in kinds
    symbols = {c.symbol for c in chunks if c.symbol}
    assert any(s in symbols for s in ("alpha", "beta", "Foo.bar", "Foo.baz"))


def test_chunker_unknown_language_falls_back(tmp_path: Path) -> None:
    sf = _make_file(
        tmp_path, "config.toml",
        "[section]\nkey = 'value'\nother = 42\nmore = true\n",
        language="toml",
    )
    chunks = list(Chunker().chunk([sf]))
    assert len(chunks) == 1
    assert chunks[0].kind == "file"


def test_chunker_markdown_splits_by_heading(tmp_path: Path) -> None:
    src = (
        "# Title\n\n"
        "Intro paragraph with enough words to pass the minimum chunk size threshold.\n\n"
        "## First section\n\n"
        "Body of the first section with sufficient content to be indexed.\n\n"
        "## Second section\n\n"
        "Body of the second section also with plenty of content.\n"
    )
    sf = _make_file(tmp_path, "notes.md", src, language="markdown")
    chunks = list(Chunker().chunk([sf]))
    assert len(chunks) >= 2
    symbols = [c.symbol for c in chunks]
    assert "First section" in symbols
    assert "Second section" in symbols
    # Parent link: H2 sections should reference the H1 title.
    h1 = next(c for c in chunks if c.symbol == "Title")
    children = [c for c in chunks if c.parent_chunk_id == h1.chunk_id]
    assert len(children) == 2


def test_chunker_gherkin_emits_scenarios(tmp_path: Path) -> None:
    src = (
        "Feature: Submitting an answer\n"
        "  Background:\n"
        "    Given a student with an active enrollment\n"
        "\n"
        "  Scenario: Correct answer increases streak\n"
        "    When the student submits a correct answer\n"
        "    Then the streak counter increases by 1\n"
        "\n"
        "  Scenario: Wrong answer resets streak\n"
        "    When the student submits a wrong answer\n"
        "    Then the streak counter resets to 0\n"
    )
    sf = _make_file(tmp_path, "submit.feature", src, language="gherkin")
    chunks = list(Chunker().chunk([sf]))
    kinds = [c.kind for c in chunks]
    assert "feature" in kinds
    assert kinds.count("scenario") == 2


def test_chunker_deterministic_ids(tmp_path: Path) -> None:
    src = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
    sf = _make_file(tmp_path, "x.py", src, language="python")
    first = list(Chunker().chunk([sf]))
    second = list(Chunker().chunk([sf]))
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


# --------------------------------------------------------------------------- leftover code


def _ast_chunks(tmp_path: Path, name: str, language: str, source: str) -> list[Chunk]:
    from stropha.ingest.chunkers.ast_generic import AstGenericChunker

    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    file = SourceFile(
        path=path, rel_path=name, language=language, size_bytes=len(source.encode())
    )
    return list(AstGenericChunker(language).chunk(file, source))


def test_code_outside_functions_is_indexed(tmp_path: Path) -> None:
    source = (
        "import os\nfrom a import (\n    first_name,\n    second_name,\n)\n\n"
        "RETRY_LIMITS = {'short': 3, 'long': 9}\n\n\n"
        "class Settings:\n    timeout_seconds: int = 30\n    endpoint_url: str = 'x'\n\n"
        "    def load(self):\n        value = os.environ['A']\n        return value\n\n\n"
        "# only a comment that nobody needs to find\n\n"
        "def run():\n    result = Settings().load()\n    return result\n\n\n"
        "register_everything(run, retries=5)\n"
    )
    chunks = _ast_chunks(tmp_path, "a.py", "python", source)
    code = [c for c in chunks if c.kind == "code"]
    assert [c.content.strip().splitlines()[0] for c in code] == [
        "RETRY_LIMITS = {'short': 3, 'long': 9}",
        "register_everything(run, retries=5)",
    ]
    lines = source.splitlines()
    for chunk in code:
        assert chunk.content.splitlines() == lines[chunk.start_line - 1 : chunk.end_line]
    assert "timeout_seconds" in code[0].content
    assert not any("first_name" in c.content for c in code)


def test_code_inside_anonymous_callbacks_is_indexed_in_small_pieces(tmp_path: Path) -> None:
    body = "".join(
        f"  $scope.action{i} = function() {{\n    save(order{i});\n  }};\n\n" for i in range(200)
    )
    source = f"app.controller('X', function($scope) {{\n{body}}});\nfunction named() {{\n  go();\n}}\n"
    code = [c for c in _ast_chunks(tmp_path, "x.js", "javascript", source) if c.kind == "code"]
    assert len(code) > 3
    assert max(len(c.content) for c in code) <= 3_000
    text = "".join(c.content for c in code)
    assert all(f"save(order{i})" in text for i in range(200))


def test_anonymous_functions_take_the_name_they_are_bound_to(tmp_path: Path) -> None:
    code = """import a from "a";

export const useBot = (id: number) => {
  return id + 1000000;
};

export const Card: React.FC<{
  title: string;
  onClick: () => void;
}> = ({ title }) => {
  return title + "card content";
};

class Box {
  private onOpen = async (x: number) => { return x + 1000000; };
}

test("rejects empty names", () => { expect(save("")).toBe(false); });
"""
    chunks = [
        c for c in AstGenericChunker("typescript").chunk(_make_file(tmp_path, "a.ts", code, "typescript"), code)
        if c.kind == "function"
    ]
    lines = code.splitlines()
    assert [(c.symbol, c.start_line) for c in chunks] == [
        ("useBot", 3), ("Card", 7), ("Box.onOpen", 15), (None, 18),
    ]
    for chunk in chunks:
        assert chunk.content.splitlines()[0].strip() in lines[chunk.start_line - 1]
        assert chunk.content.strip().startswith(("export const", "private", "test("))
