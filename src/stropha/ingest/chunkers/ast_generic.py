"""Generic AST chunker built on tree-sitter-language-pack's `process()`.

Strategy (spec §3.3.1 hierarchical):
- Each top-level container (Class/Interface/Enum/Struct/Module) → meso chunk.
- Each function / method inside a container or at module level → micro chunk.
- Each micro chunk references its container via `parent_chunk_id` and `parent_symbol`.

We skip emitting a container body chunk if it is identical to the file (i.e.
the file is a single class) — would only duplicate content with the methods.

Lines that no function chunk holds (constants, settings, class fields, scripts,
code inside anonymous callbacks) become ``code`` chunks, so every line of code is
searchable. Runs with only imports, comments or brackets are left out.

Files smaller than `SIMPLE_FILE_LINES` lines just emit one file-level chunk
(no point in AST decomposition for utility files).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import tree_sitter_language_pack as tslp

from ...logging import get_logger
from ...models import Chunk, SourceFile
from .base import (
    MAX_CHARS_PER_CHUNK,
    MIN_CHARS_PER_CHUNK,
    count_lines,
    make_chunk_id,
    sha256_hex,
)

log = get_logger(__name__)

# Below this line count, just emit one file-level chunk.
SIMPLE_FILE_LINES = 15

# StructureKind values we treat as "containers" (emit a container chunk + recurse).
_CONTAINER_KINDS = {
    "Class", "Interface", "Enum", "Struct", "Trait", "Impl", "Module",
    "Namespace", "Object", "Protocol", "Record", "Union",
}

# StructureKind values we treat as "leaves" (emit one micro chunk, no recursion).
_LEAF_KINDS = {
    "Function", "Method", "Constructor", "Getter", "Setter",
    "AssociatedFunction",
}


# Lines that carry no searchable code of their own.
_NOISE_LINE = re.compile(
    r"\s*(?:import\b|from\s+\S+\s+import\b|package\b|using\b|use\s|#include\b|export\s+\*"
    r"|//|/\*|\*|#|@|[\W_]*$)"
)
_LONG_IMPORT = re.compile(r"^(?:import|from|export|use)\b[^;=(){}\n]*[{(][^{}()]*[})]", re.M)
_FUNCTION_KINDS = ("function", "method")

# What stands before an anonymous function that gives it a name:
# "export const name: Type = memo(", "obj.name = ", "private name = ", "name: ".
_NAMED_BY = re.compile(
    r"""(?:^|\n)[ \t]*
    (?:
        (?:export\s+(?:default\s+)?)?(?:(?:const|let|var)\s+)?
        (?:(?:public|private|protected|static|readonly|override)\s+)*
        (?P<assigned>[\w$\#]+(?:\.[\w$]+)*)\s*
        (?::(?:\{[^{}]*\}|[^;={}]|=>)*)?
        =\s*
        (?:(?:React\.)?\w+(?:<[^()]*>)?\(\s*)*
      | ["']?(?P<key>[\w$-]+)["']?\s*:\s*
    )$""",
    re.X,
)
# Longest prefix to look at; a type annotation can take several lines.
_NAMED_BY_CHARS = 600
_RECEIVER = re.compile(r"^(?:(?:this|self|exports|module|window|\$scope|vm)\.)+|\bprototype\.")

# Leftover code has no natural unit, so keep it near the size of a long function.
MAX_LEFTOVER_CHARS = 3_000


def _kind_str(item: Any) -> str:
    """Normalize StructureKind enum to a comparable string."""
    return str(item.kind).split(".")[-1]


def _qualified_name(stack: list[str], name: str | None) -> str | None:
    if not name:
        return None
    return ".".join([*stack, name]) if stack else name


def _slice_ast_span(content: str, span: Any) -> str:
    """Return one tree-sitter byte span without unrelated same-line syntax."""
    raw = content.encode("utf-8")
    start = max(0, min(len(raw), int(span.start_byte)))
    end = max(start, min(len(raw), int(span.end_byte)))

    line_start = raw.rfind(b"\n", 0, start) + 1
    if not raw[line_start:start].strip(b" \t\r"):
        start = line_start

    line_end = raw.find(b"\n", end)
    line_end = len(raw) if line_end < 0 else line_end
    if not raw[end:line_end].strip(b" \t\r"):
        end = line_end

    return raw[start:end].decode("utf-8")


def _naming_prefix(content: str, span: Any) -> tuple[str | None, str]:
    """Return the name an anonymous function is bound to and the code before it.

    Without a name, the code is the rest of the line, such as the title in
    ``test("rejects empty names", () => {``.
    """
    before = content.encode("utf-8")[: max(0, int(span.start_byte))].decode("utf-8")
    window = before[-_NAMED_BY_CHARS:]
    # The last statement that could hold the binding is the one that ends here.
    for start in reversed([m.start() for m in re.finditer(r"^", window, re.M)][-12:]):
        match = _NAMED_BY.fullmatch(window[start:])
        if match is not None and (start > 0 or len(before) <= _NAMED_BY_CHARS):
            name = _RECEIVER.sub("", match["assigned"] or match["key"])
            return name, window[start:]
    line = before[before.rfind("\n") + 1 :].lstrip()
    # In "a.filter((x) => …).map((x) => …)" only the first one takes the line.
    return None, "" if "=>" in line else line


class AstGenericChunker:
    """Uses tslp.process() for languages with structure extraction support."""

    def __init__(self, language: str) -> None:
        self._language = language

    def chunk(self, file: SourceFile, content: str) -> Iterator[Chunk]:
        line_total = count_lines(content)
        if line_total <= SIMPLE_FILE_LINES or len(content) < MIN_CHARS_PER_CHUNK:
            yield from self._file_chunk(file, content, line_total)
            return

        try:
            # ``tree_sitter_language_pack`` exports ``ProcessConfig`` twice:
            # ``options.ProcessConfig`` (typed dataclass) is what we want to
            # construct, but the native ``process()`` wrapper is typed
            # against ``_native.ProcessConfig`` from the C extension. They
            # are layout-compatible at runtime; the cast is a no-op.
            result = tslp.process(
                content,
                tslp.ProcessConfig(  # type: ignore[arg-type]
                    language=self._language,
                    structure=True,
                    imports=False,
                    exports=False,
                    symbols=False,
                ),
            )
        except Exception as exc:
            log.warning(
                "ast_chunker.fallback",
                language=self._language,
                path=file.rel_path,
                error=str(exc),
            )
            yield from self._file_chunk(file, content, line_total)
            return

        if not result.structure:
            yield from self._file_chunk(file, content, line_total)
            return

        # Walk structure: emit container chunks + leaf chunks; track parent.
        emitted = 0
        emitted_by_id: dict[str, Chunk] = {}
        for item in result.structure:
            for chunk in self._walk(file, content, item, parent_stack=[], parent_chunk_id=None):
                previous = emitted_by_id.get(chunk.chunk_id)
                # Distinct byte spans can normalize to the same persisted
                # line/content chunk. Keep one copy, but leave conflicting
                # same-ID chunks visible to the pipeline's duplicate guard.
                if previous is not None and previous == chunk:
                    continue
                emitted_by_id.setdefault(chunk.chunk_id, chunk)
                emitted += 1
                yield chunk

        if emitted == 0:
            yield from self._file_chunk(file, content, line_total)
            return
        yield from self._remaining_code(file, content, list(emitted_by_id.values()))

    # ---- internals ----

    def _remaining_code(
        self, file: SourceFile, content: str, chunks: list[Chunk]
    ) -> Iterator[Chunk]:
        """Emit the runs of lines that no function chunk holds."""
        lines = content.splitlines(keepends=True)
        noise = [_NOISE_LINE.match(line) is not None for line in lines]
        for block in _LONG_IMPORT.finditer(content):
            first = content.count("\n", 0, block.start())
            for index in range(first, content.count("\n", 0, block.end()) + 1):
                noise[index] = True
        held = [False] * len(lines)
        for chunk in chunks:
            if chunk.kind.startswith(_FUNCTION_KINDS):
                for index in range(chunk.start_line - 1, min(chunk.end_line, len(lines))):
                    held[index] = True
        containers = [c for c in chunks if not c.kind.startswith(_FUNCTION_KINDS)]

        run: list[int] = []
        size = 0
        for index, line in enumerate(lines):
            if held[index]:
                yield from self._code_chunk(file, lines, noise, run, containers)
                run, size = [], 0
                continue
            # Split long runs, at a blank line when there is one nearby.
            full = size + len(line) > MAX_LEFTOVER_CHARS
            if full or (size > MAX_LEFTOVER_CHARS * 2 // 3 and not line.strip()):
                yield from self._code_chunk(file, lines, noise, run, containers)
                run, size = [], 0
            run.append(index)
            size += len(line)
        yield from self._code_chunk(file, lines, noise, run, containers)

    def _code_chunk(
        self,
        file: SourceFile,
        lines: list[str],
        noise: list[bool],
        run: list[int],
        containers: list[Chunk],
    ) -> Iterator[Chunk]:
        code = [index for index in run if not noise[index]]
        if sum(len(lines[index].strip()) for index in code) < MIN_CHARS_PER_CHUNK:
            return
        start, end = code[0] + 1, code[-1] + 1
        around = [c for c in containers if c.start_line <= start and end <= c.end_line]
        parent = min(around, key=lambda c: c.end_line - c.start_line, default=None)
        text = "".join(lines[start - 1 : end])
        digest = sha256_hex(text)
        yield Chunk(
            chunk_id=make_chunk_id(file.rel_path, start, end, digest),
            rel_path=file.rel_path,
            language=file.language,
            kind="code",
            symbol=None,
            parent_chunk_id=parent.chunk_id if parent else None,
            start_line=start,
            end_line=end,
            content=text,
            content_hash=digest,
        )

    def _file_chunk(self, file: SourceFile, content: str, line_total: int) -> Iterator[Chunk]:
        """Emit a single file-level chunk (or split if oversized)."""
        if len(content) <= MAX_CHARS_PER_CHUNK:
            h = sha256_hex(content)
            yield Chunk(
                chunk_id=make_chunk_id(file.rel_path, 1, line_total, h),
                rel_path=file.rel_path,
                language=file.language,
                kind="file",
                symbol=None,
                start_line=1,
                end_line=line_total,
                content=content,
                content_hash=h,
            )
        else:
            yield from self._slice_split(file, content, 1, line_total, kind="file_part")

    def _slice_split(
        self,
        file: SourceFile,
        content: str,
        start_line: int,
        end_line: int,
        *,
        kind: str,
        symbol: str | None = None,
        parent_chunk_id: str | None = None,
        span_content: str | None = None,
    ) -> Iterator[Chunk]:
        """Split an oversized span on line boundaries."""
        lines = (
            span_content.splitlines(keepends=True)
            if span_content is not None
            else content.splitlines(keepends=True)[start_line - 1 : end_line]
        )
        buf: list[str] = []
        buf_len = 0
        s = start_line
        cur = start_line - 1
        for line in lines:
            cur += 1
            if buf_len + len(line) > MAX_CHARS_PER_CHUNK and buf:
                text = "".join(buf)
                h = sha256_hex(text)
                yield Chunk(
                    chunk_id=make_chunk_id(file.rel_path, s, cur - 1, h),
                    rel_path=file.rel_path,
                    language=file.language,
                    kind=kind,
                    symbol=symbol,
                    parent_chunk_id=parent_chunk_id,
                    start_line=s,
                    end_line=cur - 1,
                    content=text,
                    content_hash=h,
                )
                buf = []
                buf_len = 0
                s = cur
            buf.append(line)
            buf_len += len(line)
        if buf:
            text = "".join(buf)
            h = sha256_hex(text)
            yield Chunk(
                chunk_id=make_chunk_id(file.rel_path, s, cur, h),
                rel_path=file.rel_path,
                language=file.language,
                kind=kind,
                symbol=symbol,
                parent_chunk_id=parent_chunk_id,
                start_line=s,
                end_line=cur,
                content=text,
                content_hash=h,
            )

    def _walk(
        self,
        file: SourceFile,
        content: str,
        item: Any,
        *,
        parent_stack: list[str],
        parent_chunk_id: str | None,
    ) -> Iterator[Chunk]:
        kind = _kind_str(item)
        span = item.span
        if span is None:
            return
        start = max(1, int(span.start_line) + 1)
        end = max(start, int(span.end_line) + 1)
        name = item.name
        qualified = _qualified_name(parent_stack, name)

        if kind in _LEAF_KINDS:
            body = _slice_ast_span(content, span).rstrip("\n") + "\n"
            if not name:
                name, prefix = _naming_prefix(content, span)
                qualified = _qualified_name(parent_stack, name)
                body = prefix + body.lstrip()
                start -= prefix.count("\n")
            if len(body.strip()) < MIN_CHARS_PER_CHUNK:
                return
            chunk_kind = "method" if kind in {"Method", "Constructor", "Getter", "Setter"} else "function"
            if len(body) <= MAX_CHARS_PER_CHUNK:
                h = sha256_hex(body)
                yield Chunk(
                    chunk_id=make_chunk_id(file.rel_path, start, end, h),
                    rel_path=file.rel_path,
                    language=file.language,
                    kind=chunk_kind,
                    symbol=qualified,
                    parent_chunk_id=parent_chunk_id,
                    start_line=start,
                    end_line=end,
                    content=body,
                    content_hash=h,
                )
            else:
                yield from self._slice_split(
                    file, content, start, end,
                    kind=f"{chunk_kind}_part",
                    symbol=qualified,
                    parent_chunk_id=parent_chunk_id,
                    span_content=body,
                )
            return

        if kind in _CONTAINER_KINDS:
            container_kind = {
                "Class": "class", "Interface": "interface", "Enum": "enum",
                "Struct": "struct", "Trait": "trait", "Impl": "impl",
                "Module": "module", "Namespace": "namespace", "Object": "object",
                "Protocol": "protocol", "Record": "record", "Union": "union",
            }.get(kind, "container")

            container_chunk_id: str | None = None
            # Decide whether to emit a container "skeleton" chunk. We skip Module
            # entirely (it just wraps the file). For classes/interfaces/etc. we
            # emit a compact summary that ALWAYS includes the qualified name,
            # so BM25 can match the type by identifier even when the body lives
            # in separate method chunks.
            if kind != "Module" and qualified is not None:
                signature = (getattr(item, "signature", None) or "").strip()
                doc = (getattr(item, "doc_comment", None) or "").strip()
                child_names = [
                    f"  {_kind_str(c).lower()} {c.name}"
                    for c in (item.children or [])
                    if c.name
                ]
                header = f"{container_kind} {qualified}"
                parts: list[str] = []
                if doc:
                    parts.append(doc)
                parts.append(header)
                if signature and signature != header:
                    parts.append(signature)
                if child_names:
                    parts.append("Members:\n" + "\n".join(child_names))
                skeleton = "\n".join(parts).strip()

                if len(skeleton) >= MIN_CHARS_PER_CHUNK:
                    h = sha256_hex(skeleton)
                    container_chunk_id = make_chunk_id(file.rel_path, start, end, h)
                    yield Chunk(
                        chunk_id=container_chunk_id,
                        rel_path=file.rel_path,
                        language=file.language,
                        kind=container_kind,
                        symbol=qualified,
                        parent_chunk_id=parent_chunk_id,
                        start_line=start,
                        end_line=end,
                        content=skeleton + "\n",
                        content_hash=h,
                    )

            new_stack = parent_stack + ([name] if name else [])
            for child in item.children or []:
                yield from self._walk(
                    file, content, child,
                    parent_stack=new_stack,
                    parent_chunk_id=container_chunk_id or parent_chunk_id,
                )
            return

        # Unknown kind — recurse into children but do not emit a chunk for `item`.
        new_stack = parent_stack + ([name] if name else [])
        for child in item.children or []:
            yield from self._walk(
                file, content, child,
                parent_stack=new_stack,
                parent_chunk_id=parent_chunk_id,
            )
