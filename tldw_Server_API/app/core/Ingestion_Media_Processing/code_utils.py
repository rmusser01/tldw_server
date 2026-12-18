from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import Any

from loguru import logger

MAX_CODE_CHUNKS = 16_384
MAX_CODE_CHUNK_BYTES = 64 * 1024 * 1024
_LINE_BREAKS = str.maketrans({ord(sep): "\n" for sep in "\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"})


class CodeChunkLimitError(ValueError):
    """The file's projected chunk count or aggregate text exceeds its budget."""


def _validate_window(size: int, overlap: int) -> None:
    """Require a positive stride independently of the HTTP form."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Expected a positive chunk size and 0 <= overlap < chunk size")


def _check_output_limit(count: int, byte_count: int) -> None:
    """Bound both metadata-bearing records and repeated UTF-8 chunk text."""
    if count > MAX_CODE_CHUNKS or byte_count > MAX_CODE_CHUNK_BYTES:
        raise CodeChunkLimitError(
            f"Code chunk output exceeds the per-file limit of {MAX_CODE_CHUNKS} chunks or "
            f"{MAX_CODE_CHUNK_BYTES} UTF-8 bytes."
        )


def detect_code_language(filename: str) -> str:
    """
    Infer a language label from the file extension.

    Mirrors the previous endpoint-local `_detect_code_language` behavior.
    """
    ext = Path(filename).suffix.lower()
    return {
        ".py": "python",
        ".c": "c",
        ".h": "c-header",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".hpp": "cpp",
        ".cs": "csharp",
        ".java": "java",
        ".kt": "kotlin",
        ".kts": "kotlin",
        ".swift": "swift",
        ".rs": "rust",
        ".go": "go",
        ".rb": "ruby",
        ".php": "php",
        ".pl": "perl",
        ".lua": "lua",
        ".sql": "sql",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".ini": "ini",
        ".cfg": "ini",
        ".conf": "conf",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
    }.get(ext, ext.lstrip(".") or "text")


def read_text_safe(path: Path) -> str:
    """Decode a single read, retaining the text reader's universal newline behavior."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _line_offsets(source: bytes, total: int, starts: range, size: int) -> dict[int, int]:
    """Index only chunk boundaries, even when one window spans millions of blank lines."""
    needed = set(starts)
    needed.update(start + size for start in starts if start + size < total)
    needed.discard(0)
    # Give the final line a virtual newline if the original lacks one. Every
    # chunk then ends one byte before its exclusive end-line offset.
    offsets = {0: 0, total: len(source) + int(not source.endswith(b"\n"))}
    breaks = re.finditer(b"\n", source)
    previous = 0
    for line in sorted(needed):
        offsets[line] = next(islice(breaks, line - previous - 1, None)).end()
        previous = line
    return offsets


def _materialize_line_chunks(
    source: bytes, starts: range, offsets: dict[int, int], size: int, total: int, language: str
) -> list[dict[str, Any]]:
    """Decode exactly the preflighted ranges with one-based inclusive line metadata."""
    chunks = []
    for start in starts:
        end = min(total, start + size)
        chunks.append(
            {
                "text": source[offsets[start] : offsets[end] - 1].decode("utf-8"),
                "metadata": {
                    "language": language,
                    "start_line": start + 1,
                    "end_line": end,
                    "total_lines": total,
                    "chunk_method": "lines",
                },
            }
        )
    return chunks


def chunk_code_lines(
    text: str,
    lines_per_chunk: int,
    overlap: int,
    language: str,
) -> list[dict[str, Any]]:
    """Preflight exact line-window count and UTF-8 bytes before copying any windows."""
    _validate_window(lines_per_chunk, overlap)
    if not text:
        return []
    # Match "\n".join(text.splitlines()) without allocating an object per line.
    source = text.replace("\r\n", "\n").translate(_LINE_BREAKS).encode("utf-8")
    total = source.count(b"\n") + int(not source.endswith(b"\n"))
    step = lines_per_chunk - overlap
    count = 1 + (max(0, total - lines_per_chunk) + step - 1) // step
    _check_output_limit(count, 0)
    starts = range(0, count * step, step)
    offsets = _line_offsets(source, total, starts, lines_per_chunk)
    projected = sum(offsets[min(total, start + lines_per_chunk)] - 1 - offsets[start] for start in starts)
    _check_output_limit(count, projected)
    return _materialize_line_chunks(source, starts, offsets, lines_per_chunk, total, language)


def _structure_metadata(chunk: Any, language: str, index: int, total: int) -> dict[str, Any]:
    """Expose declaration spans and preserve the structure-aware response fields."""
    metadata = asdict(chunk.metadata)
    metadata.update(metadata.pop("options", {}) or {})
    metadata.setdefault("chunk_method", "code")
    metadata.setdefault("language", language)
    if metadata.get("start_line") is None or metadata.get("end_line") is None:
        try:
            blocks = metadata.get("blocks") or []
            for key, bound in (("start_line", min), ("end_line", max)):
                values = [block[key] for block in blocks if isinstance(block, dict) and block.get(key) is not None]
                if values:
                    metadata[key] = int(bound(values))
        except (KeyError, TypeError, ValueError, RuntimeError):
            logger.debug("Failed to derive code chunk line bounds")
    metadata.update(chunk_index=index, total_chunks=total)
    return metadata


def _chunk_code_structure(text: str, size: int, overlap: int, language: str) -> list[dict[str, Any]]:
    """Use the public structural chunker, retaining its source ranges and block metadata."""
    from tldw_Server_API.app.core.Chunking.base import ChunkerConfig, ChunkingMethod
    from tldw_Server_API.app.core.Chunking.chunker import Chunker

    _validate_window(size, overlap)
    # Structural cores pack disjoint source spans up to size, then prefix
    # overlap. The public chunker emits no chunks for whitespace-only text.
    if text and not text.isspace():
        _check_output_limit((len(text) + size - 1) // size, len(text.encode("utf-8")))
    config = ChunkerConfig(default_method=ChunkingMethod.CODE, default_max_size=size, default_overlap=overlap)
    chunker = Chunker(config=config)
    results = chunker.chunk_text_with_metadata(text, method="code", max_size=size, overlap=overlap, language=language)
    total = len(results)
    _check_output_limit(total, sum(len(chunk.text.encode("utf-8")) for chunk in results))
    return [
        {"text": chunk.text, "metadata": _structure_metadata(chunk, language, index, total)}
        for index, chunk in enumerate(results, start=1)
    ]


def chunk_code(
    text: str, method: str, size: int, overlap: int, language: str
) -> tuple[list[dict[str, Any]], str | None]:
    """Apply the same bounded line policy to explicit and fallback chunking."""
    if method == "lines":
        return chunk_code_lines(text, size, overlap, language), None
    if method != "code":
        raise ValueError("Expected 'code' or 'lines' chunk method")
    try:
        from tldw_Server_API.app.core.Chunking import ChunkingError

        with suppress(ChunkingError):
            return _chunk_code_structure(text, size, overlap, language), None
    except CodeChunkLimitError:
        raise
    except (
        ArithmeticError,
        AttributeError,
        ImportError,
        LookupError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        logger.debug("Structural code chunking unavailable")
    warning = "Structure-aware code chunker failed; fell back to line chunking."
    return chunk_code_lines(text, size, overlap, language), warning


__all__ = ["CodeChunkLimitError", "detect_code_language", "read_text_safe", "chunk_code_lines", "chunk_code"]
