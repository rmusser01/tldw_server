"""Source text accounting and bounded construction in CodeGraph context."""

from __future__ import annotations

from dataclasses import replace
from io import BufferedReader, TextIOWrapper
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.CodeGraph.context import CodeGraphContextBuilder
from tldw_Server_API.app.core.CodeGraph.models import CodeGraphNode, codegraph_node_to_dict
from tldw_Server_API.app.core.MCP_unified.tests.test_codegraph_module import _context, _module_with_settings


def _source_chars(value: Any) -> int:
    """Count source-derived string values, excluding control fields and user input."""
    if isinstance(value, dict):
        return sum(
            _source_chars(child)
            for key, child in value.items()
            if key
            not in {
                "id",
                "node_id",
                "workspace_key",
                "task",
                "query",
                "kind",
                "language",
                "flags",
                "visibility",
                "provenance",
                "errors",
            }
        )
    if isinstance(value, (list, tuple)):
        return sum(_source_chars(child) for child in value)
    return len(value) if isinstance(value, str) else 0


@pytest.mark.parametrize("include_code", [False, True])
@pytest.mark.asyncio
async def test_task_context_charges_repeated_indexed_docstrings(tmp_path: Path, include_code: bool) -> None:
    """Include the same node's text in the total each time a relationship repeats it."""
    root = tmp_path / "src"
    root.mkdir()
    doc = "é" * 20_000
    (root / "app.py").write_text(
        f'def helper():\n    """{doc}"""\n    pass\n\ndef run():\n    helper()\n', encoding="utf-8"
    )
    module = _module_with_settings(tmp_path, root, {"max_context_chars": 128})
    await module.execute_tool("codegraph.index", {}, context=_context())
    args = {"task": "helper", "include_code": include_code}
    result = await module.execute_tool("codegraph.context", args, context=_context())
    (node,) = result["nodes"]
    (relationship,) = result["relationships"]
    assert node["id"] == relationship["target"]["id"]
    assert _source_chars(result) == result["truncation"]["used_chars"] == 128
    assert result["truncation"]["truncated"]
    assert bool(result["files"][0]["snippets"]) is include_code
    lookup = await module.execute_tool("codegraph.search", {"query": "helper"}, context=_context())
    assert lookup["results"][0]["docstring"] == doc


def _node() -> CodeGraphNode:
    """Build a reusable non-Python graph node."""
    return CodeGraphNode(
        id="node_stable",
        identity_key="stable",
        kind="function",
        name="f",
        qualified_name="f",
        file_path="x.ts",
        language="typescript",
        start_line=1,
        end_line=1,
    )


@given(limit=st.integers(min_value=0, max_value=500))
def test_context_counts_values_without_modifying_graph(limit: int) -> None:
    """Charge nested metadata independently at each repeated endpoint."""
    node = replace(
        _node(),
        name="x" * 25,
        qualified_name="q" * 25,
        signature="f" * 15,
        docstring="d" * 31,
        metadata={"labels": ["α" * 10, {"alias": "b" * 19}]},
    )
    data = codegraph_node_to_dict(node)
    relationship = {"id": "edge", "file_path": "x.ts", "source": data, "target": data, "metadata": {"alias": "f"}}
    builder = CodeGraphContextBuilder(workspace_root=Path.cwd(), max_context_chars=limit, max_file_size_bytes=50)
    result = builder.build(task="f", nodes=(node,), relationships=(relationship,), max_files=1, include_code=False)
    expected = _source_chars([data, relationship, node.file_path])
    assert _source_chars(result) == result["truncation"]["used_chars"] == min(expected, limit)
    assert result["truncation"]["truncated"] is (limit < expected)
    assert result["nodes"][0]["id"] == result["relationships"][0]["source"]["id"] == "node_stable"
    assert result["relationships"][0]["id"] == "edge"
    assert data["docstring"] == "d" * 31
    assert data["metadata"]["labels"][1]["alias"] == "b" * 19


@pytest.mark.parametrize(
    ("language", "prefix", "fill"),
    [
        ("python", b"def f():\n", b" "),
        ("typescript", b"def f():\n", b" "),
        ("python", b"# coding: ", b"x"),
    ],
)
def test_long_span_only_reads_bounded_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, prefix: bytes, fill: bytes
) -> None:
    """Reject whole-file reads, unbounded line reads, and reading the tail of a truncated span."""
    node = replace(_node(), language=language, end_line=150_002)
    path = tmp_path / node.file_path
    path.write_bytes(prefix + fill * 1_000_000 + b"pass\n" * 150_000)
    real_open = Path.open
    reads = []

    class TrackedReader(BufferedReader):
        """Observe the real reads that feed the text decoder."""

        def read1(self, size: int = -1) -> bytes:
            reads.append(size)
            return super().read1(size)

        def read(self, size: int | None = -1) -> bytes:
            reads.append(-1 if size is None else size)
            return super().read(size)

    def track_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == path:
            reader = TrackedReader(real_open(path, "rb", buffering=0))
            return reader if "b" in mode else TextIOWrapper(reader, **kwargs)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=24, max_file_size_bytes=2_000_000)
    result = builder.build(task="f", nodes=(node,), relationships=(), max_files=1, include_code=True)
    assert reads and min(reads) >= 0 and sum(reads) < 100_000
    if prefix.startswith(b"#"):
        assert result["files"][0]["errors"] == ["source file decoding failed: SyntaxError"]
        assert not result["files"][0]["snippets"]
        return
    (snippet,) = result["files"][0]["snippets"]
    assert snippet["text"] == (prefix + fill * 14)[:14].decode()
    assert snippet["end_line"] == 1 + snippet["text"].count("\n")
    assert snippet["truncated"] and _source_chars(result) == 24


@pytest.mark.parametrize("source", [b"", b"\n", b"\na", b"\n\n\n\n\n", b"hello\r\n"])
def test_empty_lines_and_exact_fit(tmp_path: Path, source: bytes) -> None:
    """Report the actual source range, including empty and final lines."""
    node = _node()
    (tmp_path / node.file_path).write_bytes(source)
    expected = source.decode().splitlines()[:4]
    limit = 10 + len("\n".join(expected))
    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=limit, max_file_size_bytes=100)
    result = builder.build(task="f", nodes=(node,), relationships=(), max_files=1, include_code=True)
    (snippet,) = result["files"][0]["snippets"]
    assert snippet["text"] == "\n".join(expected)
    assert (snippet["start_line"], snippet["end_line"]) == (1, len(expected))
    assert not result["truncation"]["truncated"]


def test_context_with_no_budget_never_opens_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Source reading is unnecessary after metadata exhausts the budget."""
    node = _node()
    (tmp_path / node.file_path).write_text("function f() {}", encoding="utf-8")
    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=0, max_file_size_bytes=100)

    def unexpected_open(*args: Any, **kwargs: Any) -> None:
        pytest.fail("opened source without any character budget")

    monkeypatch.setattr(Path, "open", unexpected_open)
    result = builder.build(task="f", nodes=(node,), relationships=(), max_files=1, include_code=True)
    assert result["truncation"]["used_chars"] == 0
    assert result["truncation"]["truncated"]


def test_ranked_windows_keep_physical_lines_across_blocks(tmp_path: Path) -> None:
    """Disordered overlapping windows preserve physical Python line numbers and BOM handling."""
    node = replace(_node(), language="python")
    lines = ["# café", "# coding: utf-8"] + [f"{i}é" * 350 for i in range(32)]
    path = tmp_path / node.file_path
    path.write_bytes("\r\n".join(lines).encode("utf-8-sig"))
    targets = (29, 11, 28, 1)
    nodes = tuple(replace(node, start_line=n, end_line=n) for n in targets)
    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=100_000, max_file_size_bytes=100_000)
    result = builder.build(task="f", nodes=nodes, relationships=(), max_files=1, include_code=True)
    assert [s["text"] for s in result["files"][0]["snippets"]] == [
        "\n".join(lines[max(0, n - 4) : n + 3]) for n in targets
    ]


@pytest.mark.parametrize(
    "header",
    [
        "#" + "x" * 50_000 + " coding: latin-1",
        "#" + "x" * 8187 + " coding: latin-1",
        "#" + "x" * 8180 + " coding: latin-1",
        "# coding=" + " " * 20_000 + "latin-1",
        " " * 8192 + "# ordinary\n# coding: latin-1",
        " " * 8192 + "\n# coding: latin-1",
    ],
)
def test_python_cookie_across_long_header_blocks(tmp_path: Path, header: str) -> None:
    """A supported encoding declaration may occur late in a header comment."""
    line = 5 + header.count("\n")
    node = replace(_node(), language="python", start_line=line, end_line=line)
    source = header + "\n# café\n\n\ndef f(): pass\n"
    (tmp_path / node.file_path).write_bytes(source.encode("latin-1"))
    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=500, max_file_size_bytes=100_000)
    result = builder.build(task="f", nodes=(node,), relationships=(), max_files=1, include_code=True)
    assert result["files"][0]["snippets"][0]["text"] == "# café\n\n\ndef f(): pass"


def test_python_extraction_retains_valid_codec_aliases(tmp_path: Path) -> None:
    """The bounded header scanner applies only to context, preserving indexed node identities."""
    from tldw_Server_API.app.core.CodeGraph.extractors.python_extractor import PythonAstExtractor

    node = replace(_node(), file_path="sample.py", language="python")
    raw = b"# coding: utf-8-" + b"x" * 12_000 + b"\ndef f(): pass\n"
    (tmp_path / node.file_path).write_bytes(raw)
    extraction = PythonAstExtractor().extract(workspace_key="w", file_path=node.file_path, source=raw)
    assert not extraction.errors and any(n.name == "f" for n in extraction.nodes)

    builder = CodeGraphContextBuilder(workspace_root=tmp_path, max_context_chars=100, max_file_size_bytes=20_000)
    result = builder.build(task="f", nodes=(node,), relationships=(), max_files=1, include_code=True)
    assert result["files"][0]["errors"] == ["source file decoding failed: SyntaxError"]
