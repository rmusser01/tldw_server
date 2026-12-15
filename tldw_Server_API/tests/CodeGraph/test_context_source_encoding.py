"""Exercise CodeGraph source encodings across indexing, display and repair."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.MCP_unified.tests.test_codegraph_module import _context, _module


@pytest.mark.parametrize(
    ("encoding", "headers", "newline"),
    [
        ("utf-8", ["# ordinary UTF-8 with \x85 inside a comment"], "\n"),
        ("utf-8-sig", ["# coding: utf-8"], "\n"),
        ("latin-1", ["# café", "# coding: latin-1"], "\r"),
        ("cp1252", ["# coding: cp1252"], "\r\n"),
    ],
)
@pytest.mark.asyncio
async def test_codegraph_python_source_encoding_roundtrip(
    tmp_path: Path, encoding: str, headers: list[str], newline: str
) -> None:
    """Sync and display the same Python text and one-based AST byte columns."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lines = [*headers, "def café():", '    return "thé"']
    (workspace / "sample.pyi").write_bytes((newline.join(lines) + newline).encode(encoding))
    module = _module(tmp_path, workspace)

    sync = await module.execute_tool("codegraph.sync", {}, context=_context())
    assert sync["counters"]["errors"] == 0

    search = await module.execute_tool("codegraph.search", {"query": "café", "kind": "function"}, context=_context())
    (node,) = search["results"]
    assert (node["name"], node["start_line"], node["end_line"]) == ("café", len(headers) + 1, len(lines))
    assert (node["start_column"], node["end_column"]) == (1, 18)

    context = await module.execute_tool("codegraph.context", {"task": "café"}, context=_context())
    (file,) = context["files"]
    assert file["errors"] == []
    assert file["snippets"][0]["text"] == "\n".join(lines)


@pytest.mark.parametrize(
    "bad_source",
    [
        b"# coding: unknown-codegraph-encoding\ndef sample(): pass\n",
        b"\xef\xbb\xbf# coding: latin-1\ndef sample(): pass\n",
        b"# coding: utf-8\ndef sample(): return '\xff'\n",
        b"# coding: base64\ndef sample(): pass\n",
    ],
    ids=["unknown-cookie", "conflicting-bom", "malformed-bytes", "non-text-codec"],
)
@pytest.mark.asyncio
async def test_codegraph_python_source_encoding_errors_and_recovery(tmp_path: Path, bad_source: bytes) -> None:
    """Keep diagnostics local to the file during stale context, sync and repair."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "helpers.py"
    good_source = b"def sample(): pass\n"
    path.write_bytes(good_source)
    module = _module(tmp_path, workspace)
    await module.execute_tool("codegraph.index", {}, context=_context())

    path.write_bytes(bad_source)
    context = await module.execute_tool("codegraph.context", {"task": "sample"}, context=_context())
    (file,) = context["files"]
    assert file["errors"] and file["snippets"] == []

    sync = await module.execute_tool("codegraph.sync", {}, context=_context())
    assert sync["counters"]["errors"] == 1
    files = await module.execute_tool("codegraph.files", {}, context=_context())
    (failed,) = files["files"]
    assert failed["status"] == "extraction_failed" and failed["errors"]
    search = await module.execute_tool("codegraph.search", {"query": "sample"}, context=_context())
    assert search["results"] == []

    path.write_bytes(good_source)
    await module.execute_tool("codegraph.sync", {}, context=_context())
    restored = await module.execute_tool("codegraph.search", {"query": "sample"}, context=_context())
    assert [node["name"] for node in restored["results"]] == ["sample"]
