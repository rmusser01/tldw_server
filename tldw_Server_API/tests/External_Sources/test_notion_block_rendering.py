"""Content, order and Markdown structure returned by the Notion connector."""

import re
from collections import Counter
from datetime import timedelta
from unittest.mock import patch

import httpx
import markdown
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.External_Sources import notion

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def block(kind, block_id, text="", *, children=False, **fields):
    return {
        "object": "block",
        "id": block_id,
        "type": kind,
        "has_children": children,
        kind: {"rich_text": [{"plain_text": text}], **fields},
    }


async def download(pages):
    """Return the public bytes and every (block, cursor) seen by the local transport."""
    reads = []

    async def fetch(*, method, url, headers, params, timeout):
        block_id = httpx.URL(url).path.split("/")[-2]
        key = (block_id, params.get("start_cursor"))
        reads.append(key)
        rows, cursor = pages[key]
        return httpx.Response(
            200,
            request=httpx.Request(method, url),
            json={"results": rows, "has_more": bool(cursor), "next_cursor": cursor},
        )

    fixture_value = "local Notion fixture"
    connector = notion.NotionConnector(client_id="test", client_secret=fixture_value)
    with patch.object(notion, "afetch", fetch):
        data = await connector.download_file({"tokens": {"access_token": fixture_value}}, "root")
    return data.decode("utf-8"), reads


@pytest.mark.parametrize(
    ("kind", "heading", "child_prefix"),
    [
        ("paragraph", "Parent", ""),
        ("heading_1", "# Parent", ""),
        ("heading_2", "## Parent", ""),
        ("heading_3", "### Parent", ""),
        ("quote", "> Parent", "> "),
        ("callout", "> 💡 Parent", "> "),
    ],
)
async def test_ordinary_children_span_pages_and_precede_following_siblings(kind, heading, child_prefix):
    fields = {"is_toggleable": True} if kind.startswith("heading_") else {}
    if kind == "callout":
        fields = {"icon": {"type": "emoji", "emoji": "💡"}}
    pages = {
        ("root", None): ([block(kind, "parent", "Parent", children=True, **fields)], "page2"),
        ("root", "page2"): ([block("paragraph", "after", "After")], None),
        ("parent", None): ([block("paragraph", "first", "First", children=True)], "next"),
        ("parent", "next"): ([block("paragraph", "last", "Last")], None),
        ("first", None): ([block("paragraph", "grandchild", "Grandchild")], None),
    }
    text, reads = await download(pages)
    expected = [heading, *[child_prefix + v for v in ("First", "Grandchild", "Last")]]
    if child_prefix:
        expected.append("")
    assert text.splitlines() == [*expected, "After"]
    assert Counter(reads) == Counter(pages.keys())


def table_row(block_id, *values):
    return block("table_row", block_id, cells=[[{"plain_text": v}] for v in values])


async def test_specialized_blocks_fetch_once_and_keep_their_existing_layout():
    pages = {
        ("root", None): ([block("toggle", "toggle", "Details", children=True)], None),
        ("toggle", None): (
            [
                block("numbered_list_item", "list", "Step", children=True),
                block("table", "table", children=True),
                block("unsupported_kind", "unknown", children=True),
            ],
            None,
        ),
        ("list", None): ([block("bulleted_list_item", "bullet", "Part")], None),
        ("table", None): ([table_row("header", "Key", "Value")], "more"),
        ("table", "more"): ([table_row("body", "Item", "One")], None),
        ("unknown", None): ([block("paragraph", "leaf", "Last")], None),
    }
    text, reads = await download(pages)
    assert text.splitlines() == [
        "<details><summary>Details</summary>",
        "1. Step",
        "  - Part",
        "| Key | Value |",
        "| --- | --- |",
        "| Item | One |",
        "<!-- unsupported block: unsupported_kind -->",
        "Last",
        "</details>",
    ]
    assert Counter(reads) == Counter(pages.keys())


async def test_empty_parent_keeps_nested_quote_literal_code_and_toggle():
    pages = {
        ("root", None): ([block("paragraph", "empty", children=True)], None),
        ("empty", None): ([block("quote", "quote", "Quote", children=True)], None),
        ("quote", None): ([block("toggle", "toggle", "Details", children=True)], None),
        ("toggle", None): ([block("code", "code", "if a < b:\n    emit(a)\n\nend", language="python")], None),
    }
    text, reads = await download(pages)
    assert text.splitlines() == [
        "> Quote",
        "> <details><summary>Details</summary>",
        "> ```python",
        "> if a < b:",
        ">     emit(a)",
        ">",
        "> end",
        "> ```",
        "> </details>",
    ]
    assert Counter(reads) == Counter(pages.keys())


# The first integer draw may discover constants across the full mounted app.
@settings(deadline=timedelta(seconds=5))
@given(
    st.lists(
        st.sampled_from(["paragraph", "heading_2", "quote", "callout", "toggle", "bulleted_list_item"]), max_size=6
    )
)
async def test_node_text_occurs_once_in_preorder_across_mixed_nested_blocks(kinds):
    pages = {}
    parent = "root"
    for i, kind in enumerate(kinds):
        child = f"node{i}"
        pages[parent, None] = ([block(kind, child, f"Node{i}", children=True)], "more")
        pages[parent, "more"] = ([block("paragraph", f"after{i}", f"After{i}")], None)
        parent = child
    pages[parent, None] = ([block("paragraph", "last", "Leaf")], None)
    text, reads = await download(pages)
    assert re.findall(r"Node\d+|Leaf|After\d+", text) == [
        *[f"Node{i}" for i in range(len(kinds))],
        "Leaf",
        *[f"After{i}" for i in reversed(range(len(kinds)))],
    ]
    assert Counter(reads) == Counter(pages.keys())


@pytest.mark.parametrize("kind", ["quote", "callout"])
@pytest.mark.parametrize("has_children", [True, False])
async def test_paragraph_after_a_quoted_block_is_outside_the_quote(kind, has_children):
    pages = {
        ("root", None): (
            [block(kind, "parent", "Owner", children=has_children), block("paragraph", "tail", "Sibling")],
            None,
        ),
    }
    if has_children:
        pages["parent", None] = ([block("paragraph", "child", "Inside")], None)
    text, _ = await download(pages)
    assert markdown.markdown(text).endswith("</blockquote>\n<p>Sibling</p>")
