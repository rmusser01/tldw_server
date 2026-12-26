"""Worksheet encoders preserve the projection and treat every cell as untrusted text."""

import csv
import io
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st


def _sheet(value):
    return {
        "worksheet_status": "draft",
        "artifact_version_id": value,
        "occurrences": [{"unit_ordinal": 1, "claim_text": value, "issues": [], "evidence": []}],
    }


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r", "\n", "＝", "＋", "－", "＠"])
@given(padding=st.text(alphabet=" \t\r\n\u200b\ufeff\u00a0", max_size=10))
def test_csv_guards_formula_prefixes_in_metadata_and_rows(prefix, padding):
    from tldw_Server_API.app.core.Workspaces.claim_worksheet import render

    dangerous = padding + prefix + 'SUM(2,3),"β"'
    output = render(_sheet(dangerous), "csv")
    (record,) = csv.DictReader(io.StringIO(output, newline=""))
    assert record["claim_text"] == record["artifact_version_id"] == "'" + dangerous


def test_plain_csv_and_exact_json_round_trip():
    from tldw_Server_API.app.core.Workspaces.claim_worksheet import render

    value = '測定, "11%"\r\nnext'
    (record,) = csv.DictReader(io.StringIO(render(_sheet(value), "csv"), newline=""))
    assert record["claim_text"] == value
    assert json.loads(render(_sheet("=0000123"), "json")) == _sheet("=0000123")


def test_markdown_cannot_embed_images_links_html_or_extra_rows():
    from tldw_Server_API.app.core.Workspaces.claim_worksheet import render

    value = "β | <img src=x> ![open](https://example.com) `code`\r\n# Other"
    text = render(_sheet(value), "md")
    assert "β" in text and "draft" in text.lower()
    for raw in ("<img", "![open](", "`code`", "\n# Other", "β |"):
        assert raw not in text
