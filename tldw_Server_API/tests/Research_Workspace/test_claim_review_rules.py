"""Properties of the review state machine and Studio table alignment."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
    InvalidReview,
    ReviewUnavailable,
    require_uuid,
    table_rows,
    validate_client_table,
    validate_transition,
)


@given(
    action=st.sampled_from(["approve", "flag", "reject", "reopen", "publish"]),
    prior=st.sampled_from(["pending", "approve", "flag", "reject"]),
    supported=st.booleans(),
    reason=st.sampled_from([None, " ", "Needs review", "\0", "a" * 1000, "a" * 1001]),
)
def test_only_valid_transitions_are_available(action, prior, supported, reason):
    """A prior decision can only be reopened. Reasons cannot turn a finding into support."""
    valid_reason = reason is None or ("\0" not in reason and len(reason) <= 1000)
    if prior == "pending":
        allowed = {"reject"}
        if supported:
            allowed.add("approve")
        if (reason or "").strip():
            allowed.add("flag")
    else:
        allowed = {"reopen"}
    if action in allowed and valid_reason:
        validate_transition(action, reason, prior, supported=supported)
    else:
        with pytest.raises(InvalidReview):
            validate_transition(action, reason, prior, supported=supported)


@given(
    header=st.sampled_from(["Output", "负荷", "Rate (%)", "Δ", "not adjusted"]),
    values=st.lists(st.sampled_from(["13%", "31%", "-0.01", "0.010", "否", "❄"]), min_size=1, max_size=10),
)
def test_saved_table_must_preserve_the_exact_cells_including_duplicates(header, values):
    """The viewer and checked Markdown must agree, including units and signs."""
    markdown = f"| {header} |\n| :---: |\n" + "\n".join(f"| {value} |" for value in values)
    table = {"headers": [header], "rows": [[v] for v in values]}
    validate_client_table(markdown, {"data": {"table": table}})
    table["rows"][0][0] += "0"
    with pytest.raises(ReviewUnavailable):
        validate_client_table(markdown, {"data": {"table": table}})


@pytest.mark.parametrize("row", ["| a | b |", "| a ||", "| |", r"| a \| b |", ""])
def test_ambiguous_or_missing_rows_are_ineligible(row):
    with pytest.raises(InvalidReview):
        table_rows("| header |\n| --- |\n" + row)


def test_receipts_reject_noncanonical_operation_ids():
    with pytest.raises(InvalidReview):
        require_uuid("00000000000000000000000000000000")
