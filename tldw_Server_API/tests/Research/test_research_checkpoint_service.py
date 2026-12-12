import pytest

pytestmark = pytest.mark.unit


def test_checkpoint_patch_replaces_focus_areas_without_dropping_other_keys():
    from tldw_Server_API.app.core.Research.checkpoint_service import apply_checkpoint_patch

    result = apply_checkpoint_patch(
        checkpoint_type="plan_review",
        proposed_payload={"focus_areas": ["background"], "source_policy": "balanced"},
        patch_payload={"focus_areas": ["background", "contradictions"]},
    )
    assert result.artifact_payload["source_policy"] == "balanced"
    assert result.artifact_payload["focus_areas"][1] == "contradictions"


def test_sources_review_keeps_first_seen_order_with_linear_membership_work(monkeypatch):
    from tldw_Server_API.app.core.Research import checkpoint_service

    equality_checks = 0
    set_input_visits = 0

    class CountedID(str):
        """Keep equality observable through normalization, before Pydantic returns plain strings."""

        __hash__ = str.__hash__

        def __str__(self):
            return self

        def strip(self):
            return self

        def __eq__(self, other):
            nonlocal equality_checks
            equality_checks += 1
            return super().__eq__(other)

    def counted_set(items=()):
        # Sets built after Pydantic normalization operate on plain strings.
        nonlocal set_input_visits
        if isinstance(items, list):
            set_input_visits += len(items)
        return set(items)

    monkeypatch.setattr(checkpoint_service, "set", counted_set, raising=False)
    sources = [f"id-{i}" for i in range(384)]
    lists = {
        "pinned_source_ids": sources[2::3][::-1],
        "dropped_source_ids": sources[::3][::-1],
        "prioritized_source_ids": sources[1::3] + sources[2::6],
    }
    patch = {field: [CountedID(item) for item in ids + ids[::-1]] for field, ids in lists.items()}
    result = checkpoint_service.apply_checkpoint_patch(
        checkpoint_type="sources_review",
        proposed_payload={"source_inventory": [{"source_id": item} for item in sources]},
        patch_payload=patch,
    )

    expected = {
        **lists,
        "recollect": {
            "enabled": False,
            "need_primary_sources": False,
            "need_contradictions": False,
            "guidance": "",
        },
    }
    assert result.normalized_patch == result.artifact_payload == expected
    input_count = sum(map(len, patch.values()))
    assert max(equality_checks, set_input_visits) <= 8 * input_count, (equality_checks, set_input_visits)


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        (
            {"pinned_source_ids": [" z ", "a", "z"], "dropped_source_ids": ["a", "z"]},
            "pinned_source_ids and dropped_source_ids must be disjoint: a, z",
        ),
        (
            {"dropped_source_ids": ["a"], "prioritized_source_ids": ["z-unknown", " a ", "b-unknown"]},
            "unknown source_ids: b-unknown, z-unknown",
        ),
        (
            {"dropped_source_ids": ["z", "a"], "prioritized_source_ids": [" z ", "a", "z"]},
            "prioritized_source_ids must exclude dropped ids: a, z",
        ),
    ],
)
def test_sources_review_preserves_validation_errors_and_precedence(patch, error):
    from tldw_Server_API.app.core.Research.checkpoint_service import apply_checkpoint_patch

    inventory = ["a", "z"]
    full_patch = {}
    for field in ("pinned_source_ids", "dropped_source_ids", "prioritized_source_ids"):
        valid = [f"{field}-{index}" for index in range(128)]
        inventory.extend(valid)
        full_patch[field] = valid + valid[::-1] + patch.get(field, [])
    with pytest.raises(ValueError) as exc:
        apply_checkpoint_patch(
            checkpoint_type="sources_review",
            proposed_payload={"source_inventory": [{"source_id": item} for item in inventory]},
            patch_payload=full_patch,
        )
    assert str(exc.value).startswith("invalid_checkpoint_patch:sources_review:")
    assert error in str(exc.value)
