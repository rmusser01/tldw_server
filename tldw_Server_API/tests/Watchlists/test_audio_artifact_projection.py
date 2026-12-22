"""Tests for Watchlists durable audio artifact projection helpers."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.unit


def _workflow_run(
    *,
    run_id: str = "wf_run_91",
    status: str = "succeeded",
    metadata: dict[str, Any] | None = None,
    definition_metadata: dict[str, Any] | None = None,
    inputs: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        run_id=run_id,
        status=status,
        metadata_json=json.dumps(metadata) if metadata is not None else None,
        definition_snapshot_json=json.dumps({"metadata": definition_metadata or {}}),
        inputs_json=json.dumps(inputs or {}),
    )


def _artifact(
    artifact_id: str,
    *,
    type_: str = "tts_audio",
    metadata: dict[str, Any] | None = None,
    uri: str | None = None,
    size_bytes: int = 100,
    created_at: str = "2026-05-22T10:00:00Z",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=artifact_id,
        type=type_,
        uri=uri or f"file:///tmp/{artifact_id}.mp3",
        size_bytes=size_bytes,
        mime_type="text/markdown" if type_ == "audio_script" else "audio/mpeg",
        metadata_json=json.dumps(metadata or {}),
        created_at=created_at,
    )


def _watchlist_meta(**overrides: Any) -> dict[str, Any]:
    metadata = {
        "source": "watchlist_audio_briefing",
        "watchlist_job_id": 42,
        "watchlist_run_id": 91,
        "audio_request_id": "wla_current",
    }
    metadata.update(overrides)
    return metadata


def test_build_audio_projection_graph_sanitizes_artifact_summaries():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    projection = build_audio_projection(
        run_id=91,
        task_id="task_graph",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(
            status="succeeded",
            metadata=_watchlist_meta(fallback_reason="single voice fallback used"),
        ),
        artifacts=[
            _artifact(
                "art_script",
                type_="audio_script",
                metadata=_watchlist_meta(script_artifact=True, title="Briefing script"),
                uri="file:///tmp/script.md",
                size_bytes=512,
            ),
            _artifact("art_host", metadata=_watchlist_meta(speaker_artifact=True, speaker_id="HOST", voice="af_bella")),
            _artifact(
                "art_analyst",
                metadata=_watchlist_meta(speaker_artifact=True, speaker_id="ANALYST", voice="am_adam"),
            ),
            _artifact(
                "art_final",
                metadata=_watchlist_meta(
                    final_artifact=True,
                    background_mixed=True,
                    title="Final mix",
                    uri="file:///tmp/final.mp3",
                    provenance={"uri": "file:///tmp/provenance.json", "source": "workflow"},
                ),
                size_bytes=4096,
            ),
        ],
    )

    assert projection["status"] == "completed"
    assert projection["run_id"] == 91
    assert projection["task_id"] == "task_graph"
    assert projection["workflow_run_id"] == "wf_run_91"
    assert projection["audio_request_id"] == "wla_current"
    assert projection["artifact_id"] == "art_final"
    assert projection["download_url"] == "/api/v1/workflows/artifacts/art_final/download"
    assert projection["final_artifact"]["artifact_id"] == "art_final"
    assert projection["final_artifact"]["title"] == "Final mix"
    assert "uri" not in projection["final_artifact"]
    assert "uri" not in projection["final_artifact"]["metadata"]
    assert "uri" not in projection["final_artifact"]["metadata"]["provenance"]
    assert projection["script_artifact"]["artifact_id"] == "art_script"
    assert "uri" not in projection["script_artifact"]
    assert [entry["speaker_id"] for entry in projection["speaker_artifacts"]] == ["HOST", "ANALYST"]
    assert all("uri" not in entry for entry in projection["speaker_artifacts"])
    assert projection["fallback_reason"] == "single voice fallback used"


def test_build_audio_projection_script_only_partial_graph():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    projection = build_audio_projection(
        run_id=91,
        task_id="task_script",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="running", metadata=_watchlist_meta()),
        artifacts=[
            _artifact(
                "art_script",
                type_="audio_script",
                metadata=_watchlist_meta(script_artifact=True, title="Briefing script"),
                uri="file:///tmp/script.md",
            )
        ],
    )

    assert projection["status"] == "running"
    assert projection["script_artifact"]["artifact_id"] == "art_script"
    assert projection["speaker_artifacts"] == []
    assert projection["final_artifact"] is None
    assert projection.get("artifact_id") is None
    assert projection.get("download_url") is None


def test_succeeded_workflow_without_final_audio_projects_failed():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    projection = build_audio_projection(
        run_id=91,
        task_id="task_missing_audio",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="succeeded", metadata=_watchlist_meta()),
        artifacts=[
            _artifact(
                "art_script",
                type_="audio_script",
                metadata=_watchlist_meta(script_artifact=True, title="Briefing script"),
            )
        ],
    )

    assert projection["status"] == "failed"
    assert projection["fallback_reason"] == "audio_final_artifact_missing"
    assert projection["final_artifact"] is None


def test_final_only_audio_projection_keeps_public_program_metadata_and_drops_private_paths():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    final_metadata = _watchlist_meta(
        final_artifact=True,
        program_format="host_discussion",
        show_name="Tracked Weekly",
        episode_title="Week 28",
        premise="Private source at C:\\Users\\secret\\source.txt",
        source_urls=[
            "https://example.test/story?page=2",
            "https://example.test/private?token=secret",
        ],
        show_notes={
            "sources": [
                {
                    "item_id": 11,
                    "source_id": 7,
                    "title": "Public source",
                    "url": "https://example.test/story?page=2",
                    "private_path": "C:\\Users\\secret\\source.txt",
                }
            ],
            "source_count": 1,
        },
        cast=[{"label": "Host", "role": "anchor", "synthetic_voice": "af_bella"}],
        api_key="must-not-leak",
        recipients=["private@example.test"],
        posix_path="/private/source.txt",
        windows_path="C:\\Users\\secret\\source.txt",
        unc_path="\\\\server\\share\\secret.txt",
        traversal_path="../../secret.txt",
        local_uri="file:///private/source.txt",
        unknown_public_looking_key="must-not-leak-either",
    )

    projection = build_audio_projection(
        run_id=91,
        task_id="task_final_only",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="succeeded", metadata=_watchlist_meta()),
        artifacts=[_artifact("art_final_only", metadata=final_metadata)],
    )

    assert projection["status"] == "completed"
    assert projection["script_artifact"] is None
    assert projection["artifact_id"] == "art_final_only"
    assert projection["program_format"] == "host_discussion"
    assert projection["show_name"] == "Tracked Weekly"
    assert projection["episode_title"] == "Week 28"
    assert projection["ai_generated_speech"] is True
    assert projection["speech_disclosure"] == "Synthetic AI-generated speech"
    assert projection["source_urls"] == ["https://example.test/story?page=2"]
    assert projection["show_notes"]["sources"][0]["url"] == "https://example.test/story?page=2"
    serialized = json.dumps(projection)
    for leaked in (
        "must-not-leak",
        "private@example.test",
        "/private/source.txt",
        "C:\\Users\\secret",
        "\\\\server\\share",
        "../../secret.txt",
        "file://",
    ):
        assert leaked not in serialized


def test_speaker_artifacts_do_not_become_final_audio():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    projection = build_audio_projection(
        run_id=91,
        task_id="task_speaker",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="running", metadata=_watchlist_meta()),
        artifacts=[
            _artifact("art_host", metadata=_watchlist_meta(speaker_artifact=True, speaker_id="HOST", voice="af_bella"))
        ],
    )

    assert projection["final_artifact"] is None
    assert projection.get("artifact_id") is None
    assert projection["speaker_artifacts"][0]["artifact_id"] == "art_host"


def test_background_mixed_and_current_request_take_precedence():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    projection = build_audio_projection(
        run_id=91,
        task_id="task_retry",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="completed", metadata=_watchlist_meta()),
        artifacts=[
            _artifact(
                "art_old_later",
                metadata=_watchlist_meta(audio_request_id="wla_old", final_artifact=True, title="Old final"),
                created_at="2026-05-22T12:00:00Z",
            ),
            _artifact(
                "art_raw_current",
                metadata=_watchlist_meta(final_artifact=True, title="Raw final"),
                created_at="2026-05-22T10:00:00Z",
            ),
            _artifact(
                "art_mixed_current",
                metadata=_watchlist_meta(background_mixed=True, final_artifact=True, title="Mixed final"),
                created_at="2026-05-22T10:01:00Z",
            ),
        ],
    )

    assert projection["final_artifact"]["artifact_id"] == "art_mixed_current"
    assert projection["final_artifact"]["title"] == "Mixed final"


def test_extract_workflow_run_metadata_uses_compatible_sources_in_order():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import extract_workflow_run_metadata

    assert extract_workflow_run_metadata(
        _workflow_run(
            metadata={"audio_request_id": "wla_metadata"},
            definition_metadata={"audio_request_id": "wla_definition"},
            inputs={"audio_request_id": "wla_inputs"},
        )
    )["audio_request_id"] == "wla_metadata"
    assert extract_workflow_run_metadata(
        _workflow_run(
            metadata=None,
            definition_metadata={"audio_request_id": "wla_definition"},
            inputs={"audio_request_id": "wla_inputs"},
        )
    )["audio_request_id"] == "wla_definition"
    assert extract_workflow_run_metadata(
        _workflow_run(metadata=None, definition_metadata=None, inputs={"audio_request_id": "wla_inputs"})
    )["audio_request_id"] == "wla_inputs"
    merged = extract_workflow_run_metadata(
        _workflow_run(
            metadata={"source": "watchlist_audio_briefing", "watchlist_run_id": 91},
            definition_metadata={"audio_request_id": "wla_definition", "watchlist_job_id": 42},
            inputs={"fallback_reason": "single_voice_fallback"},
        )
    )
    assert merged == {
        "source": "watchlist_audio_briefing",
        "watchlist_run_id": 91,
        "audio_request_id": "wla_definition",
        "watchlist_job_id": 42,
        "fallback_reason": "single_voice_fallback",
    }


def test_status_and_download_url_normalization():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        artifact_download_url,
        normalize_audio_status,
    )

    assert normalize_audio_status("succeeded") == "completed"
    assert normalize_audio_status("in_progress") == "running"
    assert normalize_audio_status(None, task_id="task_pending") == "pending"
    assert artifact_download_url("art id/1", target_user_id=2) == "/api/v1/workflows/artifacts/art%20id%2F1/download"


def test_find_matching_workflow_run_prefers_idempotency_lookup():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import find_matching_workflow_run

    matching_run = _workflow_run(metadata=_watchlist_meta())

    class FakeWorkflowDB:
        lookup_key: str | None = None

        def get_run_by_idempotency(self, tenant_id: str, user_id: str, idempotency_key: str):
            self.lookup_key = idempotency_key
            assert tenant_id == "tenant_1"
            assert user_id == "1"
            return matching_run

        def list_runs(self, **kwargs: Any):
            raise AssertionError("paginated scan should not run when idempotency lookup finds the run")

    db = FakeWorkflowDB()

    assert (
        find_matching_workflow_run(
            db,
            tenant_id="tenant_1",
            user_id="1",
            job_id=42,
            run_id=91,
            audio_request_id="wla_current",
        )
        is matching_run
    )
    assert db.lookup_key == "watchlist-audio-briefing:1:42:91:wla_current"


def test_find_matching_workflow_run_rejects_legacy_run_when_request_id_is_active():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import find_matching_workflow_run

    legacy_run = _workflow_run(metadata={"source": "watchlist_audio_briefing", "watchlist_run_id": 91})

    class FakeWorkflowDB:
        def get_run_by_idempotency(self, tenant_id: str, user_id: str, idempotency_key: str):
            return None

        def get_watchlist_audio_run(self, **kwargs: Any):
            return legacy_run

    assert (
        find_matching_workflow_run(
            FakeWorkflowDB(),
            tenant_id="tenant_1",
            user_id="1",
            job_id=42,
            run_id=91,
            audio_request_id="wla_current",
        )
        is None
    )


def test_build_audio_projection_rejects_legacy_artifacts_when_request_id_is_active():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    legacy_final_metadata = _watchlist_meta(final_artifact=True, title="Old final")
    legacy_final_metadata.pop("audio_request_id")

    projection = build_audio_projection(
        run_id=91,
        task_id="task_retry",
        audio_request_id="wla_current",
        workflow_run=_workflow_run(status="completed", metadata=_watchlist_meta()),
        artifacts=[_artifact("art_legacy_final", metadata=legacy_final_metadata)],
    )

    assert projection["final_artifact"] is None
    assert projection.get("artifact_id") is None


def test_merge_and_stale_helpers_preserve_unrelated_metadata():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        mark_audio_projection_stale,
        merge_audio_projection_metadata,
    )

    existing = {
        "delivery_status": "sent",
        "template_name": "daily_digest",
        "chatbook_path": "/tmp/digest.chatbook",
        "audio": {"status": "completed", "audio_request_id": "wla_old", "final_artifact": {"artifact_id": "old"}},
    }
    projection = {
        "status": "completed",
        "audio_request_id": "wla_current",
        "artifact_id": "art_final",
        "final_artifact": {"artifact_id": "art_final"},
    }

    merged = merge_audio_projection_metadata(existing, projection)

    assert merged["delivery_status"] == "sent"
    assert merged["template_name"] == "daily_digest"
    assert merged["chatbook_path"] == "/tmp/digest.chatbook"
    assert merged["audio"] == projection
    assert merged["audio_briefing_status"] == "completed"
    assert merged["audio_request_id"] == "wla_current"
    assert merged["ai_generated_speech"] is True
    assert merged["speech_disclosure"] == "Synthetic AI-generated speech"

    stale = mark_audio_projection_stale(merged, superseded_by="wla_next")

    assert "audio" not in stale
    assert stale["previous_audio"]["stale"] is True
    assert stale["previous_audio"]["superseded_by"] == "wla_next"
    assert stale["previous_audio"]["final_artifact"]["artifact_id"] == "art_final"


@pytest.mark.parametrize("status", ["queued", "running"])
def test_merge_audio_projection_keeps_incomplete_speech_pending(status: str):
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        merge_audio_projection_metadata,
    )

    merged = merge_audio_projection_metadata(
        {"ai_generated_speech": True, "speech_disclosure": "stale"},
        {"status": status, "final_artifact": None},
    )

    assert merged["ai_generated_speech"] is False
    assert merged["speech_disclosure"] == "Synthetic speech generation pending"


@pytest.mark.parametrize(
    ("status", "disclosure"),
    [
        ("failed", "Synthetic speech generation failed"),
        ("cancelled", "Synthetic speech generation cancelled"),
    ],
)
def test_merge_audio_projection_records_terminal_speech_failure_without_final_artifact(
    status: str,
    disclosure: str,
):
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        merge_audio_projection_metadata,
    )

    merged = merge_audio_projection_metadata(
        {"ai_generated_speech": True, "speech_disclosure": "stale"},
        {"status": status, "final_artifact": None},
    )

    assert merged["ai_generated_speech"] is False
    assert merged["speech_disclosure"] == disclosure


def test_scheduler_status_does_not_override_terminal_workflow_failure():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        apply_scheduler_status_to_audio_projection,
    )

    merged = apply_scheduler_status_to_audio_projection(
        {
            "run_id": 91,
            "task_id": "task_audio",
            "status": "failed",
            "fallback_reason": "audio_generation_failed",
            "final_artifact": None,
        },
        {"task_id": "task_audio", "status": "running", "queue_name": "workflows"},
    )

    assert merged["status"] == "failed"
    assert merged["fallback_reason"] == "audio_generation_failed"


def test_merge_audio_projection_does_not_claim_completed_speech_without_final_artifact():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        merge_audio_projection_metadata,
    )

    merged = merge_audio_projection_metadata(
        {},
        {"status": "completed", "final_artifact": None},
    )

    assert merged["ai_generated_speech"] is False
    assert merged["speech_disclosure"] == "Synthetic speech unavailable"


def test_mirror_audio_projection_updates_run_and_canonical_output_metadata():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import mirror_audio_projection

    run = SimpleNamespace(id=91, stats_json=json.dumps({"items": 3}))
    output = SimpleNamespace(
        id=7, run_id=91, type="briefing_markdown",
        metadata_json=json.dumps({"template_name": "daily_digest", "delivery_status": "sent"}),
    )
    run_db = SimpleNamespace(user_id=1, transaction=nullcontext, get_run=lambda *args, **kwargs: run)
    collections_db = SimpleNamespace(
        user_id=1, get_output_artifact=lambda *args, **kwargs: output,
        list_output_artifacts=lambda **kwargs: ([output], 1),
        update_output_artifact_metadata=lambda output_id, **kwargs: kwargs,
    )
    run_updates: list[dict[str, Any]] = []
    output_updates: list[dict[str, Any]] = []
    run_db.update_run = lambda run_id, **kwargs: run_updates.append({"run_id": run_id, **kwargs})
    collections_db.update_output_artifact_metadata = (
        lambda output_id, **kwargs: output_updates.append({"output_id": output_id, **kwargs})
    )

    projection = {
        "status": "completed",
        "audio_request_id": "wla_current",
        "artifact_id": "art_final",
        "final_artifact": {"artifact_id": "art_final"},
    }

    assert mirror_audio_projection(run_db, collections_db, run, projection, user_id=1) is True
    persisted_stats = json.loads(run_updates[0]["stats_json"])
    persisted_output = json.loads(output_updates[0]["metadata_json"])

    assert persisted_stats["items"] == 3
    assert persisted_stats["audio"]["artifact_id"] == "art_final"
    assert persisted_output["template_name"] == "daily_digest"
    assert persisted_output["delivery_status"] == "sent"
    assert persisted_output["audio"]["artifact_id"] == "art_final"
