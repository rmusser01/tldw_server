"""Tests for audio briefing workflow bridge.

Tests the trigger function, workflow input construction, and workflow definition.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.unit


class TestAudioBriefingWorkflowDefinition:
    """Tests for the built-in workflow definition."""

    def test_workflow_def_has_required_steps(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
        )

        step_ids = [s["id"] for s in AUDIO_BRIEFING_WORKFLOW_DEF["steps"]]
        assert "compose_script" in step_ids
        assert "clean_script" not in step_ids
        assert "generate_audio" in step_ids

    def test_workflow_def_step_types(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
        )

        steps = AUDIO_BRIEFING_WORKFLOW_DEF["steps"]
        step_types = {s["id"]: s["type"] for s in steps}
        assert step_types["compose_script"] == "audio_briefing_compose"
        assert step_types["generate_audio"] == "multi_voice_tts"

    def test_workflow_def_has_timeouts(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
        )

        for step in AUDIO_BRIEFING_WORKFLOW_DEF["steps"]:
            assert "timeout_seconds" in step, f"Step {step['id']} missing timeout"

    def test_workflow_def_passes_persona_and_background_inputs(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
        )

        compose_cfg = next(
            step["config"] for step in AUDIO_BRIEFING_WORKFLOW_DEF["steps"] if step["id"] == "compose_script"
        )
        assert compose_cfg["persona_summarize"] == "{{ inputs.persona_summarize }}"
        assert compose_cfg["persona_id"] == "{{ inputs.persona_id }}"
        assert compose_cfg["persona_provider"] == "{{ inputs.persona_provider }}"
        assert compose_cfg["persona_model"] == "{{ inputs.persona_model }}"
        assert compose_cfg["is_no_material_update"] == "{{ inputs.is_no_material_update }}"
        for key in (
            "program_format",
            "show_name",
            "premise",
            "audience",
            "tone",
            "episode_title",
            "custom_instructions",
            "analysis_allowed",
        ):
            assert compose_cfg[key] == f"{{{{ inputs.{key} }}}}"

        audio_cfg = next(
            step["config"] for step in AUDIO_BRIEFING_WORKFLOW_DEF["steps"] if step["id"] == "generate_audio"
        )
        assert audio_cfg["background_audio_uri"] == "{{ inputs.background_audio_uri }}"
        assert audio_cfg["background_volume"] == "{{ inputs.background_volume }}"
        assert audio_cfg["default_provider"] == "{{ inputs.tts_provider }}"
        assert audio_cfg["program_metadata"] == "{{ compose_script.program_metadata }}"
        assert audio_cfg["sections"] == "{{ compose_script.sections }}"

    def test_workflow_def_marks_single_voice_fallback_artifact(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
        )

        fallback_cfg = next(
            step["config"]
            for step in AUDIO_BRIEFING_WORKFLOW_DEF["steps"]
            if step["id"] == "tts_single_voice_fallback"
        )

        assert fallback_cfg["artifact_metadata"] == {
            "final_artifact": True,
            "fallback_artifact": True,
            "single_voice_fallback": True,
            "fallback_reason": "multi_voice_tts_failed",
        }
        assert fallback_cfg["provider"] == "{{ inputs.tts_provider }}"
        assert fallback_cfg["program_metadata"] == "{{ compose_script.program_metadata }}"
        assert fallback_cfg["input"] == "{{ compose_script.text }}"


class TestBuildWorkflowInputs:
    """Tests for _build_workflow_inputs."""

    def test_default_inputs(self):
        from tldw_Server_API.app.core.TTS.tts_request_resolution import ResolvedTTSRequestDefaults
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        items = [{"title": "Test", "summary": "Summary"}]
        output_prefs = {"generate_audio": True}

        with patch(
            "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.resolve_tts_request_defaults",
            return_value=ResolvedTTSRequestDefaults(
                provider="configured_provider",
                model="configured-model",
                voice="configured-voice",
            ),
        ) as resolver:
            inputs = _build_workflow_inputs(items, output_prefs)

        assert inputs["items"] == items
        assert inputs["target_audio_minutes"] == 10
        assert inputs["audio_language"] == "en"
        assert inputs["tts_model"] == "configured-model"
        assert inputs["tts_voice"] == "configured-voice"
        assert inputs["tts_speed"] == 1.0
        assert inputs["llm_provider"] == ""
        assert inputs["llm_model"] == ""
        assert inputs["voice_map"] == ""
        assert inputs["persona_summarize"] is False
        assert inputs["persona_id"] == ""
        assert inputs["persona_provider"] == ""
        assert inputs["persona_model"] == ""
        assert inputs["background_audio_uri"] == ""
        assert inputs["background_volume"] == 0.15
        assert inputs["background_delay_ms"] == 0
        assert inputs["background_fade_seconds"] == 2.0
        assert inputs["is_no_material_update"] is False
        assert inputs["program_format"] == "concise_briefing"
        assert inputs["show_name"] == ""
        assert inputs["premise"] == ""
        assert inputs["audience"] == ""
        assert inputs["tone"] == ""
        assert inputs["episode_title"] == ""
        assert inputs["custom_instructions"] == ""
        assert inputs["analysis_allowed"] is False
        resolver.assert_called_once_with(provider=None, model=None, voice=None)

    def test_canonical_editorial_and_selection_metadata_feed_workflow_inputs(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import _build_workflow_inputs

        inputs = _build_workflow_inputs(
            [{"id": 1, "source_id": 9, "title": "Final", "summary": "Final score", "url": "https://x.test"}],
            {
                "briefing_pipeline": {
                    "editorial": {
                        "program_format": "sportscast",
                        "outcome_noun": "episode",
                        "show_name": "Clubhouse Weekly",
                        "premise": "A grounded team update",
                        "audience": "Supporters",
                        "tone": "Energetic",
                        "episode_title": "Matchday 12",
                        "custom_instructions": "Lead with the latest result",
                        "analysis_allowed": True,
                    },
                    "audio": {"enabled": True, "target_minutes": 18},
                }
            },
            selection_counts={"candidate_count": 3, "included_count": 1, "omitted_count": 2},
        )

        assert inputs["program_format"] == "sportscast"
        assert inputs["outcome_noun"] == "episode"
        assert inputs["show_name"] == "Clubhouse Weekly"
        assert inputs["premise"] == "A grounded team update"
        assert inputs["audience"] == "Supporters"
        assert inputs["tone"] == "Energetic"
        assert inputs["episode_title"] == "Matchday 12"
        assert inputs["custom_instructions"] == "Lead with the latest result"
        assert inputs["analysis_allowed"] is True
        assert inputs["candidate_count"] == 3
        assert inputs["included_count"] == 1
        assert inputs["omitted_count"] == 2

    def test_legacy_audio_preferences_keep_concise_briefing_default(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import _build_workflow_inputs

        inputs = _build_workflow_inputs(
            [{"title": "Legacy", "summary": "Still supported"}],
            {"generate_audio": True},
        )

        assert inputs["program_format"] == "concise_briefing"
        assert inputs["outcome_noun"] == "briefing"
        assert inputs["analysis_allowed"] is False

    def test_custom_inputs(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        items = [{"title": "News", "summary": "Story"}]
        output_prefs = {
            "generate_audio": True,
            "target_audio_minutes": 5,
            "audio_model": "tts-1",
            "audio_voice": "nova",
            "audio_speed": 1.2,
            "audio_language": "es",
            "llm_provider": "openai",
            "llm_model": "gpt-4o",
            "persona_summarize": True,
            "persona_id": "analyst",
            "persona_provider": "openai",
            "persona_model": "gpt-4o-mini",
            "voice_map": {"HOST": "af_bella"},
            "background_audio_uri": "file:///tmp/bed.mp3",
            "background_volume": 0.2,
            "background_delay_ms": 500,
            "background_fade_seconds": 3.0,
        }

        inputs = _build_workflow_inputs(items, output_prefs)

        assert inputs["target_audio_minutes"] == 5
        assert inputs["audio_language"] == "es"
        assert inputs["tts_model"] == "tts-1"
        assert inputs["tts_voice"] == "nova"
        assert inputs["tts_speed"] == 1.2
        assert inputs["llm_provider"] == "openai"
        assert inputs["llm_model"] == "gpt-4o"
        assert inputs["persona_summarize"] is True
        assert inputs["persona_id"] == "analyst"
        assert inputs["persona_provider"] == "openai"
        assert inputs["persona_model"] == "gpt-4o-mini"
        assert inputs["voice_map"] == {"HOST": "af_bella"}
        assert inputs["background_audio_uri"] == "file:///tmp/bed.mp3"
        assert inputs["background_volume"] == 0.2
        assert inputs["background_delay_ms"] == 500
        assert inputs["background_fade_seconds"] == 3.0

    def test_status_audio_sets_no_material_update_flag(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        items = [
            {
                "title": "No material updates",
                "summary": (
                    "No qualifying new material was found. Sources succeeded: 2. "
                    "Sources failed: 1. Sources deferred: 3. Checked: now. Next run: tomorrow."
                ),
            }
        ]
        inputs = _build_workflow_inputs(
            items,
            {"generate_audio": True},
            status_audio=True,
        )

        assert inputs["is_no_material_update"] is True
        assert inputs["target_audio_minutes"] == 1
        assert inputs["items"] == items

    def test_legacy_tts_keys_feed_default_resolution(self):
        from tldw_Server_API.app.core.TTS.tts_request_resolution import ResolvedTTSRequestDefaults
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        with patch(
            "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.resolve_tts_request_defaults",
            return_value=ResolvedTTSRequestDefaults(
                provider="legacy-provider",
                model="legacy-model",
                voice="legacy-voice",
            ),
        ) as resolver:
            inputs = _build_workflow_inputs(
                [{"title": "News", "summary": "Story"}],
                {
                    "generate_audio": True,
                    "tts_provider": "legacy-provider",
                    "tts_model": "legacy-model",
                    "tts_voice": "legacy-voice",
                },
            )

        resolver.assert_called_once_with(
            provider="legacy-provider",
            model="legacy-model",
            voice="legacy-voice",
        )
        assert inputs["tts_model"] == "legacy-model"
        assert inputs["tts_voice"] == "legacy-voice"

    def test_audio_result_metadata_clears_stale_task_and_reason(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AudioBriefingTriggerResult,
            apply_audio_briefing_result_metadata,
        )

        metadata = {
            "audio_briefing_requested": True,
            "audio_briefing_status": "queued",
            "audio_briefing_task_id": "old-task",
            "audio_briefing_retry_task_id": "old-retry-task",
            "audio_briefing_reason": "old_reason",
            "audio_briefing_error": "OldError",
            "audio_request_id": "wla_old",
        }

        status = apply_audio_briefing_result_metadata(
            metadata,
            AudioBriefingTriggerResult(status="queue_unavailable"),
            retry=True,
        )

        assert status == "queue_unavailable"
        assert metadata["audio_briefing_status"] == "queue_unavailable"
        assert "audio_briefing_task_id" not in metadata
        assert "audio_briefing_retry_task_id" not in metadata
        assert "audio_briefing_reason" not in metadata
        assert "audio_briefing_error" not in metadata
        assert "audio_request_id" not in metadata

    def test_audio_result_metadata_persists_request_id(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AudioBriefingTriggerResult,
            apply_audio_briefing_result_metadata,
        )

        metadata: dict[str, Any] = {}

        status = apply_audio_briefing_result_metadata(
            metadata,
            AudioBriefingTriggerResult(
                status="submitted",
                task_id="task_audio",
                audio_request_id="wla_test_123",
            ),
            requested=True,
        )

        assert status == "queued"
        assert metadata["audio_briefing_requested"] is True
        assert metadata["audio_briefing_status"] == "queued"
        assert metadata["audio_briefing_task_id"] == "task_audio"
        assert metadata["audio_request_id"] == "wla_test_123"

    def test_structured_audio_cast_inputs_preserve_voice_map_compatibility(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        items = [{"title": "News", "summary": "Story"}]
        audio_cast = {
            "speaker_count": 2,
            "speakers": [
                {
                    "id": "host",
                    "label": "Host",
                    "role": "anchor",
                    "voice": "af_bella",
                    "persona": "calm",
                },
                {
                    "id": "analyst",
                    "label": "Analyst",
                    "voice": "am_adam",
                },
            ],
        }

        inputs = _build_workflow_inputs(
            items,
            {
                "generate_audio": True,
                "audio_cast": audio_cast,
                "voice_map": {"HOST": "af_heart"},
            },
        )

        assert inputs["audio_cast"] == audio_cast
        assert inputs["voice_map"] == {"HOST": "af_heart"}

        derived_inputs = _build_workflow_inputs(
            items,
            {
                "generate_audio": True,
                "audio_cast": audio_cast,
            },
        )

        assert derived_inputs["audio_cast"] == audio_cast
        assert derived_inputs["voice_map"] == {
            "HOST": "af_bella",
            "ANALYST": "am_adam",
        }

    def test_audio_cast_requires_matching_speaker_count(self):
        from pydantic import ValidationError

        from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import WatchlistAudioCast

        with pytest.raises(ValidationError, match="speaker_count_must_match_speakers_length"):
            WatchlistAudioCast(
                speaker_count=2,
                speakers=[
                    {
                        "id": "host",
                        "label": "Host",
                        "voice": "af_bella",
                    }
                ],
            )

    def test_derived_voice_map_uses_canonical_collision_suffixes(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            _build_workflow_inputs,
        )

        audio_cast = {
            "speaker_count": 2,
            "speakers": [
                {"id": "a-b", "label": "One", "voice": "voice-one"},
                {"id": "a_b", "label": "Two", "voice": "voice-two"},
            ],
        }

        derived = _build_workflow_inputs([{"title": "Item", "summary": "Summary"}], {"audio_cast": audio_cast})
        explicit = _build_workflow_inputs(
            [{"title": "Item", "summary": "Summary"}],
            {"audio_cast": audio_cast, "voice_map": {"A_B": "override-one"}},
        )

        assert derived["voice_map"] == {"A_B": "voice-one", "A_B_2": "voice-two"}
        assert explicit["voice_map"] == {"A_B": "override-one"}

    def test_audio_cast_requires_unique_speaker_ids(self):
        from pydantic import ValidationError

        from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import WatchlistAudioCast

        with pytest.raises(ValidationError, match="speaker_ids_must_be_unique"):
            WatchlistAudioCast(
                speaker_count=2,
                speakers=[
                    {"id": "host", "label": "Host", "voice": "af_bella"},
                    {"id": "host", "label": "Second host", "voice": "am_adam"},
                ],
            )


@pytest.mark.asyncio
async def test_unset_audio_settings_are_never_spoken_or_used_as_the_word_none():
    """The workflow engine renders a null input as the text "None"."""
    from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
        AUDIO_BRIEFING_WORKFLOW_DEF,
        _build_workflow_inputs,
    )
    from tldw_Server_API.app.core.Workflows.adapters.content.audio_briefing import run_audio_briefing_compose_adapter
    from tldw_Server_API.app.core.Workflows.engine import _resolve_step_config_templates

    inputs = _build_workflow_inputs([{"title": "Story", "summary": "Body"}], {"generate_audio": True})
    step = AUDIO_BRIEFING_WORKFLOW_DEF["steps"][0]
    config = _resolve_step_config_templates(step["type"], step["config"], {"inputs": inputs})
    script = await run_audio_briefing_compose_adapter(config, {})

    assert "None" not in config.values()
    assert script["text"].startswith("[HOST]: This is your briefing.")


class TestTriggerAudioBriefing:
    """Tests for trigger_audio_briefing."""

    class SchedulerDouble:
        """Scheduler double with an empty local worker pool that can grow."""

        def __init__(self, return_value: str) -> None:
            self.return_value = return_value
            self.calls: list[tuple[str, Any]] = []
            self.worker_pool = TestTriggerAudioBriefing.WorkerPoolStatus(workflows_count=0)
            self.scale_workers = AsyncMock(side_effect=self._scale_workers)
            self.submit = AsyncMock(side_effect=self._submit)

        async def _scale_workers(self, count: int, queue_name: str) -> int:
            self.calls.append(("scale_workers", (count, queue_name)))
            return 1

        async def _submit(self, *args: Any, **kwargs: Any) -> str:
            self.calls.append(("submit", (args, kwargs)))
            metadata = kwargs.get("metadata")
            user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
            if not isinstance(user_id, str) or not user_id.strip():
                raise ValueError("Task metadata must include a non-empty 'user_id'")
            return self.return_value

    class WorkerPoolStatus:
        def __init__(self, workflows_count: int) -> None:
            self.workflows_count = workflows_count

        def get_status(self) -> dict[str, Any]:
            return {"workers_by_queue": {"workflows": self.workflows_count}}

    @pytest.mark.asyncio
    async def test_trigger_skips_when_generate_audio_false(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": False},
            db=MagicMock(),
        )
        assert result.status == "disabled"
        assert result.task_id is None
        assert result.reason is None
        assert result.submitted is False

    @pytest.mark.asyncio
    async def test_trigger_skips_when_no_items(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = ([], 0)

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": True},
            db=db,
        )
        assert result.status == "skipped_no_items"
        assert result.task_id is None
        assert result.reason == "no_ingested_items"
        assert result.submitted is False

    @pytest.mark.asyncio
    async def test_trigger_submits_workflow(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            AUDIO_BRIEFING_WORKFLOW_DEF,
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [
                {"title": "Story 1", "summary": "Summary 1", "url": "https://example.com/1"},
                {"title": "Story 2", "summary": "Summary 2", "url": "https://example.com/2"},
            ],
            2,
        )

        mock_scheduler = self.SchedulerDouble("task_abc123")

        async def run_sync_in_test(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch(
                "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.run_in_threadpool",
                new_callable=AsyncMock,
                side_effect=run_sync_in_test,
                create=True,
            ) as mock_threadpool,
        ):
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=42,
                run_id=7,
                output_prefs={
                    "generate_audio": True,
                    "target_audio_minutes": 5,
                    "audio_request_id": "wla_stale_user_supplied",
                    "voice_map": {"HOST": "af_bella"},
                    "background_audio_uri": "file:///tmp/bed.mp3",
                    "background_volume": 0.22,
                    "persona_summarize": True,
                    "persona_id": "host_style",
                },
                db=db,
                scheduler=mock_scheduler,
                occurrence_id=8,
                output_id=9,
                tenant_id="tenant-x",
                attempt_id=13,
                attempt_number=2,
                requested_stage="generate_audio",
                resume_workflow_run_id="workflow-old",
                resume_step_id="generate_audio",
            )

        assert result.status == "submitted"
        assert result.task_id == "task_abc123"
        assert result.audio_request_id
        assert result.audio_request_id.startswith("wla_")
        assert result.audio_request_id != "wla_stale_user_supplied"
        assert result.reason is None
        assert result.submitted is True
        mock_scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        mock_scheduler.submit.assert_awaited_once()
        assert [call[0] for call in mock_scheduler.calls] == ["scale_workers", "submit"]

        # Verify the workflow submission payload
        args = mock_scheduler.submit.call_args.args
        kwargs = mock_scheduler.submit.call_args.kwargs
        assert args == ("workflow_run",)
        assert kwargs["queue_name"] == "workflows"
        assert kwargs["idempotency_key"] == (
            f"watchlist-audio-briefing:1:42:7:{result.audio_request_id}:attempt:2"
        )
        assert kwargs["max_retries"] == 1
        assert kwargs["metadata"] == {
            "source": "watchlist_audio_briefing",
            "watchlist_job_id": 42,
            "watchlist_run_id": 7,
            "audio_request_id": result.audio_request_id,
            "briefing_occurrence_id": 8,
            "watchlist_output_id": 9,
            "briefing_attempt_id": 13,
            "briefing_attempt_number": 2,
            "briefing_requested_stage": "generate_audio",
            "user_id": "1",
        }
        payload = kwargs["payload"]
        assert payload["user_id"] == 1
        assert payload["definition_snapshot"] == AUDIO_BRIEFING_WORKFLOW_DEF
        assert payload["mode"] == "sync"
        assert payload["tenant_id"] == "tenant-x"
        assert payload["resume_run_id"] == "workflow-old"
        assert payload["resume_step_id"] == "generate_audio"
        assert payload["inputs"]["target_audio_minutes"] == 5
        assert payload["inputs"]["voice_map"] == {"HOST": "af_bella"}
        assert payload["inputs"]["background_audio_uri"] == "file:///tmp/bed.mp3"
        assert payload["inputs"]["background_volume"] == 0.22
        assert payload["inputs"]["persona_summarize"] is True
        assert payload["inputs"]["persona_id"] == "host_style"
        assert payload["inputs"]["audio_request_id"] == result.audio_request_id
        assert len(payload["inputs"]["items"]) == 2
        assert payload["metadata"]["watchlist_job_id"] == 42
        assert payload["metadata"]["watchlist_run_id"] == 7
        assert payload["metadata"]["audio_request_id"] == result.audio_request_id
        assert payload["metadata"]["briefing_attempt_id"] == 13
        mock_threadpool.assert_awaited_once()
        db.list_items.assert_called_once_with(run_id=7, status="ingested", limit=100, offset=0)

    @pytest.mark.asyncio
    async def test_trigger_rejects_empty_audio_request_suffix(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import trigger_audio_briefing

        db = MagicMock()
        db.list_items.return_value = ([{"title": "Story", "summary": "Summary", "url": "https://example.com/1"}], 1)

        with pytest.raises(ValueError, match="audio_request_id"):
            await trigger_audio_briefing(
                user_id=1,
                job_id=42,
                run_id=7,
                output_prefs={"generate_audio": True, "target_audio_minutes": 5},
                db=db,
                scheduler=self.SchedulerDouble("task_abc123"),
                audio_request_id="wla_",
            )

    @pytest.mark.asyncio
    async def test_trigger_does_not_downscale_existing_workflow_workers(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "Summary", "url": "https://example.com/1"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_existing_workers")
        scheduler.worker_pool = self.WorkerPoolStatus(workflows_count=3)

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=42,
            run_id=7,
            output_prefs={"generate_audio": True},
            db=db,
            scheduler=scheduler,
        )

        assert result.status == "submitted"
        assert result.task_id == "task_existing_workers"
        scheduler.scale_workers.assert_not_awaited()
        scheduler.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_trigger_leaves_a_submit_only_scheduler_to_its_external_workers(self, tmp_path):
        """Without a local pool there is nothing to scale, and another process consumes the queue."""
        import tldw_Server_API.app.core.Scheduler.handlers.workflows  # noqa: F401 - registers workflow_run
        from tldw_Server_API.app.core.Scheduler import Scheduler, TaskStatus
        from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        briefing = {"user_id": 1, "job_id": 1, "run_id": 1, "output_prefs": {"generate_audio": True}, "db": db}
        scheduler = Scheduler(SchedulerConfig(database_url="memory://", base_path=tmp_path))
        await scheduler.start(start_workers=False)
        try:
            result = await trigger_audio_briefing(**briefing, scheduler=scheduler)
            await scheduler.write_buffer.flush()
            task = await scheduler.backend.get_task(result.task_id)
        finally:
            await scheduler.stop()

        assert result.status == "submitted"
        assert (task.handler, task.queue_name, task.status) == ("workflow_run", "workflows", TaskStatus.QUEUED)

        stopped = await trigger_audio_briefing(**briefing, scheduler=scheduler)
        assert (stopped.status, stopped.reason) == ("queue_unavailable", "workflows_queue_scale_failed")

    @pytest.mark.parametrize(
        ("article", "prefs", "queued"),
        [
            ({"title": "Dropping malformed requests. A study"}, {}, True),
            ({"summary": "To be continued...\nThe authors call eval(x), open(f) and read ../data."}, {}, True),
            ({"url": "https://requests.readthedocs.io/en/latest/"}, {}, True),
            ({"domain": "requests.readthedocs.io", "tags": ["socket.io"]}, {}, True),
            ({"id": "../../etc/passwd"}, {}, False),
            ({}, {"custom_instructions": "Then call eval(x)"}, False),
        ],
    )
    @pytest.mark.asyncio
    async def test_only_article_text_skips_the_code_pattern_filter(self, tmp_path, article, prefs, queued):
        """Articles are read aloud, never run, so code-like wording in them must not block the briefing."""
        import tldw_Server_API.app.core.Scheduler.handlers.workflows  # noqa: F401 - registers workflow_run
        from tldw_Server_API.app.core.Scheduler import Scheduler
        from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        item = {"title": "Story", "summary": "Body", "url": "https://example.org"} | article
        scheduler = Scheduler(SchedulerConfig(database_url="memory://", base_path=tmp_path))
        await scheduler.start(start_workers=False)
        try:
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True},
                db=MagicMock(),
                items=[item],
                editorial=prefs,
                scheduler=scheduler,
            )
            await scheduler.write_buffer.flush()
            task = await scheduler.backend.get_task(result.task_id) if result.task_id else None
        finally:
            await scheduler.stop()

        assert result.status == ("submitted" if queued else "enqueue_failed")
        if queued:
            read_aloud = {key: item[key] for key in ("title", "summary", "url")}
            assert task.payload["inputs"]["items"] == [read_aloud]

    @pytest.mark.asyncio
    async def test_trigger_handles_scheduler_resolution_failure(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [
                {"title": "Story", "summary": "S", "url": "https://x.com"},
            ],
            1,
        )

        with patch(
            "tldw_Server_API.app.core.Scheduler.get_global_scheduler",
            new_callable=AsyncMock,
            side_effect=RuntimeError("scheduler not available"),
        ):
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True},
                db=db,
            )

        assert result.status == "queue_unavailable"
        assert result.task_id is None
        assert result.reason == "scheduler_unavailable"
        assert result.submitted is False

    @pytest.mark.asyncio
    async def test_trigger_propagates_scheduler_resolution_cancellation(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )

        with patch(
            "tldw_Server_API.app.core.Scheduler.get_global_scheduler",
            new_callable=AsyncMock,
            side_effect=asyncio.CancelledError,
        ):
            with pytest.raises(asyncio.CancelledError):
                await trigger_audio_briefing(
                    user_id=1,
                    job_id=1,
                    run_id=1,
                    output_prefs={"generate_audio": True},
                    db=db,
                )

    @pytest.mark.asyncio
    async def test_trigger_handles_db_error(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.side_effect = RuntimeError("db error")

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": True},
            db=db,
        )
        assert result.status == "enqueue_failed"
        assert result.task_id is None
        assert result.reason == "item_load_failed"
        assert result.submitted is False

    @pytest.mark.asyncio
    async def test_trigger_propagates_item_load_cancellation(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        with patch(
            "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.run_in_threadpool",
            new_callable=AsyncMock,
            side_effect=asyncio.CancelledError,
            create=True,
        ):
            with pytest.raises(asyncio.CancelledError):
                await trigger_audio_briefing(
                    user_id=1,
                    job_id=1,
                    run_id=1,
                    output_prefs={"generate_audio": True},
                    db=MagicMock(),
                )

    @pytest.mark.asyncio
    async def test_trigger_returns_queue_unavailable_when_scale_returns_zero(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_submitted")
        scheduler.scale_workers = AsyncMock(return_value=0)

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": True},
            db=db,
            scheduler=scheduler,
        )

        assert result.status == "queue_unavailable"
        assert result.task_id is None
        assert result.reason == "workflows_queue_has_no_workers"
        scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        scheduler.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_trigger_returns_queue_unavailable_when_scale_raises(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_submitted")
        scheduler.scale_workers = AsyncMock(side_effect=RuntimeError("queue down"))

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": True},
            db=db,
            scheduler=scheduler,
        )

        assert result.status == "queue_unavailable"
        assert result.task_id is None
        assert result.reason == "workflows_queue_scale_failed"
        scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        scheduler.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_trigger_propagates_worker_scale_cancellation(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_submitted")
        scheduler.scale_workers = AsyncMock(side_effect=asyncio.CancelledError)

        with pytest.raises(asyncio.CancelledError):
            await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True},
                db=db,
                scheduler=scheduler,
            )

        scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        scheduler.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_trigger_returns_enqueue_failed_when_submit_raises(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_returned")
        scheduler.submit = AsyncMock(side_effect=RuntimeError("submit failed"))

        result = await trigger_audio_briefing(
            user_id=1,
            job_id=1,
            run_id=1,
            output_prefs={"generate_audio": True},
            db=db,
            scheduler=scheduler,
        )

        assert result.status == "enqueue_failed"
        assert result.task_id is None
        assert result.reason == "scheduler_submit_failed"
        scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        scheduler.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_trigger_propagates_submit_cancellation(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_returned")
        scheduler.submit = AsyncMock(side_effect=asyncio.CancelledError)

        with pytest.raises(asyncio.CancelledError):
            await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True},
                db=db,
                scheduler=scheduler,
            )

        scheduler.scale_workers.assert_awaited_once_with(1, "workflows")
        scheduler.submit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_trigger_uses_resolved_model_when_only_voice_is_explicit(self):
        from tldw_Server_API.app.core.TTS.tts_request_resolution import ResolvedTTSRequestDefaults
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_voice_only")

        with patch(
            "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.resolve_tts_request_defaults",
            return_value=ResolvedTTSRequestDefaults(
                provider="configured_provider",
                model="configured-model",
                voice="Bella",
            ),
        ) as resolver:
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True, "audio_voice": "Bella"},
                db=db,
                scheduler=scheduler,
            )

        assert result.status == "submitted"
        payload = scheduler.submit.call_args.kwargs["payload"]
        assert payload["inputs"]["tts_model"] == "configured-model"
        assert payload["inputs"]["tts_model"] != "kokoro"
        assert payload["inputs"]["tts_provider"] == "configured_provider"
        assert payload["inputs"]["tts_voice"] == "Bella"
        resolver.assert_called_once_with(provider=None, model=None, voice="Bella")

    @pytest.mark.asyncio
    async def test_trigger_returns_configuration_required_when_tts_defaults_empty(self):
        from tldw_Server_API.app.core.TTS.tts_request_resolution import ResolvedTTSRequestDefaults
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [{"title": "Story", "summary": "S", "url": "https://x.com"}],
            1,
        )
        scheduler = self.SchedulerDouble("task_never_submitted")

        with patch(
            "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.resolve_tts_request_defaults",
            return_value=ResolvedTTSRequestDefaults(provider="kitten_tts", model="", voice=""),
        ):
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=1,
                run_id=1,
                output_prefs={"generate_audio": True},
                db=db,
                scheduler=scheduler,
            )

        assert result.status == "configuration_required"
        assert result.task_id is None
        assert result.reason == "tts_defaults_unavailable"
        scheduler.scale_workers.assert_not_awaited()
        scheduler.submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_trigger_submits_with_object_rows(self):
        from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
            trigger_audio_briefing,
        )

        db = MagicMock()
        db.list_items.return_value = (
            [SimpleNamespace(title="Story Obj", summary="Summary Obj", url="https://example.com/obj")],
            1,
        )

        mock_scheduler = self.SchedulerDouble("task_object_row")

        with patch(
            "tldw_Server_API.app.core.Scheduler.get_global_scheduler",
            new_callable=AsyncMock,
            return_value=mock_scheduler,
        ):
            result = await trigger_audio_briefing(
                user_id=1,
                job_id=99,
                run_id=123,
                output_prefs={"generate_audio": True},
                db=db,
            )

        assert result.status == "submitted"
        assert result.task_id == "task_object_row"
        payload = mock_scheduler.submit.call_args.kwargs["payload"]
        assert payload["inputs"]["items"] == [
            {"title": "Story Obj", "summary": "Summary Obj", "url": "https://example.com/obj"}
        ]


def test_final_audio_projection_inherits_safe_program_metadata_from_script():
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import build_audio_projection

    correlation = {
        "source": "watchlist_audio_briefing",
        "watchlist_run_id": 7,
        "audio_request_id": "wla_projection_metadata",
    }
    program_metadata = {
        **correlation,
        "script_artifact": True,
        "program_format": "culture_roundtable",
        "outcome_noun": "episode",
        "show_name": "Culture Desk",
        "episode_title": "Summer releases",
        "show_notes": {
            "sources": [{"item_id": 11, "source_id": 3, "url": "https://example.test/culture"}]
        },
        "source_ids": [3],
        "source_urls": ["https://example.test/culture"],
        "candidate_count": 2,
        "included_count": 1,
        "omitted_count": 1,
        "target_duration_minutes": 20,
        "estimated_duration_minutes": 3.5,
        "target_duration_guaranteed": False,
        "cast": [{"label": "Maya", "role": "host", "synthetic_voice": "af_bella"}],
        "ai_generated_speech": True,
        "speech_disclosure": "Synthetic AI-generated speech",
        "uri": "file:///private/script.md",
        "recipients": ["private@example.test"],
        "api_key": "secret",
    }
    artifacts = [
        SimpleNamespace(
            artifact_id="script-1",
            type="audio_script",
            mime_type="text/markdown",
            size_bytes=100,
            created_at="2026-07-10T08:00:00+00:00",
            metadata_json=json.dumps(program_metadata),
        ),
        SimpleNamespace(
            artifact_id="audio-1",
            type="tts_audio",
            mime_type="audio/mpeg",
            size_bytes=1000,
            created_at="2026-07-10T08:01:00+00:00",
            metadata_json=json.dumps({**correlation, "multi_voice": True, "final_artifact": True}),
        ),
    ]

    projection = build_audio_projection(
        run_id=7,
        task_id="task-1",
        audio_request_id="wla_projection_metadata",
        workflow_run=SimpleNamespace(id="workflow-1", status="completed"),
        artifacts=artifacts,
    )

    metadata = projection["final_artifact"]["metadata"]
    assert metadata["program_format"] == "culture_roundtable"
    assert metadata["show_name"] == "Culture Desk"
    assert metadata["show_notes"]["sources"][0]["url"] == "https://example.test/culture"
    assert metadata["target_duration_minutes"] == 20
    assert metadata["estimated_duration_minutes"] == 3.5
    assert metadata["cast"][0]["synthetic_voice"] == "af_bella"
    assert metadata["ai_generated_speech"] is True
    assert metadata["speech_disclosure"] == "Synthetic AI-generated speech"
    assert metadata["script_artifact_id"] == "script-1"
    serialized = json.dumps(projection)
    assert "file://" not in serialized
    assert "private@example.test" not in serialized
    assert "secret" not in serialized
