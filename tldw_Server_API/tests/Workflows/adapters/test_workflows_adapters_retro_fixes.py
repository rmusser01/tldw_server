"""Regression tests for Workflows evaluation, subtitle, and audio adapter retro fixes (TASK-17891)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as unified
from tldw_Server_API.app.core.Workflows.adapters.audio import _inference, processing
from tldw_Server_API.app.core.Workflows.adapters.evaluation import eval as eval_adapter
from tldw_Server_API.app.core.Workflows.adapters.evaluation._config import (
    ContextWindowCheckConfig,
    EvalReadabilityConfig,
)
from tldw_Server_API.app.core.Workflows.adapters.video import subtitles

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def test_context_window_check_accepts_blank_encoding_and_null_defaults() -> None:
    """Cleared editor encoding strings and null defaults fall back instead of failing (#4876)."""
    cfg = ContextWindowCheckConfig.model_validate(
        {
            "text": "Hello workflow world",
            "model": "gpt-4",
            "max_percentage": None,
            "reserve_tokens": None,
            "encoding": "   ",
        }
    )
    assert cfg.encoding is None
    assert cfg.max_percentage == 90.0
    assert cfg.reserve_tokens == 0

    result = await eval_adapter.run_context_window_check_adapter(
        {
            "text": "Hello workflow world",
            "model": "   ",
            "max_percentage": None,
            "reserve_tokens": None,
            "encoding": "   ",
        },
        {},
    )
    assert "error" not in result
    assert result["fits"] is True
    assert result["token_count"] > 0
    assert result["context_limit"] == 8192


async def test_eval_readability_accepts_null_defaults() -> None:
    """Explicit null defaults from catalog editors do not break readability config (#4876)."""
    cfg = EvalReadabilityConfig.model_validate(
        {"text": "Simple clear sentence.", "metrics": None, "target_grade_level": None}
    )
    assert cfg.metrics == ["flesch_kincaid", "gunning_fog"]
    assert cfg.target_grade_level is None

    result = await eval_adapter.run_eval_readability_adapter(
        {"text": "Simple clear sentence.", "metrics": None, "target_grade_level": None},
        {},
    )
    assert "error" not in result
    assert "flesch_kincaid" in result["scores"]
    assert "gunning_fog" in result["scores"]


async def test_evaluations_adapter_null_action_falls_back_to_eval_type_and_geval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """action=None falls back to eval_type, then default geval, matching _omit_null_defaults (#4875)."""
    monkeypatch.setattr(eval_adapter, "is_test_mode", lambda: False)
    service = AsyncMock(spec=unified.UnifiedEvaluationService)
    service.evaluate_rag.return_value = {"evaluation_id": "rag-1", "results": {"overall_score": 0.9}}
    service.evaluate_geval.return_value = {
        "evaluation_id": "geval-1",
        "results": {"metrics": {"coherence": 5.0, "fluency": 3.0}, "average_score": 4.0},
    }
    monkeypatch.setattr(unified, "UnifiedEvaluationService", MagicMock(return_value=service))

    rag_res = await eval_adapter.run_evaluations_adapter(
        {
            "action": None,
            "eval_type": "rag",
            "question": "Q?",
            "response": "A.",
            "retrieved_contexts": ["ctx"],
        },
        {"user_id": "7"},
    )
    assert "error" not in rag_res
    service.evaluate_rag.assert_awaited_once()

    geval_res = await eval_adapter.run_evaluations_adapter(
        {"action": None, "eval_type": None, "response": "Summary text", "context": "Source text"},
        {"user_id": "7"},
    )
    assert "error" not in geval_res
    service.evaluate_geval.assert_awaited_once()


async def test_evaluations_adapter_geval_normalizes_rubric_scores_against_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_geval 1-5/1-3 metrics normalize to [0, 1] before threshold comparison (#4875)."""
    monkeypatch.setattr(eval_adapter, "is_test_mode", lambda: False)
    service = AsyncMock(spec=unified.UnifiedEvaluationService)
    monkeypatch.setattr(unified, "UnifiedEvaluationService", MagicMock(return_value=service))

    # Worst possible rubric scores (1 on 1-5 coherence, 1 on 1-3 fluency) must fail threshold=0.6
    service.evaluate_geval.return_value = {
        "evaluation_id": "geval-low",
        "results": {"metrics": {"coherence": 1.0, "fluency": 1.0}, "average_score": 1.0},
    }
    low = await eval_adapter.run_evaluations_adapter(
        {"action": "geval", "response": "Bad summary", "threshold": 0.6},
        {"user_id": "7"},
    )
    assert low["score"] == pytest.approx(0.0)
    assert low["metrics"] == {"coherence": pytest.approx(0.0), "fluency": pytest.approx(0.0)}
    assert low["passed"] is False

    # Perfect rubric scores (5 on 1-5 coherence, 3 on 1-3 fluency) must normalize to 1.0 and pass
    service.evaluate_geval.return_value = {
        "evaluation_id": "geval-high",
        "results": {"metrics": {"coherence": 5.0, "fluency": 3.0}, "average_score": 4.0},
    }
    high = await eval_adapter.run_evaluations_adapter(
        {"action": "geval", "response": "Great summary", "threshold": 0.6},
        {"user_id": "7"},
    )
    assert high["score"] == pytest.approx(1.0)
    assert high["metrics"] == {"coherence": pytest.approx(1.0), "fluency": pytest.approx(1.0)}
    assert high["passed"] is True


async def test_subtitle_generate_propagates_cancel_timeout_and_timeout_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """subtitle_generate forwards timeout_seconds, propagates cancelled sentinel, and re-raises TimeoutError (#4871)."""
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    art_dir = tmp_path / "artifacts"
    monkeypatch.setattr(subtitles, "resolve_artifacts_dir", lambda _: art_dir)
    media = tmp_path / "clip.wav"
    media.write_bytes(b"RIFF")

    seen_configs: list[dict[str, object]] = []

    async def fake_stt_cancelled(cfg: dict[str, object], _ctx: dict[str, object]) -> dict[str, object]:
        seen_configs.append(dict(cfg))
        return {"__status__": "cancelled"}

    import tldw_Server_API.app.core.Workflows.adapters as adapters_pkg

    monkeypatch.setattr(adapters_pkg, "run_stt_transcribe_adapter", fake_stt_cancelled)
    cancelled = await subtitles.run_subtitle_generate_adapter(
        {"input_path": str(media), "timeout_seconds": 12},
        {"step_run_id": "sub-cancel"},
    )
    assert cancelled == {"__status__": "cancelled"}
    assert seen_configs[0]["timeout_seconds"] == 12
    assert not (art_dir / "subtitles.srt").exists()

    async def fake_stt_timeout(_cfg: dict[str, object], _ctx: dict[str, object]) -> dict[str, object]:
        raise TimeoutError("speech inference timed out")

    monkeypatch.setattr(adapters_pkg, "run_stt_transcribe_adapter", fake_stt_timeout)
    with pytest.raises(TimeoutError):
        await subtitles.run_subtitle_generate_adapter(
            {"input_path": str(media), "timeout_seconds": 5},
            {"step_run_id": "sub-timeout"},
        )


async def test_audio_inference_cancellation_poll_survives_transient_error_and_stops_when_done() -> None:
    """Transient is_cancelled DB errors do not abort inference, and completed workers skip trailing polls (#4871)."""
    calls = 0

    def flaky_cancel() -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient db lock")
        return False

    result = await _inference.run_inference(
        {"timeout_seconds": 5},
        {"is_cancelled": flaky_cancel},
        lambda _stop: {"ok": True},
    )
    assert result == {"ok": True}
    # Pre-dispatch check ran once; worker finished immediately so no post-done poll ran.
    assert calls == 1


async def test_audio_processing_logs_ffmpeg_timeout_and_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FFmpeg TimeoutExpired and CalledProcessError log warnings with diagnostics (#4869)."""
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(processing, "resolve_artifacts_dir", lambda _: tmp_path / "out")
    src = tmp_path / "sample.wav"
    src.write_bytes(b"RIFF")

    messages: list[str] = []
    sink_id = processing.logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        async def fail_timeout(cmd: list[str], **_kwargs: object) -> None:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=7)

        monkeypatch.setattr(processing, "run_checked_async", fail_timeout)
        res_timeout = await processing.run_audio_normalize_adapter({"file_uri": src.as_uri()}, {})
        assert res_timeout == {"error": "ffmpeg_timeout", "normalized": False}

        async def fail_exit(cmd: list[str], **_kwargs: object) -> None:
            raise subprocess.CalledProcessError(returncode=234, cmd=cmd, stderr=b"invalid filter graph")

        monkeypatch.setattr(processing, "run_checked_async", fail_exit)
        res_exit = await processing.run_audio_normalize_adapter({"file_uri": src.as_uri()}, {})
        assert res_exit == {"error": "ffmpeg_error", "normalized": False}
    finally:
        processing.logger.remove(sink_id)

    joined = "\n".join(messages)
    assert "timed out after 7s" in joined
    assert "returncode=234" in joined
    assert "invalid filter graph" in joined
