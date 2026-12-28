from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Evaluations import ms_g_eval
from tldw_Server_API.app.core.Evaluations.ms_g_eval import parse_output, run_geval


def test_run_geval_save_false_does_not_write_results_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.ms_g_eval.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "2"}}]},
    )

    result = run_geval(
        transcript="Source text for evaluation.",
        summary="Short summary.",
        api_key="test_api_key",
        api_name="openai",
        save=False,
    )

    assert result["average_score"] > 0
    assert not Path("geval_results.json").exists()


@pytest.mark.parametrize(
    ("raw", "max_score", "expected"),
    [
        ("4", 5.0, 4.0),
        ("Coherence: 4", 5.0, 4.0),
        ("- Coherence: 4", 5.0, 4.0),
        ("- Consistency: 4.5.", 5.0, 4.5),
        ("- Fluency (1-3): 3", 3.0, 3.0),
        ("Fluency (1-3): 2.5", 3.0, 2.5),
        ("- Relevance (1-5): 5", 5.0, 5.0),
    ],
)
def test_parse_output_accepts_echoed_prompt_labels(raw: str, max_score: float, expected: float) -> None:
    assert parse_output(raw, max_score) == expected


@pytest.mark.parametrize(
    ("raw", "max_score"),
    [
        ("- Fluency (1-3): 4", 3.0),
        ("- Coherence: 0", 5.0),
        ("- Coherence:", 5.0),
        ("- 4", 5.0),
        ("Coherence (1-4): 3", 5.0),
    ],
)
def test_parse_output_rejects_invalid_echoed_scores(raw: str, max_score: float) -> None:
    with pytest.raises(ValueError):
        parse_output(raw, max_score)


def test_run_geval_strict_raises_on_validation_empty_reference_and_unexpected_errors(monkeypatch) -> None:
    with pytest.raises(ValueError, match="Source document cannot be empty"):
        run_geval("", "Short summary.", "fixture", "openai", strict=True)

    with pytest.raises(ValueError, match="Reference summary cannot be empty"):
        run_geval("Source text.", "Short summary.", "fixture", "openai", strict=True, reference_summary="   ")

    non_strict_ref = run_geval("Source text.", "Short summary.", "fixture", "openai", reference_summary="   ")
    assert non_strict_ref["status"] == "error"
    assert non_strict_ref["metrics"] == {}

    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected judge failure")

    monkeypatch.setattr(ms_g_eval, "geval_summarization", boom)
    with pytest.raises(RuntimeError, match="unexpected judge failure"):
        run_geval("Source text.", "Short summary.", "fixture", "openai", strict=True, metrics=["coherence"])

    non_strict_err = run_geval("Source text.", "Short summary.", "fixture", "openai", metrics=["coherence"])
    assert non_strict_err["status"] == "error"
    assert non_strict_err["metrics"] == {}


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lenient"])
def test_geval_reports_a_missing_key_as_a_credential_error(strict: bool) -> None:
    """TASK-16535.30: callers can tell a missing key from bad input, in both modes."""
    from tldw_Server_API.app.core.exceptions import ChatConfigurationError

    with pytest.raises(ChatConfigurationError) as raised:
        run_geval("Source text.", "Short summary.", None, "openai", strict=strict)
    assert raised.value.error_code == "missing_provider_credentials"


def test_geval_keeps_the_credential_code_of_a_missing_key(monkeypatch) -> None:
    """A provider without a model listing reports a missing key in prose; the rewrap must keep it a credential error."""
    from tldw_Server_API.app.core.exceptions import ChatConfigurationError, is_missing_credentials_error

    def call(**_kwargs):
        raise ChatConfigurationError(provider="zai", message="Z.AI API Key is required but not found.")

    monkeypatch.setattr(ms_g_eval, "_call_adapter_text", call)
    with pytest.raises(ChatConfigurationError) as raised:
        ms_g_eval.geval_summarization("Rate this.", 5, "zai", "k", model="m")
    assert is_missing_credentials_error(raised.value)
