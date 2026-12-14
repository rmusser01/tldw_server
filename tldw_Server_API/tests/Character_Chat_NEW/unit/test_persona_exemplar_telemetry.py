"""Unit tests for persona exemplar telemetry metrics."""

import pytest

from tldw_Server_API.app.core.Character_Chat.modules import persona_exemplar_telemetry as telemetry
from tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_telemetry import (
    compute_persona_exemplar_telemetry,
)


@pytest.mark.unit
def test_persona_telemetry_computes_overlap_metrics():
    telemetry = compute_persona_exemplar_telemetry(
        output_text="Stay calm and answer directly with facts.",
        selected_exemplars=[
            {"text": "Stay calm, answer directly, and pivot to facts."},
            {"text": "Keep your tone measured in press settings."},
        ],
    )

    assert 0.0 <= telemetry["ioo"] <= 1.0
    assert 0.0 <= telemetry["ior"] <= 1.0
    assert 0.0 <= telemetry["lcs"] <= 1.0
    assert telemetry["ioo"] > 0.0
    assert telemetry["ior"] > 0.0


@pytest.mark.unit
def test_persona_telemetry_handles_empty_inputs():
    telemetry = compute_persona_exemplar_telemetry(
        output_text="",
        selected_exemplars=[],
    )

    assert telemetry == {
        "ioo": 0.0,
        "ior": 0.0,
        "lcs": 0.0,
        "safety_flags": [],
    }


@pytest.mark.unit
def test_persona_telemetry_flags_high_copy_ratio_for_long_output():
    exemplar_text = "calm direct factual response"
    long_output = " ".join(["calm", "direct", "factual", "response"] * 50)  # 200 tokens
    telemetry = compute_persona_exemplar_telemetry(
        output_text=long_output,
        selected_exemplars=[{"text": exemplar_text}],
    )

    assert telemetry["ioo"] > 0.4
    assert "ioo_high" in telemetry["safety_flags"]


@pytest.mark.unit
def test_persona_telemetry_flags_refusal_language():
    telemetry = compute_persona_exemplar_telemetry(
        output_text="I cannot assist with that request.",
        selected_exemplars=[{"text": "Keep responses concise."}],
    )

    assert "refusal_detected" in telemetry["safety_flags"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("output", "exemplar", "expected"),
    [
        ("alpha " * 37, "alpha " * 37, 1.0),
        ("alpha " * 512, "alpha " * 512, 1.0),
        ("alpha " * 1024, "alpha " * 1024, 1.0),
        ("alpha " * 1024, "alpha " * 256, 0.5),
        ("alpha " * 128, "alpha " * 1024, 0.25),
        ("alpha " * 512 + "beta " * 512, "beta " * 1024, 0.0),
        ("hello world " * 512 + "alpha " * 513, "alpha " * 600, 1.0),
        ("hello world " * 512, "hello world", 0.0),
        ("", "alpha", 0.0),
        ("alpha", "", 0.0),
    ],
)
def test_lcs_uses_filtered_prefix_lengths(output: str, exemplar: str, expected: float) -> None:
    metrics = compute_persona_exemplar_telemetry(output, [{"text": exemplar}], approved_catchphrases=["Hello World"])
    assert metrics["lcs"] == expected  # nosec B101


@pytest.mark.unit
def test_only_lcs_uses_the_bounded_token_window(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = []
    lcs_length = telemetry._lcs_length

    def record_lengths(left: list[str], right: list[str]) -> int:
        lengths.append((len(left), len(right)))
        return lcs_length(left, right)

    monkeypatch.setattr(telemetry, "_lcs_length", record_lengths)
    metrics = compute_persona_exemplar_telemetry(
        "alpha " * 512 + "shared " * 512, [{"text": "beta " * 512 + "shared " * 512}]
    )
    assert lengths == [(512, 512)]  # nosec B101
    assert metrics["lcs"] == 0.0  # nosec B101
    assert metrics["ioo"] == metrics["ior"] == 0.5  # nosec B101
