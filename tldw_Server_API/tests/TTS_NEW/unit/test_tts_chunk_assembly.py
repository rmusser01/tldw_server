"""Segment limits and numerical compatibility for multi-part speech synthesis."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import regex
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core.TTS import audio_utils
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSCapabilities, TTSResponse
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2


@given(st.lists(st.sampled_from(["字", "A", "e\u0301", "🇫🇷", "👩‍💻"]), min_size=1, max_size=60), st.integers(3, 12))
def test_long_tokens_keep_graphemes_and_the_provider_limit(clusters, limit):
    text = "".join(clusters)
    chunks = audio_utils.split_text_into_chunks(text, target_chars=100, max_chars=limit)
    assert "".join(chunks) == text
    assert all(0 < len(chunk) <= limit for chunk in chunks)
    assert [g for chunk in chunks for g in regex.findall(r"\X", chunk)] == regex.findall(r"\X", text)


@pytest.mark.parametrize(
    ("text", "target", "limit", "minimum", "expected"),
    [
        ("alpha beta. X", 12, 12, 5, ["alpha beta.", "X"]),
        ("Hi. OK! Next?", 8, 9, 2, ["Hi. OK!", "Next?"]),
        ("Ab!\ufe0fCDEF", 4, 4, 1, ["Ab!\ufe0f", "CDEF"]),
        ("  four\twords    fit   here  ", 8, 8, 1, ["four", "words", "fit here"]),
        ("a\u0301\u0300\u0302b", 2, 2, 2, ["a\u0301", "\u0300\u0302", "b"]),
    ],
)
def test_chunk_boundaries_and_whitespace(text, target, limit, minimum, expected):
    assert audio_utils.split_text_into_chunks(text, target, limit, minimum) == expected


@pytest.mark.parametrize("lengths", [(1,), (0, 0), (0, 1, 0), (6, 3), (7, 2, 1, 9, 0, 5, 14)])
@pytest.mark.parametrize("fade", [0, 1, 5, 100])
@pytest.mark.parametrize(
    "dtypes",
    [
        (np.int16,),
        (np.float64,),
        (np.uint16, np.float32, np.int8),
        (np.int16, np.uint16, np.float32),
        (np.int32, np.float64, np.int8),
    ],
)
def test_chunk_assembly_matches_sequential_crossfades(lengths, fade, dtypes):
    rng = np.random.default_rng(2026)
    parts = []
    for i, length in enumerate(lengths):
        dtype = dtypes[i % len(dtypes)]
        if np.issubdtype(dtype, np.integer):
            bounds = np.iinfo(dtype)
            values = rng.integers(bounds.min, bounds.max, size=length, dtype=dtype)
            if length:
                values[0] = bounds.min
        else:
            values = rng.uniform(-1.2, 1.2, size=length).astype(dtype)
        parts.append(values)
    expected = parts[0]
    for part in parts[1:]:
        expected = audio_utils.crossfade_audio(expected, part, 1000, fade)
    actual = audio_utils.crossfade_audio_parts(parts, 1000, fade)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("count", [16, 64, 256])
def test_fixed_size_segments_move_linear_sample_volume(count, monkeypatch):
    parts = [np.arange(80, dtype=np.int16)] * count
    concatenate = np.concatenate
    copied = 0

    def count_samples(arrays, **kwargs):
        nonlocal copied
        copied += sum(array.size for array in arrays)
        return concatenate(arrays, **kwargs)

    monkeypatch.setattr(np, "concatenate", count_samples)
    output = audio_utils.crossfade_audio_parts(parts, 1000, 8)
    assert output.size == count * 80 - (count - 1) * 8
    assert copied <= 3 * count * 80


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "expected"), [("price" * 32, ["price"] * 32), ("A. B. End.", ["A. B.", "End."])])
@pytest.mark.parametrize("fade", [0, 1])
async def test_service_chunks_to_provider_capacity_even_below_configured_threshold(monkeypatch, text, expected, fade):
    caps = TTSCapabilities(
        provider_name="openai",
        supported_languages={"en"},
        supported_voices=[],
        supported_formats={AudioFormat.PCM},
        max_text_length=5,
        supports_streaming=False,
    )
    seen = []

    async def generate(request):
        seen.append(request.text)
        return TTSResponse(audio_data=np.arange(80, dtype=np.int16).tobytes(), format=AudioFormat.PCM, sample_rate=8000)

    adapter = SimpleNamespace(
        provider_name="openai", config={}, get_capabilities=AsyncMock(return_value=caps), generate=generate
    )
    service = TTSServiceV2(MagicMock())
    service.metrics = MagicMock()
    monkeypatch.setattr(service, "_get_adapter", AsyncMock(return_value=adapter))
    request = OpenAISpeechRequest(
        input=text,
        model="openai",
        voice="alloy",
        response_format="pcm",
        stream=False,
        extra_params={"chunking_service": True, "chunk_max_chars": 250, "chunk_crossfade_ms": fade, "audio_checks": False},
    )
    with patch.object(np, "concatenate", wraps=np.concatenate) as joins:
        chunks = [chunk async for chunk in service.generate_speech(request, provider="openai", fallback=False)]
    copied = sum(array.size for call in joins.call_args_list for array in call.args[0])
    assert copied <= 3 * len(expected) * 80
    assert len(b"".join(chunks)) == 2 * (80 * len(expected) - 8 * fade * (len(expected) - 1))
    assert seen == expected
