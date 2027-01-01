from __future__ import annotations

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio.audio_streaming import (
    _hydrate_voice_chat_history,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.audio_stream_protocol import (
    AUDIO_CHAT_ENDPOINT,
    validate_audio_stream_config,
)

pytestmark = pytest.mark.unit


def test_hydrate_voice_chat_history_preserves_system_prompt_and_bounded_turns() -> None:
    cfg = {
        "protocol_version": 1,
        "conversation_id": "conv-voice-42",
        "system_prompt": "Be concise and technical.",
        "history": [
            {"role": "user", "content": "What is BM25?"},
            {"role": "assistant", "content": "A probabilistic lexical ranking function."},
            {"role": "invalid_role", "content": "Should be ignored"},
            {"role": "user", "content": "   "},
        ],
    }

    hydrated = _hydrate_voice_chat_history(
        cfg,
        llm_system_prompt=None,
        session_id="conv-voice-42",
    )

    assert hydrated[0] == {"role": "system", "content": "session:conv-voice-42"}
    assert hydrated[1] == {"role": "system", "content": "Be concise and technical."}
    assert hydrated[2:] == [
        {"role": "user", "content": "What is BM25?"},
        {"role": "assistant", "content": "A probabilistic lexical ranking function."},
    ]


def test_v1_audio_stream_config_validator_stays_backward_compatible_with_rich_chat_context() -> None:
    parsed = validate_audio_stream_config(
        {
            "type": "config",
            "protocol_version": 1,
            "mode": "voice_chat",
            "audio_format": "pcm16",
            "sample_rate": 16000,
            "channels": 1,
            "conversation_id": "conv-voice-42",
            "system_prompt": "Helpful research assistant",
            "history": [{"role": "user", "content": "Earlier message"}],
        },
        AUDIO_CHAT_ENDPOINT,
    )
    assert parsed.sample_rate == 16000
    assert parsed.mode == "voice_chat"
