"""Voice matching must preserve spoken values and avoid partial-word dispatch."""

import pytest

from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, VoiceCommand


@pytest.fixture
def registry() -> VoiceCommandRegistry:
    commands = VoiceCommandRegistry()
    commands.load_defaults()
    commands.register_command(
        VoiceCommand(
            id="literal-stop",
            user_id=17,
            name="Stop",
            phrases=["stop"],
            action_type=ActionType.CUSTOM,
            action_config={"action": "stop"},
            priority=100,
        )
    )
    return commands


@pytest.mark.parametrize("text", ["stopwatch", "STOP2", "stop_word", "stopé"])
def test_stop_requires_a_word_boundary(registry, text):
    assert not any(phrase.lower() == "stop" for _, phrase, _ in registry.find_matching_commands(text, 17))


@pytest.mark.parametrize("text,score", [("STOP", 1.0), ("Stop now", 0.6), ("stop!", 0.9)])
def test_stop_retains_delimited_prefix_score(registry, text, score):
    matches = registry.find_matching_commands(text, 17)
    assert next(s for cmd, _, s in matches if cmd.id == "literal-stop") == pytest.approx(score)


@pytest.mark.asyncio
async def test_repeated_slot_compares_with_first_capture_and_keeps_original_value(registry):
    registry.register_command(
        VoiceCommand(
            id="repeat",
            user_id=17,
            name="Repeat",
            phrases=["repeat {Item} then {Item}"],
            action_type=ActionType.CUSTOM,
            action_config={"action": "repeat"},
        )
    )
    parser = IntentParser(registry=registry, llm_enabled=False)
    assert (await parser.parse("Stop", 17)).matched_phrase == "stop"
    parsed = await parser.parse("Repeat  C++ Notes then c++ notes", 17)
    assert parsed.intent.command_id == "repeat"
    assert parsed.intent.confidence == 0.97
    assert parsed.intent.entities == {"Item": "C++ Notes"}
    assert (await parser.parse("Repeat A then B", 17)).intent.command_id != "repeat"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase,key,tool",
    [("Remember that", "content", "notes.create"), ("Tell Me About", "query", "media.search")],
)
async def test_pattern_capture_keeps_transcript_case_and_punctuation(phrase, key, tool):
    registry = VoiceCommandRegistry()
    registry.load_defaults()
    # Use a long utterance to fall below the keyword prefix threshold.
    value = "Ada Lovelace wrote Notes for an iOS app, ID aB_42!"
    parsed = await IntentParser(registry=registry, llm_enabled=False).parse(f"{phrase} {value}", 17)
    assert parsed.match_method == "pattern"
    assert parsed.intent.confidence == 0.8
    assert parsed.intent.entities == {key: value}
    assert parsed.intent.action_config == {"tool_name": tool, key: value}
