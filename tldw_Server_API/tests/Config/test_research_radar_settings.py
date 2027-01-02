"""Research Radar's typed settings: on by default, extras by choice, and safe on bad input."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.config_sections import research_radar as settings

pytestmark = pytest.mark.unit

EXTRAS = {
    "RESEARCH_RADAR_CITATIONS_ENABLED": settings.citations_on,
    "RESEARCH_RADAR_RANKING_ENABLED": settings.ranking_on,
    "RESEARCH_RADAR_TRENDS_ENABLED": settings.trends_on,
    "RESEARCH_RADAR_FIRECRAWL_ENABLED": settings.firecrawl_search_on,
    "RESEARCH_RADAR_FIRECRAWL_PASSAGES_ENABLED": settings.firecrawl_passages_on,
}


@pytest.mark.parametrize(("value", "on"), [(None, True), ("1", True), ("0", False), ("off", False), ("", False)])
def test_radar_is_on_until_an_operator_turns_it_off(value, on):
    assert settings.radar_on({} if value is None else {"RESEARCH_RADAR_ENABLED": value}) is on


@pytest.mark.parametrize("name", EXTRAS)
def test_extras_need_an_explicit_yes(name):
    read = EXTRAS[name]
    assert [read(env) for env in ({}, {name: ""}, {name: "0"}, {name: "maybe"})] == [False] * 4
    assert all(read({name: value}) for value in ("true", "enabled", " on "))


def test_settings_follow_the_live_environment(monkeypatch):
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    assert not settings.radar_on()
    monkeypatch.delenv("RESEARCH_RADAR_ENABLED")
    assert settings.radar_on()


def test_keys_and_the_ranking_model_are_trimmed_and_blank_means_unset():
    env = {"RESEARCH_RADAR_CONTINUATION_KEY": " k ", "RESEARCH_RADAR_RANKING_MODEL": " m ", "OPENALEX_API_KEY": "o"}
    assert (settings.continuation_secret(env), settings.ranking_model(env), settings.openalex_api_key(env)) == (
        "k",
        "m",
        "o",
    )
    blank = dict.fromkeys(env, " ")
    assert not any(read(blank) for read in (settings.continuation_secret, settings.ranking_model))
    assert settings.openalex_api_key(blank) is None


def test_a_blank_firecrawl_key_is_a_choice_not_a_missing_value():
    """Blank keeps Radar from falling back to the web search key."""
    assert settings.firecrawl_api_key({}) is None
    assert settings.firecrawl_api_key({"FIRECRAWL_API_KEY": ""}) == ""


@pytest.mark.parametrize(
    ("value", "minutes"), [(None, 30), ("0", 0), ("45", 45), ("-5", 0), ("9999", 1320), ("soon", 30), ("", 30)]
)
def test_grace_is_bounded(value, minutes):
    """The bound stays below the 23 hours between two slots when clocks go forward."""
    assert settings.grace_minutes({} if value is None else {"RESEARCH_RADAR_GRACE_MINUTES": value}) == minutes


def test_card_settings_reject_unsafe_labels_and_disable_spend_on_a_bad_limit():
    assert settings.card_settings({}) == {"provider": "", "model": "", "cards_per_day": 20}
    env = {
        "RESEARCH_RADAR_CARD_PROVIDER": " OpenAI ",
        "RESEARCH_RADAR_CARD_MODEL": "gpt/x:1",
        "RESEARCH_RADAR_CARDS_PER_DAY": "500",
    }
    assert settings.card_settings(env) == {"provider": "openai", "model": "gpt/x:1", "cards_per_day": 100}
    assert settings.card_settings({"RESEARCH_RADAR_CARDS_PER_DAY": " 5 "})["cards_per_day"] == 5
    for limit in ("-1", "many", ""):
        assert settings.card_settings({"RESEARCH_RADAR_CARDS_PER_DAY": limit})["cards_per_day"] == 0
    assert settings.card_settings({"RESEARCH_RADAR_CARD_MODEL": "http://host/x"})["model"] == ""
