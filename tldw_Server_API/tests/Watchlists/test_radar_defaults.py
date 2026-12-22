"""Research Radar is on by default, while anything paid or external stays opt-in."""

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ import crypto_utils
from tldw_Server_API.app.core.Watchlists import academic_monitor, radar_confirmation

pytestmark = pytest.mark.unit

KEY = "RESEARCH_RADAR_CONTINUATION_KEY"


@pytest.fixture(autouse=True)
def _fresh_install(monkeypatch):
    """Start from a server with an auth secret and no Radar settings at all."""
    import os

    for name in [name for name in os.environ if name.startswith("RESEARCH_RADAR_")]:
        monkeypatch.delenv(name)
    _secret(monkeypatch, "first-server-secret")


def _secret(monkeypatch, value):
    settings = SimpleNamespace(AUTH_MODE="single_user", SINGLE_USER_API_KEY=value)
    monkeypatch.setattr(crypto_utils, "get_settings", lambda: settings)


def test_radar_is_on_without_any_radar_settings():
    assert academic_monitor.enabled()


@pytest.mark.parametrize("value", ["0", "false", "off", "no", ""])
def test_an_operator_can_turn_radar_off(monkeypatch, value):
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", value)
    assert not academic_monitor.enabled()


def test_background_workers_follow_the_default_and_the_switch(monkeypatch):
    from tldw_Server_API.app.services.research_radar_health import provide_radar_health_specs

    context = SimpleNamespace(test_mode=False)
    (health,) = provide_radar_health_specs(context)
    assert health.enabled(context)
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    assert not health.enabled(context)


def test_paid_and_external_extras_stay_off(monkeypatch):
    from tldw_Server_API.app.core.Third_Party import firecrawl_research
    from tldw_Server_API.app.core.Watchlists import academic_ranking, academic_trends
    from tldw_Server_API.app.services.research_radar_cards import provide_radar_card_specs

    monkeypatch.setenv("FIRECRAWL_API_KEY", "synthetic")
    context = SimpleNamespace(test_mode=False)
    (cards,) = provide_radar_card_specs(context)
    assert not cards.enabled(context)
    assert not academic_monitor.citations_enabled()
    assert not academic_trends.enabled()
    assert not academic_ranking.enabled()
    assert not firecrawl_research.enabled()
    assert not firecrawl_research.inspection_enabled()


def test_processes_sharing_an_auth_secret_accept_each_others_proofs(monkeypatch):
    ids = ["A123"]
    token = radar_confirmation.generate("7", {"text": "oats"}, ids)
    crypto_utils.reset_hmac_key_cache()
    radar_confirmation.verify("7", {"text": "oats"}, ids, token)
    _secret(monkeypatch, "another-server-secret")
    with pytest.raises(ValueError, match="confirm_exact_identities"):
        radar_confirmation.verify("7", {"text": "oats"}, ids, token)


def test_the_derived_key_is_not_the_shared_auth_key():
    import base64

    assert radar_confirmation.continuation_key() != base64.urlsafe_b64encode(crypto_utils.derive_hmac_key())


def test_a_dedicated_key_wins_and_a_broken_one_disables_radar(monkeypatch):
    dedicated = Fernet.generate_key()
    monkeypatch.setenv(KEY, dedicated.decode())
    assert radar_confirmation.continuation_key() == dedicated
    monkeypatch.setenv(KEY, "not-a-key")
    assert not academic_monitor.enabled()


def test_radar_stays_off_when_the_server_has_no_secret(monkeypatch):
    def missing(settings=None):
        raise ValueError("no configured secret")

    monkeypatch.setattr(crypto_utils, "derive_hmac_key", missing)
    assert not academic_monitor.enabled()
