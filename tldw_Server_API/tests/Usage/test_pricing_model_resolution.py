"""Model selection is independent of provider and model insertion order."""

from itertools import permutations

import pytest

from tldw_Server_API.app.core.Usage import pricing_catalog as pricing

pytestmark = pytest.mark.unit

MINI = {"prompt": 0.00015, "completion": 0.0006, "cache_read": 0.00005}
BASE = {"prompt": 0.01, "completion": 0.02}


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> pricing.PricingCatalog:
    """Isolate both public lookup paths from the installed catalog."""
    isolated = pricing.PricingCatalog()
    isolated._catalog = {}
    monkeypatch.setattr(pricing, "_DEFAULT_CATALOG", isolated)
    return isolated


@pytest.mark.parametrize("keys", permutations(["gpt-4", "gpt-4o", "gpt-4o-mini"]))
def test_specific_alias_and_exact_price(catalog: pricing.PricingCatalog, keys: tuple[str, ...]) -> None:
    catalog._catalog["openai"] = {key: MINI if key == "gpt-4o-mini" else BASE for key in keys}
    alias = "west/GPT-4o-mini-deployment-a"
    assert catalog.get_rate_details("openai", alias) == (MINI, True)
    assert pricing.find_model_token_rates(alias) == (0.00015, 0.0006, True)
    assert pricing.find_model_token_rates(alias, exact_only=True) is None
    assert pricing.compute_token_cost(alias, 1000, 1000) == 0.00075
    assert catalog.get_rate_details("openai", "gpt-4o-mini") == (MINI, False)


@pytest.mark.parametrize("model", ["gpt", "gpt-40", "gpt-4.9", "notgpt-4", "default-v2", "default"])
def test_incompatible_models_use_only_their_own_provider_default(catalog: pricing.PricingCatalog, model: str) -> None:
    catalog._catalog["cloud"] = {"gpt-4": MINI, "default": BASE}
    assert catalog.get_rate_details("cloud", model) == (BASE, True)
    assert pricing.find_model_token_rates(model) is None
    assert pricing.compute_token_cost(model, 1000, 1000) == 0.04


@pytest.mark.parametrize("keys", permutations(["alpha", "bravo"]))
def test_independent_families_are_ambiguous(catalog: pricing.PricingCatalog, keys: tuple[str, ...]) -> None:
    catalog._catalog["cloud"] = {key: MINI if key == "alpha" else BASE for key in keys}
    assert catalog.get_rate_details("cloud", "alpha-bravo") == (pricing.UNKNOWN_BILLABLE_RATE, True)
    assert pricing.find_model_token_rates("alpha-bravo") is None


@pytest.mark.parametrize("providers", permutations(["one", "two"]))
def test_conflicting_provider_prices_require_provider(
    catalog: pricing.PricingCatalog, providers: tuple[str, ...]
) -> None:
    catalog._catalog = {key: {"alpha": MINI if key == "one" else BASE} for key in providers}
    assert pricing.find_model_token_rates("alpha", exact_only=True) is None
    assert pricing.find_model_token_rates("alpha-v2") is None
    assert catalog.get_rate_details("two", "alpha") == (BASE, False)


def test_explicit_override_before_alias_or_placeholder(catalog: pricing.PricingCatalog) -> None:
    catalog._catalog["anthropic"] = {
        "claude-sonnet-4.5": MINI,
        "claude-sonnet-4-5": BASE,
        "claude-sonnet-4-5-private": {"placeholder": True},
    }
    assert pricing.find_model_token_rates("claude-sonnet-4.5") == (0.00015, 0.0006, False)
    assert pricing.find_model_token_rates("claude-sonnet-4-5-private-v2") is None
    assert catalog.get_rate_details("anthropic", "claude-sonnet-4-5-private-v2") == (
        pricing.UNKNOWN_BILLABLE_RATE,
        True,
    )


def test_equivalent_provider_prices_ignore_descriptive_metadata(catalog: pricing.PricingCatalog) -> None:
    catalog._catalog = {"one": {"alpha": MINI}, "two": {"alpha": {**MINI, "note": "same rates"}}}
    assert pricing.find_model_token_rates("alpha", exact_only=True) == (0.00015, 0.0006, False)
    assert pricing.find_model_token_rates("alpha-production") == (0.00015, 0.0006, True)
