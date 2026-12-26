"""
pricing_catalog.py

Centralized pricing lookups for LLM usage. Provides default per-1K token
rates and supports overrides via environment variable PRICING_OVERRIDES
(JSON) or a config file at tldw_Server_API/Config_Files/model_pricing.json.

Notes
- Rates are USD per 1000 tokens.
- Separate input (prompt) and output (completion) rates when available.
- Unknown models fall back to provider-level defaults and are marked
  as estimated by callers.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.anthropic_model_ids import canonical_anthropic_model_id
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name


def _lower_keys(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[str(k).lower()] = _lower_keys(v)
        else:
            out[str(k).lower()] = v
    return out


def _rate_value(rates: dict, *keys: str, default: float | None = None) -> float | None:
    for key in keys:
        if key in rates:
            try:
                return float(rates.get(key) or 0.0)
            except (TypeError, ValueError):
                return default
    return default


# Accepted spellings of the optional cache rates in an entry or a price tier.
_CACHE_RATE_ALIASES = {
    "cache_read": ("cache_read", "cache-read", "cached", "cached_input", "cache_read_input", "cached_input_tokens"),
    "cache_write": (
        "cache_write",
        "cache-write",
        "cache_creation",
        "cache_creation_input",
        "cache_write_input",
        "cache_write_input_tokens",
    ),
    "cache_write_1h": ("cache_write_1h", "cache-write-1h", "cache_write_1h_input_tokens"),
}


def _parse_rates(rates: dict) -> dict:
    """The prompt, completion and cache rates of one catalog entry or price tier."""
    entry = {
        "prompt": _rate_value(rates, "prompt", "in", "input", default=0.0) or 0.0,
        "completion": _rate_value(rates, "completion", "out", "output", default=0.0) or 0.0,
    }
    for name, aliases in _CACHE_RATE_ALIASES.items():
        value = _rate_value(rates, *aliases, default=None)
        if value is not None:
            entry[name] = value
    return entry


def _parse_long_prompt_tier(tier: dict) -> dict | None:
    """A long-prompt tier, or None when it would misprice.

    Without ``prompt`` or ``completion`` that side would cost $0 above the threshold, and without a positive
    ``above_tokens`` the tier would apply to every request.
    """
    try:
        above_tokens = int(tier.get("above_tokens", 0) or 0)
    except (TypeError, ValueError):
        return None
    if above_tokens <= 0 or not _has_rate(tier, "prompt", "in", "input") or not _has_rate(tier, "completion", "out", "output"):
        return None
    return {"above_tokens": above_tokens, **_parse_rates(tier)}


def _parse_service_tier(rates: dict) -> dict | None:
    """One service tier's rate set (``prompt``, ``completion``, cache rates, optional ``long_prompt``), or None.

    None when it would misprice: without ``prompt`` or ``completion`` that side would cost $0, and a malformed
    ``long_prompt`` would drop the tier's long-context price.
    """
    if not _has_rate(rates, "prompt", "in", "input") or not _has_rate(rates, "completion", "out", "output"):
        return None
    tier = _parse_rates(rates)
    long_prompt = rates.get("long_prompt")
    if long_prompt is not None:
        parsed = _parse_long_prompt_tier(long_prompt) if isinstance(long_prompt, dict) else None
        if parsed is None:
            return None
        tier["long_prompt"] = parsed
    return tier


def _has_rate(rates: dict, *keys: str) -> bool:
    """Whether the first of ``keys`` present holds a number; a null or unparseable rate counts as missing.

    Checks the raw value: ``_rate_value`` turns a null into 0.0, which would price that side at $0.
    """
    for key in keys:
        if key in rates:
            return rates[key] is not None and _rate_value(rates, key, default=None) is not None
    return False


UNKNOWN_BILLABLE_RATE = {"prompt": 0.01, "completion": 0.03}


def _unknown_billable_rate() -> dict[str, float]:
    """Return a fresh copy of the conservative unknown billable rate sentinel."""
    return dict(UNKNOWN_BILLABLE_RATE)


# Baseline defaults (USD per 1K tokens). These are indicative and can be
# refined over time. Kept conservative to avoid under-estimating.
DEFAULT_PRICING: dict[str, dict[str, dict[str, float]]] = {
    "openai": {
        # Legacy generalizations
        "gpt-4": {"prompt": 30e-3, "completion": 60e-3},
        "gpt-4-turbo": {"prompt": 10e-3, "completion": 30e-3},
        "gpt-3.5-turbo": {"prompt": 1e-3, "completion": 2e-3},
        # Newer families (approximate)
        "gpt-4o": {"prompt": 5e-3, "completion": 15e-3},
        "gpt-4o-mini": {"prompt": 1e-3, "completion": 2e-3},
        "gpt-4.1": {"prompt": 10e-3, "completion": 30e-3},
        "o3-mini": {"prompt": 1e-3, "completion": 2e-3},
        # Embeddings
        "text-embedding-3-small": {"prompt": 0.02e-3, "completion": 0.02e-3},
        "text-embedding-3-large": {"prompt": 0.13e-3, "completion": 0.13e-3},
        "text-embedding-ada-002": {"prompt": 0.1e-3, "completion": 0.1e-3},
    },
    "anthropic": {
        # Back-compat Claude 3 family
        "claude-3-opus": {"prompt": 15e-3, "completion": 75e-3},
        "claude-3-sonnet": {"prompt": 3e-3, "completion": 15e-3},
        "claude-3-haiku": {"prompt": 0.25e-3, "completion": 1.25e-3},
        "claude-2.1": {"prompt": 8e-3, "completion": 24e-3},
    },
    "groq": {
        "llama2-70b": {"prompt": 0.7e-3, "completion": 0.7e-3},
        "mixtral-8x7b": {"prompt": 0.6e-3, "completion": 0.6e-3},
        "llama3-70b": {"prompt": 0.8e-3, "completion": 0.8e-3},
        "llama3-8b": {"prompt": 0.1e-3, "completion": 0.1e-3},
    },
    "mistral": {
        "mistral-tiny": {"prompt": 0.25e-3, "completion": 0.25e-3},
        "mistral-small": {"prompt": 0.6e-3, "completion": 0.6e-3},
        "mistral-medium": {"prompt": 2.7e-3, "completion": 2.7e-3},
        "mistral-large": {"prompt": 8e-3, "completion": 8e-3},
    },
    "deepseek": {
        "deepseek-coder": {"prompt": 0.1e-3, "completion": 0.1e-3},
        "deepseek-chat": {"prompt": 0.2e-3, "completion": 0.2e-3},
    },
    # Additional providers (approximate defaults; override via config for accuracy)
    "google": {
        "gemini-3-pro-preview": {"prompt": 2e-3, "completion": 12e-3},
        "gemini-3-flash-preview": {"prompt": 0.5e-3, "completion": 3e-3},
        "gemini-3-pro-image-preview": {"prompt": 2e-3, "completion": 120e-3},

        "gemini-2.5-pro": {"prompt": 1.25e-3, "completion": 10e-3},
        "gemini-2.5-flash": {"prompt": 0.3e-3, "completion": 2.5e-3},
        "gemini-2.5-flash-lite": {"prompt": 0.1e-3, "completion": 0.4e-3},
        "gemini-2.5-flash-lite-preview-09-2025": {"prompt": 0.1e-3, "completion": 0.4e-3},
        "gemini-2.5-flash-native-audio-preview-12-2025": {"prompt": 3e-3, "completion": 12e-3},
        "gemini-2.5-flash-image": {"prompt": 0.3e-3, "completion": 30e-3},
        "gemini-2.5-flash-preview-tts": {"prompt": 0.5e-3, "completion": 10e-3},
        "gemini-2.5-pro-preview-tts": {"prompt": 1e-3, "completion": 20e-3},
        "gemini-2.5-computer-use-preview-10-2025": {"prompt": 1.25e-3, "completion": 10e-3},

        "gemini-2.0-flash": {"prompt": 0.1e-3, "completion": 0.4e-3},
        "gemini-2.0-flash-lite": {"prompt": 0.075e-3, "completion": 0.3e-3},

        "imagen-4.0-generate-001": {"prompt": 0.0, "completion": 0.0},
        "imagen-4.0-ultra-generate-001": {"prompt": 0.0, "completion": 0.0},
        "imagen-4.0-fast-generate-001": {"prompt": 0.0, "completion": 0.0},

        "veo-3.1-generate-preview": {"prompt": 0.0, "completion": 0.0},
        "veo-3.1-fast-generate-preview": {"prompt": 0.0, "completion": 0.0},
        "veo-3.0-generate-001": {"prompt": 0.0, "completion": 0.0},
        "veo-3.0-fast-generate-001": {"prompt": 0.0, "completion": 0.0},
        "veo-2.0-generate-001": {"prompt": 0.0, "completion": 0.0},

        "text-embedding-004": {"prompt": 0.05e-3, "completion": 0.05e-3},
        "gemini-embedding-001": {"prompt": 0.15e-3, "completion": 0.15e-3},
        "gemini-robotics-er-1.5-preview": {"prompt": 0.3e-3, "completion": 2.5e-3},
    },
    "cohere": {
        "command": {"prompt": 0.5e-3, "completion": 1.2e-3},
        "command-r": {"prompt": 1.5e-3, "completion": 3e-3},
        "embed-english-v3.0": {"prompt": 0.05e-3, "completion": 0.05e-3},
        "embed-multilingual-v3.0": {"prompt": 0.08e-3, "completion": 0.08e-3},
    },
    "qwen": {
        "qwen-max": {
            "prompt": 0.0,
            "completion": 0.0,
            "placeholder": True,
            "note": "Verify latest Model Studio pricing before billing use.",
        },
        "qwen-plus": {
            "prompt": 0.0,
            "completion": 0.0,
            "placeholder": True,
            "note": "Verify latest Model Studio pricing before billing use.",
        },
        "qwen-turbo": {
            "prompt": 0.0,
            "completion": 0.0,
            "placeholder": True,
            "note": "Verify latest Model Studio pricing before billing use.",
        },
        "qwen2.5-7b": {"prompt": 0.2e-3, "completion": 0.2e-3},
        "qwen2.5-72b": {"prompt": 0.5e-3, "completion": 0.5e-3},
    },
    # OpenRouter models are sourced from model_pricing.json overrides.
    "openrouter": {},
    "xai": {
        "grok-2": {"prompt": 3e-3, "completion": 6e-3},
    },
    "huggingface": {
        # Default to small sentinel for hosted models; often free/varied
        "default": {"prompt": 0.05e-3, "completion": 0.05e-3}
    },
    # Local providers cost nothing by default (LLM usage accounting spec §6). Change them in model_pricing.json.
    **{
        provider: {"default": {"prompt": 0.0, "completion": 0.0, "estimated": False}}
        for provider in ("llama.cpp", "kobold", "ooba", "tabbyapi", "vllm", "local-llm", "ollama", "aphrodite", "mlx")
    },
}


_MODEL_TOKEN_SEP = r"[-_/:@]"
_NON_DECIMAL_DOT = r"(?<!\d)\.|\.(?!\d)"


def _contains_model(alias: str, key: str) -> bool:
    """Match a whole catalog ID in a deployment name, keeping decimal versions intact."""
    return (
        key in alias
        and re.search(
            rf"(?:^|{_MODEL_TOKEN_SEP}|{_NON_DECIMAL_DOT}){re.escape(key)}(?=$|{_MODEL_TOKEN_SEP}|{_NON_DECIMAL_DOT})",
            alias,
        )
        is not None
    )


def _base_rates(entry: dict, *, partial: bool = False) -> tuple[float, float, bool] | None:
    """Compare only the prices and estimate flag a provider-independent lookup returns."""
    if entry.get("placeholder"):
        return None
    return float(entry["prompt"]), float(entry["completion"]), partial or bool(entry.get("estimated"))


def _family_rates(model: str, providers: Iterable[dict[str, dict]]) -> dict | None:
    """Select the most specific nested family, rejecting unrelated IDs and conflicting prices."""
    matches = [
        (key, rates)
        for models in providers
        for key, rates in models.items()
        if key and key != "default" and _contains_model(model, key)
    ]
    if not matches:
        return None
    family, rates = max(matches, key=lambda entry: len(entry[0]))
    for key, candidate in matches:
        if key == family:
            if candidate is not rates and _base_rates(candidate, partial=True) != _base_rates(rates, partial=True):
                return None
        elif not _contains_model(family, key):
            return None
    return rates


class PricingCatalog:
    """Pricing lookup with optional overrides."""

    def __init__(self) -> None:
        self._catalog = _lower_keys(DEFAULT_PRICING)
        self._load_overrides()

    def _load_overrides(self) -> None:
        # File overrides
        try:
            # Resolve to repo_root/tldw_Server_API/Config_Files/model_pricing.json
            # __file__ = .../tldw_Server_API/app/core/Usage/pricing_catalog.py
            # parents[3] = .../tldw_Server_API
            cfg_path = Path(__file__).resolve().parents[3] / "Config_Files" / "model_pricing.json"
            if cfg_path.exists():
                data = json.loads(cfg_path.read_text())
                self._merge_overrides(_lower_keys(data))
        except Exception:
            logger.warning("Failed to load pricing overrides file")

        # Env JSON overrides intentionally load last so deployment/test env
        # settings take precedence over checked-in placeholder catalog entries.
        raw = os.getenv("PRICING_OVERRIDES")
        if raw:
            try:
                data = json.loads(raw)
                self._merge_overrides(_lower_keys(data))
            except Exception:
                logger.warning("Failed to parse PRICING_OVERRIDES")

    def _merge_overrides(self, overrides: dict) -> None:
        for provider, models in overrides.items():
            if not isinstance(models, dict):
                continue
            base = self._catalog.setdefault(provider, {})
            for model, rates in models.items():
                if not isinstance(rates, dict):
                    continue
                placeholder = bool(rates.get("placeholder", False))
                estimated = bool(rates.get("estimated", False))
                note = rates.get("note")
                if placeholder:
                    entry = {"prompt": 0.0, "completion": 0.0, "placeholder": True}
                    if note is not None:
                        entry["note"] = str(note)
                    base[model] = entry
                    continue
                entry = _parse_rates(rates)
                if "placeholder" in rates:
                    entry["placeholder"] = bool(rates.get("placeholder"))
                if "estimated" in rates:
                    entry["estimated"] = estimated
                if note is not None:
                    entry["note"] = str(note)
                if rates.get("hidden"):
                    # Priced, but kept out of the model picker (limited-availability models).
                    entry["hidden"] = True
                tier = rates.get("long_prompt")
                if isinstance(tier, dict):
                    # A request whose whole prompt (cache tokens included) is above this many tokens pays the tier's rates.
                    parsed_tier = _parse_long_prompt_tier(tier)
                    if parsed_tier is None:
                        logger.warning(
                            "Ignoring the long_prompt tier of pricing entry {}/{}: it needs above_tokens > 0 and both "
                            "prompt and completion rates; the base rates apply",
                            provider,
                            model,
                        )
                    else:
                        entry["long_prompt"] = parsed_tier
                service_tiers = rates.get("service_tiers")
                if isinstance(service_tiers, dict):
                    # Keyed by the service_tier the provider reports (OpenAI: batch, flex, priority).
                    parsed_tiers = {}
                    for tier_name, tier_rates in service_tiers.items():
                        parsed = _parse_service_tier(tier_rates) if isinstance(tier_rates, dict) else None
                        if parsed is None:
                            logger.warning(
                                "Ignoring service tier {} of pricing entry {}/{}: it needs prompt and completion "
                                "rates and a valid long_prompt; the standard rates apply",
                                tier_name,
                                provider,
                                model,
                            )
                        else:
                            parsed_tiers[str(tier_name)] = parsed
                    if parsed_tiers:
                        entry["service_tiers"] = parsed_tiers
                base[model] = entry

    def get_rate_details(
        self, provider: str, model: str, *, prompt_tokens: int = 0, service_tier: str = ""
    ) -> tuple[dict[str, float], bool]:
        """
        Return pricing fields and estimated flag for provider/model.

        The returned mapping always contains ``prompt`` and ``completion``.
        Optional ``cache_read``, ``cache_write`` and ``cache_write_1h`` (the
        1-hour cache-write rate) are present only when supplied by defaults or
        overrides. ``prompt_tokens`` is the request's whole prompt (cache
        tokens included); above an entry's ``long_prompt.above_tokens`` the
        tier's rates apply. ``service_tier`` is the tier the provider reports;
        an entry's ``service_tiers`` rates for it apply, and a tier the entry
        has no rates for costs the standard rates.
        """
        prov = canonical_provider_name(provider or "")
        mdl = (model or "").lower()
        prov_map = self._catalog.get(prov, {})
        if prov == "anthropic" and mdl not in prov_map:
            # No current Anthropic API ID has a dot; the router and config defaults still say claude-sonnet-4.5.
            mdl = canonical_anthropic_model_id(mdl)

        if mdl != "default" and mdl in prov_map:
            return self._entry_rate_details(
                prov_map[mdl], estimated=False, prompt_tokens=prompt_tokens, service_tier=service_tier
            )

        family = _family_rates(mdl, (prov_map,))
        if family is not None:
            return self._entry_rate_details(
                family, estimated=True, prompt_tokens=prompt_tokens, service_tier=service_tier
            )

        if "default" in prov_map:
            # A provider-wide price (LLM usage accounting spec §6): local providers ship one at zero.
            return self._entry_rate_details(
                prov_map["default"], estimated=True, prompt_tokens=prompt_tokens, service_tier=service_tier
            )
        return _unknown_billable_rate(), True

    @staticmethod
    def _entry_rate_details(
        rates: dict, *, estimated: bool, prompt_tokens: int = 0, service_tier: str = ""
    ) -> tuple[dict[str, float], bool]:
        if isinstance(rates, dict) and rates.get("placeholder"):
            return _unknown_billable_rate(), True
        if not isinstance(rates, dict):
            return {"prompt": 0.0, "completion": 0.0}, True
        estimated = bool(rates.get("estimated", estimated))
        service = (rates.get("service_tiers") or {}).get(service_tier) if service_tier else None
        long_tier = rates.get("long_prompt")
        long_applies = isinstance(long_tier, dict) and prompt_tokens > int(long_tier.get("above_tokens", 0) or 0)
        if isinstance(service, dict) and (not long_applies or "long_prompt" in service):
            # The tier's own prices. A tier with no long-prompt price leaves a long prompt at the standard one.
            rates = service
        tier = rates.get("long_prompt")
        if isinstance(tier, dict) and prompt_tokens > int(tier.get("above_tokens", 0) or 0):
            rates = {**rates, **{k: v for k, v in tier.items() if k != "above_tokens"}}
        details = {
            "prompt": float(rates.get("prompt", 0.0) or 0.0),
            "completion": float(rates.get("completion", 0.0) or 0.0),
        }
        if "cache_read" in rates:
            details["cache_read"] = float(rates.get("cache_read", 0.0) or 0.0)
        if "cache_write" in rates:
            details["cache_write"] = float(rates.get("cache_write", 0.0) or 0.0)
        if "cache_write_1h" in rates:
            details["cache_write_1h"] = float(rates.get("cache_write_1h", 0.0) or 0.0)
        return details, estimated

    def get_rates(self, provider: str, model: str) -> tuple[float, float, bool]:
        """
        Return (prompt_per_1k, completion_per_1k, estimated) for provider/model.
        If exact model not found, try partial matches; otherwise fall back to a
        small sentinel rate (estimated=True). Takes no prompt length, so it
        prices a tiered model at its base tier.
        """
        rates, estimated = self.get_rate_details(provider, model)
        return rates["prompt"], rates["completion"], estimated


_DEFAULT_CATALOG = PricingCatalog()


def get_pricing_catalog() -> PricingCatalog:
    return _DEFAULT_CATALOG


def reset_pricing_catalog() -> PricingCatalog:
    """Reset and return the global pricing catalog instance.

    Useful when environment variables (e.g., PRICING_OVERRIDES) or the
    model pricing file change at runtime (tests, admin ops).
    """
    global _DEFAULT_CATALOG
    _DEFAULT_CATALOG = PricingCatalog()
    return _DEFAULT_CATALOG


def compute_token_cost(
    model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    provider: str | None = None,
) -> float | None:
    """Compute estimated cost in USD for the given token counts and model.

    Returns None if *model* is not provided. When *provider* is not given,
    all providers are searched for a matching model name. Rates are per 1K
    tokens as defined in the pricing catalog.
    """
    if not model:
        return None

    catalog = get_pricing_catalog()

    if provider:
        prompt_rate, completion_rate, _estimated = catalog.get_rates(provider, model)
    else:
        # Search all providers for the best match (prefer exact over partial)
        rates = find_model_token_rates(model)
        prompt_rate, completion_rate, _estimated = rates or (
            UNKNOWN_BILLABLE_RATE["prompt"], UNKNOWN_BILLABLE_RATE["completion"], True,
        )

    cost = (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1000.0
    return round(cost, 6)


def find_model_token_rates(model: str | None, *, exact_only: bool = False) -> tuple[float, float, bool] | None:
    """Find catalog rates per thousand tokens, returning None for an unpriced model."""
    if not model or model.lower() == "default":
        return None
    providers = get_pricing_catalog()._catalog.values()
    # Honor an explicit dotted override before trying the canonical Anthropic spelling.
    canonical = canonical_anthropic_model_id(model).lower()
    for name in dict.fromkeys((model.lower(), canonical)):
        exact = {_base_rates(models[name]) for models in providers if name in models}
        if exact:
            return exact.pop() if len(exact) == 1 else None

    if exact_only:
        return None
    family = _family_rates(canonical, providers)
    return _base_rates(family, partial=True) if family is not None else None


def list_provider_models(provider: str) -> list[str]:
    """Return the list of known models for a provider from the pricing catalog.

    Sources include defaults and overrides loaded from the environment and
    tldw_Server_API/Config_Files/model_pricing.json. This is useful for
    enumerating available commercial models even when not explicitly listed
    in config.txt.
    """
    try:
        prov = (provider or "").lower()
        cat = get_pricing_catalog()
        # Access the internal mapping via get_rates fallbacks would be inefficient;
        # use the loaded catalog directly.
        # _catalog structure: { provider: { model: {prompt, completion} } }
        models_map = getattr(cat, "_catalog", {}).get(prov, {})
        return sorted(
            [
                name
                for name, meta in models_map.items()
                # "default" is a provider-wide price, not a model (LLM usage accounting spec §6).
                # A hidden model is priced but not offered (its entry says "hidden": true).
                if name != "default"
                and not (isinstance(meta, dict) and (meta.get("placeholder") or meta.get("hidden")))
            ]
        )
    except Exception:
        return []
