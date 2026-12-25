"""Repository-backed settings helpers for chat macros."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Literal

from .models import MacroDefinition
from .output_profiles import DEFAULT_OUTPUT_PROFILE, SECTION_TITLE_CONTROLS, normalize_output_profile, profile_to_dict

RetentionSource = Literal["explicit", "macro", "user", "temporary"]


def default_settings() -> dict[str, Any]:
    """Return a fresh copy of the v1 chat macro settings defaults."""
    return {
        "disabled_builtins": [],
        "user_macro_enabled": {},
        "retain_scratch_branches": False,
        "output_profiles": {
            "default": profile_to_dict(DEFAULT_OUTPUT_PROFILE),
        },
    }


def resolve_retention_intent(
    normalized_args: dict[str, Any],
    supplied_args: frozenset[str],
    macro: MacroDefinition,
    user_preference: bool,
) -> tuple[bool, RetentionSource]:
    """Resolve branch retention once from explicit flag, macro default, user preference, or temporary."""
    if "keep_forks" in supplied_args:
        return bool(normalized_args["keep_forks"]), "explicit"
    arg = macro.args.get("keep_forks")
    if (arg is not None and arg.default is True) or macro.execution.retain_scratch_branches:
        return True, "macro"
    return (True, "user") if user_preference else (False, "temporary")


def normalize_settings(raw: Mapping[str, Any] | None, *, from_storage: bool = False) -> dict[str, Any]:
    """Normalize settings, repairing legacy profile values only on storage reads."""
    raw = raw or {}
    settings = deepcopy(dict(raw))
    settings.update(default_settings())

    disabled = raw.get("disabled_builtins", [])
    if isinstance(disabled, list):
        settings["disabled_builtins"] = sorted({str(name) for name in disabled})

    retain_scratch = raw.get("retain_scratch_branches")
    if isinstance(retain_scratch, bool):
        settings["retain_scratch_branches"] = retain_scratch

    user_enabled = raw.get("user_macro_enabled", {})
    if isinstance(user_enabled, Mapping):
        settings["user_macro_enabled"] = {
            str(name): enabled
            for name, enabled in user_enabled.items()
            if isinstance(enabled, bool)
        }

    raw_profiles = raw.get("output_profiles", {})
    if isinstance(raw_profiles, list):
        raw_profiles = {
            str(item.get("name")): item
            for item in raw_profiles
            if isinstance(item, Mapping) and item.get("name")
        }
    if isinstance(raw_profiles, Mapping):
        for name, profile in raw_profiles.items():
            if isinstance(profile, Mapping):
                if from_storage:
                    # Keep previously accepted empty sections and control-bearing
                    # headings readable so users can edit them after upgrading.
                    profile = dict(profile)
                    if profile.get("sections") == []:
                        profile.pop("sections")
                    titles = profile.get("section_titles")
                    if isinstance(titles, Mapping):
                        titles = {
                            section: SECTION_TITLE_CONTROLS.sub(" ", title) if isinstance(title, str) else title
                            for section, title in titles.items()
                        }
                        profile["section_titles"] = {
                            section: title
                            for section, title in titles.items()
                            if not (isinstance(title, str) and title and not title.strip())
                        }
                settings["output_profiles"][str(name)] = profile_to_dict(
                    normalize_output_profile(str(name), profile)
                )
    return settings
