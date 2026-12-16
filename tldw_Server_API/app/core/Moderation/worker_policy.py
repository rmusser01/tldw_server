"""Build standalone worker policy snapshots without touching the API singleton."""

from __future__ import annotations

import json
import os
from collections import Counter
from configparser import Error as ConfigError
from copy import deepcopy
from dataclasses import dataclass

from .models import ModerationPolicy
from .moderation_service import _MODERATION_NONCRITICAL_EXCEPTIONS, ModerationService
from .policy_compiler import PolicyCompiler

_Signature = tuple[int, int, int, int] | None
_CONFIG_ERRORS = (*_MODERATION_NONCRITICAL_EXCEPTIONS, ConfigError)
_KINDS = {"blocklist", "user_overrides", "runtime_overrides", "config"}
_REASONS = {"invalid", "missing", "unreadable", "unstable", "internal", "legacy"}


class ReloadFailure(Exception):
    """A metadata-only reload error safe for incident reporting."""

    def __init__(self, kind: str, reason: str) -> None:
        self.kind = kind if type(kind) is str and kind in _KINDS else "config"
        self.reason = reason if type(reason) is str and reason in _REASONS else "internal"
        super().__init__(self.kind, self.reason)


@dataclass(frozen=True, repr=False)
class Snapshot:
    """One stable generation. Keep mutable compiler inputs private."""

    signatures: tuple[_Signature, ...]
    _policy: ModerationPolicy
    _surfaces: dict[str, bool]
    _overrides: dict[str, dict[str, object]]
    _runtime: dict[str, object]
    _rejects: Counter[str]
    evaluator: ModerationService

    @property
    def policy(self) -> ModerationPolicy:
        return deepcopy(self._policy)

    @property
    def rejects(self) -> Counter[str]:
        return self._rejects.copy()

    @property
    def overrides(self) -> dict[str, dict[str, object]]:
        return deepcopy(self._overrides)

    @property
    def runtime(self) -> dict[str, object]:
        return deepcopy(self._runtime)

    def get_effective_policy(self, user_id: str | None, *, surface: str | None) -> ModerationPolicy:
        """Resolve from this generation alone, including for post-only calls."""
        policy, override = ModerationService._select_policy(
            self.policy, self._surfaces, self._overrides, user_id, surface
        )
        if not override:
            return policy
        return PolicyCompiler().compile_user_policy(policy, override).policy


def _invalid_constant(_: str) -> None:
    """Reject non-JSON numbers accepted by the default decoder."""
    raise ValueError("invalid JSON constant")


def _read_document(path: str | None, kind: str) -> dict:
    """Read an optional JSON object, requiring supported category shapes."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        raise ReloadFailure(kind, "invalid") from None
    except OSError:
        raise ReloadFailure(kind, "unreadable") from None
    if not isinstance(data, dict):
        raise ReloadFailure(kind, "invalid")
    return data


def _validate_categories(settings: dict, kind: str) -> None:
    categories = settings.get("categories_enabled", [])
    if not isinstance(categories, str) and not (
        isinstance(categories, list) and all(isinstance(item, str) for item in categories)
    ):
        raise ReloadFailure(kind, "invalid")


def _user_overrides(service: ModerationService, data: dict) -> dict[str, dict[str, object]]:
    """Validate before sanitizing so an invalid edit cannot silently drop a rule."""
    result = {}
    for user, settings in data.items():
        invalid = ReloadFailure("user_overrides", "invalid")
        if not user.strip() or not isinstance(settings, dict):
            raise invalid
        _validate_categories(settings, "user_overrides")
        for key in ("enabled", "input_enabled", "output_enabled"):
            if key in settings and service._parse_bool_value(settings[key]) is None:
                raise invalid
        for key in ("input_action", "output_action", "redact_replacement"):
            if key in settings and not isinstance(settings[key], str):
                raise invalid
        rules = settings.get("rules", [])
        if not isinstance(rules, list):
            raise invalid
        for rule in rules:
            if not isinstance(rule, dict) or not all(isinstance(rule.get(k), str) for k in ("id", "pattern")):
                raise invalid
            # Historical files allowed bool-like values; API writes require actual booleans.
            if "is_regex" in rule:
                rule["is_regex"] = service._parse_bool_value(rule["is_regex"])
        if service._validate_override_actions(settings) or service._validate_override_rules_strict(settings):
            raise invalid
        result[user] = service._sanitize_user_override(settings)
    return result


class WorkerLoader:
    """Registration-local presence history, accessed serially by the coordinator."""

    def __init__(self) -> None:
        self._service: ModerationService | None = None
        self._observed: set[str] = set()

    def _probe(self, paths: dict[str, str | None]) -> tuple[_Signature, ...]:
        """Finish the whole probe even if an earlier file fails on cold start."""
        signatures: list[_Signature] = []
        failure = None
        for kind, path in paths.items():
            signature = None
            if path:
                try:
                    stat = os.stat(path)
                except FileNotFoundError:
                    if kind in self._observed:
                        failure = failure or ReloadFailure(kind, "missing")
                except OSError:
                    failure = failure or ReloadFailure(kind, "unreadable")
                else:
                    self._observed.add(kind)
                    signature = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            signatures.append(signature)
        if failure:
            raise failure
        return tuple(signatures)

    def load(self, previous: Snapshot | None, *, force: bool = False) -> Snapshot:
        """Build a complete candidate or reuse an unchanged successful snapshot."""
        if self._service is None:
            try:
                self._service = ModerationService.for_worker()
            except _CONFIG_ERRORS:
                raise ReloadFailure("config", "unreadable") from None
        service = self._service
        paths = {
            "blocklist": service._blocklist_path,
            "user_overrides": service._user_overrides_path,
            "runtime_overrides": service._runtime_overrides_path,
        }
        before = self._probe(paths)
        if not force and previous is not None and previous.signatures == before:
            return previous

        blocklist, users, runtime_path = (
            path if signature else None for path, signature in zip(paths.values(), before, strict=True)
        )
        try:
            lines = list(service._read_blocklist_lines_from_path(blocklist)) if blocklist else []
        except UnicodeError:
            raise ReloadFailure("blocklist", "invalid") from None
        except OSError:
            raise ReloadFailure("blocklist", "unreadable") from None
        overrides = _user_overrides(service, _read_document(users, "user_overrides"))
        raw = _read_document(runtime_path, "runtime_overrides")
        _validate_categories(raw, "runtime_overrides")
        runtime = service._parse_runtime_overrides(raw)
        if "pii_enabled" in raw and "pii_enabled" not in runtime:
            raise ReloadFailure("runtime_overrides", "invalid")

        config = service._worker_config
        pii = PolicyCompiler.resolve_runtime_pii(runtime, config.pii_enabled)
        result = service._compile_policy(config, lines, runtime, service._load_builtin_pii_rules() if pii else [])
        indices: set[int] = set()
        for issue in result.report.issues:
            if issue.source != "blocklist":
                continue
            if issue.index is None:
                raise ReloadFailure("blocklist", "invalid")
            indices.add(issue.index)
        rejects = Counter(lines[index] for index in indices)
        if previous is not None and not rejects <= previous.rejects:
            raise ReloadFailure("blocklist", "invalid")

        after = self._probe(paths)
        for kind, old, new in zip(paths, before, after, strict=True):
            if old != new:
                raise ReloadFailure(kind, "unstable")
        return Snapshot(before, result.policy, service._surface_enabled, overrides, runtime, rejects, service)
