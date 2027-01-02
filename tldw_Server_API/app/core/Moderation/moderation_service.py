"""
moderation_service.py
Description: Centralized, configurable moderation/guardrails for chat content

Features:
- Global moderation settings (from config.txt [Moderation])
- Optional per-user overrides via a JSON mapping file
- Simple, local rule-based checks using blocklist (literals or regex)
- Redaction or blocking actions for inputs and outputs

Notes:
- No network calls; designed to function offline by default
- Streaming supports redaction and, if a block is triggered mid-stream, an SSE error is emitted followed by a [DONE] sentinel for graceful termination.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain
from typing import Literal, overload

from loguru import logger

from tldw_Server_API.app.core.config import load_and_log_configs, load_comprehensive_config
from tldw_Server_API.app.core.config_sections.moderation import parse_surface_enabled
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Moderation.execution_models import (
    BaseOperation,
    ExecutionBounds,
    ExecutionScope,
    FailureMetadata,
    Operation,
    OutputBudget,
    execution_scope,
)
from tldw_Server_API.app.core.Moderation.execution_protocol import snapshot_redaction_batch_request, snapshot_request
from tldw_Server_API.app.core.Moderation.models import (
    ModerationEvaluationResult,
    ModerationPolicy,
    PatternRule,
)
from tldw_Server_API.app.core.Moderation.policy_compiler import (
    PolicyCompilationInput,
    PolicyCompilationReport,
    PolicyCompilationResult,
    PolicyCompiler,
    ResolvedModerationConfig,
)
from tldw_Server_API.app.core.Moderation.policy_evaluator import (
    EvaluationLimits,
    PolicyEvaluator,
)
from tldw_Server_API.app.core.Moderation.surfaces import KNOWN_SURFACES
from tldw_Server_API.app.core.testing import is_truthy

_MODERATION_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,
    re.error,
)

_WARNED_UNKNOWN_SURFACES: set[str] = set()


_FileStamp = tuple[int, int, int, int]
_RLOCK_TYPE = type(threading.RLock())


def _policy_file_lock(path: str) -> FileLock:
    """Use a stable sibling inode, since publishing replaces the policy file."""
    return FileLock(f"{path}.lock", timeout=10)


def _file_stamp(path: str | None) -> _FileStamp | None:
    """Identify atomic replacements, including equal-sized edits in one clock tick."""
    if not path:
        return None
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


@dataclass(frozen=True)
class _ResolvedModerationServiceState:
    compiler_config: ResolvedModerationConfig
    blocklist_path: str | None
    user_overrides_path: str | None
    runtime_overrides_path: str | None


def copy_overlay_rules(rules: Iterable[PatternRule]) -> list[PatternRule]:
    """Detach category sets while preserving regexes and legacy untagged rule identity."""
    return [
        replace(rule, categories=rule.categories.copy())
        if isinstance(rule, PatternRule) and rule.categories is not None
        else rule
        for rule in rules
    ]


class _UserPolicy(ModerationPolicy):
    """Per-request view of a private template and a replace-only global rule list."""

    _global_rules: list[PatternRule]
    _user_rules: list[PatternRule]
    _materialized_rules: list[PatternRule] | None

    @classmethod
    def from_template(cls, template: ModerationPolicy, base: ModerationPolicy) -> _UserPolicy:
        """Defer building the mutable list until a caller needs the rules."""
        policy = cls(**vars(template))
        if template.categories_enabled is not None:
            policy.categories_enabled = template.categories_enabled.copy()
        policy._global_rules = base.block_patterns
        policy._user_rules = template.block_patterns
        policy._materialized_rules = None
        return policy

    @property
    def block_patterns(self) -> list[PatternRule]:
        """Materialize mutable rules only for callers that need them."""
        if self._materialized_rules is None:
            self._materialized_rules = copy_overlay_rules(chain(self._global_rules, self._user_rules))
        return self._materialized_rules

    @block_patterns.setter
    def block_patterns(self, rules: list[PatternRule]) -> None:
        """Keep the inherited policy field writable without mutating either source."""
        self._materialized_rules = rules


class ModerationService:
    """Loads moderation configuration and evaluates content against policies."""
    _UNCATEGORIZED_CATEGORY = PolicyEvaluator._UNCATEGORIZED_CATEGORY
    _ALLOWED_REGEX_FLAGS = set(PolicyCompiler._ALLOWED_REGEX_FLAGS)
    _ALLOWED_ACTIONS = set(PolicyCompiler._ALLOWED_ACTIONS)
    # Replaced (never mutated) on each policy load; the class default serves instances built without __init__.
    _surface_enabled: dict[str, bool] = {}
    _blocklist_stamp: _FileStamp | None = None
    _users_stamp: _FileStamp | None = None
    _users_source: str | None = None

    @classmethod
    def for_worker(cls) -> ModerationService:
        """Resolve baseline settings and evaluation limits without loading policy files."""
        return cls(_worker_only=True)

    def __init__(self, *, _worker_only: bool = False) -> None:
        self._config = load_and_log_configs() or {}
        self._lock = threading.RLock()
        self._user_overrides_write_lock = threading.RLock()
        self._blocklist_write_lock = threading.RLock()
        self._policy_evaluator = PolicyEvaluator()
        self._policy_compiler = PolicyCompiler()
        def _read_int_env(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None:
                return default
            try:
                return int(raw)
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                return default
        # Safety/performance limits (overridable via config or env)
        # NOTE: _max_scan_chars is used as the scan chunk size; the full text is scanned in chunks.
        self._max_scan_chars = _read_int_env("MODERATION_MAX_SCAN_CHARS", 200000)
        self._max_replacements_per_pattern = _read_int_env("MODERATION_MAX_REPLACEMENTS_PER_PATTERN", 1000)
        # Window extension to detect matches spanning chunk boundaries
        self._match_window_chars = _read_int_env("MODERATION_MATCH_WINDOW_CHARS", 4096)
        # Max text length for the full-text regex fallback (ReDoS guardrail)
        self._max_fallback_scan_chars = _read_int_env("MODERATION_MAX_FALLBACK_SCAN_CHARS", 800000)
        # Optional debounce for blocklist writes (ms); default disabled
        self._write_debounce_ms = _read_int_env("MODERATION_BLOCKLIST_WRITE_DEBOUNCE_MS", 0)
        self._last_blocklist_write: float = 0.0
        self._runtime_override: dict[str, object] = {}
        self._runtime_overrides_path: str | None = None
        self._pii_enabled: bool = False
        if _worker_only:
            self._worker_config = self._configure_policy(strict_config=True)
            return
        self._global_policy = self._load_global_policy()
        # Load runtime overrides file (if any) and re-apply policy
        try:
            self._load_runtime_overrides_file()
            self._global_policy = self._load_global_policy()
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            pass
        self._user_overrides: dict[str, dict[str, object]] = self._load_user_overrides()

    def _evaluation_limits(self) -> EvaluationLimits:
        with self._lock:
            return EvaluationLimits(
                max_scan_chars=self._max_scan_chars,
                match_window_chars=self._match_window_chars,
                max_fallback_scan_chars=self._max_fallback_scan_chars,
                max_replacements_per_pattern=self._max_replacements_per_pattern,
            )

    @staticmethod
    def _known_surface(surface: str) -> bool:
        """True for a registered surface id; an unknown id warns once per process and is ignored."""
        if surface in KNOWN_SURFACES:
            return True
        if surface not in _WARNED_UNKNOWN_SURFACES:
            _WARNED_UNKNOWN_SURFACES.add(surface)
            logger.warning("Ignoring unknown moderation surface key 'surface.{}' in [Moderation]", surface)
        return False

    def _load_global_policy(self) -> ModerationPolicy:
        config = self._configure_policy()
        # Stamp before reading so a concurrent replacement triggers a later refresh.
        stamp = _file_stamp(self._blocklist_path)
        policy = self._compile_global_policy_from_resolved_config(config)
        self._blocklist_stamp = stamp
        return policy

    def _configure_policy(self, *, strict_config: bool = False) -> ResolvedModerationConfig:
        """Resolve paths, surface flags and limits independently of persisted overrides."""
        mod_cfg = self._load_moderation_config_section(strict=strict_config)
        resolved = self._resolve_moderation_config(mod_cfg)
        try:
            raw_surfaces = parse_surface_enabled(mod_cfg)
            self._surface_enabled = {k: v for k, v in raw_surfaces.items() if self._known_surface(k)}
        except ValueError as exc:
            logger.warning("Ignoring [Moderation] surface keys: {}", exc)
            self._surface_enabled = {}
        self._user_overrides_path = resolved.user_overrides_path
        self._blocklist_path = resolved.blocklist_path
        self._runtime_overrides_path = resolved.runtime_overrides_path
        return resolved.compiler_config

    def _load_moderation_config_section(self, *, strict: bool = False) -> dict[str, object]:
        mod_cfg = (self._config.get("moderation") or {}) if isinstance(self._config, dict) else {}
        if mod_cfg:
            return dict(mod_cfg)
        try:
            parser = load_comprehensive_config()
            if parser and parser.has_section("Moderation"):
                return dict(parser.items("Moderation"))
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            if strict:
                raise
        return {}

    def _resolve_moderation_config(self, mod_cfg: dict[str, object]) -> _ResolvedModerationServiceState:
        def _b(key: str, default: bool) -> bool:
            val = str(mod_cfg.get(key, default)).strip().lower()
            return is_truthy(val)

        def _anchor(path_value: str) -> str:
            try:
                from pathlib import Path as _Path
                path = _Path(str(path_value))
                if path.is_absolute():
                    return str(path)
                from tldw_Server_API.app.core.Utils.Utils import get_project_root
                return str((_Path(get_project_root()) / path).resolve())
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                return str(path_value)

        blocklist_path = (
            mod_cfg.get("blocklist_file")
            or os.getenv("MODERATION_BLOCKLIST_FILE")
            or "tldw_Server_API/Config_Files/moderation_blocklist.txt"
        )
        user_overrides_path = (
            mod_cfg.get("user_overrides_file")
            or os.getenv("MODERATION_USER_OVERRIDES_FILE")
            or "tldw_Server_API/Config_Files/moderation_user_overrides.json"
        )
        runtime_overrides_path = (
            mod_cfg.get("runtime_overrides_file")
            or os.getenv("MODERATION_RUNTIME_OVERRIDES_FILE")
            or "tldw_Server_API/Config_Files/moderation_runtime_overrides.json"
        )

        with contextlib.suppress(_MODERATION_NONCRITICAL_EXCEPTIONS):
            self._max_scan_chars = int(mod_cfg.get("max_scan_chars", self._max_scan_chars))
        with contextlib.suppress(_MODERATION_NONCRITICAL_EXCEPTIONS):
            self._max_replacements_per_pattern = int(
                mod_cfg.get("max_replacements_per_pattern", self._max_replacements_per_pattern)
            )
        with contextlib.suppress(_MODERATION_NONCRITICAL_EXCEPTIONS):
            self._match_window_chars = int(mod_cfg.get("match_window_chars", self._match_window_chars))
        with contextlib.suppress(_MODERATION_NONCRITICAL_EXCEPTIONS):
            if "blocklist_write_debounce_ms" in mod_cfg:
                self._write_debounce_ms = int(mod_cfg.get("blocklist_write_debounce_ms", self._write_debounce_ms) or 0)

        cats_val = mod_cfg.get("categories_enabled") if "categories_enabled" in mod_cfg else None
        if cats_val is None:
            cats_val = os.getenv("MODERATION_CATEGORIES_ENABLED", "")
        categories_enabled: set[str] = set()
        if isinstance(cats_val, (list, set, tuple)):
            categories_enabled = {str(c).strip().lower() for c in cats_val if str(c).strip()}
        elif isinstance(cats_val, str) and cats_val.strip():
            categories_enabled = {c.strip().lower() for c in cats_val.split(",") if c.strip()}
        elif cats_val:
            logger.warning("Invalid moderation categories_enabled type")

        pii_enabled = is_truthy(
            str(mod_cfg.get("pii_enabled", os.getenv("MODERATION_PII_ENABLED", "false"))).strip().lower()
        )

        compiler_config = ResolvedModerationConfig(
            enabled=_b("enabled", False),
            input_enabled=_b("input_enabled", True),
            output_enabled=_b("output_enabled", True),
            input_action=str(mod_cfg.get("input_action", "block")).lower(),
            output_action=str(mod_cfg.get("output_action", "redact")).lower(),
            redact_replacement=str(mod_cfg.get("redact_replacement", "[REDACTED]")),
            per_user_overrides=_b("per_user_overrides", True),
            categories_enabled=categories_enabled or None,
            pii_enabled=bool(pii_enabled),
        )
        return _ResolvedModerationServiceState(
            compiler_config=compiler_config,
            blocklist_path=_anchor(str(blocklist_path)) if blocklist_path else None,
            user_overrides_path=_anchor(str(user_overrides_path)) if user_overrides_path else None,
            runtime_overrides_path=_anchor(str(runtime_overrides_path)) if runtime_overrides_path else None,
        )

    @staticmethod
    def _read_blocklist_lines_from_path(path: str) -> Iterator[str]:
        """Yield blocklist file lines without trailing newlines."""

        with open(path, encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\r\n")

    def _read_blocklist_lines_for_compile(self, path: str | None) -> Iterator[str]:
        """Yield blocklist lines for compilation with contextual logging."""

        if not path:
            return
        if not os.path.exists(path):
            logger.warning("Moderation blocklist file not found for path={}", path)
            return
        try:
            yield from self._read_blocklist_lines_from_path(path)
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            logger.exception("Failed to load moderation blocklist from path={}", path)

    def _compile_global_policy_from_resolved_config(self, config: ResolvedModerationConfig) -> ModerationPolicy:
        effective_pii_enabled = self._policy_compiler.resolve_runtime_pii(
            self._runtime_override,
            config.pii_enabled,
        )
        self._pii_enabled = bool(effective_pii_enabled)
        pii_rules = self._load_builtin_pii_rules() if effective_pii_enabled else []
        lines = self._read_blocklist_lines_for_compile(getattr(self, "_blocklist_path", None))
        result = self._compile_policy(config, lines, self._runtime_override, pii_rules)
        self._log_compilation_report(result.report)
        return result.policy

    def _compile_policy(
        self,
        config: ResolvedModerationConfig,
        lines: Iterable[str],
        runtime: dict[str, object],
        pii_rules: list[PatternRule],
    ) -> PolicyCompilationResult:
        """Compile explicit inputs without publishing policy or logging issues."""
        return self._policy_compiler.compile_global(
            PolicyCompilationInput(
                config=config,
                runtime_override=runtime,
                blocklist_lines=lines,
                pii_rules=pii_rules,
            )
        )

    @staticmethod
    def _log_compilation_report(report: PolicyCompilationReport) -> None:
        for issue in report.issues:
            if issue.source == "user_rule" and issue.reason == "invalid_is_regex":
                logger.warning("Skipped per-user rule with invalid is_regex")
            elif issue.source == "user_rule" and issue.reason == "dangerous_regex":
                logger.warning("Skipped dangerous per-user regex rule")
            elif issue.source == "user_rule" and issue.reason == "invalid_regex":
                logger.warning("Skipped invalid per-user regex rule")
            elif issue.reason == "invalid_action":
                logger.warning("Invalid moderation action in blocklist; skipping line")
            elif issue.reason == "dangerous_regex":
                logger.warning("Skipped dangerous regex in blocklist")
            elif issue.reason == "invalid_regex":
                logger.warning("Invalid blocklist pattern; skipping line")

    def _parse_rule_line(self, s: str) -> tuple[str | None, str | None, str | None, set[str] | None]:
        return self._policy_compiler.parse_rule_line(s)

    @classmethod
    def _parse_regex_expr(cls, expr: str) -> tuple[str, str] | None:
        return PolicyCompiler.parse_regex_expr(expr)

    def _load_block_patterns(self, path: str | None) -> list[PatternRule]:
        report = PolicyCompilationReport()
        lines = self._read_blocklist_lines_for_compile(path)
        rules = self._policy_compiler.compile_blocklist_lines(lines, report)
        self._log_compilation_report(report)
        return rules

    def _build_block_patterns(self, path: str | None) -> list[PatternRule]:
        """Load blocklist patterns and optionally append built-in PII rules."""
        patterns = self._load_block_patterns(path)
        if self._pii_enabled:
            try:
                pii_rules = self._load_builtin_pii_rules()
                if pii_rules:
                    patterns.extend(pii_rules)
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                logger.warning("Failed to load builtin PII rules")
        return patterns

    def _load_builtin_pii_rules(self) -> list[PatternRule]:
        """Create PatternRule list for common PII if available and enabled."""
        rules: list[PatternRule] = []
        try:
            from tldw_Server_API.app.core.Audit.unified_audit_service import PIIDetector
            for name, compiled in getattr(PIIDetector, 'PII_PATTERNS', {}).items():
                try:
                    # Ensure it's a compiled regex
                    if isinstance(compiled, re.Pattern):
                        rules.append(PatternRule(regex=compiled, action='redact', replacement='[PII]', categories={'pii', name}))
                except _MODERATION_NONCRITICAL_EXCEPTIONS:
                    continue
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            # Fallback minimal PII patterns
            try:
                basic = {
                    'pii_email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', re.IGNORECASE),
                    'pii_phone': re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'),
                }
                for name, pat in basic.items():
                    rules.append(PatternRule(regex=pat, action='redact', replacement='[PII]', categories={'pii', name}))
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                return []
        return rules

    def _is_regex_dangerous(self, expr: str) -> bool:
        return self._policy_compiler.is_regex_dangerous(expr)

    def _read_user_overrides(self, path: str, *, for_edit: bool = False) -> dict[str, dict[str, object]]:
        """Read the committed mapping. A failed read must never become an empty merge base."""
        try:
            with open(path, encoding="utf-8") as source:
                data = json.load(source)
        except FileNotFoundError:
            logger.info("Moderation user overrides file not found (optional)")
            return {}
        if not isinstance(data, dict):
            raise ValueError("Invalid moderation user overrides")
        # Keep serving valid entries from legacy files, but never silently remove
        # malformed siblings when persisting an unrelated user's edit.
        if for_edit and any(not isinstance(value, dict) for value in data.values()):
            raise ValueError("Invalid moderation user override entry")
        return {key: self._sanitize_user_override(value) for key, value in data.items() if isinstance(value, dict)}

    def _load_user_overrides(self) -> dict[str, dict[str, object]]:
        """Load a snapshot and keep the last good one if a replacement is unreadable."""
        path = getattr(self, "_user_overrides_path", None)
        if not path:
            return {}
        stamp = _file_stamp(path)
        try:
            overrides = self._read_user_overrides(path)
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            logger.error("Failed to load user overrides")
            return self._user_overrides if self._users_source == path else {}
        self._users_source = path
        self._users_stamp = stamp
        return overrides

    def _refresh_user_overrides(self) -> None:
        """Pick up other workers' committed changes without rereading unchanged JSON."""
        path = getattr(self, "_user_overrides_path", None)
        if path and _file_stamp(path) != self._users_stamp:
            with self._lock:
                self._user_overrides = self._load_user_overrides()
                self._user_policies.clear()

    def _refresh_blocklist(self) -> None:
        """Recompile replaced files without modifying policies held by in-flight evaluations."""
        path = getattr(self, "_blocklist_path", None)
        if not path or _file_stamp(path) == self._blocklist_stamp:
            return
        with self._lock:
            path = self._blocklist_path
            stamp = _file_stamp(path)
            if not path or stamp == self._blocklist_stamp:
                return
            try:
                policy = self._with_blocklist(self._read_blocklist(path))
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                logger.error("Failed to refresh moderation blocklist")
                return
            self._global_policy = policy
            self._user_policies.clear()
            self._blocklist_stamp = stamp

    def reload(self) -> None:
        """Reload global config and overrides from disk."""
        with self._lock:
            self._user_policies.clear()
            self._config = load_and_log_configs() or {}
            self._global_policy = self._load_global_policy()
            # Load runtime overrides from file and re-apply
            try:
                self._load_runtime_overrides_file()
                self._global_policy = self._load_global_policy()
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                pass
            self._user_overrides = self._load_user_overrides()

    # --------------- Settings helpers (runtime) ---------------
    def get_settings(self) -> dict[str, object]:
        self._refresh_blocklist()
        pol = self._global_policy
        pii_effective = False
        try:
            for rule in (pol.block_patterns or []):
                if not isinstance(rule, PatternRule):
                    continue
                if not rule.categories or "pii" not in rule.categories:
                    continue
                if pol.categories_enabled:
                    if rule.categories & pol.categories_enabled:
                        pii_effective = True
                        break
                else:
                    pii_effective = True
                    break
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            pii_effective = False
        cats_override: list[str] | None = None
        if "categories_enabled" in self._runtime_override:
            cats_val = self._runtime_override.get("categories_enabled") or []
            if isinstance(cats_val, (set, list, tuple)):
                cats_override = sorted([str(c) for c in cats_val])
            else:
                cats_override = [str(cats_val)]
        return {
            "pii_enabled": bool(self._runtime_override.get("pii_enabled", None)) if ("pii_enabled" in self._runtime_override) else None,
            "categories_enabled": cats_override,
            "effective": {
                "pii_enabled": pii_effective,
                "categories_enabled": sorted(pol.categories_enabled) if pol.categories_enabled else [],
            }
        }

    def update_settings(
        self,
        pii_enabled: bool | None = None,
        categories_enabled: list[str] | None = None,
        persist: bool = False,
        clear_pii: bool = False,
        clear_categories: bool = False,
    ) -> dict[str, object]:
        with self._lock:
            next_override = dict(self._runtime_override)
            if clear_pii:
                next_override.pop("pii_enabled", None)
            elif pii_enabled is not None:
                next_override["pii_enabled"] = bool(pii_enabled)
            if clear_categories:
                next_override.pop("categories_enabled", None)
            elif categories_enabled is not None:
                cats = [str(c).strip().lower() for c in categories_enabled if str(c).strip()]
                next_override["categories_enabled"] = set(cats)
            if persist:
                try:
                    self._persist_runtime_overrides(next_override)
                except _MODERATION_NONCRITICAL_EXCEPTIONS:
                    logger.warning("Failed to persist moderation overrides (continuing in-memory)")
            self._runtime_override = next_override
            # Recompute policy with overrides
            self._global_policy = self._load_global_policy()
            self._user_policies.clear()
            return self.get_settings()

    def _load_runtime_overrides_file(self) -> None:
        path = self._runtime_overrides_path
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._runtime_override = self._parse_runtime_overrides(data)
                if data.get("pii_enabled") is not None and "pii_enabled" not in self._runtime_override:
                    logger.warning("Invalid pii_enabled override value")
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            logger.warning("Failed to load runtime overrides file")

    @staticmethod
    def _parse_runtime_overrides(data: dict[str, object]) -> dict[str, object]:
        """Normalize supported settings, omitting unrecognized or unparsable values."""
        runtime: dict[str, object] = {}
        pii = PolicyCompiler.parse_bool_value(data.get("pii_enabled"))
        if pii is not None:
            runtime["pii_enabled"] = pii
        categories = PolicyCompiler.parse_categories_override(data.get("categories_enabled"))
        if categories is not None:
            runtime["categories_enabled"] = categories
        return runtime

    @staticmethod
    def _write_json_atomic(path: str, payload: object) -> None:
        """Atomically write JSON payload to ``path`` using a temporary file."""
        dirpath = os.path.dirname(os.path.abspath(path))
        if not dirpath:
            dirpath = "."
        os.makedirs(dirpath, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                dir=dirpath,
                prefix=".moderation.",
                suffix=".tmp",
            ) as tmp:
                tmp_path = tmp.name
                json.dump(payload, tmp, indent=2, ensure_ascii=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                with contextlib.suppress(_MODERATION_NONCRITICAL_EXCEPTIONS):
                    os.unlink(tmp_path)

    def _runtime_overrides_payload(self, overrides: dict[str, object]) -> dict[str, object]:
        payload: dict[str, object] = {}
        if "pii_enabled" in overrides:
            payload["pii_enabled"] = bool(overrides.get("pii_enabled"))
        if "categories_enabled" in overrides:
            cats = overrides.get("categories_enabled")
            if isinstance(cats, set):
                payload["categories_enabled"] = sorted(cats)
            elif isinstance(cats, (list, tuple)):
                payload["categories_enabled"] = list(cats)
        return payload

    def _persist_runtime_overrides(self, overrides: dict[str, object]) -> bool:
        path = self._runtime_overrides_path
        if not path:
            return False
        self._write_json_atomic(path, self._runtime_overrides_payload(overrides))
        return True

    def _persist_user_overrides(
        self,
        overrides: dict[str, dict[str, object]],
        path: str | None = None,
    ) -> bool:
        target = path if path is not None else getattr(self, "_user_overrides_path", None)
        if not target:
            return False
        self._write_json_atomic(target, overrides)
        return True

    def _save_runtime_overrides_file(self) -> None:
        path = self._runtime_overrides_path
        if not path:
            return
        try:
            self._persist_runtime_overrides(self._runtime_override)
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            logger.warning("Failed to save runtime overrides file")

    @cached_property
    def _user_policies(self) -> dict[str, ModerationPolicy]:
        """Hold at most one private template per configured user, under the service lock."""
        return {}

    def get_effective_policy(self, user_id: str | None, *, surface: str | None) -> ModerationPolicy:
        """Return policy after applying per-user overrides if enabled.

        ``surface`` narrows the default policy only: a ``[Moderation] surface.<id> = false`` key turns
        the global default off for that surface. An explicit per-user ``enabled`` override still
        coalesces over it, and the Guardian overlay still forces it on. ``None`` means no narrowing.
        """
        self._refresh_blocklist()
        if user_id and self._global_policy.per_user_overrides:
            self._refresh_user_overrides()
        with self._lock:
            base = self._global_policy
            narrowed = surface is not None and base.enabled and self._surface_enabled.get(surface) is False
            key = str(user_id) if user_id and base.per_user_overrides else None
            override = self._user_overrides.get(key) if key else None
            if not key or not override:
                return replace(base, enabled=False) if narrowed else base

            template = self._user_policies.get(key)
            if template is None:
                # The shared blocklist is independent of per-user rules. Do not
                # duplicate it for every configured user or every policy lookup.
                result = self._policy_compiler.compile_user_policy(replace(base, block_patterns=[]), override)
                self._log_compilation_report(result.report)
                template = self._user_policies[key] = result.policy
            policy = _UserPolicy.from_template(template, base)
            if narrowed and override.get("enabled") is None:
                policy.enabled = False
            return policy

    @staticmethod
    def _select_policy(
        policy: ModerationPolicy,
        surfaces: dict[str, bool],
        overrides: dict[str, dict[str, object]],
        user_id: str | None,
        surface: str | None,
    ) -> tuple[ModerationPolicy, dict[str, object] | None]:
        """Apply surface narrowing and select the applicable user override."""
        if surface is not None and policy.enabled and surfaces.get(surface, True) is False:
            policy = replace(policy, enabled=False)
        override = overrides.get(str(user_id)) if policy.per_user_overrides and user_id else None
        return policy, override

    @classmethod
    def _is_valid_action(cls, action: str) -> bool:
        return str(action).strip().lower() in cls._ALLOWED_ACTIONS

    @staticmethod
    def _normalize_override_actions(override: dict[str, object]) -> dict[str, object]:
        out = dict(override or {})
        for key in ("input_action", "output_action"):
            if key in out and out[key] is not None:
                out[key] = str(out[key]).strip().lower()
        return out

    def _validate_override_actions(self, override: dict[str, object]) -> str | None:
        for key in ("input_action", "output_action"):
            if key in (override or {}) and override.get(key) is not None:
                val = str(override.get(key)).strip().lower()
                if val not in self._ALLOWED_ACTIONS:
                    return f"invalid {key}: {override.get(key)}"
        return None

    def _validate_override_rules_strict(self, override: dict[str, object]) -> str | None:
        """Validate per-user override rules for API writes.

        Returns a descriptive validation error string when invalid, else ``None``.
        """
        rules_raw = (override or {}).get("rules")
        if rules_raw is None:
            return None
        if not isinstance(rules_raw, list):
            return "invalid rules: expected a list"
        for idx, raw in enumerate(rules_raw):
            if not isinstance(raw, dict):
                return f"invalid rule at index {idx}: expected object"
            rule_id = str(raw.get("id", "")).strip()
            pattern = str(raw.get("pattern", "")).strip()
            action = str(raw.get("action", "")).strip().lower()
            phase = str(raw.get("phase", "both")).strip().lower()
            is_regex_raw = raw.get("is_regex", False)
            if not rule_id:
                return f"invalid rule id at index {idx}"
            if not pattern:
                return f"invalid rule pattern at index {idx}"
            if action not in {"block", "warn"}:
                return f"invalid rule action: {raw.get('action')}"
            if phase not in {"input", "output", "both"}:
                return f"invalid rule phase: {raw.get('phase')}"
            if "is_regex" in raw and not isinstance(is_regex_raw, bool):
                return f"invalid rule is_regex at index {idx}: expected boolean"
            if bool(is_regex_raw):
                if self._is_regex_dangerous(pattern):
                    return f"dangerous regex in rule: {rule_id}"
                try:
                    re.compile(pattern, flags=re.IGNORECASE)
                except re.error:
                    return f"invalid regex in rule: {rule_id}"
        return None

    def _sanitize_user_override(self, override: dict[str, object]) -> dict[str, object]:
        out = self._normalize_override_actions(override)
        for key in ("input_action", "output_action"):
            if key in out and out.get(key) is not None:
                val = str(out.get(key)).strip().lower()
                if val not in self._ALLOWED_ACTIONS:
                    logger.warning("Invalid moderation override action; dropping value")
                    out.pop(key, None)
        rules_raw = out.get("rules")
        if rules_raw is None:
            return out
        if not isinstance(rules_raw, list):
            out.pop("rules", None)
            return out
        normalized_rules: list[dict[str, object]] = []
        for raw in rules_raw:
            if not isinstance(raw, dict):
                continue
            rule_id = str(raw.get("id", "")).strip()
            pattern = str(raw.get("pattern", "")).strip()
            action = str(raw.get("action", "")).strip().lower()
            phase = str(raw.get("phase", "both")).strip().lower()
            parsed_is_regex = self._parse_bool_value(raw.get("is_regex", False))
            if parsed_is_regex is None:
                continue
            is_regex = parsed_is_regex
            if not rule_id or not pattern or action not in {"block", "warn"}:
                continue
            if phase not in {"input", "output", "both"}:
                continue
            if is_regex:
                if self._is_regex_dangerous(pattern):
                    continue
                try:
                    re.compile(pattern, flags=re.IGNORECASE)
                except re.error:
                    continue
            normalized_rules.append(
                {
                    "id": rule_id,
                    "pattern": pattern,
                    "is_regex": is_regex,
                    "action": action,
                    "phase": phase,
                }
            )
        if not normalized_rules and rules_raw:
            logger.warning("Dropped invalid moderation override rules during sanitize")
        out["rules"] = normalized_rules
        return out

    def effective_policy_snapshot(self, user_id: str | None) -> dict[str, object]:
        """Return a serializable dict of the effective policy for inspection."""
        return self.get_effective_policy(user_id, surface=None).to_dict()

    @staticmethod
    def _parse_bool_value(v: object) -> bool | None:
        return PolicyCompiler.parse_bool_value(v)

    # --------------- Checking and transformations ---------------
    @contextlib.contextmanager
    def _execution_boundary(self, operation: Operation, text: str | Sequence[str], phase: str | None) -> Iterator[ExecutionScope]:
        """Keep overrides and nested batches inside one reporting/deadline scope."""
        from tldw_Server_API.app.core.Moderation.async_execution import is_in_moderation_offload
        from tldw_Server_API.app.core.Moderation.execution_incidents import (
            report_execution_failure,
            report_execution_failure_background,
        )

        with execution_scope() as scope:
            try:
                yield scope
            except ModerationExecutionError as error:
                try:
                    input_chars = (
                        len(text) if isinstance(text, str) else sum(len(item) for item in text if isinstance(item, str))
                    )
                    if is_in_moderation_offload():
                        report_execution_failure_background(
                            error,
                            metadata=FailureMetadata(operation, phase, input_chars),
                            scope=scope,
                        )
                    else:
                        report_execution_failure(
                            error, operation=operation, phase=phase, scope=scope, input_chars=input_chars,
                        )
                except Exception:  # noqa: BLE001 - reporting must never replace enforcement.
                    with contextlib.suppress(Exception):
                        logger.warning("Moderation failure reporting unavailable")
                raise error from None

    @overload
    def _execute_batch(
        self, operation: Literal["evaluate"], text: str, policy: ModerationPolicy, phase: str | None
    ) -> ModerationEvaluationResult: ...

    @overload
    def _execute_batch(
        self, operation: Literal["redact"], text: str, policy: ModerationPolicy, phase: str | None
    ) -> str: ...

    @overload
    def _execute_batch(
        self, operation: Literal["redact_with_count"], text: str, policy: ModerationPolicy, phase: str | None
    ) -> tuple[str, int]: ...

    def _execute_batch(
        self, operation: BaseOperation, text: str, policy: ModerationPolicy, phase: str | None
    ) -> ModerationEvaluationResult | str | tuple[str, int]:
        """Snapshot in the parent; only the owned child may inspect content with re."""
        from tldw_Server_API.app.core.Moderation.execution_runner import get_execution_runner

        with self._execution_boundary(operation, text, phase) as scope:
            try:
                request = snapshot_request(operation, text, policy, phase, self._evaluation_limits(), ExecutionBounds())
            except ModerationExecutionError:
                raise
            except (AttributeError, TypeError, ValueError, re.error):
                raise ModerationExecutionError("invalid_response") from None
            result = get_execution_runner().execute(request, scope).result
            if operation == "evaluate" and isinstance(result, ModerationEvaluationResult):
                return result
            if operation == "redact" and isinstance(result, str):
                return result
            if operation == "redact_with_count" and isinstance(result, tuple):
                return result
            raise ModerationExecutionError("invalid_response")

    def check_text(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None = None,
    ) -> tuple[bool, str | None]:
        """Return (is_flagged, matched_sample)."""
        result = self._evaluate_text_core(
            text,
            policy,
            phase,
            include_redacted_text=False,
        )
        return result.action != "pass", result.sample

    def build_sanitized_snippet(
        self,
        text: str,
        policy: ModerationPolicy,
        match_span: tuple[int, int] | None,
        pattern: str | None = None,
    ) -> str | None:
        """Create a sanitized snippet for a known match span and pattern."""
        return self._policy_evaluator.build_sanitized_snippet(
            text,
            policy,
            match_span,
            pattern,
        )

    def redact_text(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None = None,
    ) -> str:
        if (
            not text
            or not policy.block_patterns
            or (phase == "input" and not policy.input_enabled)
            or (phase == "output" and not policy.output_enabled)
        ):
            return text
        return self._execute_batch("redact", text, policy, phase)

    def redact_text_with_count(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None = None,
    ) -> tuple[str, int]:
        """Redact text and return (redacted_text, replacement_count)."""
        if (
            not text
            or not policy.block_patterns
            or (phase == "input" and not policy.input_enabled)
            or (phase == "output" and not policy.output_enabled)
        ):
            return text, 0
        return self._execute_batch("redact_with_count", text, policy, phase)

    def redact_texts(self, texts: Sequence[str], policy: ModerationPolicy, phase: str | None = None) -> list[str]:
        """Redact independent fields atomically under one shared execution scope."""
        from tldw_Server_API.app.core.Moderation.execution_runner import get_execution_runner

        with self._execution_boundary("redact_many", texts, phase) as scope:
            try:
                request = snapshot_redaction_batch_request(texts, policy, phase, self._evaluation_limits(), ExecutionBounds())
            except ModerationExecutionError:
                raise
            except (AttributeError, TypeError, ValueError, re.error):
                raise ModerationExecutionError("invalid_response") from None
            if getattr(self.redact_text, "__func__", None) is not ModerationService.redact_text:
                results = []
                remaining = request.bounds.max_output_chars
                for text in request.text:
                    if scope.cancelled.is_set():
                        raise asyncio.CancelledError
                    if time.monotonic() >= scope.deadline:
                        raise ModerationExecutionError("deadline_exceeded")
                    result = self.redact_text(text, policy, phase=phase)
                    if type(result) is not str:
                        raise ModerationExecutionError("invalid_response")
                    OutputBudget(remaining).check(len(result))
                    remaining -= len(result)
                    results.append(result)
                if scope.cancelled.is_set():
                    raise asyncio.CancelledError
                if time.monotonic() >= scope.deadline:
                    raise ModerationExecutionError("deadline_exceeded")
                return results
            if (
                not any(request.text) or not policy.block_patterns
                or (phase == "input" and not policy.input_enabled)
                or (phase == "output" and not policy.output_enabled)
            ):
                OutputBudget(request.bounds.max_output_chars).check(sum(map(len, request.text)))
                return list(request.text)
            batch = get_execution_runner().execute(request, scope).result
            if not isinstance(batch, list):
                raise ModerationExecutionError("invalid_response")
            return batch

    # --------------- Decision helpers ---------------
    def evaluate_text(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None = None,
    ) -> ModerationEvaluationResult:
        """Compute the canonical moderation result for text and a policy."""
        return self._evaluate_text_core(
            text,
            policy,
            phase,
            include_redacted_text=True,
        )

    def _evaluate_text_core(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None,
        *,
        include_redacted_text: bool,
    ) -> ModerationEvaluationResult:
        """Shared moderation evaluation logic for probes and full result generation."""
        with self._execution_boundary("evaluate", text, phase):
            if (
                not text
                or not policy.enabled
                or not policy.block_patterns
                or (phase == "input" and not policy.input_enabled)
                or (phase == "output" and not policy.output_enabled)
            ):
                return ModerationEvaluationResult()
            decision = self._execute_batch("evaluate", text, policy, phase)
            if include_redacted_text and decision.action == "redact":
                return replace(decision, redacted_text=self.redact_text(text, policy, phase=phase))
            return decision

    def _evaluate_action_internal(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str | None,
    ) -> tuple[str, str | None, str | None, str | None, tuple[int, int] | None]:
        """Compatibility wrapper around evaluate_text()."""
        with self._execution_boundary("evaluate", text, phase):
            result = self.evaluate_text(text, policy, phase)
            return result.action, result.redacted_text, result.matched_pattern, result.category, result.match_span

    def evaluate_action(self, text: str, policy: ModerationPolicy, phase: str) -> tuple[str, str | None, str | None, str | None]:
        """Decide the action for a given text and phase."""
        with self._execution_boundary("evaluate", text, phase):
            result = self.evaluate_text(text, policy, phase)
            return result.action, result.redacted_text, result.matched_pattern, result.category

    def evaluate_action_with_match(
        self,
        text: str,
        policy: ModerationPolicy,
        phase: str,
    ) -> tuple[str, str | None, str | None, str | None, tuple[int, int] | None]:
        """Decide action and return the match span when available."""
        with self._execution_boundary("evaluate", text, phase):
            result = self.evaluate_text(text, policy, phase)
            return result.action, result.redacted_text, result.matched_pattern, result.category, result.match_span

    # --------------- Persistence helpers ---------------
    def get_user_override(self, user_id: str) -> dict[str, object] | None:
        """Copy just one published entry, preserving the distinction between empty and missing."""
        self._refresh_user_overrides()
        return copy.deepcopy(self._user_overrides.get(str(user_id)))

    def list_user_overrides(self) -> dict[str, dict[str, object]]:
        """Return a detached snapshot so callers cannot mutate live rules."""
        self._refresh_user_overrides()
        return copy.deepcopy(self._user_overrides)

    def set_user_override(self, user_id: str, override: dict[str, object]) -> dict[str, object]:
        """Create or update a user override and persist to file if configured.

        Returns a dict ``{ok, persisted, override?, error?, error_type?}``, where
        ``error_type`` is ``validation`` or ``persistence`` when ``ok`` is false.
        """
        if not user_id:
            return {"ok": False, "persisted": False, "error": "user_id required", "error_type": "validation"}
        err = self._validate_override_actions(override)
        if err:
            return {"ok": False, "persisted": False, "error": err, "error_type": "validation"}
        rule_err = self._validate_override_rules_strict(override)
        if rule_err:
            return {"ok": False, "persisted": False, "error": rule_err, "error_type": "validation"}
        return self._edit_user_override(str(user_id), self._sanitize_user_override(copy.deepcopy(override)))

    def delete_user_override(self, user_id: str) -> dict[str, object]:
        """Delete the current committed entry, or a local entry in memory-only mode."""
        return self._edit_user_override(str(user_id), None)

    def _get_write_lock(self, attr: str) -> threading.RLock:
        lock = self.__dict__.get(attr)
        if isinstance(lock, _RLOCK_TYPE):
            return lock
        with self._lock:
            lock = self.__dict__.get(attr)
            if not isinstance(lock, _RLOCK_TYPE):
                lock = threading.RLock()
                setattr(self, attr, lock)
            return lock

    def _edit_user_override(self, key: str, value: dict[str, object] | None) -> dict[str, object]:
        """Serialize read, merge and replacement on a stable sibling lock file."""
        with self._get_write_lock("_user_overrides_write_lock"):
            try:
                with self._lock:
                    path = getattr(self, "_user_overrides_path", None)
                    if not path:
                        updated = dict(self._user_overrides)
                        if value is None:
                            if key not in updated:
                                return {"ok": False, "persisted": False, "error": "not found"}
                            del updated[key]
                        else:
                            updated[key] = value
                        self._user_policies.pop(key, None)
                        self._user_overrides = updated
                        self._users_source = None
                        self._users_stamp = None
                        if value is not None:
                            return {"ok": True, "persisted": False, "override": copy.deepcopy(value)}
                        return {"ok": True, "persisted": False}
                with _policy_file_lock(path):
                    updated = self._read_user_overrides(path, for_edit=True)
                    if value is None:
                        if key not in updated:
                            return {"ok": False, "persisted": False, "error": "not found"}
                        del updated[key]
                    else:
                        updated[key] = value
                    self._persist_user_overrides(updated, path=path)
                    stamp = _file_stamp(path)
                    with self._lock:
                        if getattr(self, "_user_overrides_path", None) == path:
                            # The locked read can include peer edits to other users.
                            for cached in tuple(self._user_policies):
                                if self._user_overrides.get(cached) != updated.get(cached):
                                    del self._user_policies[cached]
                            self._user_overrides = updated
                            self._users_source = path
                            self._users_stamp = stamp
                if value is not None:
                    return {"ok": True, "persisted": True, "override": copy.deepcopy(value)}
                return {"ok": True, "persisted": True}
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                logger.error("Failed to save user overrides")
                action = "delete" if value is None else "persist"
                return {
                    "ok": False,
                    "persisted": False,
                    "error": f"Failed to {action} user override.",
                    "error_type": "persistence",
                }

    def _read_blocklist(self, path: str) -> list[str]:
        """Allow initial creation, propagating other failures to the edit transaction."""
        try:
            return list(self._read_blocklist_lines_from_path(path))
        except FileNotFoundError:
            return []

    def get_blocklist_lines(self) -> list[str]:
        """Read current blocklist file lines (without trailing newlines)."""
        try:
            with self._lock:
                path = getattr(self, "_blocklist_path", None)
            return self._read_blocklist(path) if path else []
        except _MODERATION_NONCRITICAL_EXCEPTIONS:
            logger.error("Failed to read blocklist")
            return []

    def _with_blocklist(self, lines: list[str]) -> ModerationPolicy:
        """Compile a candidate snapshot before publishing it."""
        report = PolicyCompilationReport()
        patterns = self._policy_compiler.compile_blocklist_lines(lines, report)
        self._log_compilation_report(report)
        if self._pii_enabled:
            patterns.extend(self._load_builtin_pii_rules())
        return replace(self._global_policy, block_patterns=patterns)

    def set_blocklist_lines(self, lines: list[str]) -> bool:
        """Replace all lines using the same writer lock as managed edits."""
        ok, _ = self._edit_blocklist(replacement=lines)
        return ok

    @staticmethod
    def _blocklist_content(lines: list[str]) -> tuple[str, list[str]]:
        """Preserve trailing newline normalization for both storage and ETags."""
        text = "\n".join(lines).rstrip("\n") + "\n" if lines else ""
        return text, [line.rstrip("\n") for line in io.StringIO(text, newline=None)]

    @classmethod
    def replacement_version(cls, lines: list[str]) -> str:
        """Identify the submitted replacement even if a later writer has committed."""
        _, normalized = cls._blocklist_content(lines)
        return cls._compute_version(normalized)

    def _publish_blocklist(self, path: str, lines: list[str]) -> dict[str, object]:
        """Publish a complete candidate without holding self._lock across sleeps or disk I/O."""
        with self._lock:
            debounce_ms = self._write_debounce_ms
            last_write = self._last_blocklist_write
        if debounce_ms > 0:
            elapsed = time.monotonic() - last_write
            remaining = debounce_ms / 1000.0 - elapsed
            if remaining > 0:
                time.sleep(remaining)
        text, normalized = self._blocklist_content(lines)
        report = PolicyCompilationReport()
        compiled_patterns = self._policy_compiler.compile_blocklist_lines(normalized, report)
        self._log_compilation_report(report)
        state = self._blocklist_state(normalized)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                delete=False,
                dir=os.path.dirname(os.path.abspath(path)),
                prefix=".moderation_blocklist.",
                suffix=".tmp",
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(text)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
        stamp = _file_stamp(path)
        written_at = time.monotonic()
        with self._lock:
            self._last_blocklist_write = written_at
            if getattr(self, "_blocklist_path", None) == path:
                patterns = list(compiled_patterns)
                if self._pii_enabled:
                    patterns.extend(self._load_builtin_pii_rules())
                self._global_policy = replace(self._global_policy, block_patterns=patterns)
                self._user_policies.clear()
                self._blocklist_stamp = stamp
        return state

    def _edit_blocklist(
        self,
        expected_version: str = "",
        *,
        replacement: list[str] | None = None,
        append: str | None = None,
        delete: int | None = None,
    ) -> tuple[bool, dict[str, object]]:
        """Compare and publish while holding a lock that survives replacement."""
        with self._get_write_lock("_blocklist_write_lock"):
            with self._lock:
                path = getattr(self, "_blocklist_path", None)
            if not path:
                return False, {"error": "persist failed"}
            try:
                with _policy_file_lock(path):
                    lines = replacement
                    if lines is None:
                        lines = self._read_blocklist(path)
                        version = self._compute_version(lines)
                        if expected_version and version != expected_version:
                            return False, {"version": version, "conflict": True}
                        if delete is not None:
                            if not 0 <= delete < len(lines):
                                return False, {"error": "index out of range", "count": len(lines)}
                            del lines[delete]
                        elif append is not None:
                            lines.append(append)
                    return True, self._publish_blocklist(path, lines)
            except _MODERATION_NONCRITICAL_EXCEPTIONS:
                logger.error("Failed to write blocklist")
                return False, {"error": "persist failed"}

    # --------------- Managed blocklist with versioning ---------------
    @staticmethod
    def _normalize_lines(lines: list[str]) -> list[str]:
        return [str(ln).rstrip("\r\n") for ln in (lines or [])]

    @staticmethod
    def _compute_version(lines: list[str]) -> str:
        """Compute a stable version string (ETag) for the blocklist content."""
        norm = ModerationService._normalize_lines(lines)
        payload = ("\n".join(norm) + "\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get_blocklist_state(self) -> dict[str, object]:
        """Return current blocklist with a content hash version and indexed items."""
        return self._blocklist_state(self.get_blocklist_lines())

    def _blocklist_state(self, lines: list[str]) -> dict[str, object]:
        """Derive the version and indexed items from a single snapshot."""
        version = self._compute_version(lines)
        items = [{"id": i, "line": ln} for i, ln in enumerate(lines)]
        return {"version": version, "items": items}

    def append_blocklist_line(self, expected_version: str, line: str) -> tuple[bool, dict[str, object]]:
        """Append a line with optimistic concurrency control. Returns (ok, state)."""
        if line is None:
            return False, {"error": "line required"}
        line_text = str(line)
        if "\n" in line_text or "\r" in line_text:
            return False, {"error": "line must be single-line"}
        return self._edit_blocklist(expected_version, append=line_text)

    def delete_blocklist_index(self, expected_version: str, index: int) -> tuple[bool, dict[str, object]]:
        """Delete a line by index with optimistic concurrency control."""
        return self._edit_blocklist(expected_version, delete=index)

    # --------------- Lint helpers ---------------
    def lint_blocklist_lines(self, lines: list[str]) -> dict[str, object]:
        """Validate blocklist lines without persisting.

        Returns a dict with items [{index, line, ok, pattern_type, action, replacement, categories, error?, warning?, sample?}]
        and summary counts.
        """
        results: list[dict[str, object]] = []
        valid_count = 0
        invalid_count = 0
        for idx, raw in enumerate(lines or []):
            line = str(raw).rstrip("\n")
            item: dict[str, object] = {"index": idx, "line": line, "ok": False}
            try:
                if not line or not line.strip():
                    item.update({"ok": True, "pattern_type": "empty", "warning": "blank line (ignored)"})
                    results.append(item)
                    valid_count += 1
                    continue
                if line.lstrip().startswith("#"):
                    item.update({"ok": True, "pattern_type": "comment", "warning": "comment (ignored)"})
                    results.append(item)
                    valid_count += 1
                    continue
                expr, action, repl, cats = self._parse_rule_line(line)
                if expr is None or expr == "":
                    item.update({"ok": False, "error": "empty pattern after parsing"})
                    results.append(item)
                    invalid_count += 1
                    continue
                if action and not self._is_valid_action(action):
                    item.update({"ok": False, "error": f"invalid action: {action}"})
                    results.append(item)
                    invalid_count += 1
                    continue
                if not cats:
                    cats = {self._UNCATEGORIZED_CATEGORY}
                # Recognize /regex/flags form as regex
                regex_parts = self._parse_regex_expr(expr)
                is_regex = regex_parts is not None
                invalid_flags_warning = None
                if not is_regex and expr.startswith("/") and expr.rfind("/") > 0:
                    last_slash = expr.rfind("/")
                    flags_part = expr[last_slash + 1:]
                    if flags_part and flags_part.isalpha() and len(flags_part) <= len(self._ALLOWED_REGEX_FLAGS):
                        fs = flags_part.lower()
                        if any(ch not in self._ALLOWED_REGEX_FLAGS for ch in fs):
                            invalid_flags_warning = "invalid regex flags; treating as literal"
                item.update({
                    "action": action,
                    "replacement": repl,
                    "categories": sorted(cats) if cats else [],
                })
                if is_regex:
                    raw_pat, flags_part = regex_parts
                    if self._is_regex_dangerous(raw_pat):
                        item.update({"ok": False, "pattern_type": "regex", "error": "dangerous regex (nested quantifiers/too complex)"})
                        results.append(item)
                        invalid_count += 1
                        continue
                    try:
                        flags = re.IGNORECASE
                        flags_str = (flags_part or "").lower()
                        if 'i' in flags_str:
                            flags |= re.IGNORECASE
                        if 'm' in flags_str:
                            flags |= re.MULTILINE
                        if 's' in flags_str:
                            flags |= re.DOTALL
                        if 'x' in flags_str:
                            flags |= re.VERBOSE
                        re.compile(raw_pat, flags=flags)
                    except re.error as e:
                        item.update({"ok": False, "pattern_type": "regex", "error": f"invalid regex: {e}"})
                        results.append(item)
                        invalid_count += 1
                        continue
                    item.update({"ok": True, "pattern_type": "regex", "sample": raw_pat})
                    valid_count += 1
                else:
                    # For literal samples, present unescaped '#'
                    item.update({"ok": True, "pattern_type": "literal", "sample": expr.replace("\\#", "#")})
                    if invalid_flags_warning:
                        item["warning"] = invalid_flags_warning
                    valid_count += 1
                results.append(item)
            except _MODERATION_NONCRITICAL_EXCEPTIONS as e:
                item.update({"ok": False, "error": str(e)})
                results.append(item)
                invalid_count += 1
        return {"items": results, "valid_count": valid_count, "invalid_count": invalid_count}


# Singleton accessor
_moderation_service: ModerationService | None = None
_service_lock = threading.Lock()


def get_moderation_service() -> ModerationService:
    global _moderation_service
    if _moderation_service is None:
        with _service_lock:
            if _moderation_service is None:
                _moderation_service = ModerationService()
    return _moderation_service
