"""JavaScript and TypeScript import resolution helpers for CodeGraph."""

from __future__ import annotations

import json
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

_SOURCE_EXTENSIONS = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mts",
    ".cts",
    ".mjs",
    ".cjs",
    ".json",
)


@dataclass(frozen=True)
class JsTsProjectConfig:
    """Nearest JS/TS project config relevant to a source file."""

    config_path: str
    base_url: str
    paths: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ImportResolution:
    """Resolved or classified JS/TS import specifier."""

    specifier: str
    resolution_kind: str
    resolved_path: str | None = None
    reason: str | None = None
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ConfigProblem:
    """A cached diagnostic without a retained exception traceback."""

    message: str


@dataclass
class _CompilerOptions:
    """Location-independent settings that affect import resolution."""

    base_url: str
    paths: dict[str, tuple[str, ...]]


@dataclass
class _ConfigCache:
    """Nearest project settings and parsed documents for a single index run."""

    # A directory can belong to different trusted workspace roots.
    directories: dict[tuple[Path, Path], JsTsProjectConfig | _ConfigProblem | None] = field(default_factory=dict)
    options: dict[Path, _CompilerOptions | _ConfigProblem] = field(default_factory=dict)


_run_cache: ContextVar[_ConfigCache | None] = ContextVar("codegraph_project_configs", default=None)


@contextmanager
def cache_project_configs() -> Iterator[None]:
    """Share config discovery within one index run and isolate nested or concurrent runs."""
    token = _run_cache.set(_ConfigCache())
    try:
        yield
    finally:
        _run_cache.reset(token)


def load_js_ts_project_config(workspace_root: Path, source_path: str | Path) -> JsTsProjectConfig | None:
    """Load the nearest tsconfig.json or jsconfig.json for a workspace-relative file."""
    workspace = workspace_root.resolve()
    source_abs = _resolve_under_workspace(workspace, source_path)
    if source_abs is None or source_abs == workspace:
        return None

    cache = _run_cache.get() or _ConfigCache()
    current = source_abs.parent
    visited = []
    config = None
    while True:
        key = (workspace, current)
        if key in cache.directories:
            config = cache.directories[key]
            break
        visited.append(key)
        for config_name in ("tsconfig.json", "jsconfig.json"):
            config = _load_config(workspace, current / config_name, cache)
            if config is not None:
                break
        if config is not None or current == workspace:
            break
        current = current.parent
    for key in visited:
        cache.directories[key] = config
    if isinstance(config, _ConfigProblem):
        raise ValueError(config.message)
    return config


def resolve_js_ts_import(workspace_root: Path, source_path: str | Path, specifier: str) -> ImportResolution:
    """Resolve a JS/TS import specifier without following dependencies outside the workspace."""
    workspace = workspace_root.resolve()
    source_abs = _resolve_under_workspace(workspace, source_path)
    if source_abs is None:
        return ImportResolution(specifier=specifier, resolution_kind="unresolved", reason="source_outside_workspace")

    config = load_js_ts_project_config(workspace, source_abs)
    return resolve_js_ts_import_with_config(workspace, source_abs, specifier, config)


def resolve_js_ts_import_with_config(
    workspace_root: Path,
    source_path: str | Path,
    specifier: str,
    config: JsTsProjectConfig | None,
) -> ImportResolution:
    """Resolve an import using a caller-supplied project config cache entry."""
    workspace = workspace_root.resolve()
    source_abs = _resolve_under_workspace(workspace, source_path)
    if source_abs is None:
        return ImportResolution(specifier=specifier, resolution_kind="unresolved", reason="source_outside_workspace")

    if specifier.startswith(("./", "../")):
        return resolve_relative_import(workspace, source_abs, specifier)

    if config is not None:
        alias_result = resolve_path_alias_import(workspace, config, specifier)
        if alias_result is not None:
            return alias_result

    return ImportResolution(specifier=specifier, resolution_kind="external", reason="external_package")


def resolve_relative_import(workspace_root: Path, source_abs: Path, specifier: str) -> ImportResolution:
    """Resolve a relative import from one source file."""
    candidate_base = (source_abs.parent / specifier).resolve()
    if not _is_under_workspace(workspace_root, candidate_base):
        return ImportResolution(specifier=specifier, resolution_kind="unresolved", reason="relative_target_escapes_workspace")

    resolved = _resolve_source_candidate(workspace_root, candidate_base)
    if resolved is not None:
        return ImportResolution(
            specifier=specifier,
            resolution_kind="relative",
            resolved_path=_workspace_relative(workspace_root, resolved),
        )

    return ImportResolution(
        specifier=specifier,
        resolution_kind="unresolved",
        reason="not_found",
        candidates=_candidate_strings(workspace_root, candidate_base),
    )


def resolve_path_alias_import(
    workspace_root: Path,
    config: JsTsProjectConfig,
    specifier: str,
) -> ImportResolution | None:
    """Resolve a specifier through tsconfig/jsconfig paths, if it matches one."""
    matches = list(_matching_path_aliases(config.paths, specifier))
    if not matches:
        return None

    base_abs = (workspace_root / config.base_url).resolve()
    attempted: list[str] = []
    saw_escape = False
    for target_pattern, wildcard_value in matches:
        target = target_pattern.replace("*", wildcard_value) if wildcard_value is not None else target_pattern
        candidate_base = (base_abs / target).resolve()
        if not _is_under_workspace(workspace_root, candidate_base):
            saw_escape = True
            continue
        resolved = _resolve_source_candidate(workspace_root, candidate_base)
        if resolved is not None:
            return ImportResolution(
                specifier=specifier,
                resolution_kind="alias",
                resolved_path=_workspace_relative(workspace_root, resolved),
            )
        attempted.extend(_candidate_strings(workspace_root, candidate_base))

    if saw_escape and not attempted:
        return ImportResolution(
            specifier=specifier,
            resolution_kind="unresolved",
            reason="alias_target_escapes_workspace",
        )

    return ImportResolution(
        specifier=specifier,
        resolution_kind="unresolved",
        reason="not_found",
        candidates=tuple(dict.fromkeys(attempted)),
    )


def _load_config(workspace: Path, path: Path, cache: _ConfigCache) -> JsTsProjectConfig | _ConfigProblem | None:
    """Reuse the parsed document while resolving relative paths at the config's logical location."""
    try:
        try:
            path.lstat()
        except FileNotFoundError:
            return None
        physical = path.resolve(strict=True)
        if not physical.is_relative_to(workspace):
            raise ValueError("configuration points outside the workspace")
        if physical not in cache.options:
            if not stat.S_ISREG(physical.stat().st_mode):
                raise ValueError("expected a regular configuration file")
            cache.options[physical] = _read_compiler_options(physical)
        options = cache.options[physical]
        if isinstance(options, _ConfigProblem):
            return _ConfigProblem(f"{path.relative_to(workspace)}: {options.message}")
        base = (path.parent / options.base_url).resolve()
        if not base.is_relative_to(workspace):
            base = path.parent
        return JsTsProjectConfig(
            config_path=physical.relative_to(workspace).as_posix(),
            base_url=base.relative_to(workspace).as_posix(),
            paths=options.paths,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return _ConfigProblem(f"{path.relative_to(workspace)}: {exc}")


def _read_compiler_options(path: Path) -> _CompilerOptions | _ConfigProblem:
    """Keep only the settings needed by the resolver, or a diagnostic for dependent files."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
        parsed = json.loads(_normalize_jsonc(raw), parse_constant=_reject_json_constant)
    except (OSError, ValueError, RecursionError) as exc:
        return _ConfigProblem(str(exc))
    if not isinstance(parsed, dict):
        return _ConfigProblem("expected a JSON object")
    compiler_options = parsed.get("compilerOptions", {})
    if not isinstance(compiler_options, dict):
        compiler_options = {}

    base_url_value = compiler_options.get("baseUrl", ".")
    base_url = base_url_value if isinstance(base_url_value, str) else "."

    paths_value = compiler_options.get("paths", {})
    paths: dict[str, tuple[str, ...]] = {}
    if isinstance(paths_value, dict):
        for pattern, targets in paths_value.items():
            if not isinstance(pattern, str):
                continue
            if isinstance(targets, str):
                paths[pattern] = (targets,)
            elif isinstance(targets, list):
                paths[pattern] = tuple(target for target in targets if isinstance(target, str))

    return _CompilerOptions(base_url, paths)


def _reject_json_constant(name: str) -> None:
    """The JSON decoder accepts non-finite numbers by default, outside the tsconfig syntax."""
    raise ValueError(f"Invalid JSON literal {name}")


def _matching_path_aliases(
    paths: dict[str, tuple[str, ...]],
    specifier: str,
) -> tuple[tuple[str, str | None], ...]:
    """Return alias targets whose pattern matches a specifier, longest prefix first."""
    matches: list[tuple[int, tuple[str, str | None]]] = []
    for pattern, targets in paths.items():
        wildcard_value = _match_alias_pattern(pattern, specifier)
        if wildcard_value is None and pattern != specifier:
            continue
        static_prefix = pattern.split("*", 1)[0]
        for target in targets:
            matches.append((len(static_prefix), (target, wildcard_value)))
    return tuple(item for _, item in sorted(matches, key=lambda entry: entry[0], reverse=True))


def _match_alias_pattern(pattern: str, specifier: str) -> str | None:
    """Return the wildcard text for a matching paths pattern, or None when unmatched."""
    if "*" not in pattern:
        return "" if pattern == specifier else None
    prefix, suffix = pattern.split("*", 1)
    if not specifier.startswith(prefix) or (suffix and not specifier.endswith(suffix)):
        return None
    end = len(specifier) - len(suffix) if suffix else len(specifier)
    return specifier[len(prefix) : end]


def _resolve_source_candidate(workspace_root: Path, candidate_base: Path) -> Path | None:
    """Resolve a file or index-file candidate under the workspace, if it exists."""
    candidates: list[Path]
    if candidate_base.suffix:
        candidates = [candidate_base]
    else:
        candidates = [candidate_base.with_suffix(extension) for extension in _SOURCE_EXTENSIONS]
        candidates.extend(candidate_base / f"index{extension}" for extension in _SOURCE_EXTENSIONS)

    for candidate in candidates:
        resolved = candidate.resolve()
        if _is_under_workspace(workspace_root, resolved) and resolved.is_file():
            return resolved
    return None


def _candidate_strings(workspace_root: Path, candidate_base: Path) -> tuple[str, ...]:
    """Return workspace-relative candidate paths considered for a missing import."""
    if not _is_under_workspace(workspace_root, candidate_base):
        return ()
    if candidate_base.suffix:
        return (_workspace_relative(workspace_root, candidate_base),)
    candidates = [candidate_base.with_suffix(extension) for extension in _SOURCE_EXTENSIONS]
    candidates.extend(candidate_base / f"index{extension}" for extension in _SOURCE_EXTENSIONS)
    return tuple(_workspace_relative(workspace_root, candidate.resolve()) for candidate in candidates)


def _resolve_under_workspace(workspace_root: Path, path: str | Path) -> Path | None:
    """Resolve a path only when the result remains inside the workspace root."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    resolved = candidate.resolve()
    if not _is_under_workspace(workspace_root, resolved):
        return None
    return resolved


def _is_under_workspace(workspace_root: Path, path: Path) -> bool:
    """Return whether path is the workspace root or a descendant of it."""
    resolved_workspace = workspace_root.resolve()
    resolved_path = path.resolve()
    return resolved_path == resolved_workspace or resolved_workspace in resolved_path.parents


def _workspace_relative(workspace_root: Path, path: Path) -> str:
    """Render a resolved path as a POSIX workspace-relative path."""
    return path.resolve().relative_to(workspace_root.resolve()).as_posix()


def _normalize_jsonc(text: str) -> str:
    """Mask comments and trailing commas without changing strings or diagnostic positions."""
    result = list(text)
    in_string = False
    escape = False
    previous = None
    trailing_comma = None
    index = 0
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == "/" and next_char == "/":
            while index < len(text) and text[index] not in "\r\n":
                result[index] = " "
                index += 1
            continue
        if char == "/" and next_char == "*":
            end = text.find("*/", index + 2)
            if end == -1:
                raise json.JSONDecodeError("Unterminated block comment", text, index)
            for offset in range(index, end + 2):
                if text[offset] not in "\r\n":
                    result[offset] = " "
            index = end + 2
            continue
        if char not in " \t\r\n":
            if char in "]}" and trailing_comma is not None:
                result[trailing_comma] = " "
            trailing_comma = index if char == "," and previous not in (None, "{", "[", ",", ":") else None
            in_string = char == '"'
            previous = char
        index += 1
    return "".join(result)


__all__ = [
    "ImportResolution",
    "JsTsProjectConfig",
    "cache_project_configs",
    "load_js_ts_project_config",
    "resolve_js_ts_import",
    "resolve_js_ts_import_with_config",
    "resolve_path_alias_import",
    "resolve_relative_import",
]
