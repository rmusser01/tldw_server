"""Strict single-file evidence for effectful Skill execution."""

from __future__ import annotations

import errno
import hashlib
import math
import os
import re
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from itertools import islice
from pathlib import Path
from threading import Event

import yaml  # type: ignore[import-untyped]  # PyYAML ships no stubs in the static CI environment.
from yaml.events import (  # type: ignore[import-untyped]  # PyYAML ships no stubs in the static CI environment.
    AliasEvent,
    CollectionEndEvent,
    CollectionStartEvent,
    DocumentStartEvent,
    ScalarEvent,
)
from yaml.nodes import (  # type: ignore[import-untyped]  # PyYAML ships no stubs in the static CI environment.
    MappingNode,
    Node,
    ScalarNode,
    SequenceNode,
)

from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityBlocked, ContextIntegrityResolver
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Infrastructure.distributed_lock import _acquire_platform_file_lock
from tldw_Server_API.app.core.Skills.exceptions import SkillsError
from tldw_Server_API.app.core.Skills.skill_parser import MAX_SKILL_MD_BYTES, SKILL_NAME_PATTERN, SkillParser
from tldw_Server_API.app.core.Skills.skills_service import skill_asset_id, skill_digest

_MAIN_FILE = "SKILL.md"
_FRONTMATTER_DIVIDER = re.compile(rb"^---\r?(?:\n|\Z)", re.MULTILINE)
_MAX_FRONTMATTER_BYTES = 16_384
_MAX_FRONTMATTER_NODES = 64
_MAX_FRONTMATTER_DEPTH = 4
_MAX_SKILL_DIRECTORY_NAMES = 4_096
_YAML_CORE = "tag:yaml.org,2002:"
_KEYS = frozenset(
    {
        "name",
        "description",
        "argument-hint",
        "argument_hint",
        "disable-model-invocation",
        "disable_model_invocation",
        "user-invocable",
        "user_invocable",
        "allowed-tools",
        "allowed_tools",
        "model",
        "context",
    }
)
_PROHIBITED_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_PATH_NOT_FOUND = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
_ACCESS_DENIED = frozenset({errno.EACCES, errno.EPERM})


class _SnapshotFailure(StrEnum):
    NOT_FOUND = "not_found"
    CHANGED = "changed"
    UNAVAILABLE = "unavailable"
    INTEGRITY_UNAVAILABLE = "integrity_unavailable"
    REQUIRES_FORK = "requires_fork"
    TOOLS_UNSUPPORTED = "tools_unsupported"
    MODEL_SELECTOR_UNSUPPORTED = "model_selector_unsupported"


class _SnapshotError(SkillsError):
    """Carry only a fixed failure classification, never file or parser details."""

    def __init__(self, reason: _SnapshotFailure) -> None:
        self.reason = reason
        super().__init__(reason.value)


@dataclass(frozen=True, slots=True, repr=False)
class _StrictSkill:
    name: str
    description: str | None
    argument_hint: str | None
    disable_model_invocation: bool
    user_invocable: bool
    allowed_tools: tuple[str, ...]
    model: str | None
    context: str
    content: str


@dataclass(frozen=True, slots=True, repr=False)
class _SkillCapture:
    raw_bytes: bytes
    file_hash: str
    parsed: _StrictSkill
    revalidate: Callable[[], None]
    check_replacement: Callable[[str | None], None]


def _check_yaml_budget(header: str) -> None:
    """Bound PyYAML events before composing a node tree (root depth zero)."""
    depth = nodes = 0
    for event in yaml.parse(header, Loader=yaml.SafeLoader):
        if isinstance(event, AliasEvent) or (isinstance(event, DocumentStartEvent) and (event.version or event.tags)):
            raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
        if isinstance(event, (CollectionStartEvent, ScalarEvent)):
            nodes += 1
            if (
                nodes > _MAX_FRONTMATTER_NODES
                or depth > _MAX_FRONTMATTER_DEPTH
                or event.anchor is not None
                or event.tag is not None
            ):
                raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
            if isinstance(event, CollectionStartEvent):
                depth += 1
        elif isinstance(event, CollectionEndEvent):
            depth -= 1


def _require_text(text: str) -> str:
    if _PROHIBITED_TEXT.search(text):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    return text


def _text(node: Node | None) -> str:
    if not isinstance(node, ScalarNode) or node.tag != _YAML_CORE + "str":
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    return _require_text(node.value)


def _is_null(node: Node | None) -> bool:
    return node is None or (isinstance(node, ScalarNode) and node.tag == _YAML_CORE + "null")


def _optional_text(node: Node | None) -> str | None:
    return None if _is_null(node) else _text(node)


def _flag(node: Node | None, *, default: bool) -> bool:
    if node is None:
        return default
    if isinstance(node, ScalarNode) and node.tag == _YAML_CORE + "bool":
        if node.value in ("true", "True", "TRUE"):
            return True
        if node.value in ("false", "False", "FALSE"):
            return False
    raise _SnapshotError(_SnapshotFailure.NOT_FOUND)


def _tools(node: Node | None) -> tuple[str, ...]:
    if _is_null(node):
        return ()
    if not isinstance(node, SequenceNode) or node.tag != _YAML_CORE + "seq":
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    return tuple(_text(member) for member in node.value)


def _parse_execution_skill(raw: bytes, name: str) -> _StrictSkill:
    """Parse exact field types without granting visibility or eligibility."""
    if len(raw) > MAX_SKILL_MD_BYTES or not SKILL_NAME_PATTERN.fullmatch(name):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    opening = _FRONTMATTER_DIVIDER.match(raw)
    closing = _FRONTMATTER_DIVIDER.search(raw, opening.end()) if opening else None
    if opening is None or closing is None or closing.start() - opening.end() > _MAX_FRONTMATTER_BYTES:
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    try:
        header = _require_text(raw[opening.end() : closing.start()].decode("utf-8"))
        content = _require_text(raw[closing.end() :].decode("utf-8"))
        _check_yaml_budget(header)
        root = yaml.compose(header, Loader=yaml.SafeLoader)
    except (ValueError, OverflowError, yaml.YAMLError):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND) from None
    if not isinstance(root, MappingNode) or root.tag != _YAML_CORE + "map":
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)

    fields: dict[str, Node] = {}
    for key_node, value in root.value:
        key = _text(key_node)
        normalized = key.replace("-", "_")
        if key not in _KEYS or normalized in fields:
            raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
        fields[normalized] = value

    declared_name = _optional_text(fields.get("name"))
    context = _text(fields.get("context"))
    if (declared_name is not None and declared_name != name) or context not in ("fork", "inline"):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    return _StrictSkill(
        name=name,
        description=_optional_text(fields.get("description")),
        argument_hint=_optional_text(fields.get("argument_hint")),
        disable_model_invocation=_flag(fields.get("disable_model_invocation"), default=False),
        user_invocable=_flag(fields.get("user_invocable"), default=True),
        allowed_tools=_tools(fields.get("allowed_tools")),
        model=_optional_text(fields.get("model")),
        context=context,
        content=content.strip(),
    )


def _filesystem_failure(error: OSError, missing: _SnapshotFailure) -> _SnapshotError:
    if error.errno in _ACCESS_DENIED:
        return _SnapshotError(_SnapshotFailure.NOT_FOUND)
    if error.errno in _PATH_NOT_FOUND:
        return _SnapshotError(missing)
    return _SnapshotError(_SnapshotFailure.UNAVAILABLE)


def _supports_capture() -> bool:
    return (
        os.name == "posix"
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.scandir in os.supports_fd
        and os.stat in os.supports_follow_symlinks
        and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
    )


def _release_descriptor(fd: int, primary: BaseException | None = None) -> None:
    try:
        os.close(fd)
    except OSError:
        if primary is None:
            raise _SnapshotError(_SnapshotFailure.UNAVAILABLE) from None
        primary.add_note("Skill snapshot descriptor release failed")


def _open_owned_at(handles: ExitStack, name: str, flags: int, parent_fd: int) -> int:
    fd = os.open(name, flags, dir_fd=parent_fd)
    handles.push(lambda _type, error, _traceback: _release_descriptor(fd, error))
    return fd


@contextmanager
def _open_owner_directory(owner_dir: Path, flags: int) -> Iterator[int]:
    """Open an absolute owner directory without resolving any symlinks."""
    fd = os.open(owner_dir.anchor, flags)
    try:
        for component in owner_dir.parts[1:]:
            parent_fd, fd = fd, os.open(component, flags, dir_fd=fd)
            _release_descriptor(parent_fd)
        yield fd
    except BaseException as error:
        _release_descriptor(fd, error)
        raise
    else:
        _release_descriptor(fd)


def _identity(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)


def _fingerprint(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _require_exact_skill_entry(parent_fd: int, name: str, inode: int, reason: _SnapshotFailure) -> None:
    # Opening by name alone cannot prove spelling on case-folding filesystems.
    with os.scandir(parent_fd) as entries:
        for entry in islice(entries, _MAX_SKILL_DIRECTORY_NAMES):
            if entry.name == name:
                if entry.inode() != inode:
                    raise _SnapshotError(_SnapshotFailure.CHANGED)
                return
    raise _SnapshotError(reason)


def _require_single_main(skill_fd: int, reason: _SnapshotFailure) -> None:
    with os.scandir(skill_fd) as entries:
        first = next(entries, None)
        if first is None or first.name != _MAIN_FILE or next(entries, None) is not None:
            raise _SnapshotError(reason)


def _read_main(file_fd: int, expected_size: int) -> bytes:
    data = bytearray()
    remaining = MAX_SKILL_MD_BYTES + 1
    while remaining:
        chunk = os.read(file_fd, min(remaining, 64 * 1024))
        if not chunk:
            break
        data.extend(chunk)
        remaining -= len(chunk)
    if remaining == 0:
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    if len(data) != expected_size:
        raise _SnapshotError(_SnapshotFailure.CHANGED)
    return bytes(data)


def _remaining(deadline: float, stop: Event | None = None) -> float:
    remaining = deadline - time.monotonic()
    if not math.isfinite(remaining) or remaining <= 0 or (stop is not None and stop.is_set()):
        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
    return remaining


def _check_lock(skills_fd: int, lock_fd: int) -> None:
    named = os.stat(".trash.lock", dir_fd=skills_fd, follow_symlinks=False)
    if named.st_nlink != 1 or _identity(named) != _identity(os.fstat(lock_fd)):
        raise _SnapshotError(_SnapshotFailure.CHANGED)


def _lock_registry(handles: ExitStack, skills_fd: int, deadline: float, stop: Event | None) -> int:
    """Use the CRUD lock inode; closing the owned descriptor releases flock."""
    try:
        _remaining(deadline, stop)
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = _open_owned_at(handles, ".trash.lock", flags, skills_fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
        while True:
            try:
                _acquire_platform_file_lock(fd)
                break
            except BlockingIOError:
                time.sleep(min(0.05, _remaining(deadline, stop)))
        _remaining(deadline, stop)
        _check_lock(skills_fd, fd)
        return fd
    except OSError:
        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE) from None


@contextmanager
def _capture_execution_skill(
    owner_dir: Path, name: str, *, deadline: float | None = None, stop: Event | None = None
) -> Iterator[_SkillCapture]:
    """Hold the captured identity through the caller's final in-scope check."""
    if not _supports_capture() or owner_dir.anchor != "/" or ".." in owner_dir.parts:
        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
    if not SKILL_NAME_PATTERN.fullmatch(name):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as handles:
        try:
            owner_fd = handles.enter_context(_open_owner_directory(owner_dir, directory_flags))
            skills_fd = _open_owned_at(handles, "skills", directory_flags, owner_fd)
            lock_fd = _lock_registry(handles, skills_fd, deadline, stop) if deadline is not None else None
            skill_fd = _open_owned_at(handles, name, directory_flags, skills_fd)
            owner_identity = _identity(os.fstat(owner_fd))
            skills_identity = _identity(os.fstat(skills_fd))
            directory_stat = os.fstat(skill_fd)
            directory_evidence = _fingerprint(directory_stat)
            _require_exact_skill_entry(skills_fd, name, directory_stat.st_ino, _SnapshotFailure.NOT_FOUND)
            _require_single_main(skill_fd, _SnapshotFailure.NOT_FOUND)
            expected = os.stat(_MAIN_FILE, dir_fd=skill_fd, follow_symlinks=False)
            if not stat.S_ISREG(expected.st_mode) or expected.st_size > MAX_SKILL_MD_BYTES:
                raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
        except OSError as error:
            raise _filesystem_failure(error, _SnapshotFailure.NOT_FOUND) from None

        try:
            file_fd = _open_owned_at(handles, _MAIN_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, skill_fd)
            file_evidence = _fingerprint(expected)
            if _fingerprint(os.fstat(file_fd)) != file_evidence:
                raise _SnapshotError(_SnapshotFailure.CHANGED)
        except OSError as error:
            raise _filesystem_failure(error, _SnapshotFailure.CHANGED) from None

        active = True

        def check_replacement(row_uuid: str | None) -> None:
            """Only CRUD recovery may decide whether an interrupted swap committed."""
            if not active:
                raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
            with os.scandir(skills_fd) as entries:
                for index, entry in enumerate(entries):
                    if index >= _MAX_SKILL_DIRECTORY_NAMES:
                        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
                    if entry.name.startswith(".replacing-"):
                        identifier = entry.name.removeprefix(".replacing-").partition(".")[0]
                        if identifier in (name, row_uuid):
                            raise _SnapshotError(_SnapshotFailure.CHANGED)

        def revalidate() -> None:
            if not active:
                raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
            try:
                # Reopen the owner by name to detect replacement above the captured subtree.
                with _open_owner_directory(owner_dir, directory_flags) as current_owner:
                    if lock_fd is not None:
                        _check_lock(skills_fd, lock_fd)
                    _require_exact_skill_entry(skills_fd, name, directory_stat.st_ino, _SnapshotFailure.CHANGED)
                    _require_single_main(skill_fd, _SnapshotFailure.CHANGED)
                    if (
                        _identity(os.fstat(current_owner)) != owner_identity
                        or _identity(os.stat("skills", dir_fd=current_owner, follow_symlinks=False)) != skills_identity
                        or _fingerprint(os.stat(name, dir_fd=skills_fd, follow_symlinks=False)) != directory_evidence
                        or _fingerprint(os.fstat(skill_fd)) != directory_evidence
                        or _fingerprint(os.stat(_MAIN_FILE, dir_fd=skill_fd, follow_symlinks=False)) != file_evidence
                        or _fingerprint(os.fstat(file_fd)) != file_evidence
                    ):
                        raise _SnapshotError(_SnapshotFailure.CHANGED)
            except OSError as error:
                raise _filesystem_failure(error, _SnapshotFailure.CHANGED) from None

        try:
            try:
                raw = _read_main(file_fd, expected.st_size)
                parsed = _parse_execution_skill(raw, name)
            except _SnapshotError as error:
                if error.reason is _SnapshotFailure.NOT_FOUND:
                    # A read or parse rejection may be the result of a concurrent edit.
                    revalidate()
                raise
            except OSError as error:
                raise _filesystem_failure(error, _SnapshotFailure.CHANGED) from None

            file_hash = hashlib.sha256(raw).hexdigest()
            revalidate()
            yield _SkillCapture(raw, file_hash, parsed, revalidate, check_replacement)
        finally:
            active = False


@dataclass(frozen=True, slots=True, repr=False)
class SkillRunSnapshot:
    """Verified execution input with no file handles or database references."""

    name: str
    version: int
    content: str
    execution_mode: str = "fork"
    allowed_tools: tuple[str, ...] = ()
    single_file: bool = True


def _verify_digest(resolver: ContextIntegrityResolver, user_id: int, captured: _SkillCapture) -> None:
    name = captured.parsed.name
    try:
        resolver.require_digest_allowed(
            skill_asset_id(user_id, name),
            current_digest=skill_digest(user_id, name, {_MAIN_FILE: captured.raw_bytes}),
            purpose="skill_execution",
        )
    except ContextIntegrityBlocked:
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND) from None
    except Exception:  # noqa: BLE001 - shared resolver failures must not expose asset details
        raise _SnapshotError(_SnapshotFailure.INTEGRITY_UNAVAILABLE) from None


def _reconcile(
    db: CharactersRAGDB, captured: _SkillCapture, directory: Path, deadline: float, stop: Event | None
) -> SkillRunSnapshot:
    parsed = captured.parsed
    name = parsed.name
    row = db.get_skill_registry(name, include_deleted=True)
    if row is not None and (row["deleted"] or not row["user_invocable"] or row["disable_model_invocation"]):
        raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
    captured.check_replacement(row["uuid"] if row else None)
    if parsed.context != "fork":
        raise _SnapshotError(_SnapshotFailure.REQUIRES_FORK)
    if parsed.allowed_tools:
        raise _SnapshotError(_SnapshotFailure.TOOLS_UNSUPPORTED)
    if parsed.model is not None:
        raise _SnapshotError(_SnapshotFailure.MODEL_SELECTOR_UNSUPPORTED)

    payload = {
        "name": name,
        "description": parsed.description or SkillParser.extract_first_paragraph(parsed.content),
        "argument_hint": parsed.argument_hint,
        "context": parsed.context,
        "allowed_tools": None,
        "model": None,
        "disable_model_invocation": False,
        "user_invocable": True,
        "directory_path": str(directory),
        "file_hash": captured.file_hash,
    }
    captured.revalidate()
    _remaining(deadline, stop)
    if row is None:
        uuid, version = db.insert_skill_registry(payload), 1
    else:
        uuid, version = row["uuid"], row["version"]
        if not uuid or type(version) is not int or version < 1 or row["name"] != name:
            raise _SnapshotError(_SnapshotFailure.CHANGED)
        if row["file_hash"] != captured.file_hash or row["directory_path"] != str(directory):
            db.update_skill_registry(name, payload, expected_version=version, expected_uuid=uuid)
            version += 1
    current = db.get_skill_registry(name, include_deleted=True)
    if (
        not current
        or current["deleted"]
        or not current["user_invocable"]
        or current["disable_model_invocation"]
        or (current["name"], current["uuid"], current["version"], current["file_hash"], current["directory_path"])
        != (name, uuid, version, captured.file_hash, str(directory))
    ):
        raise _SnapshotError(_SnapshotFailure.CHANGED)
    captured.check_replacement(uuid)
    captured.revalidate()
    _remaining(deadline, stop)
    return SkillRunSnapshot(name, version, parsed.content)


def load_skill_run_snapshot(
    *,
    user_id: int,
    db_path: Path,
    name: str,
    resolver: ContextIntegrityResolver | None,
    deadline: float,
    stop: Event | None = None,
) -> SkillRunSnapshot:
    """Capture, verify, reconcile and release synchronously on one worker."""
    from tldw_Server_API.app.core.DB_Management.chacha.skill_execution import skill_execution_transaction

    if type(user_id) is not int or user_id <= 0:
        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
    if resolver is None or resolver.boot_state.mode not in ("enforce", "hardened") or resolver.boot_state.degraded:
        raise _SnapshotError(_SnapshotFailure.INTEGRITY_UNAVAILABLE)
    try:
        _remaining(deadline, stop)
        owner = DatabasePaths.resolve_user_db_base_dir() / str(user_id)
        if db_path != owner / DatabasePaths.CHACHA_DB_NAME:
            raise _SnapshotError(_SnapshotFailure.UNAVAILABLE)
        with _capture_execution_skill(owner, name, deadline=deadline, stop=stop) as captured:
            if not captured.parsed.user_invocable or captured.parsed.disable_model_invocation:
                raise _SnapshotError(_SnapshotFailure.NOT_FOUND)
            _verify_digest(resolver, user_id, captured)
            _remaining(deadline, stop)
            with skill_execution_transaction(user_id, db_path, remaining=lambda: _remaining(deadline, stop)) as db:
                result = _reconcile(db, captured, owner / "skills" / name, deadline, stop)
            captured.revalidate()
        _remaining(deadline, stop)
        return result
    except _SnapshotError:
        raise
    except ConflictError:
        raise _SnapshotError(_SnapshotFailure.CHANGED) from None
    except Exception:  # noqa: BLE001 - contain backend and release failures at the worker boundary
        raise _SnapshotError(_SnapshotFailure.UNAVAILABLE) from None
