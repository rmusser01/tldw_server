"""Bounded read-only inventory for explicitly drained native root provisioning."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from configparser import Error as ConfigError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha import native_catalog_inventory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.content_backend import (
    get_content_backend,
    is_published_content_backend,
    load_content_db_settings,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_vector_publication import journal_path
from tldw_Server_API.app.core.DB_Management.Sync_DB import SYNC_DB_FILENAME
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeCatalogDescriptor,
    NativeStorageAuthority,
    managed_native_root,
)

from .native_storage_inventory_evidence import _verify_root_contents, prove_other_root_inventory

_UNPROVEN = "native_authority_inventory_unproven"
_MAX_FILES = 10000
_MAX_CATALOGS_PER_BACKEND = 1024
_MAX_SNAPSHOT_SECONDS = 30
_SQLITE_HEADER = b"SQLite format 3\0".hex()
# Deployment-wide default used by DocumentUploadDraftStore.
_SHARED_DOCUMENT_DRAFTS = "document_upload_drafts.db"
# Exact default relative paths of built-in stores, composed without calling
# DatabasePaths' creating accessors during the read-only inventory.
_MANAGED_CATALOGS = frozenset((
    Path(DatabasePaths.CHACHA_DB_NAME),
    Path(DatabasePaths.MEDIA_DB_NAME),
    Path(DatabasePaths.AUDIT_SUBDIR) / DatabasePaths.AUDIT_DB_NAME,
    Path(DatabasePaths.EVALUATIONS_SUBDIR) / DatabasePaths.EVALUATIONS_DB_NAME,
    Path(DatabasePaths.PROMPTS_SUBDIR) / DatabasePaths.PROMPTS_DB_NAME,
    Path(DatabasePaths.PROMPT_STUDIO_SUBDIR) / "prompt_studio.db",
    Path(DatabasePaths.WORKFLOWS_SUBDIR) / DatabasePaths.WORKFLOWS_DB_NAME,
    Path(DatabasePaths.WORKFLOWS_SUBDIR) / DatabasePaths.WORKFLOWS_SCHEDULER_DB_NAME,
    Path(DatabasePaths.CHROMA_SUBDIR) / "chroma.sqlite3",
    journal_path(Path(DatabasePaths.CHROMA_SUBDIR)),
    Path(DatabasePaths.VECTOR_STORE_SUBDIR) / "vector_store_meta.db",
    Path(DatabasePaths.VECTOR_STORE_SUBDIR) / "vector_store_batches.db",
    Path(DatabasePaths.VOICES_SUBDIR) / DatabasePaths.VOICE_REGISTRY_DB_NAME,
    Path(DatabasePaths.PERSONALIZATION_DB_NAME),
    Path(DatabasePaths.GUARDIAN_DB_NAME),
    Path(DatabasePaths.RESEARCH_SESSIONS_DB_NAME),
    Path(DatabasePaths.KANBAN_DB_NAME),
    Path(DatabasePaths.SLIDES_DB_NAME),
    Path(DatabasePaths.EXPLAINER_DB_NAME),
    Path(SYNC_DB_FILENAME),
    Path("ScheduledTasks.db"),
    Path("automation_message_store.db"),
    Path("orchestration.db"),
    Path("chat_videos") / "chat_videos_durable.db",
))
CatalogBindings = dict[Path, set[tuple[int | None, str | None]]]


@dataclass(frozen=True)
class _InventoryWitness:
    require_configuration: Callable[[], None]
    recheck: Callable[[NativeStorageAuthority], Awaitable[None]]

    def __call__(self) -> None:
        self.require_configuration()


def _catalog_routes(
    base: Path, routing: dict[str, tuple[dict[str, Any], ...]], *, host_id: str, postgres: bool,
) -> tuple[CatalogBindings, CatalogBindings, set[Path], set[str]]:
    """Use every retained pool incarnation and every immutable recorded catalog."""
    directories: CatalogBindings = defaultdict(set)
    recorded_sqlite: CatalogBindings = defaultdict(set)
    known_bindings = set()
    for owner in routing["owners"]:
        binding = (owner["user_id"], owner["user_pool_id"])
        known_bindings.add(binding)
        directory = DatabasePaths.resolve_user_base_directory(binding[0], base_dir_override=base)
        directories[directory].add(binding)

    required_sqlite = set()
    required_postgres = set()
    for record in routing["authority_locations"]:
        root = Path(record["canonical_root"])
        root.relative_to(base)
        if record["host_id"] != host_id or root.name != "chat_assets":
            raise ValueError(_UNPROVEN)
        directories[root.parent].add((record["user_id"], record["user_pool_id"]))
        has_postgres_record = False
        for descriptor in record["catalog_descriptors"]:
            if descriptor.backend == "postgres":
                required_postgres.add(descriptor.catalog_identity)
                has_postgres_record = True
                continue
            path = Path(descriptor.catalog_identity)
            path.relative_to(base)
            binding = (descriptor.owner_user_id, descriptor.owner_user_pool_id)
            if path == base / _SHARED_DOCUMENT_DRAFTS:
                if binding != (None, None):
                    raise ValueError(_UNPROVEN)
            else:
                if binding not in known_bindings:
                    raise ValueError(_UNPROVEN)
                recorded_sqlite[path].add(binding)
            required_sqlite.add(path)
        if not postgres:
            required_sqlite.add(root.parent / DatabasePaths.CHACHA_DB_NAME)
        elif not has_postgres_record:
            raise ValueError(_UNPROVEN)
    return directories, recorded_sqlite, required_sqlite, required_postgres


def _catalog_bindings(
    path: Path, directories: CatalogBindings, recorded_sqlite: CatalogBindings,
) -> set[tuple[int | None, str | None]]:
    owners = set(recorded_sqlite.get(path, ()))
    for directory in path.parents:
        bindings = directories.get(directory)
        if bindings and path.relative_to(directory) in _MANAGED_CATALOGS:
            owners.update(bindings)
    return owners


_HEADER_PROBE_LIMIT = 16 * 1024 * 1024
_HEADER_PROBE_SCRIPT = r"""
import json, os, stat, sys
limit = 16 * 1024 * 1024
fields = {"path", "device", "inode", "size", "mtime_ns"}
try:
    data = sys.stdin.buffer.read(limit + 1)
    if len(data) > limit:
        raise ValueError("probe_input_bound")
    request = json.loads(data)
    if set(request) != {"version", "files"} or request["version"] != "native-inventory-header-v1":
        raise ValueError("probe_input_shape")
    rows = request["files"]
    if type(rows) is not list or len(rows) > 10000:
        raise ValueError("probe_file_bound")
    result = []
    for row in rows:
        if type(row) is not dict or set(row) != fields or type(row["path"]) is not str:
            raise ValueError("probe_file_shape")
        if any(type(row[key]) is not int for key in fields - {"path"}):
            raise ValueError("probe_file_facts")
        fd = os.open(row["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            opened = os.fstat(fd)
            facts = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
            if not stat.S_ISREG(opened.st_mode) or facts != tuple(row[key] for key in ("device", "inode", "size", "mtime_ns")):
                raise ValueError("probe_identity_changed")
            header = os.read(fd, 16)
            after = os.fstat(fd)
            if facts != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError("probe_file_changed")
            result.append(dict(row, header=header.hex()))
        finally:
            os.close(fd)
    output = json.dumps({"version": "native-inventory-header-v1", "files": result}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
    if len(output) > limit:
        raise ValueError("probe_output_bound")
    sys.stdout.buffer.write(output)
except (OSError, ValueError, TypeError, KeyError, AttributeError):
    sys.exit(1)
"""


def _probe_catalog_headers(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read raw headers in one isolated process without dropping parent SQLite locks."""
    import subprocess  # nosec B404 -- Fixed isolated SQLite header probe.

    try:
        if len(files) > 10000:
            raise ValueError("probe_file_bound")
        request = execution_json({"version": "native-inventory-header-v1", "files": files}).encode("utf-8")
        if len(request) > _HEADER_PROBE_LIMIT:
            raise ValueError("probe_input_bound")
        # Fixed interpreter/script, no shell or application imports. run kills and
        # reaps its owned child on timeout; paths travel only as bounded JSON stdin.
        process = subprocess.run(  # nosec B603 -- Fixed interpreter and script, paths are only JSON data.
            [sys.executable, "-I", "-S", "-c", _HEADER_PROBE_SCRIPT],
            input=request,
            capture_output=True,
            check=True,
            timeout=30,
        )
        if len(process.stdout) > _HEADER_PROBE_LIMIT:
            raise ValueError("probe_output_bound")
        reply = json.loads(process.stdout)
        if (
            type(reply) is not dict
            or set(reply) != {"version", "files"}
            or reply["version"] != "native-inventory-header-v1"
            or type(reply["files"]) is not list
            or len(reply["files"]) != len(files)
            or execution_json(reply).encode("utf-8") + b"\n" != process.stdout
        ):
            raise ValueError("probe_output_shape")
        for expected, observed in zip(files, reply["files"], strict=True):
            if (
                type(observed) is not dict
                or set(observed) != {*expected, "header"}
                or any(
                    type(observed[key]) is not type(value) or observed[key] != value for key, value in expected.items()
                )
                or type(observed["header"]) is not str
                or len(observed["header"]) != 2 * min(expected["size"], 16)
                or len(observed["header"]) % 2
                or any(c not in "0123456789abcdef" for c in observed["header"])
            ):
                raise ValueError("probe_output_identity")
        return reply["files"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError) as exc:
        raise NativeStorageUnavailable("native_authority_inventory_unproven") from exc



def _file_identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _catalog_files(base: Path) -> tuple[list[tuple[Path, tuple[int, int, int, int]]], set[Path]]:
    """Distinguish SQLite catalogs by header before any SQLite handle touches sidecars."""
    initial = base.lstat()
    pending = [(base, initial.st_dev, initial.st_ino)]
    entries = 0
    files = []
    roots = set()
    while pending:
        directory, device, inode = pending.pop()
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            opened = os.fstat(fd)
            if (opened.st_dev, opened.st_ino) != (device, inode):
                raise ValueError(_UNPROVEN)
            if directory.name == "chat_assets" and directory.parent.parent == base:
                roots.add(directory)
            with os.scandir(fd) as scan:
                for entry in scan:
                    entries += 1
                    if entries > _MAX_FILES:
                        raise ValueError(_UNPROVEN)
                    path = directory / entry.name
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append((path, info.st_dev, info.st_ino))
                    elif stat.S_ISREG(info.st_mode):
                        files.append({
                            "path": str(path),
                            "device": info.st_dev,
                            "inode": info.st_ino,
                            "size": info.st_size,
                            "mtime_ns": info.st_mtime_ns,
                        })
                    else:
                        raise ValueError(_UNPROVEN)
        finally:
            os.close(fd)

    catalogs = []
    for observed in _probe_catalog_headers(files):
        path = Path(observed["path"])
        expected = tuple(observed[key] for key in ("device", "inode", "size", "mtime_ns"))
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or _file_identity(before) != expected:
            raise ValueError(_UNPROVEN)
        if observed["header"] == _SQLITE_HEADER:
            catalogs.append((path, expected))
        elif path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            raise ValueError(_UNPROVEN)
    if len(catalogs) > _MAX_CATALOGS_PER_BACKEND:
        raise ValueError(_UNPROVEN)
    return sorted(catalogs), roots


def _inspect_configured_catalogs(
    base: Path,
    directories: CatalogBindings,
    recorded_sqlite: CatalogBindings,
    required_sqlite: set[Path],
    required_postgres: set[str],
    backend: Any,
    inventory_role: str | None,
    target_sqlite: Path,
    expected_owner: tuple[str, str],
) -> tuple[list[dict[str, Any]], set[Path]]:
    with chacha_operation(independent=True):
        files, roots = _catalog_files(base)
        if not required_sqlite.issubset(path for path, _ in files):
            raise ValueError(_UNPROVEN)
        inspections = []
        budget = native_catalog_inventory.CatalogChainBudget()
        for path, expected in files:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or _file_identity(before) != expected:
                raise ValueError(_UNPROVEN)
            shared = path == base / _SHARED_DOCUMENT_DRAFTS
            if shared:
                user, pool = None, None
            else:
                owners = _catalog_bindings(path, directories, recorded_sqlite)
                if len(owners) != 1:
                    raise ValueError(_UNPROVEN)
                user, pool = next(iter(owners))
                if pool is None:
                    raise ValueError(_UNPROVEN)
            descriptor = NativeCatalogDescriptor(str(path), "sqlite", user, pool)
            inspection = native_catalog_inventory._inspect_sqlite_catalog(
                path, descriptor, expected_owner=expected_owner if backend is None and path == target_sqlite else None,
                budget=budget, allow_prepared=backend is None,
            )
            if shared and inspection["native_table_counts"]:
                raise ValueError(_UNPROVEN)
            after = path.lstat()
            if not stat.S_ISREG(after.st_mode) or _file_identity(after) != expected:
                raise ValueError(_UNPROVEN)
            inspections.append(inspection)
        if backend is not None:
            postgres = native_catalog_inventory._inspect_postgres_catalogs(
                backend, inventory_role=inventory_role, expected_owner=expected_owner, budget=budget,
            )
            seen = {item["descriptor"]["catalog_identity"] for item in postgres}
            if not postgres or len(postgres) > _MAX_CATALOGS_PER_BACKEND or not required_postgres.issubset(seen):
                raise ValueError(_UNPROVEN)
            inspections.extend(postgres)
        elif required_postgres:
            raise ValueError(_UNPROVEN)
    return inspections, roots


def _summarize(
    inspections: list[dict[str, Any]],
    other_proofs: list[list[dict[str, Any]]],
    native: AuthnzNativeStorageRepo,
    *,
    subject: FrozenChatSubject,
    host_id: str,
    canonical_root: str,
) -> str:
    """Encode exact catalog counts and only independently verified other-root chains."""
    catalogs = []
    for inspection, proofs in zip(inspections, other_proofs, strict=True):
        if set(inspection) != {
            "descriptor", "native_table_counts", "unqualified_file_count", "non_file_count", "chains", "terminal_chains",
        }:
            raise ValueError(_UNPROVEN)
        unknown = inspection["unqualified_file_count"]
        chains = inspection["chains"]
        terminals = inspection["terminal_chains"]
        if (
            type(unknown) is not int or unknown != 0 or type(chains) is not list or type(terminals) is not list
            or len(chains) + len(terminals) != len(proofs)
        ):
            raise ValueError(_UNPROVEN)
        catalogs.append({
            "descriptor": inspection["descriptor"],
            "native_table_counts": inspection["native_table_counts"],
            "target_count": 0,
            "unknown_count": 0,
            "non_file_count": inspection["non_file_count"],
            "proven_other": proofs,
        })
    catalogs.sort(key=lambda item: (item["descriptor"]["backend"], item["descriptor"]["catalog_identity"]))
    encoded = execution_json({
        "inventory_version": "native-catalog-inventory-v1",
        "user_id": subject.user_id,
        "user_pool_id": subject.user_pool_id,
        "host_id": host_id,
        "canonical_root": canonical_root,
        "catalogs": catalogs,
    })
    native._inventory(encoded, host_id=host_id, canonical_root=canonical_root, subject=subject)
    return encoded


async def inventory_native_catalogs_for_provisioning(
    *, subject: FrozenChatSubject, host_id: str, native: AuthnzNativeStorageRepo, inventory_role: str | None = None,
) -> tuple[str, _InventoryWitness]:
    """Read drained catalogs and retain a recheck for the exact configuration inspected."""
    try:
        base = DatabasePaths.resolve_user_db_base_dir()
        root = managed_native_root(subject.user_id)
        root.relative_to(base)
        canonical_root = str(root)
        native._validate_location(host_id, canonical_root, subject)
        if base.resolve(strict=True) != base:
            raise ValueError(_UNPROVEN)

        configuration = load_comprehensive_config()
        settings = load_content_db_settings(configuration)
        if settings.backend_type not in (BackendType.SQLITE, BackendType.POSTGRESQL):
            raise ValueError(_UNPROVEN)
        postgres = settings.backend_type == BackendType.POSTGRESQL
        backend = get_content_backend(configuration) if postgres else None
        if postgres and backend is None:
            raise ValueError(_UNPROVEN)

        def require_current_configuration() -> None:
            try:
                if (
                    DatabasePaths.resolve_user_db_base_dir() != base
                    or managed_native_root(subject.user_id) != root
                    or load_content_db_settings(load_comprehensive_config()) != settings
                    or (postgres and not is_published_content_backend(backend))
                ):
                    raise ValueError(_UNPROVEN)
            except (ConfigError, OSError, ValueError, TypeError, AttributeError):
                raise NativeStorageUnavailable(_UNPROVEN) from None

        routing = await native.read_native_catalog_owner_inventory()
        if not any(
            (owner["live_user_id"], owner["user_pool_id"], owner["owner_namespace_id"])
            == (subject.user_id, subject.user_pool_id, subject.owner_namespace_id)
            for owner in routing["owners"]
        ):
            raise ValueError(_UNPROVEN)
        directories, recorded_sqlite, required_sqlite, required_postgres = _catalog_routes(
            base, routing, host_id=host_id, postgres=postgres,
        )
        other_locations = tuple(row for row in routing["authority_locations"] if row["canonical_root"] != canonical_root)
        target_sqlite = root.parent / DatabasePaths.CHACHA_DB_NAME
        if not postgres:
            required_sqlite.add(target_sqlite)
        provider = sys.modules.get("tldw_Server_API.app.core.Character_Chat.chacha_db_provider")
        if provider is not None:
            # Cached handles can reveal an additional route that needs operator
            # attention. The configured and recorded locations supply coverage.
            for db in provider.snapshot_cached_chacha_db_instances():
                if db.backend_type == BackendType.POSTGRESQL:
                    if db.backend is not backend:
                        raise ValueError(_UNPROVEN)
                elif not _catalog_bindings(Path(db.db_path).resolve(), directories, recorded_sqlite):
                    raise ValueError(_UNPROVEN)
        async def capture(expected_routing: dict[str, tuple[dict[str, Any], ...]]) -> tuple[str, dict[str, tuple[str, ...]]]:
            require_current_configuration()
            deadline = time.monotonic() + _MAX_SNAPSHOT_SECONDS
            async with asyncio.timeout(_MAX_SNAPSHOT_SECONDS):
                inspections, roots = await asyncio.to_thread(
                    _inspect_configured_catalogs, base, directories, recorded_sqlite, required_sqlite, required_postgres,
                    backend, inventory_role, target_sqlite, (subject.client_id, subject.owner_namespace_id),
                )
                proofs, evidence = await prove_other_root_inventory(
                    inspections, roots - {root}, other_locations, native=native, host_id=host_id,
                    deadline=deadline,
                )
                encoded = _summarize(
                    inspections, proofs, native, subject=subject, host_id=host_id, canonical_root=canonical_root,
                )
                if await native.read_native_catalog_owner_inventory() != expected_routing:
                    raise ValueError(_UNPROVEN)
            require_current_configuration()
            return encoded, evidence

        original = await capture(routing)

        async def recheck(created: NativeStorageAuthority) -> None:
            try:
                current = await native.read_native_catalog_owner_inventory()
                prior = tuple(
                    row for row in current["authority_locations"] if row["authority_id"] != created.authority_id
                )
                if current["owners"] != routing["owners"] or prior != routing["authority_locations"]:
                    raise ValueError(_UNPROVEN)
                (target,) = (row for row in current["authority_locations"] if row["authority_id"] == created.authority_id)
                if (
                    target["state"], target["root_generation"], target["inventory_digest"], target["host_id"],
                    target["canonical_root"], target["user_id"], target["user_pool_id"], target["owner_namespace_id"],
                ) != (
                    "provisioning", created.root_generation, created.inventory_digest, host_id, canonical_root,
                    subject.user_id, subject.user_pool_id, subject.owner_namespace_id,
                ):
                    raise ValueError(_UNPROVEN)
                if await capture(current) != original:
                    raise ValueError(_UNPROVEN)
                await asyncio.to_thread(
                    _verify_root_contents, created, [], deadline=time.monotonic() + _MAX_SNAPSHOT_SECONDS,
                )
                require_current_configuration()
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, NativeStorageUnavailable):
                raise NativeStorageUnavailable(_UNPROVEN) from None

        return original[0], _InventoryWitness(require_current_configuration, recheck)
    except (ConfigError, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, NativeStorageUnavailable):
        raise NativeStorageUnavailable(_UNPROVEN) from None
