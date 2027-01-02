"""Durable named INI profiles and administrative config edits."""

from __future__ import annotations

import asyncio
import configparser
import io
import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.config_paths import resolve_config_file
from tldw_Server_API.app.core.exceptions import SetupLockTimeoutError
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.Setup import setup_manager
from tldw_Server_API.app.services.admin_system_ops_service import publish_admin_file

_PROFILES_FILE = os.getenv("TLDW_CONFIG_PROFILES_FILE", "Databases/config_profiles.json")
Sections = dict[str, dict[str, str]]


class _MissingProfile(LookupError):
    """A named restore target was absent inside the lock."""


class ConfigProfileError(RuntimeError):
    """A profile or configuration could not be safely read or published."""


class ConfigProfileInputError(ConfigProfileError):
    """The submitted INI options fail ordinary ConfigParser validation."""


def _restrict_windows_acl(path: Path, *, directory: bool = False) -> None:
    """Protect a Windows snapshot or its empty staging directory before use."""
    if sys.platform != "win32":
        raise ConfigProfileError("Private Windows ACL unavailable")
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    convert.restype = wintypes.BOOL
    get_dacl = security.GetSecurityDescriptorDacl
    get_dacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.BOOL),
    ]
    get_dacl.restype = wintypes.BOOL
    apply = security.SetNamedSecurityInfoW
    apply.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    apply.restype = wintypes.DWORD
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    # Protected DACL: owner rights and Local System. Inherit onto staged children.
    inheritance = "OICI" if directory else ""
    descriptor = ctypes.c_void_p()
    acl = f"D:P(A;{inheritance};FA;;;OW)(A;{inheritance};FA;;;SY)"
    if not convert(acl, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        dacl = ctypes.c_void_p()
        present, defaulted = wintypes.BOOL(), wintypes.BOOL()
        if not get_dacl(descriptor, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not present or not dacl:
            raise ConfigProfileError("Private Windows ACL unavailable")
        # SE_FILE_OBJECT; PROTECTED_DACL_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION.
        error = apply(str(path), 1, 0x80000004, None, None, dacl, None)
        if error:
            raise ctypes.WinError(error)
    finally:
        kernel.LocalFree(descriptor)


def _publish(path: Path, payload: bytes, *, mode: int | None = None) -> None:
    if os.name == "nt":
        # A POSIX mode on mkstemp alone cannot set a Windows ACL. Harden an
        # empty directory first so the file inherits protection at creation.
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            staging = Path(directory)
            _restrict_windows_acl(staging, directory=True)
            publish_admin_file(
                path, payload, staging_dir=staging, protect_staged_file=lambda p, _fd: _restrict_windows_acl(p)
            )
    else:
        publish_admin_file(
            path,
            payload,
            mode=mode,
            protect_staged_file=(lambda _p, fd: _protect_posix_descriptor(fd)) if mode is None else None,
        )


def _publish_ini(path: Path, text: str) -> None:
    """Retain the protected staging directory on Windows and directory sync on POSIX."""
    _publish(path, text.encode("utf-8"), mode=stat.S_IMODE(path.stat().st_mode))


def _protect_posix_descriptor(fd: int) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid():
        raise ConfigProfileError("Configuration profile store must belong to the service account")
    if stat.S_IMODE(info.st_mode) != 0o600:
        os.fchmod(fd, 0o600)
        if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
            raise ConfigProfileError("Could not restrict configuration profile permissions")
        os.fsync(fd)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigProfileError("Duplicate key in configuration profile store")
        result[key] = value
    return result


def _read_profiles(path: Path) -> dict[str, dict[str, Any]]:
    try:
        if os.name == "nt":
            if path.is_symlink() or path.is_dir():
                raise ConfigProfileError("Configuration profile store must be a regular file")
            _restrict_windows_acl(path)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return {}
    with os.fdopen(fd, encoding="utf-8") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ConfigProfileError("Configuration profile store must be a regular file")
        if os.name == "posix":
            _protect_posix_descriptor(fd)
        profiles = json.load(stream, object_pairs_hook=_unique_keys)
    if not isinstance(profiles, dict):
        raise ConfigProfileError("Invalid configuration profile store")
    for profile in profiles.values():
        if not isinstance(profile, dict) or not isinstance(profile.get("sections"), dict):
            raise ConfigProfileError("Invalid configuration profile record")
        if any(not isinstance(profile.get(key, ""), str) for key in ("name", "description", "created_at")):
            raise ConfigProfileError("Invalid configuration profile metadata")
        if profile.get("sections_format") not in (None, "raw_ini"):
            raise ConfigProfileError("Unsupported configuration profile format")
        for values in profile["sections"].values():
            if not isinstance(values, dict) or any(not isinstance(value, str) for value in values.values()):
                raise ConfigProfileError("Invalid configuration profile section")
    return profiles


def _new_profile(name: str, sections: Sections, description: str, *, raw: bool = False) -> dict[str, Any]:
    profile = {
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": description,
        "sections": sections,
    }
    if raw:
        profile["sections_format"] = "raw_ini"
    return profile


def _read_ini(path: Path) -> configparser.ConfigParser:
    # Treat [DEFAULT] as a normal named section for capture. This keeps explicit
    # overrides, template expressions and escaped percent signs exactly as written.
    parser = configparser.ConfigParser(interpolation=None, default_section="")
    with path.open(encoding="utf-8") as stream:
        parser.read_file(stream)
    return parser


def _sections(parser: configparser.ConfigParser) -> Sections:
    return {section: dict(parser.items(section, raw=True)) for section in parser.sections()}


def _serialize(parser: configparser.ConfigParser) -> str:
    output = io.StringIO()
    parser.write(output)
    return output.getvalue()


def _validate_ini_changes(changes: Sections) -> None:
    for section_name, options in changes.items():
        if not isinstance(section_name, str) or not section_name.strip() or any(ch in section_name for ch in "\r\n]\x00"):
            raise ConfigProfileInputError("Invalid INI section or value")
        for option_name, value in options.items():
            if not isinstance(option_name, str) or not option_name.strip() or any(ch in option_name for ch in "\r\n=:\x00"):
                raise ConfigProfileInputError("Invalid INI section or value")
            if not isinstance(value, str) or "\x00" in value:
                raise ConfigProfileInputError("Invalid INI section or value")
            # Universal newline parsing otherwise treats a bare CR as a new line.
            if "\r" in value.replace("\r\n", "\n"):
                raise ConfigProfileInputError("Invalid INI section or value")
    try:
        configparser.ConfigParser().read_dict(changes)
    except (ValueError, configparser.Error):
        raise ConfigProfileInputError("Invalid INI section or value") from None


def _validate_rendered_changes(effective: configparser.ConfigParser, changes: Sections) -> None:
    """Check interpolation and reject multiline values the INI reader cannot preserve."""
    for section, options in changes.items():
        for key, value in options.items():
            effective.get(section, key)
            # Compare the template itself, before interpolation expands references and %%.
            if "\n" in value and effective.get(section, key, raw=True) != value.replace("\r\n", "\n"):
                raise ValueError("Lossy multiline INI value")


@contextmanager
def _locked_profiles() -> Iterator[tuple[Path, dict[str, dict[str, Any]]]]:
    path = Path(_PROFILES_FILE)
    try:
        with FileLock(path.with_name(path.name + ".lock"), timeout=5):
            yield path, _read_profiles(path)
    except (OSError, ValueError, configparser.Error, LockAcquisitionError, SetupLockTimeoutError, RecursionError):
        # Parser and filesystem exceptions can include raw input. Only the
        # sanitized operation error belongs in HTTP responses and server logs.
        raise ConfigProfileError("Configuration profile operation failed") from None


def _save_profiles(path: Path, profiles: dict[str, dict[str, Any]]) -> None:
    _publish(path, json.dumps(profiles, indent=2).encode("utf-8"))


class ConfigProfileStore:
    """Serialize read-modify-publish operations across workers sharing the configured file."""

    async def list_profiles(self) -> list[dict[str, Any]]:
        def read():
            with _locked_profiles() as (_, profiles):
                result = [
                    {
                        "name": name,
                        "description": p.get("description", ""),
                        "created_at": p.get("created_at", ""),
                        "section_count": len(p["sections"])
                        - int(p.get("sections_format") == "raw_ini" and "DEFAULT" in p["sections"]),
                    }
                    for name, p in profiles.items()
                ]
                return sorted(result, key=lambda item: item["created_at"], reverse=True)

        return await asyncio.to_thread(read)

    async def get_profile(self, name: str) -> dict[str, Any] | None:
        def read():
            with _locked_profiles() as (_, profiles):
                profile = profiles.get(name)
                if profile is None or profile.get("sections_format") != "raw_ini":
                    return profile
                # Admin detail historically exposes interpolated section values.
                raw = configparser.ConfigParser(interpolation=None, default_section="")
                raw.read_dict(profile["sections"])
                effective = configparser.ConfigParser()
                effective.read_string(_serialize(raw))
                result = dict(profile)
                del result["sections_format"]
                result["sections"] = {s: dict(effective.items(s)) for s in effective.sections()}
                return result

        return await asyncio.to_thread(read)

    async def delete_profile(self, name: str) -> bool:
        def delete():
            with _locked_profiles() as (path, profiles):
                if name not in profiles:
                    return False
                del profiles[name]
                _save_profiles(path, profiles)
                return True

        return await asyncio.to_thread(delete)

    async def save_profile(self, name: str, sections: Sections, description: str = "") -> dict[str, Any]:
        def save():
            with _locked_profiles() as (path, profiles):
                profiles[name] = _new_profile(name, sections, description)
                _save_profiles(path, profiles)
                return profiles[name]

        return await asyncio.to_thread(save)

    async def snapshot_current_config(self, name: str, description: str = "") -> dict[str, Any]:
        def snapshot():
            with _locked_profiles() as (path, profiles):
                sections = _sections(_read_ini(resolve_config_file()))
                profiles[name] = _new_profile(name, sections, description, raw=True)
                _save_profiles(path, profiles)
                return profiles[name]

        return await asyncio.to_thread(snapshot)

    async def export_config(self) -> dict[str, Any]:
        def export():
            parser = configparser.ConfigParser()
            try:
                with resolve_config_file().open(encoding="utf-8") as stream:
                    parser.read_file(stream)
                sections = {name: dict(parser.items(name)) for name in parser.sections()}
            except (OSError, ValueError, configparser.Error):
                raise ConfigProfileError("Configuration export failed") from None
            return {"sections": sections, "exported_at": datetime.now(timezone.utc).isoformat()}

        return await asyncio.to_thread(export)

    def _edit_config(
        self,
        changes: Sections,
        *,
        restore: str | None = None,
        section: str | None = None,
    ) -> dict[str, Any]:
        # Always lock the profile store before the INI. Setup takes only the latter.
        with (
            _locked_profiles() as (path, profiles),
            setup_manager.locked_config_path(resolve_config_file()) as ini_path,
        ):
            if restore is not None and restore not in profiles:
                raise _MissingProfile
            current = _read_ini(ini_path)
            before = _sections(current)
            if restore is not None:
                target = profiles[restore]
                changes = target["sections"]
                if target.get("sections_format") != "raw_ini":
                    # Historical profiles stored interpolated values, including literal %.
                    changes = {
                        s: {k: v.replace("%", "%%") for k, v in options.items()} for s, options in changes.items()
                    }
                current = configparser.ConfigParser(interpolation=None, default_section="")
                name = f"pre_restore_{restore}"
                description = f"Auto-snapshot before restoring profile '{restore}'"
            elif section is not None:
                name = f"pre_edit_{section}"
                description = f"Auto-snapshot before editing section [{section}]"
            else:
                name, description = "pre_import", "Auto-snapshot before config import"

            if restore is None:
                # The edit/import API accepts normal ConfigParser.set syntax.
                # Validate only supplied values; raw snapshots may contain older syntax.
                _validate_ini_changes(changes)
                output = setup_manager.render_config_changes(ini_path, changes)
            else:
                current.read_dict(changes)
                output = _serialize(current)
            response = {"updated_sections": list(changes), "imported_at": datetime.now(timezone.utc).isoformat()}
            remote_access = None
            try:
                effective = configparser.ConfigParser()
                effective.read_file(io.StringIO(output, newline=None))
                if restore is None:
                    _validate_rendered_changes(effective, changes)
                    if section is not None:
                        response = dict(effective.items(section))
                field = setup_manager.REMOTE_ACCESS_FIELD
                if restore is not None or any(k.lower() == field for k in changes.get(setup_manager.SETUP_SECTION, {})):
                    try:
                        remote_access = effective.getboolean(setup_manager.SETUP_SECTION, field, fallback=False)
                    except ValueError:
                        if restore is None:
                            raise
                        remote_access = False
            except (ValueError, configparser.Error):
                raise ConfigProfileInputError("Invalid INI section or value") from None

            # Keep the public latest-snapshot name and retain its predecessor in
            # the same private store. The profile lock covers both changes.
            if name in profiles:
                archived = f"rollback_{uuid4().hex}"
                while archived in profiles:
                    archived = f"rollback_{uuid4().hex}"
                profiles[archived] = {**profiles[name], "name": archived}
            profiles[name] = _new_profile(name, before, description, raw=True)
            _save_profiles(path, profiles)
            setup_manager.commit_config(ini_path, output, publisher=_publish_ini, remote_access=remote_access)
            return response

    async def update_config_section(self, section: str, values: dict[str, str]) -> dict[str, Any]:
        return await asyncio.to_thread(self._edit_config, {section: values}, section=section)

    async def import_config(self, sections: Sections) -> dict[str, Any]:
        return await asyncio.to_thread(self._edit_config, sections)

    async def restore_profile(self, name: str) -> dict[str, Any] | None:
        try:
            return await asyncio.to_thread(self._edit_config, {}, restore=name)
        except _MissingProfile:
            return None


_store = ConfigProfileStore()


async def get_config_profile_store() -> ConfigProfileStore:
    """Return the stateless service for the configured profile file."""
    return _store
