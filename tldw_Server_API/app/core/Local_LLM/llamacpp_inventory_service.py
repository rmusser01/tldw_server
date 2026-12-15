from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.config import load_comprehensive_config, refresh_config_cache
from tldw_Server_API.app.core.Local_LLM import handler_utils
from tldw_Server_API.app.core.Local_LLM.llamacpp_admin_schemas import (
    LlamaCppAsset,
    LlamaCppAssetImportPreviewResponse,
    LlamaCppAssetMetadata,
    LlamaCppAssetsResponse,
    LlamaCppInventoryItem,
    LlamaCppInventoryResponse,
    LlamaCppModelMetadata,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_config_lock import LockAcquisitionError, llamacpp_config_write_lock
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ModelNotFoundError, ServerError
from tldw_Server_API.app.core.Setup import setup_manager

_QUANT_RE = re.compile(r"(?:^|[-_.])(Q\d(?:_[A-Z0-9]+)*|F16|F32|BF16|IQ\d_[A-Z0-9_]+)(?:[-_.]|$)", re.IGNORECASE)
_PARAM_RE = re.compile(r"(?:^|[-_.])(\d+(?:\.\d+)?[bm])(?:[-_.]|$)", re.IGNORECASE)
_CTX_RE = re.compile(r"(?:^|[-_.])(?:ctx|context)[-_.]?(\d{3,6})(?:[-_.]|$)", re.IGNORECASE)
_REGISTERED_PATH_DELIMITERS = {",", os.pathsep}
_ASSET_SOURCE_ORDER = {"registered_path": 0, "models_dir": 1, "imported_folder": 2}
_ASSET_KIND_ORDER = {"folder": 0, "gguf": 1, "mmproj": 2, "unknown": 3}
_PAIRING_DROP_TOKENS = {
    "bf16",
    "f16",
    "f32",
    "gguf",
    "mmproj",
    "projector",
}


def model_id_for_path(path: Path) -> str:
    """Return the stable inventory ID for a canonical local GGUF path."""
    canonical = str(_canonical_path(path, "Model"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"gguf:{digest}"


def asset_id_for_path(path: Path, kind: str) -> str:
    """Return the stable local asset ID for a canonical path and asset kind."""
    normalized_kind = str(kind).strip().lower() or "unknown"
    canonical = str(_canonical_path(path, "Asset"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"{normalized_kind}:{digest}"


def scan_assets(
    config_state: dict[str, Any] | None = None, limit: int = 500, *, allowed_bases: list[Path] | None = None,
) -> LlamaCppAssetsResponse:
    """Return a bounded local llama.cpp asset inventory."""
    saved_config = _saved_config_from_state(config_state)
    models_dir = _optional_path(saved_config.get("models_dir"))
    registered_paths = _path_list(saved_config.get("registered_model_paths"))
    imported_folders = _path_list(saved_config.get("imported_asset_folders"))
    if allowed_bases is None:
        allowed_bases = _allowed_bases_for_config(saved_config)
    warnings: list[str] = []
    assets: list[LlamaCppAsset] = []
    seen_ids: set[str] = set()
    scan_limited = False
    walk = _InventoryWalk(limit, warnings, "Asset")

    def include(asset: LlamaCppAsset | None) -> bool:
        """Return false only when a distinct asset would exceed the output cap."""
        if asset is None or asset.asset_id in seen_ids:
            return True
        if len(assets) >= limit:
            return False
        assets.append(asset)
        seen_ids.add(asset.asset_id)
        return True

    def scan_folder(folder: Path, source: str) -> bool:
        for path in walk.files(folder):
            asset = _asset_for_path(path, source=source, allowed_bases=allowed_bases, warnings=warnings)
            if not include(asset):
                return False
        return True

    for path in registered_paths:
        if not include(_asset_for_path(path, source="registered_path", allowed_bases=allowed_bases, warnings=warnings)):
            scan_limited = True
            break

    if models_dir is None:
        warnings.append("LlamaCpp.models_dir is not configured; only registered asset paths and imported folders were checked.")
    elif not models_dir.exists():
        warnings.append(f"Configured models_dir '{models_dir}' does not exist.")
    elif not models_dir.is_dir():
        warnings.append(f"Configured models_dir '{models_dir}' is not a directory.")
    elif not scan_limited:
        scan_limited = not scan_folder(models_dir, "models_dir")

    for folder in imported_folders:
        if scan_limited:
            break
        folder_asset = _folder_asset_for_path(folder, allowed_bases=allowed_bases)
        if not include(folder_asset):
            scan_limited = True
            break
        if folder_asset.resolved_path and not folder_asset.warnings:
            scan_limited = not scan_folder(Path(folder_asset.resolved_path), "imported_folder")

    _attach_mmproj_candidates(assets)
    assets.sort(
        key=lambda asset: (
            _ASSET_SOURCE_ORDER.get(asset.source, 99),
            _ASSET_KIND_ORDER.get(asset.kind, 99),
            asset.display_name.lower(),
            asset.resolved_path or asset.path,
        )
    )
    return LlamaCppAssetsResponse(assets=assets, warnings=warnings, scan_limited=scan_limited or walk.limited)


def scan_inventory(config_state: dict[str, Any] | None = None, limit: int = 500) -> LlamaCppInventoryResponse:
    """Return a bounded GGUF inventory from configured and registered local paths."""
    saved_config = _saved_config_from_state(config_state)
    models_dir = _optional_path(saved_config.get("models_dir"))
    registered_paths = _path_list(saved_config.get("registered_model_paths"))
    warnings: list[str] = []
    items: list[LlamaCppInventoryItem] = []
    seen_ids: set[str] = set()
    scan_limited = False

    allowed_bases = _allowed_bases_for_config(saved_config)
    for path in registered_paths:
        if _is_projector_asset_path(path):
            continue
        item = _item_for_path(path, source="registered_path", allowed_bases=allowed_bases, warnings=warnings)
        if item is None:
            continue
        if item.model_id not in seen_ids:
            items.append(item)
            seen_ids.add(item.model_id)

    walk = _InventoryWalk(limit, warnings, "Model")
    if models_dir is None:
        warnings.append("LlamaCpp.models_dir is not configured; only registered model paths were checked.")
    elif not models_dir.exists():
        warnings.append(f"Configured models_dir '{models_dir}' does not exist.")
    elif not models_dir.is_dir():
        warnings.append(f"Configured models_dir '{models_dir}' is not a directory.")
    else:
        for path in walk.files(models_dir):
            if _asset_kind_for_path(path) != "gguf":
                continue
            item = _item_for_path(path, source="models_dir", allowed_bases=allowed_bases, warnings=warnings)
            if item is None or item.model_id in seen_ids:
                continue
            if len(items) >= limit:
                scan_limited = True
                break
            items.append(item)
            seen_ids.add(item.model_id)

    items.sort(key=lambda item: (item.source != "registered_path", item.basename.lower(), item.path))
    return LlamaCppInventoryResponse(models=items, warnings=warnings, scan_limited=scan_limited or walk.limited)


def register_model_path(path: Path) -> LlamaCppInventoryItem:
    """Persist a local registered model path and return its inventory representation.

    Registration only persists paths under the configured models_dir or
    allowed_paths. Missing or non-GGUF paths within those roots are saved and
    reported with warnings so operators can correct them from the WebUI.
    Unresolvable paths are rejected because they cannot get a deterministic safe
    ID and should not be persisted.
    """
    canonical = _canonical_path(path, "Registered model")
    _validate_registered_path_for_config(canonical)
    try:
        with llamacpp_config_write_lock():
            saved_config = _read_saved_config()
            allowed_bases = _allowed_bases_for_config(saved_config)
            if not allowed_bases or not handler_utils.is_path_allowed(canonical, allowed_bases):
                raise ServerError("Registered model path is outside allowed llama.cpp paths.")
            existing = _path_list(saved_config.get("registered_model_paths"))
            existing_by_id: dict[str, Path] = {}
            for item in existing:
                try:
                    existing_canonical = _canonical_path(item, "Registered model")
                    existing_by_id[model_id_for_path(existing_canonical)] = existing_canonical
                except ServerError:
                    existing_by_id[_unresolved_path_key(item)] = item.expanduser()
            existing_by_id.setdefault(model_id_for_path(canonical), canonical)

            registered_value = ", ".join(str(item) for item in existing_by_id.values())
            setup_manager.update_config({"LlamaCpp": {"registered_model_paths": registered_value}})
            refresh_config_cache()
    except Exception as exc:
        if isinstance(exc, LockAcquisitionError):
            raise ServerError("Failed to acquire the llama.cpp config write lock.") from exc
        if isinstance(exc, ServerError):
            raise
        raise ServerError("Failed to persist registered llama.cpp model path.") from exc

    saved_config["registered_model_paths"] = [registered_value]
    allowed_bases = _allowed_bases_for_config(saved_config)
    item = _item_for_path(canonical, source="registered_path", allowed_bases=allowed_bases)
    if item is None:
        raise ServerError("Registered model path could not be resolved.")
    return item


def register_asset_path(path: Path) -> LlamaCppAsset:
    """Persist a local registered asset path and return its asset representation."""
    canonical = _canonical_path(path, "Registered asset")
    _validate_path_for_config(canonical, "registered_model_paths", "Registered asset path")
    try:
        with llamacpp_config_write_lock():
            saved_config = _read_saved_config()
            allowed_bases = _allowed_bases_for_config(saved_config)
            if not allowed_bases or not handler_utils.is_path_allowed(canonical, allowed_bases):
                raise ServerError("Registered asset path is outside allowed llama.cpp paths.")
            existing = _path_list(saved_config.get("registered_model_paths"))
            existing_by_id: dict[str, Path] = {}
            for item in existing:
                try:
                    existing_canonical = _canonical_path(item, "Registered asset")
                    existing_by_id[asset_id_for_path(existing_canonical, _asset_kind_for_path(existing_canonical))] = (
                        existing_canonical
                    )
                except ServerError:
                    existing_by_id[_unresolved_path_key(item)] = item.expanduser()
            existing_by_id.setdefault(asset_id_for_path(canonical, _asset_kind_for_path(canonical)), canonical)

            registered_value = ", ".join(str(item) for item in existing_by_id.values())
            setup_manager.update_config({"LlamaCpp": {"registered_model_paths": registered_value}})
            refresh_config_cache()
    except Exception as exc:
        if isinstance(exc, LockAcquisitionError):
            raise ServerError("Failed to acquire the llama.cpp config write lock.") from exc
        if isinstance(exc, ServerError):
            raise
        raise ServerError("Failed to persist registered llama.cpp asset path.") from exc

    saved_config["registered_model_paths"] = [registered_value]
    allowed_bases = _allowed_bases_for_config(saved_config)
    asset = _asset_for_path(canonical, source="registered_path", allowed_bases=allowed_bases)
    if asset is None:
        raise ServerError("Registered asset path could not be resolved.")
    return asset


def import_asset_folder(path: Path) -> LlamaCppAsset:
    """Register an existing allowlisted local folder for asset scanning."""
    canonical = _canonical_path(path, "Imported asset folder")
    _validate_path_for_config(canonical, "imported_asset_folders", "Imported asset folder")
    if not canonical.exists():
        raise ServerError("Imported asset folder does not exist.")
    if not canonical.is_dir():
        raise ServerError("Imported asset path is not a folder.")

    try:
        with llamacpp_config_write_lock():
            saved_config = _read_saved_config()
            allowed_bases = _allowed_bases_for_config(saved_config)
            if not allowed_bases or not handler_utils.is_path_allowed(canonical, allowed_bases):
                raise ServerError("Imported asset folder is outside allowed llama.cpp paths.")
            existing = _path_list(saved_config.get("imported_asset_folders"))
            existing_by_id: dict[str, Path] = {}
            for item in existing:
                try:
                    existing_canonical = _canonical_path(item, "Imported asset folder")
                    existing_by_id[asset_id_for_path(existing_canonical, "folder")] = existing_canonical
                except ServerError:
                    existing_by_id[_unresolved_path_key(item)] = item.expanduser()
            existing_by_id.setdefault(asset_id_for_path(canonical, "folder"), canonical)

            imported_value = ", ".join(str(item) for item in existing_by_id.values())
            setup_manager.update_config({"LlamaCpp": {"imported_asset_folders": imported_value}})
            refresh_config_cache()
    except Exception as exc:
        if isinstance(exc, LockAcquisitionError):
            raise ServerError("Failed to acquire the llama.cpp config write lock.") from exc
        if isinstance(exc, ServerError):
            raise
        raise ServerError("Failed to persist imported llama.cpp asset folder.") from exc

    saved_config["imported_asset_folders"] = [imported_value]
    allowed_bases = _allowed_bases_for_config(saved_config)
    return _folder_asset_for_path(canonical, allowed_bases=allowed_bases)


def preview_import_asset_folder(path: Path, *, limit: int = 500) -> LlamaCppAssetImportPreviewResponse:
    """Return a bounded, non-mutating preview for an allowlisted asset folder."""
    canonical = _canonical_path(path, "Imported asset folder")
    _validate_path_for_config(canonical, "imported_asset_folders", "Imported asset folder")
    if not canonical.exists():
        raise ServerError("Imported asset folder does not exist.")
    if not canonical.is_dir():
        raise ServerError("Imported asset path is not a folder.")

    allowed_bases = _allowed_bases_for_config(_read_saved_config())
    _validate_allowed_asset_path(canonical, allowed_bases, "Imported asset folder")

    warnings: list[str] = []
    assets: list[LlamaCppAsset] = []
    seen_ids: set[str] = set()
    scan_limited = False
    asset_limit = max(limit, 0)
    folder_asset = _folder_asset_for_path(canonical, allowed_bases=allowed_bases)

    walk = _InventoryWalk(asset_limit, warnings, "Asset")
    for candidate in walk.files(canonical):
        asset = _asset_for_path(
            candidate,
            source="imported_folder",
            allowed_bases=allowed_bases,
            warnings=warnings,
        )
        if asset is None or asset.asset_id in seen_ids:
            continue
        if len(assets) >= asset_limit:
            scan_limited = True
            break
        seen_ids.add(asset.asset_id)
        assets.append(asset)

    _attach_mmproj_candidates(assets)
    assets.sort(
        key=lambda asset: (
            _ASSET_KIND_ORDER.get(asset.kind, 99),
            asset.display_name.lower(),
            asset.resolved_path or asset.path,
        )
    )
    return LlamaCppAssetImportPreviewResponse(
        folder=folder_asset,
        assets=assets,
        asset_counts=_asset_counts(assets),
        warnings=warnings,
        scan_limited=scan_limited or walk.limited,
        will_persist=False,
    )


def _validate_registered_path_for_config(path: Path) -> None:
    _validate_path_for_config(path, "registered_model_paths", "Registered model path")


def _validate_path_for_config(path: Path, field: str, label: str) -> None:
    text = str(path)
    try:
        setup_manager.validate_config_value_single_line("LlamaCpp", field, text)
    except ValueError as exc:
        raise ServerError(f"{label} contains unsupported config characters.") from exc
    if any(delimiter in text for delimiter in _REGISTERED_PATH_DELIMITERS):
        raise ServerError(f"{label} contains unsupported list delimiter characters.")


def resolve_model_id(model_id: str) -> Path:
    """Resolve a stable inventory model_id to a canonical local path."""
    wanted = str(model_id).strip()
    if not wanted:
        raise ModelNotFoundError("Model ID is required.")

    saved_config = _read_saved_config()
    allowed_bases = _allowed_bases_for_config(saved_config)
    inventory = scan_inventory(limit=500)
    for item in inventory.models:
        if item.model_id == wanted:
            path = _canonical_path(Path(item.path), "Model")
            if path.suffix.lower() != ".gguf" or _asset_kind_for_path(path) != "gguf" or not path.is_file():
                raise ModelNotFoundError(f"Model ID {wanted} does not reference an available GGUF file.")
            if not allowed_bases or not handler_utils.is_path_allowed(path, allowed_bases):
                raise ServerError("Model path is outside allowed llama.cpp paths.")
            return path
    raise ModelNotFoundError(f"Model ID {wanted} was not found in the llama.cpp inventory.")


@dataclass
class AssetResolutionContext:
    """Inventory IDs and validation roots for a single metadata response."""

    by_id: dict[str, LlamaCppAsset] = field(default_factory=dict)
    allowed_bases: list[Path] = field(default_factory=list)

    def scan(self) -> bool:
        """Read policy once, index the first occurrence of each ID, and return truncation."""
        config = _read_saved_config()
        self.allowed_bases = _allowed_bases_for_config(config)
        result = scan_assets({"saved_config": config}, allowed_bases=self.allowed_bases)
        for asset in result.assets:
            self.by_id.setdefault(asset.asset_id, asset)
        return result.scan_limited

    def resolve_path(self, raw_path: str | Path, expected_kind: str, label: str) -> Path:
        """Recheck the actual path against this response's configuration."""
        return resolve_asset_path(raw_path, expected_kind=expected_kind, label=label, allowed_bases=self.allowed_bases)


AssetLookup = list[LlamaCppAsset] | AssetResolutionContext


def resolve_asset_id(
    asset_id: str,
    expected_kind: str | None = None,
    assets: AssetLookup | None = None,
) -> LlamaCppAsset:
    """Resolve a stable asset inventory ID to an available local asset."""
    wanted = str(asset_id or "").strip()
    if not wanted:
        raise ModelNotFoundError("Asset ID is required.")
    normalized_kind = str(expected_kind or "").strip().lower() or None
    if isinstance(assets, AssetResolutionContext):
        asset = assets.by_id.get(wanted)
        allowed_bases = assets.allowed_bases
    else:
        search_pool = assets if assets is not None else scan_assets().assets
        asset = next((item for item in search_pool if item.asset_id == wanted), None)
        allowed_bases = _allowed_bases_for_config(_read_saved_config())
    if asset is None:
        raise ModelNotFoundError(f"Asset ID {wanted} was not found.")
    if normalized_kind and asset.kind != normalized_kind:
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference a {normalized_kind} asset."
        )
    if not asset.resolved_path:
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference an available local asset."
        )
    path = _canonical_path(Path(asset.resolved_path), "Asset")
    if not path.exists():
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference an available local asset."
        )
    if asset.kind in {"gguf", "mmproj"} and not path.is_file():
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference an available local asset."
        )
    if asset.kind == "folder" and not path.is_dir():
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference an available local asset."
        )
    if (
        normalized_kind in {"gguf", "mmproj"}
        and _asset_kind_for_path(path) != normalized_kind
    ):
        raise ModelNotFoundError(
            f"Asset ID {wanted} does not reference a {normalized_kind} asset."
        )
    _validate_allowed_asset_path(path, allowed_bases, "Asset path")
    return asset.model_copy(update={"resolved_path": str(path)})


def resolve_asset_path(
    raw_path: str | Path,
    expected_kind: str,
    *,
    label: str = "Asset",
    allowed_bases: list[Path] | None = None,
) -> Path:
    """Resolve and validate a local llama.cpp asset path."""
    normalized_kind = str(expected_kind or "").strip().lower()
    path = _canonical_path(Path(raw_path), label)
    if not normalized_kind:
        raise ModelNotFoundError(f"{label} path requires an expected asset kind.")
    if normalized_kind == "folder":
        if not path.is_dir():
            raise ModelNotFoundError(
                f"{label} path does not reference an available folder."
            )
    else:
        if not path.is_file():
            raise ModelNotFoundError(
                f"{label} path does not reference an available local file."
            )
        if _asset_kind_for_path(path) != normalized_kind:
            raise ModelNotFoundError(
                f"{label} path does not reference a {normalized_kind} asset."
            )

    if allowed_bases is None:
        allowed_bases = _allowed_bases_for_config(_read_saved_config())
    _validate_allowed_asset_path(path, allowed_bases, f"{label} path")
    return path


def _validate_allowed_asset_path(path: Path, allowed_bases: list[Path], label: str) -> None:
    if not allowed_bases or not handler_utils.is_path_allowed(path, allowed_bases):
        raise ServerError(f"{label} is outside allowed llama.cpp paths.")


class _InventoryWalk:
    """Share one physical directory-entry budget across all roots in a response."""

    def __init__(self, limit: int, warnings: list[str], label: str) -> None:
        self.remaining = max(1000, 20 * limit)
        self.limited = False
        self.warnings = warnings
        self.label = label

    def files(self, root: Path) -> Iterator[Path]:
        """Yield GGUF paths from the examined prefix. Unreadable entries still consume the budget."""
        directories = [root]
        while directories and not self.limited:
            directory = directories.pop()
            children: list[Path] = []
            files: list[Path] = []
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if self.remaining == 0:
                            self.limited = True
                            self.warnings.append(f"{self.label} inventory scan reached the traversal limit.")
                            break
                        self.remaining -= 1
                        try:
                            is_dir = entry.is_dir()
                        except OSError:
                            # A failed lookup (for example, a symlink loop) is
                            # not evidence of a file, even with a GGUF suffix.
                            warning = f"{self.label} inventory entry could not be resolved."
                            if warning not in self.warnings:
                                self.warnings.append(warning)
                            continue
                        if is_dir:
                            try:
                                is_symlink = entry.is_symlink()
                            except OSError:
                                is_symlink = True
                            if not is_symlink:
                                children.append(Path(entry.path))
                        elif entry.name.lower().endswith(".gguf"):
                            files.append(Path(entry.path))
            except OSError as exc:
                self.warnings.append(f"Could not scan '{exc.filename}': {exc.strerror or type(exc).__name__}.")
            yield from sorted(files, key=lambda path: path.name)
            directories.extend(sorted(children, key=lambda path: path.name, reverse=True))


def _asset_for_path(
    path: Path,
    *,
    source: str,
    allowed_bases: list[Path],
    warnings: list[str] | None = None,
) -> LlamaCppAsset | None:
    try:
        canonical = _canonical_path(path, "Asset")
    except ServerError:
        if warnings is not None:
            warnings.append("Could not inspect an asset inventory path because it could not be resolved.")
        return None

    basename = canonical.name
    kind = _asset_kind_for_path(canonical)
    item_warnings: list[str] = []
    size_bytes: int | None = None
    modified_at: str | None = None

    if kind == "unknown":
        item_warnings.append("Registered asset path does not reference a recognized GGUF or mmproj file.")
    elif kind == "gguf":
        item_warnings.append("Asset capability is unknown until inspected or selected in a profile.")

    if not canonical.exists():
        item_warnings.append("Registered asset path is missing.")
    elif not canonical.is_file():
        item_warnings.append("Registered asset path is not a file.")
    else:
        try:
            stat_result = canonical.stat()
            size_bytes = stat_result.st_size
            modified_at = datetime.fromtimestamp(stat_result.st_mtime, UTC).isoformat()
        except PermissionError:
            item_warnings.append("Registered asset path is not readable.")
        except OSError:
            item_warnings.append("Could not read registered asset metadata.")

    if allowed_bases and not handler_utils.is_path_allowed(canonical, allowed_bases):
        item_warnings.append("Asset path is outside allowed llama.cpp paths and cannot be used until allowed_paths is updated.")

    return LlamaCppAsset(
        asset_id=asset_id_for_path(canonical, kind),
        kind=kind,
        identity_basis="resolved_path",
        path=str(path.expanduser()),
        resolved_path=str(canonical),
        display_name=_display_name(basename),
        source=source,
        size_bytes=size_bytes,
        modified_at=modified_at,
        metadata=_asset_metadata_from_filename(basename),
        capabilities=_capabilities_for_asset(kind),
        warnings=item_warnings,
    )


def _folder_asset_for_path(path: Path, *, allowed_bases: list[Path]) -> LlamaCppAsset:
    canonical = _canonical_path(path, "Imported asset folder")
    warnings: list[str] = []
    modified_at: str | None = None

    if not canonical.exists():
        warnings.append("Imported asset folder is missing.")
    elif not canonical.is_dir():
        warnings.append("Imported asset path is not a folder.")
    else:
        try:
            modified_at = datetime.fromtimestamp(canonical.stat().st_mtime, UTC).isoformat()
        except PermissionError:
            warnings.append("Imported asset folder is not readable.")
        except OSError:
            warnings.append("Could not read imported folder metadata.")

    if allowed_bases and not handler_utils.is_path_allowed(canonical, allowed_bases):
        warnings.append("Imported asset folder is outside allowed llama.cpp paths and cannot be scanned until allowed_paths is updated.")

    return LlamaCppAsset(
        asset_id=asset_id_for_path(canonical, "folder"),
        kind="folder",
        identity_basis="resolved_path",
        path=str(path.expanduser()),
        resolved_path=str(canonical),
        display_name=canonical.name or str(canonical),
        source="imported_folder",
        modified_at=modified_at,
        metadata=LlamaCppAssetMetadata(),
        capabilities=["asset_folder"],
        warnings=warnings,
    )


def _asset_kind_for_path(path: Path) -> str:
    lowered_name = path.name.lower()
    if not lowered_name.endswith(".gguf"):
        return "unknown"
    stem = lowered_name[:-5]
    if "mmproj" in stem or "projector" in stem:
        return "mmproj"
    return "gguf"


def _is_projector_asset_path(path: Path) -> bool:
    try:
        candidate = _canonical_path(path, "Model")
    except ServerError:
        candidate = path
    return _asset_kind_for_path(candidate) == "mmproj"


def _capabilities_for_asset(kind: str) -> list[str]:
    if kind == "mmproj":
        return ["vision_projector"]
    if kind == "gguf":
        return ["unknown"]
    return []


def _attach_mmproj_candidates(assets: list[LlamaCppAsset]) -> None:
    by_parent: dict[Path, list[LlamaCppAsset]] = {}
    for asset in assets:
        if asset.kind not in {"gguf", "mmproj"} or not asset.resolved_path:
            continue
        by_parent.setdefault(Path(asset.resolved_path).parent, []).append(asset)

    for grouped_assets in by_parent.values():
        base_assets = [asset for asset in grouped_assets if asset.kind == "gguf"]
        projector_assets = [asset for asset in grouped_assets if asset.kind == "mmproj"]
        if not base_assets or not projector_assets:
            continue

        # Discover edges in projector order, then emit the inverse links in model order.
        candidates: list[list[LlamaCppAsset]] = [[] for _ in base_assets]
        if len(projector_assets) == 1:
            for matches in candidates:
                matches.append(projector_assets[0])
        else:
            bases_by_token: dict[str, list[int]] = {}
            for index, base in enumerate(base_assets):
                for token in _pairing_tokens(base.display_name):
                    bases_by_token.setdefault(token, []).append(index)
            for projector in projector_assets:
                matched: set[int] = set()
                for token in _pairing_tokens(projector.display_name):
                    matched.update(bases_by_token.get(token, ()))
                    if len(matched) == len(base_assets):
                        break
                for index in matched:
                    candidates[index].append(projector)

        linked_bases = {projector.asset_id: set(projector.base_model_asset_ids) for projector in projector_assets}
        for base, matches in zip(base_assets, candidates, strict=True):
            linked_projectors = set(base.mmproj_asset_ids)
            for projector in matches:
                if projector.asset_id not in linked_projectors:
                    base.mmproj_asset_ids.append(projector.asset_id)
                    linked_projectors.add(projector.asset_id)
                if base.asset_id not in linked_bases[projector.asset_id]:
                    projector.base_model_asset_ids.append(base.asset_id)
                    linked_bases[projector.asset_id].add(base.asset_id)
            if matches:
                _append_unique_warning(
                    base.warnings,
                    "mmproj pairing is inferred; verify the projector before launching vision profiles.",
                )


def _pairing_tokens(value: str) -> set[str]:
    tokens = {token for token in re.split(r"[^a-zA-Z0-9]+", value.lower()) if token}
    return {
        token
        for token in tokens
        if token not in _PAIRING_DROP_TOKENS and not _QUANT_RE.fullmatch(token) and not _PARAM_RE.fullmatch(token)
    }


def _append_unique_warning(warnings: list[str], warning: str) -> None:
    if warning not in warnings:
        warnings.append(warning)


def _asset_counts(assets: list[LlamaCppAsset]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for asset in assets:
        counts[asset.kind] = counts.get(asset.kind, 0) + 1
    return counts


def _item_for_path(
    path: Path,
    *,
    source: str,
    allowed_bases: list[Path],
    warnings: list[str] | None = None,
) -> LlamaCppInventoryItem | None:
    try:
        canonical = _canonical_path(path, "Model")
    except ServerError:
        if warnings is not None:
            warnings.append("Could not inspect a model inventory path because it could not be resolved.")
        return None
    basename = canonical.name
    item_warnings: list[str] = []
    size_bytes: int | None = None
    modified_at: str | None = None

    if canonical.suffix.lower() != ".gguf":
        item_warnings.append("Registered path does not reference a GGUF file.")
    if not canonical.exists():
        item_warnings.append("Registered path is missing.")
    elif not canonical.is_file():
        item_warnings.append("Registered path is not a file.")
    else:
        try:
            stat_result = canonical.stat()
            size_bytes = stat_result.st_size
            modified_at = datetime.fromtimestamp(stat_result.st_mtime, UTC).isoformat()
        except PermissionError:
            item_warnings.append("Registered path is not readable.")
        except OSError:
            item_warnings.append("Could not read registered path metadata.")

    if allowed_bases and not handler_utils.is_path_allowed(canonical, allowed_bases):
        item_warnings.append("Model path is outside allowed llama.cpp paths and cannot be started until allowed_paths is updated.")

    return LlamaCppInventoryItem(
        model_id=model_id_for_path(canonical),
        display_name=_display_name(basename),
        basename=basename,
        source=source,
        path=str(canonical),
        size_bytes=size_bytes,
        modified_at=modified_at,
        metadata=_metadata_from_filename(basename),
        warnings=item_warnings,
    )


def _canonical_path(path: Path, label: str) -> Path:
    try:
        # lgtm[py/path-injection] llama.cpp inventory paths are admin-configured and checked against allowed bases before launch.
        return path.expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ServerError(f"{label} path could not be resolved.") from exc


def _unresolved_path_key(path: Path) -> str:
    digest = hashlib.sha256(str(path.expanduser()).encode("utf-8")).hexdigest()[:24]
    return f"unresolved:{digest}"


def _metadata_from_filename(filename: str) -> LlamaCppModelMetadata:
    quant_match = _QUANT_RE.search(filename)
    param_match = _PARAM_RE.search(filename)
    ctx_match = _CTX_RE.search(filename)
    return LlamaCppModelMetadata(
        quantization=quant_match.group(1).upper() if quant_match else None,
        parameter_hint=param_match.group(1).upper() if param_match else None,
        context_hint=int(ctx_match.group(1)) if ctx_match else None,
    )


def _asset_metadata_from_filename(filename: str) -> LlamaCppAssetMetadata:
    quant_match = _QUANT_RE.search(filename)
    param_match = _PARAM_RE.search(filename)
    ctx_match = _CTX_RE.search(filename)
    family_hint = _display_name(filename).replace("_", " ").replace("-", " ").strip() or None
    return LlamaCppAssetMetadata(
        quantization=quant_match.group(1).upper() if quant_match else None,
        parameter_hint=param_match.group(1).upper() if param_match else None,
        context_hint=int(ctx_match.group(1)) if ctx_match else None,
        family_hint=family_hint,
    )


def _display_name(filename: str) -> str:
    return filename[:-5] if filename.lower().endswith(".gguf") else filename


def _saved_config_from_state(config_state: dict[str, Any] | None) -> dict[str, Any]:
    if config_state and isinstance(config_state.get("saved_config"), dict):
        return dict(config_state["saved_config"])
    return _read_saved_config()


def _allowed_bases_for_config(saved_config: dict[str, Any]) -> list[Path]:
    models_dir = _optional_path(saved_config.get("models_dir"))
    allowed_paths = _path_list(saved_config.get("allowed_paths"))
    return handler_utils.build_allowed_paths(models_dir, allowed_paths) if models_dir else allowed_paths


def _read_saved_config() -> dict[str, Any]:
    parser = load_comprehensive_config()
    section = parser["LlamaCpp"] if parser and parser.has_section("LlamaCpp") else None
    if section is None:
        return {"allowed_paths": [], "registered_model_paths": [], "imported_asset_folders": []}
    return {
        "models_dir": _str_or_none(section.get("models_dir", fallback=None)),
        "allowed_paths": _split_list(section.get("allowed_paths", fallback="")),
        "registered_model_paths": _split_list(section.get("registered_model_paths", fallback="")),
        "imported_asset_folders": _split_list(section.get("imported_asset_folders", fallback="")),
    }


def _optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    return Path(text).expanduser() if text else None


def _path_list(value: Any) -> list[Path]:
    if not value:
        return []
    if isinstance(value, str):
        values = _split_list(value)
    else:
        values = [str(item).strip() for item in value if str(item).strip()]
    return [Path(item).expanduser() for item in values]


def _split_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [part.strip() for part in str(raw).replace(os.pathsep, ",").split(",") if part.strip()]


def _str_or_none(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None
