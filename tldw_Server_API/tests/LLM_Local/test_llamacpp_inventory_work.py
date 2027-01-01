"""Bound real llama.cpp inventory work while preserving catalog and launch behavior."""

import errno
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Local_LLM import llamacpp_inventory_service as inventory
from tldw_Server_API.app.core.Local_LLM.llamacpp_admin_schemas import LlamaCppAssetsResponse
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_capabilities import resolve_profile_launch
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import LlamaCppProfile, LlamaCppProfileMode
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ModelNotFoundError, ServerError
from tldw_Server_API.tests.LLM_Local.test_llm_models_metadata_llamacpp_profiles import _asset, _client_for_profiles


def test_mounted_profile_metadata_observes_inventory_and_config_once(monkeypatch, tmp_path):
    class CountedAssets(list):
        visits = 0

        def __iter__(self):
            for asset in super().__iter__():
                self.visits += 1
                yield asset

    assets = CountedAssets(_asset(f"gguf:{i}", "gguf", tmp_path / f"{i}.gguf") for i in range(99))
    assets.append(_asset("mmproj:p", "mmproj", tmp_path / "mmproj-last.gguf"))
    scan = LlamaCppAssetsResponse(assets=[]).model_copy(update={"assets": assets, "scan_limited": True})
    profiles = [
        LlamaCppProfile(
            profile_id=f"vision-{i}",
            name=f"Vision {i}",
            mode=LlamaCppProfileMode.VISION,
            model_id="gguf:98",
            mmproj_model_id="mmproj:p",
        )
        for i in range(6)
    ]
    allowed, resolve = inventory._allowed_bases_for_config, inventory.resolve_asset_path
    read = Mock(return_value={"models_dir": str(tmp_path)})
    with _client_for_profiles(monkeypatch, profiles=profiles, assets=[], scan_assets_response=scan) as client:
        monkeypatch.setattr(inventory, "resolve_asset_path", resolve)
        monkeypatch.setattr(inventory, "_allowed_bases_for_config", allowed)
        monkeypatch.setattr(inventory, "_read_saved_config", read)
        response = client.get("/api/v1/llm/models/metadata")
        assert response.status_code == 200
        results = [entry for entry in response.json()["models"] if entry.get("source") == "managed_llamacpp_profile"]
        assert [entry["llamacpp_profile_id"] for entry in results] == [p.profile_id for p in profiles]
        assert all(
            e["capabilities"]["vision"] and any("truncated" in w for w in e["capability_warnings"]) for e in results
        )
        assert (assets.visits, read.call_count) == (100, 1)

        # Start resolves against current files and current allowlisting, even with a pre-scanned list.
        read.return_value = {"models_dir": str(tmp_path / "other")}
        with pytest.raises(ServerError, match="outside allowed"):
            resolve_profile_launch(profiles[0], assets=assets)
        read.return_value = {"models_dir": str(tmp_path)}
        (tmp_path / "mmproj-last.gguf").unlink()
        with pytest.raises(ModelNotFoundError, match="available"):
            resolve_profile_launch(profiles[0], assets=assets)


def _count_directory_entries(monkeypatch: pytest.MonkeyPatch) -> Counter:
    real = inventory.os.scandir
    counts = Counter()

    @contextmanager
    def observed(path: Path):
        # Supply a repeatable native DirEntry prefix, then count entries actually consumed by the service.
        with real(path) as stream:
            entries = sorted(stream, key=lambda entry: entry.name)

        def counted():
            for entry in entries:
                counts["entries"] += 1
                yield entry

        yield counted()

    monkeypatch.setattr(inventory.os, "scandir", observed)
    return counts


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(("scan", "field"), [("assets", "assets"), ("inventory", "models"), ("preview", "assets")])
def test_truncated_directory_keeps_examined_model_and_reports_limited(tmp_path, monkeypatch, nested, scan, field):
    root = tmp_path / "models"
    directory = root / "folder" if nested else root
    directory.mkdir(parents=True)
    (directory / "00-visible.gguf").touch()
    for i in range(1003):
        (directory / f"junk-{i:04}.txt").touch()
    cfg = {"models_dir": str(root)}
    monkeypatch.setattr(inventory, "_read_saved_config", lambda: cfg)
    counts = _count_directory_entries(monkeypatch)
    if scan == "preview":
        result = inventory.preview_import_asset_folder(root, limit=1)
    elif scan == "assets":
        result = inventory.scan_assets({"saved_config": cfg}, limit=1)
    else:
        result = inventory.scan_inventory({"saved_config": cfg}, limit=1)
    assert len(getattr(result, field)) == 1
    assert result.scan_limited and any("traversal limit" in w for w in result.warnings)
    assert counts["entries"] <= 1001


def test_legacy_registered_models_consume_cap_without_unbounded_empty_tree_walk(tmp_path, monkeypatch):
    root = tmp_path / "models"
    root.mkdir()
    registered = [tmp_path / "one.gguf", tmp_path / "two.gguf"]
    for path in registered:
        path.touch()
    for i in range(1004):
        (root / f"junk-{i}").touch()
    counts = _count_directory_entries(monkeypatch)
    result = inventory.scan_inventory(
        {
            "saved_config": {
                "models_dir": str(root),
                "allowed_paths": [str(tmp_path)],
                "registered_model_paths": [str(p) for p in registered],
            }
        },
        limit=1,
    )
    assert [item.basename for item in result.models] == ["one.gguf", "two.gguf"]
    assert result.scan_limited and counts["entries"] <= 1001


@pytest.mark.parametrize("dense", [False, True])
def test_ordered_pairing_only_tokenizes_each_asset_once(tmp_path, monkeypatch, dense):
    models = [
        _asset(f"gguf:{i}", "gguf", tmp_path / f"{'family-family' if dense else 'base'}-{i}.gguf") for i in range(30)
    ]
    projectors = [
        _asset(f"mmproj:{i}", "mmproj", tmp_path / f"mmproj-{'family' if dense else 'vision'}-p{i}.gguf")
        for i in range(30)
    ]
    tokenize = Mock(wraps=inventory._pairing_tokens)
    monkeypatch.setattr(inventory, "_pairing_tokens", tokenize)
    inventory._attach_mmproj_candidates(models + projectors)
    assert all(a.mmproj_asset_ids == ([p.asset_id for p in projectors] if dense else []) for a in models)
    assert all(p.base_model_asset_ids == ([m.asset_id for m in models] if dense else []) for p in projectors)
    assert all(any("inferred" in w for w in m.warnings) == dense for m in models)
    assert tokenize.call_count <= len(models) + len(projectors)


def test_single_projectors_pair_only_with_models_in_the_same_directory(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    models = [_asset("gguf:first", "gguf", tmp_path / "a.gguf"), _asset("gguf:second", "gguf", other / "b.gguf")]
    projectors = [
        _asset("mmproj:first", "mmproj", tmp_path / "mmproj-z.gguf"),
        _asset("mmproj:second", "mmproj", other / "mmproj-x.gguf"),
    ]
    for _ in range(2):
        inventory._attach_mmproj_candidates(models + projectors)
    assert [m.mmproj_asset_ids for m in models] == [[projectors[0].asset_id], [projectors[1].asset_id]]
    assert [p.base_model_asset_ids for p in projectors] == [[models[0].asset_id], [models[1].asset_id]]


@pytest.mark.parametrize("kind", ["registered", "folder"])
def test_asset_result_at_exact_capacity_is_complete_after_duplicate_or_empty_source(tmp_path, kind):
    root = tmp_path / "models"
    root.mkdir()
    cfg = {"models_dir": str(root)}
    if kind == "registered":
        model = root / "explicit.gguf"
        model.touch()
        cfg["registered_model_paths"] = [str(model)]
    else:
        cfg["imported_asset_folders"] = [str(root)]
    result = inventory.scan_assets({"saved_config": cfg}, limit=1)
    assert len(result.assets) == 1 and result.scan_limited is False


def test_model_and_imported_directories_share_one_entry_budget(tmp_path, monkeypatch):
    root = tmp_path / "models"
    imported = tmp_path / "imported"
    for folder in (root, imported):
        folder.mkdir()
        for i in range(650):
            (folder / f"item-{i}.txt").touch()
    counts = _count_directory_entries(monkeypatch)
    result = inventory.scan_assets(
        {
            "saved_config": {
                "models_dir": str(root),
                "allowed_paths": [str(imported)],
                "imported_asset_folders": [str(imported)],
            }
        },
        limit=2,
    )
    assert [asset.kind for asset in result.assets] == ["folder"]
    assert result.scan_limited and counts["entries"] == 1001


def test_real_metadata_scan_uses_one_current_policy_for_ids_and_direct_paths(tmp_path, monkeypatch):
    root = tmp_path / "models"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    base = root / "shared.gguf"
    projector = root / "mmproj-shared.gguf"
    base.touch()
    projector.touch()
    profiles = [
        LlamaCppProfile(
            profile_id="by-id",
            name="ID",
            mode=LlamaCppProfileMode.VISION,
            model_id=inventory.asset_id_for_path(base, "gguf"),
            mmproj_model_id=inventory.asset_id_for_path(projector, "mmproj"),
        ),
        LlamaCppProfile(
            profile_id="by-path",
            name="Path",
            mode=LlamaCppProfileMode.VISION,
            model_path=str(base),
            server_args={"mmproj": str(projector)},
        ),
    ]
    read = Mock(return_value={"models_dir": str(root)})
    allowed = Mock(wraps=inventory._allowed_bases_for_config)
    scan, resolve = inventory.scan_assets, inventory.resolve_asset_path
    with _client_for_profiles(monkeypatch, profiles=profiles, assets=[]) as client:
        monkeypatch.setattr(inventory, "_read_saved_config", read)
        monkeypatch.setattr(inventory, "_allowed_bases_for_config", allowed)
        monkeypatch.setattr(inventory, "scan_assets", scan)
        monkeypatch.setattr(inventory, "resolve_asset_path", resolve)
        for attempt, expected in enumerate([True, False], start=1):
            response = client.get("/api/v1/llm/models/metadata")
            assert response.status_code == 200
            entries = [
                entry for entry in response.json()["models"] if entry.get("source") == "managed_llamacpp_profile"
            ]
            assert len(entries) == 2 and all(entry["capabilities"]["vision"] == expected for entry in entries)
            assert read.call_count == allowed.call_count == attempt
            read.return_value = {"models_dir": str(other)}


@pytest.mark.parametrize(("scan", "field"), [("assets", "assets"), ("inventory", "models"), ("preview", "assets")])
def test_cyclic_symlinks_do_not_abort_directory_scan_or_leak_paths(tmp_path, monkeypatch, scan, field):
    root = tmp_path / "models"
    nested = root / "nested"
    nested.mkdir(parents=True)
    loop_entry = root / "00-loop"
    loop_gguf = root / "01-loop.gguf"
    try:
        loop_entry.symlink_to(loop_entry)
        loop_gguf.symlink_to(loop_gguf)
    except OSError as exc:
        pytest.skip(f"Symlinks are unavailable in this environment: {exc}")
    (root / "sibling.gguf").touch()
    (nested / "child.gguf").touch()

    cfg = {"models_dir": str(root)}
    monkeypatch.setattr(inventory, "_read_saved_config", lambda: cfg)
    _count_directory_entries(monkeypatch)
    if scan == "preview":
        result = inventory.preview_import_asset_folder(root, limit=10)
    elif scan == "assets":
        result = inventory.scan_assets({"saved_config": cfg}, limit=10)
    else:
        result = inventory.scan_inventory({"saved_config": cfg}, limit=10)

    discovered = [item.display_name for item in getattr(result, field)]
    assert discovered == ["child", "sibling"]
    assert result.scan_limited is False
    assert any("could not be resolved" in warning for warning in result.warnings)
    assert all(str(tmp_path) not in warning and "loop" not in warning for warning in result.warnings)


def test_inventory_walk_rejects_unresolvable_gguf_before_non_strict_resolution(tmp_path, monkeypatch):
    loop = Mock(path=str(tmp_path / "private-loop.gguf"))
    loop.name = "private-loop.gguf"
    loop.is_dir.side_effect = OSError(errno.ELOOP, "private-loop", loop.path)
    sibling = tmp_path / "working.gguf"
    sibling.touch()
    with inventory.os.scandir(tmp_path) as entries:
        working = next(entry for entry in entries if entry.name == sibling.name)

    @contextmanager
    def scan(path):
        assert path == tmp_path  # nosec B101 - pytest assertion
        yield iter((loop, working))

    warnings = []
    walk = inventory._InventoryWalk(10, warnings, "Model")
    budget = walk.remaining
    with monkeypatch.context() as patch:
        patch.setattr(inventory.os, "scandir", scan)
        paths = list(walk.files(tmp_path))

    assert paths == [sibling]  # nosec B101 - pytest assertion
    assert walk.remaining == budget - 2  # nosec B101 - pytest assertion
    assert len(warnings) == 1 and "could not be resolved" in warnings[0]  # nosec B101 - pytest assertion
    assert str(tmp_path) not in warnings[0] and "private-loop" not in warnings[0]  # nosec B101 - pytest assertion
