from __future__ import annotations

from pathlib import Path

import pytest


def test_scope_key_for_tool_call_changes_when_workspace_bundle_changes(tmp_path: Path) -> None:
    from tldw_Server_API.app.services.mcp_hub_approval_service import _scope_key_for_tool_call

    workspace_alpha_root = str((tmp_path / "workspace-alpha").resolve())
    workspace_beta_root = str((tmp_path / "workspace-beta").resolve())
    workspace_gamma_root = str((tmp_path / "workspace-gamma").resolve())
    alpha_readme = str((Path(workspace_alpha_root) / "src/README.md").resolve())
    beta_index = str((Path(workspace_beta_root) / "docs/index.md").resolve())

    first = _scope_key_for_tool_call(
        "files.read",
        {"paths": [alpha_readme, beta_index]},
        scope_payload={
            "workspace_bundle_ids": ["workspace-alpha", "workspace-beta"],
            "workspace_bundle_roots": [workspace_alpha_root, workspace_beta_root],
            "normalized_paths": [alpha_readme, beta_index],
            "reason": "path_outside_allowlist_scope",
        },
    )
    second = _scope_key_for_tool_call(
        "files.read",
        {"paths": [alpha_readme, beta_index]},
        scope_payload={
            "workspace_bundle_ids": ["workspace-alpha", "workspace-gamma"],
            "workspace_bundle_roots": [workspace_alpha_root, workspace_gamma_root],
            "normalized_paths": [alpha_readme, beta_index],
            "reason": "path_outside_allowlist_scope",
        },
    )

    assert first.startswith("tool:files.read|args:")
    assert second.startswith("tool:files.read|args:")
    assert first != second


@pytest.mark.asyncio
async def test_multi_root_service_maps_absolute_paths_to_allowed_workspace_bundle(tmp_path: Path) -> None:
    from tldw_Server_API.app.services.mcp_hub_multi_root_path_service import (
        McpHubMultiRootPathService,
    )

    service = McpHubMultiRootPathService(workspace_root_resolver=object())
    workspace_alpha_root = str((tmp_path / "workspace-alpha").resolve())
    workspace_beta_root = str((tmp_path / "workspace-beta").resolve())
    alpha_readme = str((Path(workspace_alpha_root) / "src/README.md").resolve())
    beta_index = str((Path(workspace_beta_root) / "docs/index.md").resolve())

    result = await service.resolve_path_bundle(
        raw_paths=[
            alpha_readme,
            beta_index,
        ],
        active_workspace_id="workspace-alpha",
        active_base_path=workspace_alpha_root,
        allowed_workspace_ids=["workspace-alpha", "workspace-beta"],
        workspace_roots_by_id={
            "workspace-alpha": workspace_alpha_root,
            "workspace-beta": workspace_beta_root,
        },
    )

    assert result["ok"] is True
    assert result["workspace_bundle_ids"] == ["workspace-alpha", "workspace-beta"]
    assert result["path_workspace_map"] == {
        alpha_readme: "workspace-alpha",
        beta_index: "workspace-beta",
    }


@pytest.mark.asyncio
async def test_multi_root_service_denies_ambiguous_workspace_match(tmp_path: Path) -> None:
    from tldw_Server_API.app.services.mcp_hub_multi_root_path_service import (
        McpHubMultiRootPathService,
    )

    service = McpHubMultiRootPathService(workspace_root_resolver=object())
    workspace_alpha_root = str((tmp_path / "workspace-alpha").resolve())
    workspace_alpha_docs_root = str((Path(workspace_alpha_root) / "docs").resolve())
    shared_doc = str((Path(workspace_alpha_docs_root) / "shared.md").resolve())

    result = await service.resolve_path_bundle(
        raw_paths=[shared_doc],
        active_workspace_id="workspace-alpha",
        active_base_path=workspace_alpha_root,
        allowed_workspace_ids=["workspace-alpha", "workspace-alpha-docs"],
        workspace_roots_by_id={
            "workspace-alpha": workspace_alpha_root,
            "workspace-alpha-docs": workspace_alpha_docs_root,
        },
    )

    assert result["ok"] is False
    assert result["reason"] == "path_matches_multiple_workspace_roots"


@pytest.mark.asyncio
async def test_each_bundle_resolves_distinct_roots_and_candidates_once_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter
    from threading import get_ident

    from tldw_Server_API.app.services.mcp_hub_multi_root_path_service import McpHubMultiRootPathService

    roots = {str(i): str(tmp_path / f"root{i}") for i in range(8)}
    paths = [str(Path(roots[str(i % 8)]) / f"file{i}") for i in range(24)]
    calls: list[tuple[str, int]] = []
    resolve = Path.resolve
    loop_thread = get_ident()

    def track(path: Path, strict: bool = False) -> Path:
        if tmp_path in path.parents:
            calls.append((str(path), get_ident()))
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", track)
    service = McpHubMultiRootPathService()
    for _ in range(2):
        calls.clear()
        result = await service.resolve_path_bundle(
            raw_paths=paths,
            active_workspace_id="0",
            active_workspace_root=roots["0"],
            active_base_path=roots["0"],
            allowed_workspace_ids=list(roots),
            workspace_roots_by_id=roots,
        )
        assert result["ok"]
        assert Counter(path for path, _ in calls) == Counter([*roots.values(), *paths])
        assert all(thread != loop_thread for _, thread in calls)


@pytest.mark.asyncio
async def test_workspace_root_refreshes_after_symlink_changes(tmp_path: Path) -> None:
    from tldw_Server_API.app.services.mcp_hub_multi_root_path_service import McpHubMultiRootPathService

    service = McpHubMultiRootPathService()
    link = tmp_path / "active"
    for folder in ("first", "second"):
        target = tmp_path / folder
        target.mkdir()
        link.symlink_to(target, target_is_directory=True)
        result = await service.resolve_path_bundle(
            raw_paths=["readme.md"],
            active_workspace_id="w",
            active_workspace_root=str(link),
            active_base_path=None,
            allowed_workspace_ids=["w"],
        )
        assert result["resolved_workspace_roots_by_id"] == {"w": str(target.resolve())}
        assert result["path_workspace_map"] == {str(target.resolve() / "readme.md"): "w"}
        link.unlink()


@pytest.mark.asyncio
async def test_missing_root_and_equal_roots_keep_distinct_denials(tmp_path: Path) -> None:
    from tldw_Server_API.app.services.mcp_hub_multi_root_path_service import McpHubMultiRootPathService

    service = McpHubMultiRootPathService()
    for supplied, reason in [
        ({}, "workspace_root_unavailable"),
        ({"b": str(tmp_path)}, "path_matches_multiple_workspace_roots"),
    ]:
        result = await service.resolve_path_bundle(
            raw_paths=[str(tmp_path / "readme.md")],
            active_workspace_id="a",
            active_base_path=None,
            active_workspace_root=str(tmp_path),
            allowed_workspace_ids=["b", "a"],
            workspace_roots_by_id=supplied,
        )
        assert result["reason"] == reason
