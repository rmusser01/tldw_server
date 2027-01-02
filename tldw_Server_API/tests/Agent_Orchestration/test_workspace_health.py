"""Tests for workspace health monitoring service."""

from __future__ import annotations

import asyncio
import tempfile
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Agent_Orchestration.models import ACPWorkspace
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.services import workspace_discovery_service as discovery
from tldw_Server_API.app.services.workspace_health_service import WorkspaceHealthService

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def svc():
    return WorkspaceHealthService()


def _make_workspace(root_path: str, workspace_id: int = 1) -> ACPWorkspace:
    """Create a minimal ACPWorkspace for testing."""
    return ACPWorkspace(
        id=workspace_id,
        name="test-ws",
        root_path=root_path,
        user_id=1,
        created_at="2025-01-01T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# Path existence
# ---------------------------------------------------------------------------


async def test_health_missing_path(svc):
    """Non-existent path should return 'missing' status."""
    ws = _make_workspace("/this/path/does/not/exist")
    result = await svc.check_health(ws)
    assert result.health_status == "missing"
    assert result.path_exists is False
    assert len(result.issues) == 1
    assert "does not exist" in result.issues[0]


async def test_health_existing_path(svc, tmp_path):
    """Existing path should return 'healthy' status."""
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    assert result.health_status == "healthy"
    assert result.path_exists is True


# ---------------------------------------------------------------------------
# Disk space
# ---------------------------------------------------------------------------


async def test_health_includes_disk_free(svc, tmp_path):
    """Health check should include disk free space."""
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    assert result.disk_free_mb is not None
    assert result.disk_free_mb > 0


# ---------------------------------------------------------------------------
# Git metadata
# ---------------------------------------------------------------------------


async def test_health_no_git_dir(svc, tmp_path):
    """Non-git directory should have None git fields."""
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    assert result.git_current_branch is None
    assert result.git_is_dirty is None


async def test_health_with_git_dir(svc, tmp_path):
    """Directory with .git should attempt git metadata extraction."""
    # Create a minimal git repo
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    # Even if git commands fail (bare .git dir), path_exists should be True
    assert result.path_exists is True


# ---------------------------------------------------------------------------
# Health result to_dict
# ---------------------------------------------------------------------------


async def test_health_result_to_dict(svc, tmp_path):
    """to_dict should include all fields."""
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    d = result.to_dict()
    assert "workspace_id" in d
    assert "health_status" in d
    assert "path_exists" in d
    assert "disk_free_mb" in d
    assert "checked_at" in d
    assert "issues" in d


# ---------------------------------------------------------------------------
# Batch refresh
# ---------------------------------------------------------------------------


async def test_refresh_all(tmp_path):
    """refresh_all should check all workspaces and persist results."""
    with tempfile.TemporaryDirectory() as db_dir:
        db = OrchestrationDB(user_id=1, db_dir=db_dir)
        ws1 = db.create_workspace(name="WS1", root_path=str(tmp_path))
        ws2 = db.create_workspace(name="WS2", root_path="/nonexistent/path/xyz")

        svc = WorkspaceHealthService()
        results = await svc.refresh_all(db)

        assert len(results) == 2
        # WS1 (real path) should be healthy
        r1 = next(r for r in results if r.workspace_id == ws1.id)
        assert r1.health_status == "healthy"
        # WS2 (nonexistent) should be missing
        r2 = next(r for r in results if r.workspace_id == ws2.id)
        assert r2.health_status == "missing"

        # Verify persistence
        updated_ws1 = db.get_workspace(ws1.id)
        assert updated_ws1.health_status == "healthy"
        assert updated_ws1.last_health_check is not None
        updated_ws2 = db.get_workspace(ws2.id)
        assert updated_ws2.health_status == "missing"

        db.close()


# ---------------------------------------------------------------------------
# Health classification
# ---------------------------------------------------------------------------


async def test_healthy_classification(svc, tmp_path):
    """Workspace with existing path and no issues is healthy."""
    ws = _make_workspace(str(tmp_path))
    result = await svc.check_health(ws)
    assert result.health_status == "healthy"
    assert result.issues == []


@pytest.mark.parametrize(
    ("outcome", "expected_dirty"),
    [("clean", False), ("dirty", True), ("nonzero", None), ("missing", None), ("timeout", None)],
)
async def test_discovery_and_persisted_git_status(svc, tmp_path, monkeypatch, outcome, expected_dirty):
    """Failed status clears prior certainty, while a missing origin alone is fine."""
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)

    async def spawn(executable, command, *args, **kwargs):
        if outcome == "missing":
            raise FileNotFoundError
        status = command == "status"
        exit_code = int(not status or outcome == "nonzero")
        data = b"?? new\n" if status and outcome in {"dirty", "nonzero"} else b""
        proc = Mock(returncode=exit_code)
        proc.stdout.read = AsyncMock(side_effect=[data, b""])
        proc.wait = AsyncMock(return_value=exit_code)
        if status and outcome == "timeout":
            proc.stdout.read.side_effect = [TimeoutError(), b""]
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    (candidate,) = await discovery.WorkspaceDiscoveryService().discover(str(tmp_path))
    assert candidate.git_is_dirty is expected_dirty
    db = OrchestrationDB(user_id=1, db_dir=str(tmp_path))
    try:
        ws = db.create_workspace(name="repo", root_path=str(root), git_is_dirty=False)
        (result,) = await svc.refresh_all(db)
        stored = db.get_workspace(ws.id)
        assert stored.git_is_dirty is result.git_is_dirty is expected_dirty
        assert stored.health_status == ("degraded" if expected_dirty is None else "healthy")
        assert result.issues == (["Git status unavailable"] if expected_dirty is None else [])
    finally:
        db.close()


async def test_discovery_and_refresh_share_child_budget(svc, tmp_path, monkeypatch):
    """One hundred repositories across overlapping requests share eight child slots."""
    roots = [tmp_path / f"repo-{i:03}" for i in range(100)]
    for root in roots:
        (root / ".git").mkdir(parents=True)
    db = Mock()
    db.list_workspaces.return_value = [_make_workspace(str(root), i) for i, root in enumerate(roots)]
    active = peak = started = 0

    async def spawn(*args, **kwargs):
        nonlocal active, peak, started
        active += 1
        started += 1
        peak = max(peak, active)

        async def wait():
            nonlocal active
            await asyncio.sleep(0)
            active -= 1
            return 0

        proc = Mock(returncode=0)
        proc.stdout.read = AsyncMock(return_value=b"")
        proc.wait = wait
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    discovered, refreshed = await asyncio.gather(
        discovery.WorkspaceDiscoveryService().discover(str(tmp_path)), svc.refresh_all(db)
    )
    assert active == 0
    assert started == 800
    assert 1 < peak <= 8
    assert [item.root_path for item in discovered] == [str(root.resolve()) for root in roots]
    assert [result.workspace_id for result in refreshed] == list(range(100))
    assert db.update_workspace_health.call_count == 100


@pytest.mark.parametrize("refresh_all", [False, True])
async def test_health_metadata_is_safe_before_persistence(svc, tmp_path, monkeypatch, refresh_all):
    """Single and batch health checks must both return a public repository identity."""
    from tldw_Server_API.app.services import workspace_discovery_service

    async def run_git(cwd, *args):
        if args == ("remote", "get-url", "origin"):
            return "https://reader:fixture-only@host.test/org/repo.git"
        return None

    monkeypatch.setattr(workspace_discovery_service, "_run_git_command", run_git)
    (tmp_path / ".git").mkdir()
    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    try:
        workspace = db.create_workspace(name="Fixture", root_path=str(tmp_path))
        if refresh_all:
            [result] = await svc.refresh_all(db)
            row = db._get_conn().execute("SELECT git_remote_url FROM acp_workspaces").fetchone()
            assert row[0] == "https://host.test/org/repo.git"
        else:
            result = await svc.check_health(workspace)
        assert result.git_remote_url == "https://host.test/org/repo.git"
        assert "fixture-only" not in str(result.to_dict())
    finally:
        db.close()
