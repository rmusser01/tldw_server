"""Exercise governance-pack preparation against a controllable local Git process."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.services import mcp_hub_governance_pack_distribution_service as distribution

pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(os.name != "posix", reason="POSIX test executable")]

_SOURCE = {"source_type": "git", "repo_url": "https://example.test/pack.git", "ref": "main", "ref_kind": "branch"}
_SCRIPT = """
import os
from pathlib import Path
import sys
import time

args = sys.argv[1:]
step = args[0] if args[0] == "clone" else args[2]
checkout = Path(args[-1] if step == "clone" else args[1])
if step == "clone":
    checkout.mkdir()
if step == "rev-parse":
    print("1" * 40)
if step == os.environ["FAKE_GIT_STEP"]:
    marker = Path(__file__).parent / "started"
    marker.write_text(str(os.getpid()) + " " + str(checkout))
    if os.getenv("FAKE_GIT_VERBOSE"):
        print("[GNUPG:] VALIDSIG ABCD1234", file=sys.stderr)
        print("x" * 300000, file=sys.stderr)
    else:
        time.sleep(3)
        sys.exit(1)
"""


@pytest.fixture
def service(tmp_path, monkeypatch):
    git = tmp_path / "fake-git"
    git.write_text(f"#!{sys.executable}\n" + _SCRIPT)
    git.chmod(0o700)
    monkeypatch.setattr(distribution, "_git_executable", lambda: str(git))
    trust = SimpleNamespace(
        evaluate_git_source=AsyncMock(
            return_value={
                "allowed": True,
                "verification_required": True,
                "trusted_git_key_fingerprints": ["ABCD1234"],
            }
        )
    )
    return distribution.McpHubGovernancePackDistributionService(trust_service=trust, repo=AsyncMock())


def _assert_clean(tmp_path: Path) -> None:
    pid, checkout = (tmp_path / "started").read_text().split(" ", 1)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)
    assert not Path(checkout).parent.exists()


@pytest.mark.parametrize("step", ["clone", "verify-commit"])
async def test_preparation_deadline_reaps_git_and_removes_checkout(service, tmp_path, monkeypatch, step):
    monkeypatch.setenv("FAKE_GIT_STEP", step)
    monkeypatch.setenv("MCP_HUB_PACK_GIT_TIMEOUT_SECONDS", "1")
    async with asyncio.timeout(2.5):
        with pytest.raises(ValueError, match="Git operation timed out"):
            await service.prepare_source_candidate(source=_SOURCE, actor_id=1)
    _assert_clean(tmp_path)


@pytest.mark.parametrize("step", ["clone", "verify-commit"])
async def test_cancellation_reaps_git_before_checkout_cleanup(service, tmp_path, monkeypatch, step):
    monkeypatch.setenv("FAKE_GIT_STEP", step)
    request = asyncio.create_task(service.prepare_source_candidate(source=_SOURCE, actor_id=1))
    async with asyncio.timeout(2):
        while not (tmp_path / "started").exists() and not request.done():
            await asyncio.sleep(0.01)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    _assert_clean(tmp_path)


async def test_oversized_signature_output_cannot_be_used_as_partial_evidence(service, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GIT_STEP", "verify-commit")
    monkeypatch.setenv("FAKE_GIT_VERBOSE", "1")
    with pytest.raises(ValueError, match="Git output exceeded"):
        await service.prepare_source_candidate(source=_SOURCE, actor_id=1)
    _assert_clean(tmp_path)


@pytest.mark.parametrize("bad_value", ["nan", "inf", "-1", "0", "disabled"])
async def test_invalid_budget_stops_before_launch(service, monkeypatch, tmp_path, bad_value):
    monkeypatch.setenv("FAKE_GIT_STEP", "clone")
    monkeypatch.setenv("MCP_HUB_PACK_GIT_TIMEOUT_SECONDS", bad_value)
    with pytest.raises(ValueError, match="finite and positive"):
        await service.prepare_source_candidate(source=_SOURCE, actor_id=1)
    assert not (tmp_path / "started").exists()


async def test_reauthorization_stops_a_stalled_signature_check(service, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_GIT_STEP", "verify-commit")
    monkeypatch.setenv("MCP_HUB_PACK_GIT_TIMEOUT_SECONDS", "1")
    async with asyncio.timeout(2.5):
        with pytest.raises(ValueError, match="Git operation timed out"):
            await service._reauthorize_prepared_candidate(
                candidate={
                    "source_type": "git",
                    "source_location": _SOURCE["repo_url"],
                    "source_commit_resolved": "1" * 40,
                },
                actor_id=1,
                revalidate_trust=True,
            )
    _assert_clean(tmp_path)


async def test_cancel_during_process_launch_waits_for_ownership(service, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_GIT_STEP", "clone")
    launched = asyncio.Event()
    release = asyncio.Event()
    create = asyncio.create_subprocess_exec

    async def delayed_launch(*args, **kwargs):
        process = await create(*args, **kwargs)
        while not (tmp_path / "started").exists():
            await asyncio.sleep(0.01)
        launched.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_launch)
    task = asyncio.create_task(service.prepare_source_candidate(source=_SOURCE, actor_id=1))
    try:
        async with asyncio.timeout(2):
            await launched.wait()
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    _assert_clean(tmp_path)
