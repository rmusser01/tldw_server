"""Image-store diagnostics correlate VZ state with individual run manifests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Sandbox.image_store import SandboxImageStore
from tldw_Server_API.app.core.Sandbox.macos_diagnostics import probe_image_store


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SandboxImageStore:
    """Prepare a real image store with one run and its template."""
    root = tmp_path / "store"
    monkeypatch.setenv("TLDW_SANDBOX_IMAGE_STORE_ROOT", str(root))
    disk = tmp_path / "disk"
    disk.write_bytes(b"disk")
    store = SandboxImageStore(root_path=root)
    template = store.register_template(runtime="vz_linux", template_name="shared", disk_paths=[disk])
    store.prepare_run_clone(template_id=template, run_id="first")
    return store


def test_shared_template_keeps_exact_run_and_path_matches_only(store: SandboxImageStore) -> None:
    """An inactive clone must not inherit another VM's state or reason."""
    for run_id in ("second", "inactive"):
        store.prepare_run_clone(template_id="vz_linux:shared", run_id=run_id)
    path = store.root_path / "runs" / "first" / "manifest.json"
    rows = [
        {"run_id": "first", "vm_id": "id-only", "status": "healthy"},
        {"run_id": "second", "template_id": "vz_linux:shared", "vm_id": "live", "status": "healthy"},
        {"run_manifest_path": str(path), "vm_id": "stopped", "status": "stale_session", "reason": "vm_missing"},
    ]
    report = probe_image_store({"items": rows})
    matches = {
        item["run_id"]: (
            item["matched_vm_id"],
            item["matched_reconciliation_status"],
            item["matched_reconciliation_reason"],
        )
        for item in report["items"]
    }
    assert matches == {
        "first": ("stopped", "stale_session", "vm_missing"),
        "second": ("live", "healthy", None),
        "inactive": (None, None, None),
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "other"},
        {"run_manifest_path": "/store/runs/other/manifest.json"},
        {"helper_template_id": "vz_linux:other"},
    ],
)
def test_conflicting_identity_blocks_template_fallback(store: SandboxImageStore, overrides: dict[str, str]) -> None:
    """A single template match cannot override conflicting identity information."""
    row = {"persisted_template_id": "vz_linux:shared", "vm_id": "other", **overrides}
    report = probe_image_store({"items": [row]})
    assert report["items"][0]["matched_vm_id"] is None


@pytest.mark.parametrize(("runs", "rows", "expected"), [(1, 1, "vm-0"), (2, 1, None), (1, 2, None)])
def test_legacy_template_fallback_requires_one_run_and_one_row(
    store: SandboxImageStore, runs: int, rows: int, expected: str | None
) -> None:
    """Repeated aliases on a legacy row still identify just one template."""
    if runs == 2:
        store.prepare_run_clone(template_id="vz_linux:shared", run_id="second")
    legacy = [
        {"vm_id": f"vm-{i}", "persisted_template_id": "vz_linux:shared", "helper_template_id": "vz_linux:shared"}
        for i in range(rows)
    ]
    report = probe_image_store({"items": legacy})
    assert [item["matched_vm_id"] for item in report["items"]] == [expected] * runs


@pytest.mark.parametrize("identity", ["run_id", "run_manifest_path"])
def test_duplicate_identity_is_ambiguous(store: SandboxImageStore, identity: str) -> None:
    """Duplicate exact keys must not select a VM based on input order."""
    value = "first" if identity == "run_id" else str(store.root_path / "runs" / "first" / "manifest.json")
    report = probe_image_store({"items": [{identity: value, "vm_id": vm} for vm in ("a", "b")]})
    assert report["items"][0]["matched_vm_id"] is None


@pytest.mark.parametrize(("manifest_count", "row_count"), [(24, 32), (48, 32), (24, 64)])
def test_reconciliation_lookup_work_scales_linearly(
    store: SandboxImageStore, manifest_count: int, row_count: int
) -> None:
    """Count identity reads on lookups that miss every reconciliation row."""
    reads = 0

    class CountedIdentity(str):
        def __str__(self) -> str:
            nonlocal reads
            reads += 1
            return super().__str__()

    for i in range(1, manifest_count):
        store.prepare_run_clone(template_id="vz_linux:shared", run_id=f"run-{i}")
    rows = [
        {
            "run_id": CountedIdentity(f"other-{i}"),
            "run_manifest_path": CountedIdentity(f"/other/{i}"),
            "template_id": CountedIdentity("other"),
        }
        for i in range(row_count)
    ]
    report = probe_image_store({"items": rows})
    assert len(report["items"]) == manifest_count
    assert reads <= 5 * (manifest_count + row_count)
