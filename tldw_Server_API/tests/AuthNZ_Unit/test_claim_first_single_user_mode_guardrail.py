"""
Guardrail audit for claim-first authorization in API endpoint layers.

This test prevents endpoint/auth-dependency authorization logic from drifting
back to mode-based branching on ``is_single_user_mode()``. Claim-first checks
should rely on principal roles/permissions. A single compatibility fallback in
``auth_deps`` remains allowlisted for explicit opt-out behavior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.tests.lint import _moved_endpoint_code

_ALLOWLISTED = {
    (
        "app/api/v1/API_Deps/auth_deps.py",
        "return bool(is_single_user_mode() or is_single_user_profile_mode())",
    ),
}


def offending_lines(paths: list[Path], project_root: Path) -> list[str]:
    """``rel:line:text`` for each non-allowlisted ``is_single_user_mode(`` line in ``paths``."""
    offending: list[str] = []
    for path in paths:
        rel = path.relative_to(project_root).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "is_single_user_mode(" in line and (rel, line.strip()) not in _ALLOWLISTED:
                offending.append(f"{rel}:{lineno}:{line.strip()}")
    return offending


@pytest.mark.unit
def test_api_auth_layers_avoid_single_user_mode_authorization_branches():
    project_root = Path(__file__).resolve().parents[2]
    api_root = project_root / "app" / "api" / "v1"
    assert api_root.exists(), f"Expected API root path not found: {api_root}"

    # The API tree, then the code moved out of the endpoints (a moved handler may not re-grow a mode branch).
    paths = sorted({*api_root.rglob("*.py"), *_moved_endpoint_code.moved_files()})
    assert any("completion_admission" in p.name for p in paths), "the moved files are not scanned"
    offending = offending_lines(paths, project_root)

    assert offending == [], (
        "Found non-allowlisted is_single_user_mode authorization branches in API layer: "
        f"{offending}"
    )


@pytest.mark.unit
def test_a_single_user_mode_branch_in_a_moved_file_is_reported(tmp_path: Path):
    moved = tmp_path / "app" / "core" / "Persona" / "live_stream_tools.py"
    moved.parent.mkdir(parents=True)
    moved.write_text("def f():\n    if is_single_user_mode():\n        return True\n")
    assert offending_lines([moved], tmp_path) == [
        "app/core/Persona/live_stream_tools.py:2:if is_single_user_mode():"
    ]
