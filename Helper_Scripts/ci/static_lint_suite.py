#!/usr/bin/env python3
"""Canonical pure-AST/stdlib static lint ratchet suite (ADR-324, TASK-16444).

This module is the single source of truth shared by ``backend-required.yml`` on
``dev`` PRs and ``Helper_Scripts/ci/run_local_ci.py``. Every test listed in
``DEV_STATIC_LINT_TESTS`` must:

1. Require only the Python standard library, ``pytest``, and in-repo lint/CI
   helpers (zero heavy app runtime imports and zero subprocess app imports), so
   ``dev`` PR CI stays within ADR-106's bare-Python budget.
2. Be green on ``origin/dev`` without rubber-stamping pre-existing drift.
3. Also remain in ``main``'s ``backend-required.yml`` superset.

Ratchets that are pure-AST but currently red on ``origin/dev`` (due to prior
un-gated ``dev`` merges) are tracked in ``PENDING_DEV_PROMOTION_LINT_TESTS``
and promoted into ``DEV_STATIC_LINT_TESTS`` as each baseline is reconciled.
"""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec: B404
import sys
import tempfile
from pathlib import Path

DEV_STATIC_LINT_TESTS: tuple[str, ...] = (
    "tldw_Server_API/tests/lint/test_auth_token_parsing_ratchet.py",
    "tldw_Server_API/tests/lint/test_core_to_api_import_boundary.py",
    "tldw_Server_API/tests/lint/test_direct_llm_adapter_calls_ratchet.py",
    "tldw_Server_API/tests/lint/test_embeddings_structure_pins.py",
    "tldw_Server_API/tests/lint/test_endpoint_auth_deps_import_boundary.py",
    "tldw_Server_API/tests/lint/test_keyword_identity_ratchet.py",
    "tldw_Server_API/tests/lint/test_llm_worker_hook_registration.py",
    "tldw_Server_API/tests/lint/test_no_import_time_env_writes.py",
    "tldw_Server_API/tests/lint/test_no_inline_sse_frames.py",
    "tldw_Server_API/tests/lint/test_no_raw_sql_in_endpoints.py",
    "tldw_Server_API/tests/lint/test_owner_scope_ratchet.py",
    "tldw_Server_API/tests/lint/test_private_coercion_ratchet.py",
    "tldw_Server_API/tests/lint/test_schemas_config_boundary.py",
    "tldw_Server_API/tests/lint/test_scope_predicate_ratchet.py",
    "tldw_Server_API/tests/lint/test_test_mode_branch_ratchet.py",
)

# Pure-AST/stdlib ratchets currently red on origin/dev (due to prior un-gated
# dev merges). Reconcile each baseline/regression and move it into
# DEV_STATIC_LINT_TESTS in subsequent waves.
PENDING_DEV_PROMOTION_LINT_TESTS: tuple[str, ...] = (
    "tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py",
    "tldw_Server_API/tests/lint/test_db_management_logic_imports.py",
    "tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py",
    "tldw_Server_API/tests/lint/test_env_read_ratchet.py",
    "tldw_Server_API/tests/lint/test_function_size_ratchet.py",
    "tldw_Server_API/tests/lint/test_service_singleton_ratchet.py",
)

# Intentionally main-only: both spawn subprocesses that import runtime
# ``tldw_Server_API.app.*`` modules, so they require full app dependencies
# outside dev's bare-Python budget (ADR-106).
MAIN_ONLY_SUBPROCESS_LINT_TESTS: tuple[str, ...] = (
    "tldw_Server_API/tests/lint/test_layering_contract.py",
    "tldw_Server_API/tests/lint/test_rag_pipeline_structure_pins.py",
)


def build_pytest_command(
    python_executable: str | None = None,
    *,
    cache_dir: str | None = None,
    config_file: str | None = None,
    rootdir: str | None = None,
) -> list[str]:
    """Build the isolated pytest command for ``DEV_STATIC_LINT_TESTS``."""
    py = python_executable or sys.executable
    resolved_cache = cache_dir or str(Path(tempfile.gettempdir()) / "pytest-cache-dev-static-lint")
    resolved_config = config_file or "/dev/null"
    cmd = [
        py,
        "-m",
        "pytest",
        "-q",
        "--disable-warnings",
        "-c",
        resolved_config,
        "--noconftest",
        "-o",
        f"cache_dir={resolved_cache}",
    ]
    if rootdir is not None:
        cmd.append(f"--rootdir={rootdir}")
    cmd.extend(DEV_STATIC_LINT_TESTS)
    return cmd


def run_suite(
    repo_root: Path,
    *,
    python_executable: str | None = None,
    base_ref: str | None = None,
) -> int:
    """Execute ``DEV_STATIC_LINT_TESTS`` in a root-conftest-isolated subprocess."""
    resolved_root = repo_root.resolve()
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    repo_str = str(resolved_root)
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_str
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    if base_ref:
        env.setdefault("BACKLOG_TASK_FORMAT_BASE", base_ref)

    with tempfile.TemporaryDirectory(prefix="tldw-dev-static-lint-") as tmp_dir:
        tmp_path = Path(tmp_dir).resolve()
        empty_cfg = tmp_path / "pytest.ini"
        empty_cfg.write_text("", encoding="utf-8")
        cmd = build_pytest_command(
            python_executable,
            cache_dir=str(tmp_path / "cache"),
            config_file=str(empty_cfg),
            rootdir=repo_str,
        )
        proc = subprocess.run(cmd, cwd=resolved_root, env=env, check=False)  # nosec: B603
        return int(proc.returncode)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List or run the canonical bare-Python static lint ratchet suite.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--print",
        dest="print_paths",
        action="store_true",
        help="Print one canonical test path per line and exit.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run the canonical bare-Python static lint suite (default).",
    )
    parser.add_argument(
        "--base",
        help="Optional git ref forwarded as BACKLOG_TASK_FORMAT_BASE when unset.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.print_paths:
        for rel in DEV_STATIC_LINT_TESTS:
            print(rel)
        return 0
    repo_root = Path(__file__).resolve().parents[2]
    return run_suite(repo_root, base_ref=args.base)


if __name__ == "__main__":
    raise SystemExit(main())
