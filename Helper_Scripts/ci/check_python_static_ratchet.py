#!/usr/bin/env python3
"""Diff-gated Python static ratchet for ruff and mypy (ADR-324, TASK-16444).

Enforces zero new lint/type regressions on changed Python files without
requiring unrelated cleanup of legacy baseline errors:

- New files (absent at merge-base): 0 findings allowed.
- Modified or renamed files: finding count per ``(file, code)`` must not
  increase compared to the file's content at ``merge-base(base, HEAD)``
  evaluated under the same ``pyproject.toml`` configuration.
- Deleted files: skipped.
- Fail-closed: unreachable base refs, missing tools, or non-parseable tool
  crashes return a non-zero exit code.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess  # nosec: B404
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ToolName = Literal["ruff", "mypy"]

DEFAULT_SCOPE_PREFIXES: tuple[str, ...] = (
    "tldw_Server_API/",
    "apps/mcp-unified/src/mcp_unified/",
)

# Mirrors [tool.mypy] exclude in pyproject.toml (mypy ignores exclude for explicit file args).
MYPY_EXCLUDED_SEGMENTS: frozenset[str] = frozenset({"tests", "migrations", "build", "dist"})

_MYPY_LINE_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<severity>error|note):\s*(?P<message>.*?)(?:\s+\[(?P<code>[^\]]+)\])?$"
)


class RatchetError(RuntimeError):
    """Fail-closed operational error (unreachable git ref, missing tool, crash)."""


@dataclass(frozen=True)
class ChangedFile:
    """A changed Python file tracked across merge-base and target snapshot."""

    status: str  # A, M, R, C
    old_path: str | None
    new_path: str


@dataclass(frozen=True)
class Finding:
    """Single normalized static analysis finding."""

    path: str
    line: int
    col: int
    code: str
    message: str


@dataclass(frozen=True)
class Regression:
    """Per-(file, code) regression where head exceeds base."""

    path: str
    code: str
    base_count: int
    head_count: int
    is_new_file: bool
    findings: tuple[Finding, ...]


def _git_bin() -> str:
    return shutil.which("git") or "git"


def _run_git(repo_root: Path, args: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(  # nosec: B603
        [_git_bin(), *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RatchetError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc


def _run_git_bytes(repo_root: Path, args: Sequence[str]) -> bytes:
    proc = subprocess.run(  # nosec: B603
        [_git_bin(), *args],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RatchetError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout


def _normalize_rel(raw: str) -> str:
    return raw.replace("\\", "/").lstrip("./")


def _in_scope(rel_path: str, scope_prefixes: Sequence[str]) -> bool:
    if not rel_path.endswith(".py"):
        return False
    if not scope_prefixes:
        return True
    return any(rel_path.startswith(prefix) for prefix in scope_prefixes)


def _excluded_for_mypy(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    return any(part in MYPY_EXCLUDED_SEGMENTS for part in parts)


def _resolve_merge_base(repo_root: Path, base_ref: str | None, head_ref: str | None, *, staged: bool) -> str | None:
    if staged:
        proc = _run_git(repo_root, ["rev-parse", "--verify", "HEAD^{commit}"], check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    target_head = head_ref or "HEAD"
    if base_ref:
        _run_git(repo_root, ["cat-file", "-e", f"{base_ref}^{{commit}}"])
        return _run_git(repo_root, ["merge-base", base_ref, target_head]).stdout.strip()

    for candidate in ("origin/dev", "dev", "origin/main", "main"):
        probe = _run_git(repo_root, ["rev-parse", "--verify", f"{candidate}^{{commit}}"], check=False)
        if probe.returncode == 0:
            mb = _run_git(repo_root, ["merge-base", candidate, target_head], check=False)
            if mb.returncode == 0 and mb.stdout.strip():
                return mb.stdout.strip()

    head_probe = _run_git(repo_root, ["rev-parse", "--verify", "HEAD^{commit}"], check=False)
    return head_probe.stdout.strip() if head_probe.returncode == 0 else None


def _parse_name_status_z(raw: bytes, scope_prefixes: Sequence[str]) -> list[ChangedFile]:
    tokens = [t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\0") if t]
    changed: list[ChangedFile] = []
    idx = 0
    while idx < len(tokens):
        status_token = tokens[idx]
        idx += 1
        code = status_token[:1]
        if code in {"R", "C"}:
            if idx + 1 >= len(tokens):
                break
            old_path = _normalize_rel(tokens[idx])
            new_path = _normalize_rel(tokens[idx + 1])
            idx += 2
            if _in_scope(new_path, scope_prefixes):
                changed.append(ChangedFile(status=code, old_path=old_path, new_path=new_path))
        else:
            if idx >= len(tokens):
                break
            path = _normalize_rel(tokens[idx])
            idx += 1
            if not _in_scope(path, scope_prefixes):
                continue
            item_old_path: str | None = None if code == "A" else path
            changed.append(ChangedFile(status=code, old_path=item_old_path, new_path=path))
    return changed


def discover_changed_files(
    repo_root: Path,
    merge_base: str | None,
    *,
    head_ref: str | None = None,
    staged: bool = False,
    explicit_files: Sequence[str] | None = None,
    scope_prefixes: Sequence[str] = DEFAULT_SCOPE_PREFIXES,
) -> list[ChangedFile]:
    """Collect changed Python files in scope with base/head path mapping."""
    if explicit_files is not None:
        results: list[ChangedFile] = []
        seen: set[str] = set()
        for raw in explicit_files:
            rel = _normalize_rel(raw)
            if rel in seen or not _in_scope(rel, scope_prefixes):
                continue
            if not staged and not (repo_root / rel).is_file():
                continue
            seen.add(rel)
            old_path: str | None = None
            if merge_base:
                exists = _run_git(repo_root, ["cat-file", "-e", f"{merge_base}:{rel}"], check=False)
                if exists.returncode == 0:
                    old_path = rel
            results.append(ChangedFile(status="M" if old_path else "A", old_path=old_path, new_path=rel))
        return results

    if staged:
        if merge_base is None:
            raw_bytes = _run_git_bytes(repo_root, ["diff", "--cached", "--name-status", "-z", "--diff-filter=AMCR"])
        else:
            raw_bytes = _run_git_bytes(
                repo_root,
                ["diff", "--cached", "--name-status", "-M", "-z", "--diff-filter=AMCR", merge_base],
            )
        return _parse_name_status_z(raw_bytes, scope_prefixes)

    if merge_base is None:
        return []

    diff_args = ["diff", "--name-status", "-M", "-z", "--diff-filter=AMCR", merge_base]
    if head_ref:
        diff_args.append(head_ref)
    changed = _parse_name_status_z(_run_git_bytes(repo_root, diff_args), scope_prefixes)

    if not head_ref:
        seen = {item.new_path for item in changed}
        untracked_raw = _run_git_bytes(repo_root, ["ls-files", "--others", "--exclude-standard", "-z"])
        for entry in untracked_raw.split(b"\0"):
            if not entry:
                continue
            rel = _normalize_rel(entry.decode("utf-8", errors="surrogateescape"))
            if rel not in seen and _in_scope(rel, scope_prefixes) and (repo_root / rel).is_file():
                changed.append(ChangedFile(status="A", old_path=None, new_path=rel))
                seen.add(rel)

    return changed


def _run_ruff(workdir: Path, rel_paths: Sequence[str], python_exe: str) -> list[Finding]:
    if not rel_paths:
        return []
    cmd = [
        python_exe,
        "-m",
        "ruff",
        "check",
        "--force-exclude",
        "--no-fix",
        "--output-format",
        "json",
        *rel_paths,
    ]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)  # nosec: B603
    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout).strip()
        raise RatchetError(f"ruff failed (exit {proc.returncode}): {detail}")
    output = proc.stdout.strip()
    if not output:
        if proc.returncode == 1:
            detail = proc.stderr.strip()
            raise RatchetError(f"ruff exited 1 with empty JSON output: {detail}")
        return []
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise RatchetError(f"ruff produced invalid JSON: {exc}: {output[:300]}") from exc
    if not isinstance(payload, list):
        raise RatchetError(f"ruff JSON root must be a list, got {type(payload).__name__}")

    findings: list[Finding] = []
    workdir_resolved = workdir.resolve()
    for item in payload:
        raw_filename = str(item.get("filename", ""))
        file_path = Path(raw_filename)
        try:
            rel = file_path.resolve().relative_to(workdir_resolved).as_posix()
        except ValueError:
            rel = _normalize_rel(raw_filename)
        loc = item.get("location") or {}
        code = str(item.get("code") or "RUFF_ERROR")
        message = str(item.get("message") or "")
        findings.append(
            Finding(
                path=rel,
                line=int(loc.get("row", 0) or 0),
                col=int(loc.get("column", 0) or 0),
                code=code,
                message=message,
            )
        )
    return findings


def _run_mypy(workdir: Path, rel_paths: Sequence[str], python_exe: str) -> list[Finding]:
    if not rel_paths:
        return []
    config_file = workdir / "pyproject.toml"
    cmd = [
        python_exe,
        "-m",
        "mypy",
        "--follow-imports=silent",
        "--ignore-missing-imports",
        "--show-error-codes",
        "--no-error-summary",
        "--no-color-output",
        "--hide-error-context",
    ]
    if config_file.is_file():
        cmd.extend(["--config-file", str(config_file)])
    cmd.extend(rel_paths)

    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)  # nosec: B603
    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout).strip()
        raise RatchetError(f"mypy failed (exit {proc.returncode}): {detail}")

    findings: list[Finding] = []
    unparsed_lines: list[str] = []
    target_set = {_normalize_rel(p) for p in rel_paths}
    workdir_resolved = workdir.resolve()
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _MYPY_LINE_RE.match(line)
        if not match:
            unparsed_lines.append(line)
            continue
        if match.group("severity") != "error":
            continue
        raw_path = match.group("path")
        candidate = Path(raw_path)
        if candidate.is_absolute():
            try:
                rel = candidate.resolve().relative_to(workdir_resolved).as_posix()
            except ValueError:
                rel = _normalize_rel(raw_path)
        else:
            rel = _normalize_rel(raw_path)
        if rel not in target_set:
            continue
        findings.append(
            Finding(
                path=rel,
                line=int(match.group("line")),
                col=int(match.group("col") or 0),
                code=match.group("code") or "mypy-error",
                message=match.group("message").strip(),
            )
        )

    if proc.returncode == 1 and not findings:
        detail = "\n".join(unparsed_lines[:10]) or proc.stderr.strip() or proc.stdout.strip()
        raise RatchetError(f"mypy exited 1 without parseable findings: {detail}")
    return findings


def _run_tool(tool: ToolName, workdir: Path, rel_paths: Sequence[str], python_exe: str) -> list[Finding]:
    if tool == "ruff":
        return _run_ruff(workdir, rel_paths, python_exe)
    if tool == "mypy":
        return _run_mypy(workdir, rel_paths, python_exe)
    raise RatchetError(f"Unsupported tool: {tool}")


def _materialize_snapshot(
    repo_root: Path,
    tmp_dir: Path,
    paths: Sequence[str],
    revision: str,
    tool: ToolName,
) -> list[str]:
    """Keep local imports at the same revision as the modules mypy checks."""
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        (tmp_dir / "pyproject.toml").write_bytes(pyproject.read_bytes())

    if tool == "mypy":
        # Missing modules become Any under --ignore-missing-imports. Export
        # package markers, stubs and sources together, including unchanged imports.
        tree = revision or _run_git(repo_root, ["write-tree"]).stdout.strip()
        archive = tmp_dir / "sources.zip"
        _run_git(repo_root, ["archive", "--format=zip", "-0", f"--output={archive}", tree, "--", "*py*"])
        with zipfile.ZipFile(archive) as sources:
            for name in sources.namelist():
                if name.endswith((".py", ".pyi", "/py.typed")):
                    sources.extract(name, tmp_dir)
    else:
        for rel_path in paths:
            dest = tmp_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(_run_git_bytes(repo_root, ["show", f"{revision}:{rel_path}"]))
    return list(paths)


def compare_counts(
    changed: Sequence[ChangedFile],
    base_findings: Sequence[Finding],
    head_findings: Sequence[Finding],
) -> list[Regression]:
    """Compare per-(file, code) counts and return all regressions."""
    old_to_new: dict[str, str] = {}
    new_file_paths: set[str] = set()
    for item in changed:
        if item.old_path is None:
            new_file_paths.add(item.new_path)
        else:
            old_to_new[item.old_path] = item.new_path

    base_counts: Counter[tuple[str, str]] = Counter()
    for finding in base_findings:
        mapped_path = old_to_new.get(finding.path, finding.path)
        base_counts[(mapped_path, finding.code)] += 1

    head_counts: Counter[tuple[str, str]] = Counter()
    grouped_head: dict[tuple[str, str], list[Finding]] = {}
    for finding in head_findings:
        key = (finding.path, finding.code)
        head_counts[key] += 1
        grouped_head.setdefault(key, []).append(finding)

    regressions: list[Regression] = []
    for key in sorted(head_counts):
        path, code = key
        head_count = head_counts[key]
        base_count = 0 if path in new_file_paths else base_counts.get(key, 0)
        if head_count > base_count:
            regressions.append(
                Regression(
                    path=path,
                    code=code,
                    base_count=base_count,
                    head_count=head_count,
                    is_new_file=path in new_file_paths,
                    findings=tuple(grouped_head[key]),
                )
            )
    return regressions


def _format_regressions(tool: ToolName, regressions: Sequence[Regression]) -> str:
    lines = [f"{tool} diff-ratchet FAILED ({len(regressions)} regressed file/code group(s)):"]
    for reg in regressions:
        if reg.is_new_file:
            lines.append(f"  NEW FILE {reg.path} [{reg.code}]: {reg.head_count} finding(s) (0 allowed)")
        else:
            lines.append(
                f"  REGRESSION {reg.path} [{reg.code}]: {reg.base_count} -> {reg.head_count}"
            )
        for finding in reg.findings:
            loc = f"{finding.path}:{finding.line}:{finding.col}" if finding.col else f"{finding.path}:{finding.line}"
            lines.append(f"    {loc}: {finding.message} [{finding.code}]")
    return "\n".join(lines)


def run_ratchet(
    tool: ToolName,
    repo_root: Path,
    base_ref: str | None,
    *,
    head_ref: str | None = None,
    staged: bool = False,
    explicit_files: Sequence[str] | None = None,
    scope_prefixes: Sequence[str] = DEFAULT_SCOPE_PREFIXES,
    python_executable: str | None = None,
) -> int:
    """Run the diff-gated static ratchet and return 0 on pass, non-zero on failure."""
    python_exe = python_executable or sys.executable
    try:
        merge_base = _resolve_merge_base(repo_root, base_ref, head_ref, staged=staged)
        changed = discover_changed_files(
            repo_root,
            merge_base,
            head_ref=head_ref,
            staged=staged,
            explicit_files=explicit_files,
            scope_prefixes=scope_prefixes,
        )
        if tool == "mypy":
            changed = [c for c in changed if not _excluded_for_mypy(c.new_path)]
        if not staged:
            changed = [c for c in changed if (repo_root / c.new_path).is_file()]
        if not changed:
            print(f"{tool} diff-ratchet: no scoped Python files changed; passed.")
            return 0

        if staged:
            with tempfile.TemporaryDirectory(prefix=f"tldw-{tool}-staged-") as staged_dir:
                staged_paths = _materialize_snapshot(
                    repo_root, Path(staged_dir), [item.new_path for item in changed], "", tool
                )
                head_findings = _run_tool(tool, Path(staged_dir), staged_paths, python_exe)
        else:
            head_paths = [item.new_path for item in changed]
            head_findings = _run_tool(tool, repo_root, head_paths, python_exe)

        # Optimization: if head has 0 findings, no regression is possible.
        if not head_findings:
            print(f"{tool} diff-ratchet: {len(changed)} file(s) checked, 0 findings; passed.")
            return 0

        # Only evaluate base snapshots for modified/renamed files that actually have head findings.
        files_with_head_findings = {f.path for f in head_findings}
        base_candidates = [
            item
            for item in changed
            if item.old_path is not None and item.new_path in files_with_head_findings
        ]
        base_findings: list[Finding] = []
        if base_candidates and merge_base:
            with tempfile.TemporaryDirectory(prefix=f"tldw-{tool}-base-") as base_dir:
                base_paths = _materialize_snapshot(
                    repo_root, Path(base_dir), [item.old_path for item in base_candidates if item.old_path], merge_base, tool
                )
                base_findings = _run_tool(tool, Path(base_dir), base_paths, python_exe)

        regressions = compare_counts(changed, base_findings, head_findings)
        if regressions:
            print(_format_regressions(tool, regressions), file=sys.stderr)
            return 1

        print(
            f"{tool} diff-ratchet: {len(changed)} file(s) checked, "
            f"0 new findings introduced (legacy baseline unchanged or reduced); passed."
        )
        return 0
    except RatchetError as exc:
        print(f"{tool} diff-ratchet ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enforce diff-gated ruff or mypy ratchets on changed Python files.",
    )
    parser.add_argument("--tool", choices=("ruff", "mypy"), required=True)
    parser.add_argument("--base", help="Base git ref/SHA (defaults to origin/dev locally).")
    parser.add_argument("--head", help="Optional head git ref/SHA (CI PR head).")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check only staged index files against HEAD (for pre-commit).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Optional explicit repo-relative file paths to evaluate.",
    )
    parser.add_argument(
        "--scope-prefix",
        action="append",
        dest="scope_prefixes",
        help="Restrict checks to paths starting with this prefix (repeatable).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = Path(_run_git(Path.cwd(), ["rev-parse", "--show-toplevel"]).stdout.strip())
    prefixes = tuple(args.scope_prefixes) if args.scope_prefixes else DEFAULT_SCOPE_PREFIXES
    return run_ratchet(
        args.tool,
        repo_root,
        args.base,
        head_ref=args.head,
        staged=args.staged,
        explicit_files=args.files,
        scope_prefixes=prefixes,
    )


if __name__ == "__main__":
    raise SystemExit(main())
