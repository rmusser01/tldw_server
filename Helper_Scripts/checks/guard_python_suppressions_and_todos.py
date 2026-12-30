#!/usr/bin/env python3
"""Diff-scoped Python suppression and TODO/FIXME guard (TASK-16446).

Inspects newly added Python comment lines (using ``tokenize`` so string
literals never false-positive) under ``tldw_Server_API/`` and
``Helper_Scripts/``:

- ``# noqa`` must include explicit rule code(s) and a reason after ``--`` or
  ``-`` (e.g. ``# noqa: F401 -- re-exported public symbol``).
- ``# type: ignore`` must include explicit bracketed code(s) and a reason
  after a second ``#`` (e.g. ``# type: ignore[arg-type]  # third-party stub``).
- ``# nosec`` must include at least one explicit Bandit rule ID (``B\\d{3}``).
- ``TODO``, ``FIXME``, and ``XXX`` markers must reference a task, issue, or
  ADR (``TASK-\\d+``, ``#\\d+``, or ``ADR-\\d+``).
"""

from __future__ import annotations

import argparse
import codecs
import io
import os
import re
import shutil
import subprocess  # nosec: B404
import sys
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SCOPE_PREFIXES: tuple[str, ...] = (
    "tldw_Server_API/",
    "Helper_Scripts/",
)

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

_NOQA_RE = re.compile(r"\bnoqa\b(?P<rest>.*)", re.IGNORECASE)
_NOQA_VALID_RE = re.compile(
    r"^\s*:\s*[A-Z]{1,6}\d{2,4}(?:\s*,\s*[A-Z]{1,6}\d{2,4})*\s+(?:--|-)\s*\S+",
    re.IGNORECASE,
)

_TYPE_IGNORE_RE = re.compile(r"\btype\s*:\s*ignore(?P<rest>.*)")
_TYPE_IGNORE_VALID_RE = re.compile(
    r"^\s*\[[\w-]+(?:\s*,\s*[\w-]+)*\]\s+#\s*[^#\s]",
)

_NOSEC_RE = re.compile(r"\bnosec\b(?P<rest>.*)", re.IGNORECASE)
_NOSEC_VALID_RE = re.compile(r"\bB\d{3}\b")

_TODO_RE = re.compile(r"\b(?:TODO|FIXME|XXX)\b")
_TRACKER_REF_RE = re.compile(r"(?:\bTASK-\d+(?:\.\d+)*\b|#\d+\b|\bADR-\d+\b)")


class GuardError(RuntimeError):
    """Fail-closed operational error."""


@dataclass(frozen=True)
class Violation:
    """Single diff-scoped comment guard failure."""

    path: str
    line: int
    rule: str
    message: str
    comment: str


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
        raise GuardError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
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
        raise GuardError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout


def _normalize_rel(raw: str) -> str:
    return raw.replace("\\", "/").lstrip("./")


def _in_scope(rel_path: str, scope_prefixes: Sequence[str]) -> bool:
    if not rel_path.endswith(".py"):
        return False
    if not scope_prefixes:
        return True
    return any(rel_path.startswith(prefix) for prefix in scope_prefixes)


def _resolve_merge_base(repo_root: Path, base_ref: str | None, *, staged: bool) -> str | None:
    if staged:
        probe = _run_git(repo_root, ["rev-parse", "--verify", "HEAD^{commit}"], check=False)
        return probe.stdout.strip() if probe.returncode == 0 else None

    if base_ref:
        _run_git(repo_root, ["cat-file", "-e", f"{base_ref}^{{commit}}"])
        return _run_git(repo_root, ["merge-base", base_ref, "HEAD"]).stdout.strip()

    for candidate in ("origin/dev", "dev", "origin/main", "main"):
        probe = _run_git(repo_root, ["rev-parse", "--verify", f"{candidate}^{{commit}}"], check=False)
        if probe.returncode == 0:
            mb = _run_git(repo_root, ["merge-base", candidate, "HEAD"], check=False)
            if mb.returncode == 0 and mb.stdout.strip():
                return mb.stdout.strip()

    head = _run_git(repo_root, ["rev-parse", "--verify", "HEAD^{commit}"], check=False)
    return head.stdout.strip() if head.returncode == 0 else None


def _parse_added_lines_by_file(diff_text: str, scope_prefixes: Sequence[str]) -> dict[str, set[int]]:
    added: dict[str, set[int]] = {}
    current_file: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw_target = line[4:].strip()
            if raw_target.startswith('"') and raw_target.endswith('"'):
                # Git quotes special paths with C escapes, including octal UTF-8 bytes.
                name, _ = codecs.escape_decode(raw_target[1:-1].encode("utf-8"))
                raw_target = os.fsdecode(name)
            if raw_target == "/dev/null":
                current_file = None
                continue
            rel = _normalize_rel(raw_target[2:] if raw_target.startswith("b/") else raw_target)
            current_file = rel if _in_scope(rel, scope_prefixes) else None
            continue
        if current_file is None:
            continue
        match = _HUNK_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0:
            continue
        added.setdefault(current_file, set()).update(range(start, start + count))
    return added


def _extract_comments(source: str) -> list[tuple[int, str]]:
    comments: list[tuple[int, str]] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                comments.append((tok.start[0], tok.string))
    except tokenize.TokenError:
        for idx, line in enumerate(source.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                comments.append((idx, stripped))
    return comments


def check_source_comments(rel_path: str, source: str, added_lines: set[int] | None) -> list[Violation]:
    """Check Python comment tokens on added lines (or all lines when ``added_lines`` is None)."""
    violations: list[Violation] = []
    for line_no, comment_text in _extract_comments(source):
        if added_lines is not None and line_no not in added_lines:
            continue
        body = comment_text.lstrip("#").strip()

        noqa_match = _NOQA_RE.search(body)
        if noqa_match and not _NOQA_VALID_RE.match(noqa_match.group("rest")):
            violations.append(
                Violation(
                    path=rel_path,
                    line=line_no,
                    rule="noqa-reason",
                    message="# noqa must name explicit rule code(s) and a reason (e.g. `# noqa: F401 -- <reason>`)",
                    comment=comment_text,
                )
            )

        ti_match = _TYPE_IGNORE_RE.search(body)
        if ti_match and not _TYPE_IGNORE_VALID_RE.match(ti_match.group("rest")):
            violations.append(
                Violation(
                    path=rel_path,
                    line=line_no,
                    rule="type-ignore-reason",
                    message="# type: ignore must specify error code(s) and a reason (e.g. `# type: ignore[arg-type]  # <reason>`)",
                    comment=comment_text,
                )
            )

        nosec_match = _NOSEC_RE.search(body)
        if nosec_match and not _NOSEC_VALID_RE.search(nosec_match.group("rest")):
            violations.append(
                Violation(
                    path=rel_path,
                    line=line_no,
                    rule="nosec-code",
                    message="# nosec must name at least one Bandit rule ID (e.g. `# nosec: B404`)",
                    comment=comment_text,
                )
            )

        if _TODO_RE.search(body) and not _TRACKER_REF_RE.search(body):
            violations.append(
                Violation(
                    path=rel_path,
                    line=line_no,
                    rule="todo-ref",
                    message="TODO/FIXME/XXX comments must include a TASK-<n>, #<issue>, or ADR-<n> reference",
                    comment=comment_text,
                )
            )

    return violations


def run_guard(
    repo_root: Path,
    *,
    base_ref: str | None = None,
    staged: bool = False,
    head_ref: str | None = None,
    scope_prefixes: Sequence[str] = DEFAULT_SCOPE_PREFIXES,
) -> int:
    """Run the diff-scoped suppression/TODO guard and return exit status."""
    try:
        added_by_file: dict[str, set[int] | None] = {}
        if head_ref:
            if not base_ref or staged:
                raise GuardError("A committed range requires two refs and no staged changes argument")
            # Resolve both endpoints before using them in a revision expression or path lookup.
            base, head_ref = (
                _run_git(repo_root, ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"]).stdout.strip()
                for ref in (base_ref, head_ref)
            )
            diff_out = _run_git(
                repo_root, ["diff", "--unified=0", "--no-color", f"{base}...{head_ref}", "--"]
            ).stdout
            added_by_file.update(_parse_added_lines_by_file(diff_out, scope_prefixes))
        elif staged:
            merge_base = _resolve_merge_base(repo_root, base_ref, staged=True)
            diff_args = ["diff", "--cached", "--unified=0", "--no-color"]
            if merge_base:
                diff_args.append(merge_base)
            diff_out = _run_git(repo_root, diff_args).stdout
            for rel, lines in _parse_added_lines_by_file(diff_out, scope_prefixes).items():
                added_by_file[rel] = lines
        else:
            merge_base = _resolve_merge_base(repo_root, base_ref, staged=False)
            if merge_base:
                diff_out = _run_git(
                    repo_root,
                    ["diff", "--unified=0", "--no-color", merge_base],
                ).stdout
                for rel, lines in _parse_added_lines_by_file(diff_out, scope_prefixes).items():
                    added_by_file[rel] = lines

            untracked = _run_git_bytes(repo_root, ["ls-files", "--others", "--exclude-standard", "-z"])
            for entry in untracked.split(b"\0"):
                if not entry:
                    continue
                rel = _normalize_rel(entry.decode("utf-8", errors="surrogateescape"))
                if _in_scope(rel, scope_prefixes) and (repo_root / rel).is_file():
                    added_by_file[rel] = None

        violations: list[Violation] = []
        for rel in sorted(added_by_file):
            if staged or head_ref:
                source = _run_git_bytes(repo_root, ["show", f"{head_ref or ''}:{rel}"]).decode("utf-8", errors="replace")
            else:
                path = repo_root / rel
                if not path.is_file():
                    continue
                source = path.read_text(encoding="utf-8", errors="replace")
            violations.extend(check_source_comments(rel, source, added_by_file[rel]))

        if violations:
            print(f"Python suppression/TODO guard FAILED ({len(violations)} violation(s)):", file=sys.stderr)
            for v in violations:
                print(f"  {v.path}:{v.line} [{v.rule}]: {v.message}", file=sys.stderr)
                print(f"    {v.comment}", file=sys.stderr)
            return 1

        return 0
    except GuardError as exc:
        print(f"Python suppression/TODO guard ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reject unreasoned Python suppressions and unreferenced TODOs on added lines.",
    )
    parser.add_argument("--base", help="Base git ref/SHA (defaults to origin/dev locally).")
    parser.add_argument("--staged", action="store_true", help="Inspect only staged index diffs.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = Path(_run_git(Path.cwd(), ["rev-parse", "--show-toplevel"]).stdout.strip())
    # Hosted pre-commit runs on a clean index. Inspect the committed PR range,
    # even when the local worktree contains different bytes.
    if args.staged:
        base, head = os.getenv("PRE_COMMIT_FROM_REF"), os.getenv("PRE_COMMIT_TO_REF")
        if base and head:
            return run_guard(repo_root, base_ref=base, head_ref=head)
        if base or head:
            print("Incomplete pre-commit revision range", file=sys.stderr)
            return 2
    return run_guard(repo_root, base_ref=args.base, staged=args.staged)


if __name__ == "__main__":
    raise SystemExit(main())
