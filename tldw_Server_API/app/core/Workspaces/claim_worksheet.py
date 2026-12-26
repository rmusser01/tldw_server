"""Build a private, non-authoritative Claim Ledger worksheet for one checked table."""

from __future__ import annotations

import csv
import html
import io
import json
import re
import unicodedata
from typing import Any, Literal

from ..DB_Management.ChaChaNotes_DB import CharactersRAGDB
from ..Research_Workspace import claim_evidence
from ..Research_Workspace.claim_ledger import Head, ReviewConflict, digest

WorksheetFormat = Literal["json", "csv", "md"]
CONTENT_TYPES = {"json": "application/json", "csv": "text/csv", "md": "text/markdown"}


def project(db: CharactersRAGDB, media: Any, head: Head) -> dict:
    """Allowlist worksheet fields. Resolve ranges, but never copy passages or private reasons."""
    evidence = claim_evidence.resolve(db, media, head)
    run, rows = db.workspace_store.claim_reviews.checked_snapshot(head, current=evidence.inputs)
    units = claim_evidence.saved_units(db, head)
    if not rows or len(rows) != len(units):
        raise ReviewConflict
    items = []
    for row, unit in zip(rows, units, strict=True):
        if row["unit_key"] != unit.unit_id or row["assertion_digest"] != digest(unit.text):
            raise ReviewConflict
        checked = evidence.present(row)
        items.append(
            {
                "occurrence_id": row["occurrence_id"],
                "unit_key": row["unit_key"],
                "unit_ordinal": row["unit_ordinal"],
                "claim_id": row["claim_id"],
                "claim_text": unit.text,
                "machine_status": row["machine_status"],
                "checked_at": row["checked_at"],
                "issues": checked["issues"],
                "evidence": [{key: ref[key] for key in ("source_id", "start", "end")} for ref in checked["evidence"]],
                "action": row["action"],
                "review_version": row["review_version"],
                "decided_at": row["decided_at"],
                "origin_run_id": row["origin_run_id"],
                "origin_occurrence_id": row["origin_occurrence_id"],
            }
        )
    issues = json.loads(run["issues_json"])
    complete = (
        run["verdict"] == "grounded"
        and not issues
        and run["checked_units"] == len(items)
        and all(
            r["action"] == "approve" and r["machine_status"] == "verified" and r["evidence"] and not r["issues"]
            for r in items
        )
    )
    return {
        "worksheet_status": "reviewed" if complete else "draft",
        "freshness": "current",
        "workspace_id": head.workspace_id,
        "artifact_id": head.artifact_id,
        "artifact_version_id": head.artifact_version_id,
        "version": head.version,
        "ledger_id": head.ledger_id,
        "run_id": head.run_id,
        "revision": head.revision,
        "verdict": run["verdict"],
        "run_issues": issues,
        "expected_units": run["expected_units"],
        "checked_units": run["checked_units"],
        "reviewed_units": sum(r["action"] != "pending" for r in items),
        "occurrences": items,
    }


def _text(value: Any) -> str:
    """Keep nested issue and range lists machine readable even in a CSV cell."""
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def _csv_cell(value: Any) -> str:
    """Guard even whitespace-obscured operators and spreadsheet control prefixes."""
    text = _text(value)
    for char in text:
        if char in "=+-@＝＋－＠\t\r\n":
            return "'" + text
        if not char.isspace() and unicodedata.category(char) not in {"Cc", "Cf"}:
            break
    return text


def _markdown_fields(fields: dict) -> list[str]:
    """Keep untrusted values on a single list line and escape Markdown and HTML syntax."""
    lines = []
    for key, value in fields.items():
        escaped = html.escape(_text(value), quote=False)
        escaped = re.sub(r"[\\`*_{}\[\]()#!|~\r\n]", lambda match: f"&#{ord(match[0])};", escaped)
        lines.append(f"- **{key.replace('_', ' ').capitalize()}** {escaped}")
    return lines


def render(sheet: dict, fmt: WorksheetFormat) -> str:
    """Encode one bounded projection in memory so authorization can be checked before release."""
    if fmt == "json":
        return json.dumps(sheet, ensure_ascii=False, indent=2) + "\n"
    meta = {key: value for key, value in sheet.items() if key != "occurrences"}
    rows = sheet["occurrences"]
    if fmt == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, quoting=csv.QUOTE_ALL)
        writer.writerow([*meta, *rows[0]])
        for row in rows:
            writer.writerow(_csv_cell(v) for v in (*meta.values(), *row.values()))
        return buffer.getvalue()
    lines = ["# Private Claim Ledger worksheet", "", *_markdown_fields(meta)]
    for row in rows:
        lines.extend(["", f"## Row {row['unit_ordinal']}", "", *_markdown_fields(row)])
    return "\n".join(lines) + "\n"
