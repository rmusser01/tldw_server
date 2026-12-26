"""First-attempt corpus review with independent human labels and automatic diagnostics."""
from __future__ import annotations

import json
import re
from pathlib import Path

from Helper_Scripts.Evals.paired_pdf_review import totals
from Helper_Scripts.Evals.political_pdf_eval_report import _attempt, _fingerprint, _load, _path, _read_json
from Helper_Scripts.Evals.run_political_pdf_eval import digest, encoded


def summarize(rows: dict, grades: dict | None) -> dict:
    """Unreviewed answers have no completeness score. Keep all planned answers in totals."""
    if not rows or (grades is not None and set(rows) != set(grades)):
        raise ValueError("Grade each planned response exactly once")
    summary = {}
    for model in sorted({r["model"] for r in rows.values()}):
        batch = {k: v for k, v in rows.items() if v["model"] == model}
        scores = []
        if grades is not None:
            for key, row in batch.items():
                grade = grades[key]
                if grade["fingerprint"] != row["fingerprint"] or (not row["answer"] and grade["score"] != "00000"):
                    raise ValueError(f"Mismatched grade or missing first answer at {key}")
                scores.append(grade["score"])
        human = totals(scores) if scores else [None] * 5
        summary[model] = {
            "questions": len(batch), "pages_found": sum(v["page_hit"] for v in batch.values()),
            "clear_placement": sum(v["placed"] for v in batch.values()),
            "all_supported": sum(v["supported"] is True for v in batch.values()),
            "unchecked": sum(v["supported"] is None for v in batch.values()),
            "correct": human[0], "answer_completeness": human[1], "citation_completeness": human[2],
            "citation_correctness": human[3], "usable": human[4],
        }
    return summary


def _row(root: Path, first: dict, config: dict, model: dict, case: dict) -> dict:
    suffix = f"{model['key']}:{case['id']}:retrieved"
    search = first.get(f"retrieval:{case['id']}:{config['qa']['retrieval_mode']}", {})
    answer = first.get("qa:" + suffix, {})
    check = first.get("qa-verification:" + suffix, {})
    prose, passages, findings = "", {}, []
    if answer.get("checks", {}).get("structured_output_valid"):
        original = _read_json(_path(root, answer["response_path"]))["body"]
        content = original["choices"][0]["message"]["content"]
        prose = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", content))["summary"]
        request = _read_json(_path(root, answer["request_path"]))["context_evidence"]
        passages = {p["id"]: p["text"] for p in request["passages"]}
    support = None
    if check.get("http_status") == 200 and prose:
        metrics = _attempt(root, check, case, config)["metrics"]["strict_verification"]
        receipt = _read_json(_path(root, check["response_path"]))["body"]
        assessed = _read_json(_path(root, check["request_path"]))["body"]["text"]
        if metrics["integrity_valid"] and (assessed == prose or assessed.startswith(prose + "\n\n")):
            findings = receipt["findings"]
            if metrics["all_claims_evaluated"]:
                support = metrics["all_claims_supported"]
    gaps = answer.get("checks", {}).get("citation_review")
    audit = {}
    if case.get("evidence_anchors"):
        from Helper_Scripts.Evals.pdf_corpus import anchor_hits

        def hits(event: dict, *, initial: bool = False) -> list[bool]:
            request = _read_json(_path(root, event["request_path"])) if event.get("request_path") else {}
            context = request.get("context_evidence") or {}
            excerpts = context.get("passages", [])
            if initial:
                excerpts = context.get("initial_passages", excerpts)
            return anchor_hits(case["evidence_anchors"], [p["text"] for p in excerpts])

        audit = {"evidence_anchors": case["evidence_anchors"], "anchor_hits": {
            "retrieved": hits(first.get("qa-plan:" + suffix, answer), initial=True), "writer": hits(answer)}}
    return {**audit,
        "model": model["key"], "provider": model["provider"], "model_id": model["model"],
        "question": case["question"], "pages": [p["pdf_page"] for p in case["source_pages"]],
        "expected": case["expected_source_facts"], "answer": prose, "passages": passages, "findings": findings,
        "page_hit": search.get("outcome") == "completed" and search["checks"]["all_expected_pages_covered"],
        "placed": bool(prose) and gaps == [], "placement_gaps": gaps, "supported": support,
        "attempt_time": answer.get("utc_time"), "returned_model": original.get("model") if prose else None,
    }


def packet(out: Path, grades: dict | None = None) -> dict:
    """Read only the first recorded attempts. The review key includes document and model identity."""
    out = out.resolve()
    rows = {}
    for name, config_hash in _read_json(_path(out, "panel.json"))["documents"].items():
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
            raise ValueError("Invalid document ID")
        root = _path(out, name)
        manifest, cases, _, ledger = _load(root)
        config = manifest["config"]
        if digest(encoded(config)) != config_hash:
            raise ValueError("Unexpected document or configuration")
        first = {r["operation_id"]: r for r in ledger if r["attempt"] == 1}
        for model in config["models"]:
            for case in cases.values():
                key = f"{name}:{model['key']}:{case['id']}"
                row = _row(root, first, config, model, case)
                row["source_sha256"] = manifest["source_sha256"]
                row["fingerprint"] = _fingerprint([key, config_hash, row])
                rows[key] = row
    return {"summary": summarize(rows, grades), "rows": rows,
            "grades": {k: {"fingerprint": r["fingerprint"], "score": "", "note": ""} for k, r in rows.items()}}
