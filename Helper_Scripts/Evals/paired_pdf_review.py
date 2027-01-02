"""Review first-attempt answers on the frozen Mandate panel without sending labels to the model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from Helper_Scripts.Evals.political_pdf_eval_report import _attempt, _fingerprint, _load, _path, _read_json

from tldw_Server_API.app.core.Claims_Extraction.citation_syntax import CITATION_RUN

PANEL = Path(__file__).parent / "configs/mandate_15.v1.json"


def panel_cases() -> list[dict]:
    return _read_json(PANEL)["cases"]


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text.casefold())) + " "


def missing_parts(case: dict, answer: str) -> list[str]:
    """Literal signals for reviewer triage only. Evidence rows cannot complete missing prose."""
    plain = CITATION_RUN.sub(" ", answer)
    prose = _words(plain)
    clauses = [_words(s) for s in re.split(r"[.!?;\n]", plain)]
    missing = []
    for label, alternatives in case["review_parts"].items():
        anchors = case.get("review_anchors", {}).get(label, [])
        # A second actor's powers elsewhere in an answer cannot fill this slot.
        groups = [alternatives, *anchors]
        if not any(all(any(_words(option) in text for option in group) for group in groups)
                   for text in (clauses if anchors else [prose])):
            missing.append(label)
    return missing


def totals(grades: list[str]) -> list[int]:
    """A usable grade requires all four review dimensions to pass."""
    if not grades or any(not isinstance(g, str) or not re.fullmatch("[01]{5}", g)
                         or (g.endswith("1") and "0" in g) for g in grades):
        raise ValueError("Expected complete five-bit review scores")
    return [sum(map(int, column)) for column in zip(*grades, strict=True)]


def compare_grades(rows: list[dict], grades: dict) -> dict:
    """Bind human review to the exact trial so old labels cannot slip into a fresh run."""
    if set(grades) != {row["id"] for row in rows}:
        raise ValueError("Grade every first attempt exactly once")
    scores = []
    unanswered = []
    for row in rows:
        grade = grades[row["id"]]
        if grade["fingerprint"] != row["fingerprint"]:
            raise ValueError("Mismatched or missing first attempt")
        if not row["answer"].strip():
            if grade["score"] != "00000":
                raise ValueError("Mismatched grade for unanswered first attempt")
            unanswered.append(row["id"])
        scores.append(grade["score"])
    result = {"current": totals(scores), "unanswered": unanswered}
    for system in ("notebooklm", "previous_luna"):
        result[system] = totals([row[system] for row in rows])
        for bit, label in (("1", "gains"), ("0", "losses")):
            result[f"{system}_{label}"] = [row["id"] for row, score in zip(rows, scores, strict=True)
                                          if score[-1] == bit and row[system][-1] != bit]
    return result


def review_rows(root: Path) -> list[dict]:
    """Require the exact source and questions, preserving the original answer even on rejection."""
    manifest, cases, _, records = _load(root)
    config = manifest["config"]
    panel = _read_json(PANEL)
    if (manifest["source_sha256"] != panel["source_sha256"] or len(cases) != len(panel["cases"])
            or len(config["models"]) != 1 or config["qa"]["contexts"] != ["retrieved"]
            or not config.get("verification", {}).get("required")):
        raise ValueError("Expected the full single-model strict retrieval pilot")
    first = {r["operation_id"]: r for r in records if r["attempt"] == 1}
    rows = []
    for item in panel["cases"]:
        name = item["id"]
        if any(cases.get(name, {}).get(k) != item[k] for k in ("question", "source_pages")):
            raise ValueError(f"Changed question or reference pages for {name}")
        key = f"{config['models'][0]['key']}:{name}:retrieved"
        qa = first["qa:" + key]
        check = first.get("qa-verification:" + key)
        verification = {}
        if check and check.get("http_status") == 200:
            verification = _attempt(root, check, item, config)["metrics"]["strict_verification"]
        answer = ""
        if qa.get("http_status") == 200 and qa.get("checks", {}).get("structured_output_valid"):
            content = _read_json(_path(root, qa["response_path"]))["body"]["choices"][0]["message"]["content"]
            answer = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", content))["summary"]
        rows.append({"id": name, "question": item["question"], "answer": answer,
                     "review_parts_not_found": missing_parts(item, answer),
                     "citation_review": qa.get("checks", {}).get("citation_review"),
                     "claims_supported": verification.get("all_claims_supported"),
                     "notebooklm": item["notebooklm"], "previous_luna": item["previous_luna"],
                     "fingerprint": _fingerprint([key, qa["utc_time"], answer, verification])})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--grades", type=Path, help="Completed JSON grades from the review packet")
    args = parser.parse_args()
    rows = review_rows(args.run.resolve())
    report = {"columns": _read_json(PANEL)["score_columns"], "rows": rows}
    if args.grades:
        report["comparison"] = compare_grades(rows, _read_json(args.grades))
    else:
        report["grades"] = {r["id"]: {"fingerprint": r["fingerprint"], "score": ""} for r in rows}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
