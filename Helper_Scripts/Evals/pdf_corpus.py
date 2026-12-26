"""Freeze and run source-bound QA for independent PDF panels. See PDF_CORPUS_REVIEW.md."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import pymupdf

from Helper_Scripts.Evals import run_political_pdf_eval as pilot

DEFAULT_SETTINGS = Path(__file__).parent / "configs/pdf_corpus_local.v1.json"


def _id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Use short alphanumeric IDs with optional underscores or hyphens")
    return value


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _file(root: Path, name: str) -> Path:
    path = (root / f"{_id(name)}.pdf").resolve()
    if path.parent != root.resolve():
        raise ValueError("PDF must be in the corpus directory")
    return path


def anchor_hits(anchors: list[str], passages: list[str]) -> list[bool]:
    """Check literal phrases within individual excerpts, ignoring case and PDF whitespace."""
    texts = [" ".join(re.sub(r"<br\s*/?>", " ", text.casefold()).split()) for text in passages]
    return [any(" ".join(phrase.casefold().split()) in text for text in texts) for phrase in anchors]


def freeze(spec: dict, root: Path) -> dict:
    """Create a portable question bank. No server paths, credentials or assignments."""
    documents: list[dict] = []
    seen: set[str] = set()
    for entry in spec["documents"]:
        key = _id(entry["id"])
        data = _file(root, key).read_bytes()
        fingerprint = pilot.digest(data)
        if fingerprint in seen or any(d["id"].casefold() == key.casefold() for d in documents):
            raise ValueError("Duplicate document ID or PDF")
        seen.add(fingerprint)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            cases: list[dict] = []
            for case in entry["cases"]:
                name = _id(case["id"])
                if not isinstance(case["question"], str) or not case["question"].strip() or any(c["id"] == name for c in cases):
                    raise ValueError("Missing question or duplicate case ID")
                facts = case["expected_source_facts"]
                if not isinstance(facts, list) or not facts or not all(isinstance(f, str) and f.strip() for f in facts):
                    raise ValueError("Include expected source facts for each case")
                pages = case["pages"]
                if not pages or any(type(i) is not int or not 1 <= i <= len(pdf) for i in pages):
                    raise ValueError("Use one-based physical page numbers")
                anchors = []
                for number in sorted(set(pages)):
                    text = pdf[number - 1].get_text()
                    if not text.strip():
                        raise ValueError(f"{key} page {number} has no extractable text")
                    anchors.append({"pdf_page": number, "extracted_page_sha256": pilot.digest(text.encode())})
                terms = case.get("evidence_anchors", [])
                if (not isinstance(terms, list) or any(not isinstance(t, str) or not t.strip() for t in terms)
                        or not all(anchor_hits(terms, [pdf[i - 1].get_text() for i in pages]))):
                    raise ValueError("Every evidence anchor must occur on a reference page")
                cases.append({"id": name, "question": case["question"], "source_pages": anchors,
                              "expected_source_facts": facts, **({"evidence_anchors": terms} if terms else {})})
            if not cases:
                raise ValueError("Each document needs a case")
            documents.append({"id": key, "url": entry.get("url"), "source_sha256": fingerprint,
                              "pdf_pages": len(pdf), "cases": cases})
    if not documents:
        raise ValueError("An empty corpus cannot be evaluated")
    return {"schema_version": 1, "documents": documents}


def plans(bank: dict, root: Path, settings: dict, bindings: dict, folder: Path) -> dict:
    """Validate every page and model before creating any paid requests."""
    if bank.get("schema_version") != 1 or not bank.get("documents"):
        raise ValueError("Expected a frozen PDF bank")
    pilot.fields(settings, "api models retrieval verification brief_pipeline frozen_briefs")
    settings = settings.copy()
    briefs = settings.pop("brief_pipeline", False)
    if not settings["models"] or len(settings["retrieval"]["modes"]) != 1:
        raise ValueError("Provide at least one model and one retrieval mode per trial")
    keys = [_id(d["id"]) for d in bank["documents"]]
    if len({k.casefold() for k in keys}) != len(keys) or len({d["source_sha256"] for d in bank["documents"]}) != len(keys):
        raise ValueError("Repeated document in frozen panel")
    frozen = settings.get("frozen_briefs")
    if "frozen_briefs" in settings:
        if not isinstance(frozen, dict) or set(frozen) != set(keys):
            raise ValueError("Frozen outlines must cover every document")
        settings.pop("frozen_briefs")
    if bindings and set(bindings) != set(keys):
        raise ValueError("Provide a binding for each PDF")
    folder.mkdir(mode=0o700)
    result = {}
    for doc in bank["documents"]:
        key = doc["id"]
        fixture = folder / (key + ".json")
        _write(fixture, doc)
        binding = bindings[key] if bindings else {"media_id": 1, "workspace_id": "offline"}
        if not isinstance(binding["workspace_id"], str) or not binding["workspace_id"].strip():
            raise ValueError("Each PDF must have a workspace")
        config = {"schema_version": 1, **settings, "cases": str(fixture),
                  "workspace_id": binding["workspace_id"],
                  "source": {"path": str(_file(root, key)), "sha256": doc["source_sha256"],
                             "pdf_pages": doc["pdf_pages"], "media_id": binding["media_id"]},
                  "qa": {"contexts": ["retrieved"], "retrieval_mode": settings["retrieval"]["modes"][0],
                         "brief_pipeline": briefs},
                  "verification": {**settings.get("verification", {}), "required": True}}
        if frozen is not None:
            config["qa"]["frozen_briefs"] = frozen[key]
        path = folder / (key + ".config.json")
        _write(path, config)
        result[key] = pilot.load_plan(path)
    return result


def run_all(prepared: dict, out: Path) -> int:
    """Use the same owned-source journal as the single-document pilot."""
    from Helper_Scripts.common.repo_utils import configure_local_egress

    # Report imports initialize the HTTP client and snapshot the local port policy.
    configure_local_egress(next(iter(prepared.values()))["config"]["api"]["base_url"])
    from Helper_Scripts.Evals.pdf_corpus_review import packet
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report

    # Journal every document before spending on any of them. Resume reuses
    # these GET receipts and keeps skipped cases in the first-attempt review.
    failed = False
    for key, plan in prepared.items():
        with pilot.Runner(plan, out / key) as trial:
            checks = trial.source()
            if plan["config"]["qa"]["retrieval_mode"] != "text":
                checks.append(trial.vector_readiness())
            if any(row["outcome"] != "completed" for row in checks):
                print(f"Source checks failed for {key}", file=sys.stderr)
                failed = True
                continue
            try:
                trial.canonical_source()
            except ValueError as exc:
                print(f"Source checks failed for {key}: {exc}", file=sys.stderr)
                failed = True
    ready = not failed
    for key, plan in prepared.items():
        directory = out / key
        if ready:
            print(f"Running {key}", file=sys.stderr, flush=True)
            with pilot.Runner(plan, directory, resume=True) as trial:
                results = trial.execute(["qa"])
            failed |= any(row["outcome"] != "completed" for row in results)
        write_report(directory)
    review = packet(out)
    _write(out / "review.json", review)
    print(json.dumps(review["summary"], indent=2))
    return int(failed or any(row["unchecked"] or row["pages_found"] < row["questions"]
                             for row in review["summary"].values()))


def prepare_outlines(prepared: dict, out: Path, *, single: bool = False) -> int:
    """Journal a single planning pass and export only the matched input records."""
    from Helper_Scripts.common.repo_utils import configure_local_egress

    configure_local_egress(next(iter(prepared.values()))["config"]["api"]["base_url"])
    frozen = {}
    for key, plan in prepared.items():
        with pilot.Runner(plan, out / key) as trial:
            frozen[key] = trial.freeze_briefs()
    _write(out / "frozen_briefs.json", frozen["single"] if single else frozen)
    return 0


def main(argv: list[str] | None = None) -> int:
    """No provider or upload requests without an explicit execute flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "plan", "run", "review", "score", "outlines"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in ("review", "score"):
            from Helper_Scripts.Evals.pdf_corpus_review import packet
            if not args.out or (args.command == "score" and not args.grades):
                raise ValueError("Use --out RUN and supply --grades for scoring")
            grades = json.loads(args.grades.read_text())["grades"] if args.command == "score" else None
            result = packet(args.out, grades)
            print(json.dumps(result if grades is None else result["summary"], indent=2, ensure_ascii=False))
            return 0
        if args.config:
            if args.command != "outlines" or args.bank or not args.execute or not args.out:
                raise ValueError("Single-PDF planning requires outlines --config, --execute and a new --out directory")
            single = pilot.load_plan(args.config)
            args.out.mkdir(mode=0o700)
            return prepare_outlines({"single": single}, args.out, single=True)
        if not args.bank or not args.pdf_dir:
            raise ValueError("Supply --bank and --pdf-dir")
        bank = json.loads(args.bank.read_text())
        if args.command == "freeze":
            if not args.out:
                raise ValueError("Supply a new bank filename with --out")
            _write(args.out, freeze(bank, args.pdf_dir))
            return 0
        if args.command in ("run", "outlines") and not (args.execute and args.out and args.bindings):
            raise ValueError("Live runs require --execute, --bindings and a new --out directory")
        settings = json.loads(args.settings.read_text())
        bindings = json.loads(args.bindings.read_text()) if args.bindings else {}
        if args.bindings and not bindings:
            raise ValueError("Empty bindings")
        with tempfile.TemporaryDirectory() as temp:
            prepared = plans(bank, args.pdf_dir, settings, bindings, Path(temp) / "config")
            if args.command == "plan":
                count = sum(p["paid_operations"]["qa"] for p in prepared.values())
                extras = {key: sum(p["paid_operations"].get(key, 0) for p in prepared.values())
                          for key in ("qa_plan", "qa_repair_max", "qa_repair_verification_max")}
                print(json.dumps({**extras, "documents": list(prepared), "answers": count, "verification_requests": count,
                                  "bindings_supplied": bool(bindings), "provider_calls": "variable per claim"}))
                return 0
        args.out.mkdir(mode=0o700)
        prepared = plans(bank, args.pdf_dir, settings, bindings, args.out / "_config")
        _write(args.out / "panel.json", {"documents": {k: p["config_sha256"] for k, p in prepared.items()}})
        if args.command == "outlines":
            return prepare_outlines(prepared, args.out)
        return run_all(prepared, args.out)
    except (ValueError, KeyError, TypeError, OSError, pilot.UnsafeResume, pymupdf.FileDataError) as exc:
        print(f"Corpus stopped ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
