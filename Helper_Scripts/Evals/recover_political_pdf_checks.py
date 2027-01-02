"""Replay only unfinished QA/control findings from a trusted local run in a new journal."""

import argparse
import hashlib
import json
from pathlib import Path


def pending(rows):
    return [row for row in rows if row["status"] in ("error", "not_checked")]


def terminal(row):
    return bool(row and row["status"] in ("supported", "unsupported", "contradicted"))


def identity(operation, fid, text):
    return hashlib.sha256(json.dumps([operation, fid, text]).encode()).hexdigest()


def rebind(original, ids, snapshot):
    """Bind exactly the cited quotes to the active enrollment after an identical-source check."""
    selected = [row for row in original if row["id"] in ids]
    if not ids or len(selected) != len(ids) or {r["id"] for r in selected} != set(ids):
        raise ValueError("Missing or ambiguous locator")
    out = []
    for row in selected:
        start, end = row["start_char"], row["end_char"]
        source = snapshot["content"]
        if not (
            type(start) is int
            and type(end) is int
            and 0 <= start < end <= len(source)
            and source[start:end] == row["quote"]
        ):
            raise ValueError("Canonical source text changed")
        out.append(dict(row, source_id=snapshot["source_id"], navigation_version=snapshot["navigation_version"]))
    return out


def jobs(roots, config):
    """Read the latest receipt for each original verification without changing the journal."""
    from Helper_Scripts.Evals.political_pdf_eval_report import verification_metrics
    from Helper_Scripts.Evals.run_political_pdf_eval import Runner

    from tldw_Server_API.app.core.Claims_Extraction.citation_syntax import qa_copy_key

    (model,) = config["models"]
    override = config.get("verification", {})
    target = (override.get("provider", model["provider"]), override.get("model", model["model"]))
    done = set()
    for root in roots:
        reader = Runner({"config": {"api": {}}}, root)
        meta = json.loads(reader.checked_path("manifest.json").read_text())
        if meta["source_sha256"] != config["source"]["sha256"]:
            raise ValueError("Different PDF")
        reader.load_journal()
        seen = set()
        for e in reversed(reader.events):
            if e["stage"] not in ("qa_verification", "verification_regression"):
                continue
            op = e["operation_id"]
            if op in seen:
                continue
            seen.add(op)
            if e["event"] != "finished" or e.get("http_status") != 200:
                raise ValueError("Reconcile missing or ambiguous HTTP outcomes in the original runner")
            report = reader.body(e)
            req = json.loads(reader.checked_path(e["request_path"]).read_text())["body"]
            if (req["api_provider"], req["model"]) != target:
                raise ValueError("Verifier identity differs")
            quotes = {x["id"]: x["quote"] for x in req["evidence"]}
            metrics = verification_metrics(report, req["text"], quotes, expected_identity=target)
            if not metrics["integrity_valid"]:
                raise ValueError("Invalid prior report")
            # Passage IDs are local to one response. Keep every original occurrence
            # in the recovery fingerprint, even when only its first copy is sent.
            leaders = {}
            retries = []
            for row in pending(report["findings"]):
                key = identity(op, row["id"], row["text"])
                if key in done:
                    raise ValueError("Duplicate operation in input")
                done.add(key)
                group = qa_copy_key(row["text"], row["evidence_ids"])
                if group and group in leaders:
                    leaders[group].setdefault("copies", []).append(row)
                    continue
                job = {
                    "key": key,
                    "original": op,
                    "finding": row,
                    "evidence": req["evidence"],
                    "expected": e["checks"].get("expected_statuses"),
                    "model": target,
                }
                retries.append(job)
                if group:
                    leaders[group] = job
            yield from retries


def run(args):
    """Validate for free by default. Record each isolated recheck in a new journal."""
    from Helper_Scripts.common.repo_utils import configure_local_egress
    from Helper_Scripts.Evals.run_political_pdf_eval import Runner, load_plan

    plan = load_plan(args.config)
    cfg = plan["config"]
    if any(args.output.resolve().is_relative_to(root.resolve()) for root in args.previous):
        raise ValueError("Use a separate directory outside the original journal")
    # Loading the report module initializes server defaults. Register the validated
    # loopback port first, just as the main evaluator does, honoring existing policy.
    if args.execute:
        configure_local_egress(cfg["api"]["base_url"])
    selected = list(jobs(args.previous, cfg))
    count = sum(1 + len(job.get("copies", [])) for job in selected)
    print(f"Unfinished findings = {count}, verification requests = {len(selected)}", flush=True)
    if not args.execute or not selected:
        return
    from Helper_Scripts.Evals.political_pdf_eval_report import verification_metrics

    plan["paid_operations"] = {"finding_retry": len(selected)}
    plan["recovery_input"] = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    with Runner(plan, args.output, resume=args.resume) as client:
        if args.resume:
            # Reading the source is free. A failed or interrupted read must not end the recovery for good.
            latest = {e["operation_id"]: e for e in client.events if e["stage"] in ("source", "qa_source")}
            client.retry_operations.update(op for op, e in latest.items() if e.get("outcome") != "completed")
        if any(x["outcome"] != "completed" for x in client.source()):
            raise ValueError("Source preflight failed")
        current = client.canonical_source()
        items = []
        for job in selected:
            row = job["finding"]
            proof = rebind(job["evidence"], row["evidence_ids"], current)
            items.append(
                (
                    job,
                    {
                        "workspace_id": cfg["workspace_id"],
                        "evidence": proof,
                        "text": row["text"],
                        "api_provider": job["model"][0],
                        "model": job["model"][1],
                    },
                )
            )
        for job, body in items:
            op = "recover:" + job["key"]
            ids = [job["finding"]["id"], *(copy["id"] for copy in job.get("copies", []))]
            last = next((e for e in reversed(client.events) if e["operation_id"] == op), None)
            if args.resume and last and last["event"] == "finished" and last["outcome"] != "unknown":
                findings = client.body(last)["findings"] if last.get("http_status") == 200 else None
                if findings is None or len(findings) == 1 and pending(findings):
                    client.retry_operations.add(op)
            event = client.request(
                op,
                "finding_retry",
                "POST",
                "/api/v1/research-workspace/citations/verify",
                body=body,
                metadata={
                    "prior_operation": job["original"],
                    "prior_finding": job["finding"]["id"],
                    "prior_finding_ids": ids,
                    "expected": job["expected"],
                },
            )
            if event.get("http_status") != 200:
                raise ValueError("Stopped after HTTP failure")
            res = client.body(event)
            quotes = {x["id"]: x["quote"] for x in body["evidence"]}
            metrics = verification_metrics(res, body["text"], quotes, expected_identity=job["model"])
            if not metrics["integrity_valid"] or len(res["findings"]) != 1:
                raise ValueError("Changed claim boundaries or invalid verifier report")
            (item,) = res["findings"]
            if not terminal(item):
                raise ValueError("Stopped at first incomplete check. Preserve the run before retrying.")
            print(job["original"], ",".join(ids), item["status"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--previous", type=Path, action="append", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--resume", action="store_true")
    try:
        run(cli.parse_args())
    except ValueError as exc:
        cli.error(str(exc))
