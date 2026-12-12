"""Validate isolated run evidence and render a reviewable Markdown session index."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.ux_eval import watchlists
from tools.ux_eval.engine import compare, summarize
from tools.ux_eval.run import rows


def validate_trace(row, protocol, image_exists):
    """Reject incomplete evidence and actions outside the recorded choices."""
    if (
        not image_exists
        or row["protocol"] != protocol
        or row["steps"] != len(row["trace"])
        or any(e["action"] not in e["menu"] for e in row["trace"])
    ):
        raise ValueError(f"Inconsistent trace for {row['session']}")


def check_start(case, setup):
    """Validate the original Watchlists pack's declared starting populations."""
    size = {"B1": 0, "X11": 0, "R1": 14, "R6": 500}.get(case.key, 12)
    expected = {
        "initial_checked": 12 if case.key == "R1" else 0,
        "items": size,
        "queued": 2 if case.key == "R1" else size,
    }
    if setup != expected:
        raise ValueError(f"Unexpected initial data for {case.session}")


def duplicate_submissions(writes):
    """Count repeated identical POST requests, without inferring backend effects."""
    keys = [(w["path"], json.dumps(w["payload"], sort_keys=True)) for w in writes if w["method"] == "POST"]
    return len(keys) - len(set(keys))


def load_run(folder, pack=watchlists):
    """Verify matrix, manifest, setup, image framing and independent ledger replay."""
    manifest = json.loads((folder / "manifest.json").read_text())
    inputs = {k: manifest[k] for k in ("model", "browser", "axe", "files")}
    if hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() != manifest["protocol"]:
        raise ValueError("Invalid manifest")
    data = rows(folder)
    summarize(data)
    cases = {c.session: c for c in pack.cases()}
    if {r["session"] for r in data} != cases.keys():
        raise ValueError("Incomplete scenario matrix")
    for r in data:
        session = r["session"]
        case = cases[session]
        image = (folder / f"{session}.jpg").read_bytes()
        validate_trace(r, manifest["protocol"], image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"))
        if (case.goal, case.persona, case.viewport) != (r["goal"], r["persona"], tuple(r["viewport"])):
            raise ValueError(f"Case has changed for {session}")
        fixture = pack.Fixture(case)
        if pack is watchlists:
            check_start(case, r["setup"])
        elif hasattr(pack, "validate_setup"):
            pack.validate_setup(case, r["setup"])
        for write in r["writes"]:
            fixture.write(**write)
        if any(r[k] != v for k, v in fixture.grade().items()):
            raise ValueError(f"Grade cannot be reproduced for {session}")
    return data


def metrics(r):
    """Count observations without interpreting repeated labels as mistakes."""
    actions = [e["action"] for e in r["trace"]]
    return {
        "repeats": len(actions) - len(set(actions)),
        "blocked": sum("error" in e for e in r["trace"]),
        "dialogs": sum(e["dialog"] and (i == 0 or not r["trace"][i - 1]["dialog"]) for i, e in enumerate(r["trace"])),
        "overflow": int(any(e["overflow"] for e in [*r["trace"], r["terminal"]])),
        "writes": len(r["writes"]),
        "duplicate_posts": duplicate_submissions(r["writes"]),
        "runtime_errors": len(r["errors"]),
    }


def paired(before, after):
    """Keep regressions in scope and accessibility separate from exploratory signals."""
    result = compare(before, after)
    base = {r["session"]: r for r in before}

    def changed(test):
        return sorted(r["session"] for r in after if test(base[r["session"]], r))

    result["new_mismatches"] = changed(lambda a, b: a["result"] != "mismatch" and b["result"] == "mismatch")
    result["new_duplicate_posts"] = changed(
        lambda a, b: duplicate_submissions(b.get("writes", [])) > duplicate_submissions(a.get("writes", []))
    )
    result["new_browser_errors"] = changed(lambda a, b: not a["errors"] and b["errors"])
    result["new_axe_rules"] = changed(lambda a, b: bool(b["violations"].keys() - a["violations"].keys()))
    result["paired_verified_action_delta"] = {
        r["session"]: r["steps"] - base[r["session"]]["steps"]
        for r in after
        if r["result"] == base[r["session"]]["result"] == "verified"
    }
    return result


def goal_rollup(data):
    """Group observed first choices and recorded request counts by goal."""

    def labels(values):
        return (
            ", ".join(f"{label.replace('|', '&#124;')} ×{count}" for label, count in Counter(values).most_common())
            or "—"
        )

    groups = {}
    for r in data:
        groups.setdefault(r["session"].rsplit("-", 1)[0], []).append(r)
    lines = []
    for key, attempts in groups.items():
        first = labels(r["trace"][0]["action"] if r["trace"] else "No action" for r in attempts)
        writes = labels(f"{w['method']} {w['path'] or 'watchlists'}" for r in attempts for w in r["writes"])
        goal = attempts[0]["goal"].replace("|", "&#124;")
        lines.append(f"| {key} | {goal} | {first} | {writes} |")
    return lines


def render(data):
    """Create a session index with the evidence needed to audit each classification."""
    summary = summarize(data)
    counts = Counter()
    for row in data:
        counts.update(metrics(row))
    rules = Counter(rule for r in data for rule in r["violations"])
    lines = [
        "# Session index",
        "",
        f"{len(data)} sessions · {summary['steps']} attempted actions · {counts['blocked']} action errors · {counts['repeats']} repeated labels · {counts['runtime_errors']} page errors.",
        "",
        "Each linked session opens its final viewport. The [trace file](sessions.jsonl) contains the menu at each decision, terminal observations, request bodies and the grading checkpoint. Session IDs combine the scenario and persona from the review. Widths are in CSS pixels.",
        "",
        "Verified and mismatch refer only to a defined submission checkpoint. Open means the checkpoint was never reached. Explore means no reliable end-state check was defined. The prediction is the model’s own final answer. A repeated label may be intentional. Writes count intercepted Watchlists requests recorded by the fixture.",
        "",
        f"Observed {counts['duplicate_posts']} repeated identical POSTs and {counts['dialogs']} transitions into dialogs in action traces. Sessions with document width exceeding the viewport · {counts['overflow']}. This check misses clipping inside a panel.",
        "",
        "## Automated accessibility findings",
        "",
        "Terminal screens flagged by axe per rule, including repeat observations of the same UI. These counts cannot establish accessibility conformance.",
        "",
        *[f"- {rule} · {n}" for rule, n in rules.most_common()],
        "",
        "## Goals and observed choices",
        "",
        "The final column counts all logged requests across attempts for a goal, including unrelated changes. Paths are relative to the Watchlists API.",
        "",
        "| ID | Goal | First choice | Recorded requests |",
        "|---|---|---|---|",
        *goal_rollup(data),
        "",
        "## Individual attempts",
        "",
        "| Session | Width | Check | Prediction | Actions | Repeats | Blocked | Writes | End |",
        "|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for r in data:
        m = metrics(r)
        result = (
            "explore" if r["checkpoint"] == "exploratory" else "open" if r["result"] == "unverified" else r["result"]
        )
        lines.append(
            f"| [{r['session']}]({r['session']}.jpg) | {r['viewport'][0]} | {result} | {r['prediction']} | {r['steps']} | {m['repeats']} | {m['blocked']} | {m['writes']} | {r['stop']} |"
        )
    return "\n".join(lines)


def main():
    """Print one index or compare two complete runs without changing either."""
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--after", type=Path)
    args = parser.parse_args()
    data = load_run(args.folder)
    if args.after:
        print(json.dumps(paired(data, load_run(args.after)), indent=2))
    else:
        print(render(data))


if __name__ == "__main__":
    main()
