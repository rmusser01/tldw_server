"""CLI for a local evaluation or a paired comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright
from tools.ux_eval import watchlists
from tools.ux_eval.engine import LocalPolicy, attempt, compare, summarize, validate_origin


def rows(path):
    return [json.loads(line) for line in (path / "sessions.jsonl").read_text().splitlines()]


def run(pack=watchlists):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--origin", default="http://127.0.0.1:18496")
    parser.add_argument("--build")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--axe", type=Path)
    args = parser.parse_args()
    if args.compare:
        print(compare(*map(rows, args.compare)))
        return
    if not args.build or not args.out:
        parser.error("need --build and --out")
    origin = validate_origin(args.origin)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model = os.environ["UX_MODEL"]
    policy = LocalPolicy(model)
    axe = args.axe.read_text() if args.axe else ""
    cases = [c for c in pack.cases() if not args.only or c.session in args.only]
    if not cases or (args.only and len(cases) != len(args.only)):
        parser.error("check session names")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("UX_BROWSER"))
        inputs = {
            "model": Path(model).name,
            "browser": browser.version,
            "axe": hashlib.sha256(axe.encode()).hexdigest(),
            "files": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (Path(__file__), Path(__file__).with_name("engine.py"), Path(pack.__file__))
            },
        }
        protocol = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        (out / "manifest.json").write_text(
            json.dumps(dict(build=args.build, protocol=protocol, **inputs), indent=2) + "\n"
        )
        with (out / "sessions.jsonl").open("x") as fh:
            for case in cases:
                r = attempt(browser, origin, case, pack.Fixture(case), policy, out, protocol, axe)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    case.session,
                    r["result"],
                    r["seconds"],
                    [e["action"] for e in r["trace"]],
                    r["errors"][:1],
                    flush=True,
                )
        browser.close()
    print(summarize(rows(out)))


if __name__ == "__main__":
    run()
