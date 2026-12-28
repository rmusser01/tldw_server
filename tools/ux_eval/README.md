# Local AI agent UX evaluation

[Section 21](../../Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md#21-proposed-usability-testing-plan) · [Watchlists run](../../Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline/README.md) · [Design](../../Docs/Design/UX_EVALUATION_BASELINE_2026_12_11.md)

Use this for repeatable discovery probes against a local browser build. The policy chooses each action from rendered options. A separate fixture checks intercepted requests. The report can replay the request ledger without the model or a browser. Human comprehension, perception, screen-reader use, usefulness and confidence require a separate study.

## Reproduce the Watchlists run

Use a local checkout with the app dependencies already installed. The original run used Python 3.11, Playwright 1.54.0, Chromium headless shell 145.0.7632.6, axe-core 4.11.1, MLX 0.32.1, mlx-lm 0.31.3 and transformers 4.57.3 on Apple silicon. Model weights and browser binaries are local prerequisites. No provider tokens are needed. Launch only a trusted local development build without real credentials. The fixture intercepts browser traffic. It cannot sandbox arbitrary server-side code.

From the repo root, export the selected WebUI commit and reuse installed dependencies. For comparison, change the commit and use a fresh directory. Check that dependencies match the revision. An archive freezes app sources, while the linked dependency directories still belong to the host checkout.

```sh
revision=2a0de368eea53a2214c4a1cf4ea570a62bc3fb03
snapshot=$(mktemp -d)
git archive "$revision" apps | tar -x -C "$snapshot"
for location in apps apps/tldw-frontend apps/packages/ui
do
    ln -s "$PWD/$location/node_modules" "$snapshot/$location/node_modules"
done
cd "$snapshot/apps/tldw-frontend"
NEXT_PUBLIC_API_URL=http://127.0.0.1:18496 \
TLDW_INTERNAL_API_ORIGIN=http://127.0.0.1:18497 \
NEXT_TELEMETRY_DISABLED=1 bun run dev:webpack -- -H 127.0.0.1 -p 18496
```

In another shell at the repository root, select the local model snapshot and browser. The build identifier is supplied by the operator. Check it against the served archive before starting. Use a new output directory on each attempt. Add `--only B1-N A1-N R1-I R6-L X9-L` for a smoke run in its own directory.

```sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UX_MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-MLX-4bit/snapshots/173234aa840d113125e9f2271100ddbaf16c9620"
export UX_BROWSER="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1208/chrome-headless-shell-mac-arm64/chrome-headless-shell"
revision=2a0de368eea53a2214c4a1cf4ea570a62bc3fb03
out="$(mktemp -d)/watchlists"
python -m tools.ux_eval.run --out "$out" --build "$revision" \
  --origin http://127.0.0.1:18496 \
  --axe apps/node_modules/.bun/axe-core@4.11.1/node_modules/axe-core/axe.min.js
python -m tools.ux_eval.report "$out" > "$out/Index.md"
```

Stop the temporary dev server after the run. Keep the manifest, JSONL, terminal JPEGs and index together. An interrupted run leaves the completed evidence on disk. Preserve it for diagnosis. Use a clean directory and a complete run before publishing. The full report rejects missing sessions, duplicate IDs, changed briefs, missing JPEGs, malformed action choices, incorrect initial populations and unreproducible grades. An empty violation list is meaningful only when axe was provided.

## Compare and test

```sh
source .venv/bin/activate
baseline=Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline
python -m tools.ux_eval.report "$baseline" --after "$out"
python -m pytest -q tools/ux_eval/test_eval.py
ruff check tools/ux_eval
ruff format --check tools/ux_eval
python -m bandit -r tools/ux_eval -x tools/ux_eval/test_eval.py
```

The comparison checks matching session IDs and protocol hashes. The hash covers the runner, engine, case pack, model snapshot directory name, browser version and axe script digest. Keep the same weights, environment and dependency versions. Changing the evaluation protocol requires a new run on both app revisions. Investigate newly mismatched requests, lost checkpoints, repeated submissions, page errors and new accessibility rules. Action differences are reported only where both checkpoints were verified. Compare actual request bodies and screenshots before attributing a change to the interface. Development builds, browser timing, current dates and hardware can change observations even with greedy inference.

## What the agent can see and do

- The model gets persona text, a goal, a short rendered text excerpt, three recent attempts and up to 26 action labels. The local policy uses the largest next-token score among the allowed letters A–Z with thinking disabled. It receives no expected route, server result, test ID, source or grading code. Menu order and the small model can strongly bias its choices.
- The browser scans controls in the active dialog, open options or page, including scrollable offscreen content. It derives names from labels, placeholders, ARIA and text. It collapses duplicate names, offers preset values for recognized fields, puts fills first and deprioritizes past actions. Playwright attempts clicks and fills with a 750 ms action timeout. A timeout may reflect a moving, hidden or obstructed target. Controls missing from a menu can be an extraction problem.
- Each session gets a new context with reduced motion, US English, Pacific time and a synthetic account. The three ordered personas for each goal use 1440 × 900, 1024 × 768 and 390 × 844. K is a prompt, not a keyboard traversal. The runner uses pointer actions at every size. No human timing or disability inference is valid.
- The agent has ten attempts, at most two per identical label. It stops at a checked submission, exhaustion of choices, two successive action errors or the budget (60 seconds checked between steps). The terminal prediction is another constrained answer from the same model. It has no role in grading. Elapsed time includes inference and browser waits. The trace stores excerpts and choices, not a complete DOM or a video.
- Only local document and static GETs are passed through by the HTTP handler. The context blocks service workers and intercepts WebSockets without connecting to a server. The synthetic routes model common Watchlists responses, including a separate entry for every recorded submission. Telemetry is swallowed, previews are stubbed, and many unmodeled routes have empty responses. There is no live crawling, synthesis, delivery or account mutation. Never place secrets or real customer data in a scenario or screenshot.

## Reuse the engine

Implement a small Python pack following [watchlists.py](watchlists.py). Define `cases()` with unique, safe scenario and persona identifiers. Supply natural starting routes, goals, persona briefs and viewport sizes. Implement a fresh `Fixture(case)` per run.

| Interface | Responsibility |
|---|---|
| `document`, `init(origin)`, `prepare(page)` | Identify the local page, seed synthetic storage and return the starting state. Keep setup outside measured actions. |
| `exclude(name)`, `value(name)` | Scope the UI and map rendered field labels to available user inputs without prescribing navigation. |
| `respond(method, url, payload)`, `write(path, payload, method)`, `writes` | Serve fixtures, record request data before defaults and support replay. |
| `terminal()`, `grade()` | Stop on a decisive check. Return a checkpoint name and verified, mismatch or unverified. Use exploratory as the checkpoint if the goal needs judgment. |
| `validate_setup(case, setup)` | Optionally reject an invalid start when auditing evidence. |

Call `tools.ux_eval.run.run(pack)` from the pack's entry point. Use `report.load_run(folder, pack)` with `render` or `paired` for separate analysis. A different local policy can implement `choose(brief, labels, question)` and be passed to `engine.attempt`. Freeze the new policy and include its identity in the manifest before collecting paired evidence. Keep deterministic product tests separate from model choices.
