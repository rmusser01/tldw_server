# Upgrade-script shell lookup follow-up — Task67

Existing task: TASK-13260.278.18.83.67. This follow-up changes only `tldw_Server_API/tests/test_upgrade_script_contract.py`, this owned plan and the official task. Prior launcher, CRLF and SQLite-owner repairs and their historical results remain intact. AC3/DoD1 stay open.

Root's once-consumed Nativefcab Windows Python 3.12 core-server-smoke job145413515314/run47438334852 has actual2FAIL/404PASS/184.86s after successful server health. The failing postcheck witness is absent; the positive update returns128 with `fatal: not a git repository`. The Git double logs every invocation before dispatch, and its source produces neither128 nor that diagnostic. Real Git therefore escaped the fixture. The exact Windows PATH conversion/reordering remains unknown. No evidence is fetched again.

The fixture currently prepends a native PATH before launching Git Bash. The approved repair establishes the owned tools directory inside child Bash startup with a private LF `BASH_ENV` file, canonicalizes its path using Bash builtins and refuses unless command lookup selects the owned Git double before the original script runs. The actual script invocation, two command-double programs, all five original real-script test bodies/assertions and fifteen-second subprocess deadline remain unchanged. No production or global Git setting changes.

ADR check: **ADR required: no.** This confines existing command doubles to their owning unit fixture without a durable architecture, production-upgrade or platform-support decision. Existing ownership and privacy contracts remain; ADR-059 governs canonical task edits.

## Stage 1: Source diagnosis and association
**Goal**: Bind the actual failure to fixture command lookup and preserve historical qualification limits.
**Success Criteria**: Existing Task67 updated before edits; command-double source checked; private immutable baselines captured; no claim about the unobserved Windows PATH transformation.
**Tests**: Source-only review and bounded provenance supplied by root. No logs/artifacts refetched.
**Status**: Complete

## Stage 2: Actual-body causal RED
**Goal**: Make shell-startup precedence defeat the old fixture without allowing real Git or application execution.
**Success Criteria**: A private startup guard prepends an owned refusing Git, delegates any owned fixture startup file and permits execution only of the two fixed private Git doubles. Both actual originally failing test bodies fail before the repair. Unknown Python commands remain refused by the unchanged Python double.
**Tests**: Two committed actual-body controls under strict SDK/app-main/model import refusal, disabled plugin autoload and `--noconftest`; no real Git update, pip/app, database, server or browser.
**Status**: Complete

## Stage 3: Minimal child-shell ownership repair
**Goal**: Bind Git lookup after Bash has initialized its PATH.
**Success Criteria**: Private LF startup file selects the canonical owned tools path and refuses any other Git. Windows drive paths and spaces are passed as quoted data; original scripts, doubles, arguments, return-code assertions, backup/cleanup verdicts and deadlines are preserved.
**Tests**: Same causal controls and complete isolated upgrade-script module; local POSIX controls are not Windows production-upgrade qualification.
**Status**: Complete

## Stage 4: Verification and independent handoff
**Goal**: Freeze a reviewable candidate with genuine results and explicit limits.
**Success Criteria**: Syntax/Ruff/Black and raw baseline/current Bandit; original function/assertion/double and whole-byte inverse checks; source/plan/task manifest for root's independent actual/index review. No new medium/high findings, suppressions, skips or wider budgets.
**Tests**: Pure module only if the guard permits. Prior43-case historical scope is not relabeled as current execution. Actual Windows3.12/3.13 and original hosted owner remain open until a new-head result.
**Status**: In Progress

### Frozen candidate evidence

- Baseline test SHA256 `cb23dc1ec341e0a76c6218e78a5859c5a468e27293f68cdb3283cea64f7240c1`; genuine RED source with the new control and unchanged fixture SHA256 `0969aa7da01113b6c5bbc730ce04fd6ee73edde67c2fbb7234feae1379f3903a`.
- Before the fixture fix, the two controls call the **actual two originally failing test bodies** and give **2 FAIL / 11 DESELECTED / 3 warnings / 1.11s / natural exit1**. The postcheck witness is absent and the positive update returns the owned refusal's97, rather than pretending to reproduce native128. Two private refusal markers confirm the selected Git was the owned refusing double. No real Git or network operation runs.
- The control's private `BASH_ENV` prepends the refusing directory after Bash startup, delegates an existing startup file only when that file belongs to the private fixture, and permits `git` execution only through the two fixed private doubles. The Python command remains the original closed stdlib double; `-m pip` and `-m Helper_Scripts.upgrade_helpers` are recorded protocol inputs, not actual imports or installs. The launch observer preserves argv, cwd, capture, return and timeout; unknown/nonowned launches refuse. The observer's monkeypatch is lexical and ends before outer teardown.
- The candidate writes an LF-only child startup file. The directory is carried as `tools.as_posix()` data, quoted for Bash `cd --`, converted by builtin `pwd -P` before use in Bash's colon-delimited PATH, and checked against `command -v git`. This keeps drive-letter colons and spaces out of native PATH parsing. The actual script and Python launcher continue to receive quoted absolute paths. Actual Git Bash handling still needs hosted proof; no simulated Windows execution is claimed.
- First complete current upgrade module: **13 PASS / 3 warnings / 3.98s / natural exit0**. After new-code-only quote formatting, final complete execution is **13 PASS / 3 warnings / 3.74s / natural exit0**; no skips or deselections. This is11 original cases plus2 new controls. The prior43-case alert/adjacent result is historical and was not rerun. No real SQLite/application scope is started locally.
- Exact final owned-double traces are `git rev-parse HEAD`, `git rev-parse --abbrev-ref HEAD`, `git pull origin main`, `python -m pip install -e .` and `python -m Helper_Scripts.upgrade_helpers`. No refusal marker remains in the final run. These are private stand-in observations, not production mutations.
- APPENV3.12.13 plus the existing approved overlay; inherited precollection/child `BaseException` guard refuses SDK/instrumentation, app-main/all application modules, model modules and the real upgrade helper. Disabled plugin autoload, `--noconftest`, private basetemps and no cacheprovider isolate the pure scope. Original subprocess **15 seconds** and pytest **300/thread** remain unchanged. Warnings are the existing unsupported config options `asyncio_default_fixture_loop_scope`, `asyncio_mode` and `plugins` under this explicit pure plugin selection.
- Baseline/current syntax and Ruff pass. Static-venv Black120 passes for both changed regions (fixture and new control). Whole-file baseline/current Black each report the same inherited backup-assert formatting difference; the original assertion bytes are retained, so no whole-file clean claim.
- Raw unsuppressed Bandit scans naturally exit1 both times: **9 LOW B101 → 10 LOW B101**, zero medium/high findings or scan errors. The one additional finding is the new refusal-marker assertion. All21 existing suppression comments are exact; no new suppression. Bandit's inherited comment-token warnings are retained in the private raw logs.
- Whole-byte inverse removes only the child startup block/two environment fields and the appended control to reproduce the baseline at `cb23dc...`. The fixture AST inverse is exact; all12 other original definitions, all28 original assertion ASTs and both complete command-double programs/calls are exact. Current assertions total29. All subprocess argv/cwd/env remainder/capture/check/15-second fields are unchanged.
- Production `upgrade.sh` is byte-exact5ed at `ce5a5d34d9cba13152898044b8eb515ae496958c4ec5246b8e260576f07ce138`; `upgrade_helpers.py` is byte-exact5ed at `66d192fcc0fe4cfe61b3d378c8122f1d3767ebb5b72c86fa318cb7d9b1382c3a`. No production, global Git, CI, return-code, assertion, skip or budget change occurred.

Private evidence: `/private/tmp/task67-upgrade-shell-path.UFCFMx/`. Its manifest binds the final source, this plan and canonical Task67. Root independent actual/index review and normal publication remain open. **Actual Windows3.12/3.13 and supported-platform upgrade qualification remain OPEN; exact Windows startup PATH transformation remains UNKNOWN.** Original hosted failures remain failures and are not refetched or relabeled.
