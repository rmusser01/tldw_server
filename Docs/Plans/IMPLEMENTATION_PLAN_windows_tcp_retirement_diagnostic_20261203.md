# Windows TCP retirement diagnostic implementation plan

Task: TASK-13260.278.18.83.111. Root-approved specification: the bounded diagnostic
scope and constraints recorded in this task. Execute inline with the executing-plans
workflow; no delegation, Git/index mutation or publication by this implementer.

**Goal:** Retain phase facts from the exact three frozen Windows failures before
attributing cause or changing production or fixture behavior.

**Architecture:** A temporary pytest plugin observes original request contexts and
upstream callbacks through delegating wrappers, then restores their original bindings.
Closed metadata is appended immediately to an exclusive held `phases.txt` file so a
fatal original watchdog cannot erase all facts through pytest FD capture; a final
capsule also records source/observer faults. Observation adds overhead
and does not constitute unmodified native qualification.

**Tech stack:** Existing Python/pytest, standard library, existing Actions dependency
setup and original HTTP libraries. No new dependency or general observer framework.

**ADR check:** No new durable architecture rule: temporary observation preserves
existing security, retry, transport and ownership rules. ADR-059/084 govern tracking.
README explicitly exempts temporary experiments/test-only implementation details
unless they establish durable policy.

## Global constraints

- Application remains `5ed9317ce0a8b82dd20a65cf2ecff777718ca963`, tracked-clean.
- Exact original IPv6-first, strict-deadline and raw-disconnect `[False]` cases only.
- Preserve `300/thread`, request/poll2s and policy0.15s. No retry, extra sleep,
  timeout increase, task-name assertion filter or backend change.
- Both actual frozen Windows owners use thread: Win312 core-utils inherits the
  pyproject300/thread default (only research-websearch overrides120/thread); Win313
  explicitly selects thread on Windows.
- No local listeners/services/models/installs/network or frame/signal instrumentation.
- No production or original test/fixture edits. A future fixture correction must
  prove socket/runtime/monitor retirement before fixture cancellation and retain an
  all-task verdict after owned listener retirement within the original poll budget.
- New push paths are disjoint from UAT390/391 and Task95. Root publishes only after
  Task99 handoff and the protected branch window.
- Metadata accepts only closed enums, bounded counts/status/errno/booleans/times;
  never URLs, bodies, arguments, environment values, exception text or stack data.

## Stage 1: Characterize contracts
**Goal:** Prove safe observer delegation and metadata admission with no socket IO.
**Success Criteria:** Return/error identity and original arguments survive; both
Windows profiles are admitted; foreign contexts, malformed metadata and profile
drift refuse; wrapper cleanup restores exact original bindings.
**Tests:** Pure fake request contexts, fake upstream/server callbacks, faulted output,
failure retention, fake rearmed listener tasks and a retained product-task negative.
**Status:** Complete

## Stage 2: Implement the pinned diagnostic
**Goal:** Add only three new diagnostic source paths.
**Success Criteria:** Workflow selects Windows3.12/3.13 and exactly the three original
nodes; plugin verifies both checkouts/profile and restores runtime wrappers.
**Files:** `.github/workflows/windows-tcp-retirement-diagnostic.yml`,
`Helper_Scripts/ci/windows_tcp_retirement_diagnostic.py`,
`Helper_Scripts/ci/test_windows_tcp_retirement_diagnostic.py`.
**Tests:** Actual workflow/source guards, request/upstream wrapper controls and
restoration/inversion; no local execution of original TCP cases.
**Status:** Complete

## Stage 3: Verify and freeze
**Goal:** Hand final source, raw security findings and limitations to root review.
**Success Criteria:** Full pure module, Ruff/Black/actionlint and raw Bandit recorded;
all new findings explained or fixed without suppression/threshold changes.
**Tests:** Pure pytest module with confcutdir excluding application fixtures; scoped
static tools, source hashes and canonical task-format checks.
**Status:** Complete

## Stage 4: Root publication and hosted observations
**Goal:** Root publishes through its protected branch window and assesses new facts.
**Success Criteria:** Normal exact-head publication; one attempt, no manual retry;
diagnostic results distinguish observed phase facts from unknown original causes.
**Tests:** Root-owned hosted Windows312/313 diagnostic and later separately reviewed
uninstrumented qualification after any causally justified repair.
**Status:** In Progress

## Local verification and limits

The prior reviewed source freeze passed41cases/3inherited warnings/no skips/errors
in0.64pytest seconds, observed natural exit0. It never creates an application, event loop, socket,
listener, thread, model or service. Fake immediate awaitables and an exact installed
stdlib `IocpProactor.accept` AST execute only against fake overlapped/socket/future
objects. The real `BaseProactorEventLoop._start_serving/_stop_serving` methods prove
accept-task rearming: the original in-context global predicate fails, owned listener
retirement clears that task, and a distinct pending product task remains detectable.
This is mechanism evidence, not native Windows qualification or a product repair.

Initial19missing-plugin contract failures were expected and are not Windows causal
evidence. Meaningful observer RED controls exposed duplicate-node admission,
clock/projection faults masking results, install/read-only-session binding failures,
and the stdout-versus-FD-capture retention problem; each was corrected and tested.
One full37case run had36passes and a test-placement NameError after a patch inserted
the IOCP test tail into the capsule test. Only the two affected controls were first
rechecked after restoring that tail; the later final full41case run passes. One
apply_patch context mismatch made no implementation write. No failed run is promoted.

Ruff, Black and cached actionlint1.7.12 pass; formatter changes are whole-module
AST-identical and source parses/whitespace are clear. Raw Bandit1.9.3 exits1 with
67LOW(62B101,2B404,3B603),1MEDIUM B102,0HIGH/scan errors. The MEDIUM at test line435
executes only the installed stdlib method AST with fixed fake globals; no user/env
code, network or process loader is involved. It remains UNSUPPRESSED for root's
exact-site security disposition. Eleven explained local BLE001 comments cover only
sticky observation faults that must preserve original work; no Bandit suppression,
threshold, detector or baseline change. Stage3 awaits independent source/security
review and final index review, and Stage4 remains unexecuted.

The request observer records normal context-entry/exit/error boundaries, not precise
TCP-connect versus header-transmission timing. Server receipt count and public
received/closed/reader-EOF/writer-closing flags supply the complementary facts.
Task deltas are based before `upstream` entry, distinct from the original test's
in-context baseline. No coroutine-name filtering, frame inspection, sampler or signal
instrumentation exists. Records are checked before filesystem append; final cleanup
attempts both source guards, capsule publication and phase-handle fsync/close while
preserving an original pytest failure. Files contain only bounded public metadata;
POSIX mode hints do not claim Windows ACL or hardware rollback assurance.

Both original TCP test files and `LlamaCppAdapter` remain byte-exact5ed. The current
aiohttp entry/request/fallback/timeout/session functions were separately checked
AST-exact5ed; HTTP79/85 changes do not establish a cause for these old failures.
All historical native causes remain unknown beyond the source-supported listener
ownership mismatch. An unpaired context event is not DNS/connect causality, a new
observational pass cannot explain an old failure, and no unmodified native acceptance
or whole-UAT/CI pass is claimed.

Prior source freeze reviewed by root (superseded only by the bounded reporting delta below):
- Workflow: `3c85c2e33ad14158fa268f6f8ac57a4e1ba6b9acb2a4f500b94eca06573d9f23`
- Plugin: `09c6b5d8cc82da1c583ba3f5743dc69f32f01256c60468fdf4ca8751d7c4c601`
- Pure tests: `4db4ec09d7f7063f31c93dee72a6f927551d6db58e9539540ccc7aac0c0758b6`

No Git/index mutation, publication, log/artifact refetch or local native TCP run was
performed. Root owns the Task99 handoff/branch window and any hosted execution.

## Root review follow-up: phase retirement and elapsed metadata

Root found two reporting defects in the prior freeze: capsule composition preceded
phase-file fsync/close, and the session-wide elapsed cap incorrectly reused the
600-second individual-duration cap. Six new pure controls first produced3FAIL/3PASS
with41deselected in0.21pytest seconds. The failures show both phase-fsync and
phase-close faults published `observer_failed:false`, and a valid900-second elapsed
receipt was rejected. No native case or historical cause is inferred from these REDs.

The phase handle is now fsynced and closed before composing/publishing the capsule;
either fault is latched into its `observer_failed` value. Original pytest failure and
publishing-fault refusal remain covered. Session elapsed metadata admits0..1200seconds,
consistent with the existing20-minute job; individual durations remain0..600seconds.
The new controls retain duration600 acceptance and600.001 refusal, plus elapsed900
acceptance and1200.001 refusal. This changes metadata admission only: the workflow,
three original cases,300/thread watchdog,2s/0.15s limits and20-minute job are unchanged.

Final whole pure module47PASS/3inherited warnings/no skips/errors in0.60pytest seconds,
observed natural exit0. Configured Ruff/Black and cached actionlint pass; formatting
is whole-module AST-identical. An initial formatting-only static attempt used110
columns instead of the configured120 and failed Ruff/Black; configured formatting
resolved it without semantic changes. AST parsing and source whitespace checks pass.
Raw Bandit exits1 with71LOW(66B101,2B404,3B603),1MEDIUM B102,0HIGH/scan errors.
The four added LOW findings are test assertions. Root independently reviewed the
test-line435 B102 boundary as trusted installed-stdlib code under fixed fake IOCP
globals; it remains UNSUPPRESSED. There is no Bandit-green claim or suppression,
threshold, baseline, detector or production/test-fixture change.

Current source freeze awaiting root's bounded delta/final-index review:
- Workflow3642B: `3c85c2e33ad14158fa268f6f8ac57a4e1ba6b9acb2a4f500b94eca06573d9f23`
- Plugin19697B: `349efecbf4d1ab79f31bb8693683bec142b28bf365287e783b44b32572520761`
- Pure tests25623B: `82c73a7937cc471c7461479fc52edfb2fd4c7f501d30339388f92b319a795e86`

At that source freeze, Stage3 remained In Progress for review and Stage4 was
unexecuted. Historical causes, observer overhead and unmodified native/full-CI
acceptance remain OPEN.

## Publication and queued hosted run

Root's actual-source, bounded-delta and final-index reviews are CLEAR. Normal
combined13-file commit/exact-faaee-lease publication is
fd92dfafab77b4276946c62f03106b8814a07f1e, parentfaaee,
tree5e914a1a362cf80a1ef7653218e597321b933d1e,
patch132242B/SHA4f0e71e7a09ac0d47a9490f7651000612d844ebdfcc4f6af67e2b452680f8be4.
Root verified remote REST/GQL identity, restored all17 Native checkpoint paths
byte-exactly and closed the branch-window reader. Application5ed and Native3f6 remain
unchanged. Windows run47257923553 was created once, push/attempt1/new published head,
last observed QUEUED. No target result or capsule is claimed. Stage4 is In Progress;
actual-outcome criteria and all historical-cause/native/full-CI limitations remain
open. No new source change, test, runtime, network or log/artifact read accompanied
this record update.

Follow-up135 records the completed fd92 observer's precollection source-guard failure; the3actualTCPcases never executed. Exact LF and fullCRLF raw source hashes are now admitted without normalization or altered case/budget/cleanup logic. Pure58PASS, independent actual reviewCLEAR; new actual hosted evidence remains OPEN. Windows serialization as the historical cause is unproven.
