# Chat Macros ACP Fork Execution And Retention

Date: 2026-09-27
Task: TASK-13379
Status: Design drafted for written-spec review; implementation not started.

The requester approved the architecture, history-only continuation model, and
source-review safeguards in conversation. Written-spec approval is still required
before implementation planning. This document refines the ACP slice of the
[original Chat Macros design](../superpowers/specs/2026-07-03-chat-macros-design.md).
Where their lifecycle wording differs, this document governs this slice.

## Goal And Scope

Make ACP-selected macro branches execute in real, owner-authorized child sessions.
Stop every macro-owned child when its attempt ends. Explicitly retained branches
can later open in ACP, continue with an agent, and preserve subsequent conversation
history and lineage across further closes and reopenings.

Reopening means a fresh runtime with saved conversation context. It does not
restore sandbox files, tool state, outstanding tool calls, permission approvals,
environment variables, or an exact native agent checkpoint. The runtime is not
kept alive by a retention setting. Workspace selection is freshly validated; a
host workspace, if permitted, is its current contents, not a restored snapshot.

This slice does not add foreground macro execution, recurring Agent automation,
native Chatbook fork APIs, supporting-file bundles, additional presets, or a
general retained-fork registry. Those remain separate work items. Normal macro
result/postback behavior and parent-session isolation remain unchanged.

## Architecture And Authority

Use the existing Chat Macros service, Jobs worker, branch repository, ACP runner
clients, and ACP persistence boundary. Do not call HTTP routes from the worker;
extract a focused ACP lifecycle service shared by adapters and new restore ingress.

| Boundary | Authority |
| --- | --- |
| Per-user ChaChaNotes macro records | Run/branch identity, frozen retention intent, attempt/reopen references, latest conversation head, and projected lifecycle state |
| Shared ACP persistence | Owner-bound session records, ordered messages, minimal lineage, expiry, and runtime-operation receipts |
| Jobs | Macro execution, retries, cancellation and durable reconciliation work |
| Runner/runtime | Agent capabilities and observed creation/stop/teardown outcomes |

ACP is the conversation authority; macro tables must not become a second full
transcript store. Runtime-operation receipts are bounded control records, not a
new product-level registry. They contain operation identity and cleanup handles,
not prompts, credentials, or tool arguments. There is no cross-database atomic
transaction: replay-safe receipts and monotonic reference updates reconcile the
two stores after crashes. SQL remains in DB_Management abstractions.

## Execution Selection And Source Cut

`chat_native` continues through the existing LLM branch runner. `acp_fork` requires
server-verified ACP support and fails explicitly if unavailable. `auto` selects ACP
only for an ACP-aware run with an eligible branch and a supported, owner-authorized
source; otherwise it records an explicit chat-native fallback reason. Snapshot
metadata such as `forkable` or `resumable` is a hint, never authorization or proof
of adapter support.

At admission, record a bounded source cut: source session ID, inclusive message
index, and fingerprint of the selected conversation prefix. Appends after that cut
do not enter any branch. Each child copies the same prefix in an ACP DB transaction
after checking owner, scope, expiry, fingerprint, replay compatibility and context
budget. If the source was purged or the prefix changed while queued, do not silently
use newer history or reconstruct it from browser storage.

Fallback is allowed only before runtime creation/prompt dispatch. Once an ACP
attempt may have executed, timeout, cancellation, denial or unknown outcome cannot
cause an automatic chat-native rerun. All selection and failure reasons are typed
and visible in run detail.

Unavailable adapters fail required ACP before launch. `auto` may fall back before
launch. Eligibility includes background execution gates, reliable session-scoped
text capture, safe prompt bootstrap and a verifiable stop boundary. This slice must
not enable a runtime solely because it advertises fork support.

## Retention Controls And Expiry

Temporary is the default. Resolve retention once at admission and persist both the
resolved value and its source. Apply these rules in order:

1. An explicitly supplied `keep_forks` boolean wins, including `false`.
2. Otherwise, an opt-in macro default retains history if either its declared
   `keep_forks` argument default or `execution.retain_scratch_branches` is true.
3. Otherwise, the validated user `retain_scratch_branches` preference applies.
4. Otherwise, history is temporary.

`--keep-forks` requests true; the existing boolean syntax
`--keep-forks=false` requests false. Structured API argument presence has identical
semantics. Preserve supplied-argument presence separately from default-filled
normalized arguments; a parser-generated false must not mask user defaults. No
new alternate flag is necessary. Editor, YAML and API round-trips preserve these
settings. Queued runs do not change intent when user or macro defaults are edited.

Retention intent never overrides current server privacy policy. Use ACP's existing
configured retention window, including its existing disabled-purge semantics, not
a new independent macro timeout. Any stricter current server limit takes effect
at access. Expiry is computed from the last durably recorded conversation activity,
not session creation during restore, metadata reads, Open clicks, bootstrap-state
changes or cleanup retries. A real new user/assistant turn may advance activity;
merely copying history must preserve its existing retention anchor.

Evaluate expiry inside the ACP history-read/copy transaction, then recheck before
publishing a newly created restored session. Serialize purge with these operations.
If expiry wins after a runtime was created, stop that runtime, do not expose copied
history, and preserve only cleanup receipts. Periodic maintenance is physical
reclamation, not the authorization boundary.

Failed and cancelled attempts follow the same retention intent, keeping only
conversation content actually captured. Before a successful retry, superseded
attempts must be confirmed stopped. Their history expires normally; only the
selected latest attempt is the branch's reopen target. Do not create an attempt
browser or combine failed attempts into one invented conversation.

For temporary branches, purge scratch conversation copies after verified stop.
Retained transcripts become unavailable on expiry even before physical purge.
Minimal branch IDs, lineage IDs, status, usage and the original macro output remain
subject to existing macro-run retention. Expiry of ACP history does not promise
deletion of the already-posted macro result. Logs and audit receipts contain no
raw transcript or secret configuration.

## Durable Lifecycle And Recovery

Execution status, history status and runtime status are separate fields. A completed
macro can have saved history and pending cleanup; none implies another.

| Dimension | States |
| --- | --- |
| Execution | Existing pending, running, completed, failed, cancelled |
| History | none, saved, expired, unavailable |
| Runtime | not_created, creating, active, stopping, stopped, unknown |
| Operation receipt | pending, completed, recovery_required |

Persist stable branch identity, original child ID, latest continued-history session
ID, minimal root lineage, history revision, retention intent/source and a fenced
operation claim. Each create, prompt, reopen and stop has a stable receipt identity
bound to owner, branch, attempt/generation and operation kind. Cleanup handles and
creation acknowledgement must be durable as soon as known, including failed or
cancelled attempts. Generic branch upsert must not clear lifecycle references when
an unrelated status field changes.

Use a DB-backed compare-and-set claim and monotonic generation, not only an asyncio
lock. Concurrent requests for the same generation reuse its receipt. A stale worker
cannot overwrite a newer head or publish a second runtime. Reopen, close, expiry
and cleanup serialize on that branch generation. Global ACP concurrency/budget
admission still applies independently.

A lease expiring is not proof that the previous agent stopped. On process loss,
reconcile the adapter operation identity before creating or prompting again. If
the adapter cannot locate an uncertain create, preserve `recovery_required` and
do not retry creation blindly. If dispatch may have executed, never blindly replay
the prompt. A known failure permits a new attempt only after its child is stopped.
Adapters lacking the necessary recovery/stop contract are unavailable for this
background ACP path; do not claim exactly-once remote execution.

Cancellation and timeout invoke ACP cancel and child stop, rather than merely
cancelling the local Python await. Finalization runs for success, failure, timeout,
cancellation, recording errors and worker restart. It stops only macro-owned child
resources, never the parent or a shared runner process serving other sessions.

Stop requires positive session-scoped acknowledgement or runtime termination
evidence. Sandbox cleanup additionally requires cancellation/destruction evidence
for its owned resources. A returned `None`, suppressed exception, lost connection
or DB closed status is not sufficient. Retain non-sensitive cleanup handles until
verified teardown. Cleanup failure does not silently replace successful macro
output with failure, but remains visible and blocks unsafe retries/reopens.

Jobs-backed reconciliation retries bounded, idempotent cleanup and recovers stale
claims after startup. Exhausted retries remain `recovery_required`, with a sanitized
reason and operator visibility; never silently drop them or run an infinite loop.
Do not create one new scheduler or timer per branch.

Cleanup continues after owner deletion or permission revocation under narrowly
scoped service authority to stop the resources identified by existing receipts.
That authority cannot restore/read conversation content or launch replacement
agents. Deleting a user/run must not delete outstanding cleanup receipts first.

## Conversation Capture And Restore

ACP `session/prompt` can return only a stop reason. Assistant content arriving in
`session/update` is part of the conversation and must be collected by session and
turn before queues are cleared. Do not share a destructive polling queue between
the UI and the recorder; recording must not depend on an attached browser.

Persist ordered user/assistant text exactly once per turn using stable turn/event
identity. Record partial assistant text on interruption and mark the turn outcome;
do not fabricate an empty assistant message. A capture overflow, missing event,
unsupported content block or interrupted persistence makes history `unavailable`
until integrity is established. Do not label incomplete history Saved. Apply
existing configured prompt/event/storage limits; no unbounded transcript buffer.

Restore only supported conversation text and minimal lineage. Do not execute raw
stored JSON, replay permission decisions, recreate outstanding tool calls, or copy
historical environment/MCP credentials. Unsupported rich content fails with
`history_not_restorable`; do not silently flatten or omit it. Exceeding the selected
agent's context budget fails explicitly rather than silently truncating or
summarizing history. Preserving history for inspection does not imply it is replayable.

Use a fresh runtime ID and owner-validated current configuration. Saved messages
are bootstrap context, not new conversation events; persist only the new turn.
Mark bootstrap consumed only after the prompt succeeds and the new turn is durably
captured. Unknown prompt outcome enters recovery instead of replaying the first
turn and duplicating context. The first new prompt, not the Open click, starts a turn.

Recheck expiry, ownership and current permissions before consuming bootstrap on
that first prompt; a runtime opened just before expiry is not a way to replay history
later. Every new linked-session prompt has current authorization. Expired bootstrap
is refused and its unused runtime is stopped with the same recoverable cleanup rules.

After a restored session continues and closes, advance the branch's latest head
only if its generation/revision still matches. The ACP session keeps durable
branch-origin linkage so normal ACP prompt/close paths can reconcile the latest
history even after the browser disconnects or the server restarts. Repeated reopening
must include these continued turns, while original macro output remains immutable.
Capture, stop and reconciliation guarantees also apply to these linked sessions.

Keep minimal lineage IDs independent of ancestor transcript rows so purging an
ancestor cannot break lineage display or resurrect its content. A restore follows
only the authorized latest head; it never searches unrelated sessions as fallback.

## Permissions And Isolation

Authorize restore from durable macro-run/branch and ACP session ownership, plus
current active persona/workspace permissions. Do not require the stopped source
runtime to exist, and do not weaken existing live-session access checks to support
this feature. Ownership mismatch or cross-user ID substitution returns the same
not-found response as an absent branch. Removed workspace access blocks restore.

Rebuild current effective ACP policy on creation and every governed action. Retained
history conveys no permission grant. Background macro children remain prompt-only
in this slice, matching the existing macro capability restriction: deny tool,
terminal and filesystem capability calls at the adapter/policy boundary, not just
through prompt wording. An adapter unable to enforce that restriction is ineligible.
Never grant tools from arbitrary macro YAML. Requests requiring interactive approval
are denied/cancelled promptly with a typed reason, not left waiting for an unattached
UI. Reopening interactively uses current ACP approval UI and policy for new user
turns, never old grants or macro-supplied permissions.

Validate agent availability, current workspace/cwd, MCP configuration and allowed
egress again. Historical settings are identifiers/provenance, not trusted launch
payloads. If configuration cannot be safely reconstructed, fail explicitly. Current
quota and per-session budget gates apply to every new runtime. Normal ACP inactivity
and session-duration limits apply after reopening; retention does not extend them.

This is explicit user-dispatched macro work, not Scheduled Tasks Agent execution.
Do not route scheduled jobs through this API, change certification gates, or claim
this ordinary transcript mechanism satisfies scheduled-mode non-disclosure rules.

## API And UI Contract

Extend existing run detail with structured, sanitized branch lifecycle metadata:
selected execution strategy/fallback reason, history status/replay eligibility,
expiry, runtime status, latest session reference, active operation ID and permitted
actions. Do not expose cleanup handles, permission snapshots or raw transcript
content in that projection. Legacy `retained` is a compatibility projection, not
proof of saved history; old rows with only a true boolean are not automatically Saved.

Add `POST /api/v1/chat/macros/runs/{run_id}/branches/{branch_id}/open-acp`.
Require a bounded idempotency key and an `expected_history_revision` from run detail
for starting a new runtime. Bind the receipt to owner, branch, that revision and
operation kind. Reusing a key for different input returns conflict. Replay an
existing receipt before considering new creation; if its runtime is now closed,
return a typed conflict requiring refreshed detail and a new key, not a stale active
ID. Within one active generation, different keys still converge to the same currently
authorized session without replaying history. An outdated expected revision can
never start a new runtime or overwrite a newer conversation head.

New creation is Jobs-backed and returns its durable receipt for polling. A ready
receipt or existing authorized active runtime may return 200 directly. Failed enqueue
is a known pre-launch failure with no runtime; uncertain worker creation follows
the recovery contract rather than scheduling a second create.

| Response | Meaning |
| --- | --- |
| 200 | Authorized active/restored session ready; returns session ID and generation |
| 202 | Creation in progress; returns operation ID and existing run-detail polling URL |
| 404 | Missing/not-owned branch or source |
| 409 | Not retained, expired, not restorable, cleanup pending, recovery required, or conflicting idempotency input; typed reason |
| 403 | Authenticated owner's current permission revoked |
| 429 / 503 | Existing quota or unavailable-runtime/service admission; safe retry metadata |

New ingress uses claim-first authentication/permission checks and token-scope
enforcement. Owner lookup alone is insufficient. Resource Governor applies to
this runtime-creating endpoint: own route-map and policy-store coverage and reserve
the relevant request/job/concurrency budgets; missing required policy denies. Do not
assume existing router rate limits provide all admission controls.

Run detail derives Saved, Active, Expired, Cleanup Pending or Recovery Required
from structured state. A chat-native branch or an attempt that never created ACP
shows no retained-session action, even if retention was requested. Retention and
cleanup are separate indicators when both apply. Disable Open while unsafe; polling
receipts does not create runtimes. Reopening before the macro is terminal is a typed
conflict, so interactive work cannot race the macro's finalizer.

Open in ACP uses the returned server ID to hydrate the existing ACP route/store;
the frontend does not manufacture a local-only fork. Switching user/workspace
invalidates stale pending navigation. Show the history-only restoration boundary
at the restore action, without claiming workspace/checkpoint recovery. Existing
ACP close semantics stop the restored agent; another Open then uses its latest history.

## Migration And Implementation Boundaries

Migrate through existing DB_Management schema/version mechanisms. Add nullable
references and explicit defaults; backfill only from verified ACP owner/state and
transcript data. Unknown legacy lifecycle is unavailable, not guessed successful.
No transcript duplication or inferred runtime resurrection during migration.

Changes will be limited to Chat Macros runner dispatch/admission/parser/settings,
macro DB/repository models, ACP lifecycle/capture/restore integration, governed API
schemas/routes, and shared frontend macro/ACP navigation controls. Regenerate OpenAPI
types/fingerprint with CI-matched dependencies if public schemas change. Reuse
existing Jobs, ACP quota/policy, DAO and UI patterns; no unrelated ACP refactor.

## Verification And Exit Criteria

| Area | Required evidence |
| --- | --- |
| Dispatch | Real ACP fork/prompt routing; server capability checks; identical frozen source cuts; explicit pre-launch auto fallback; required ACP failures never run chat-native |
| Capture | Stream-only responses, interleaved children, polling/UI consumers, partial turns, duplicate delivery, overflow, persistence failure and rich-content rejection |
| Lifetime | Completion/failure/cancellation/timeout stop children; parent remains usable; close/destroy failures stay pending; worker restart resumes cleanup |
| Recovery | Concurrent workers/opens, lost create acknowledgement, claim expiry, stale writers, crash at every cross-store boundary; no blind prompt replay or duplicate children |
| Restore | Closed source owner authorization; no first-turn bootstrap duplication; multiple continue/close/reopen cycles preserve latest history and lineage; no checkpoint/tool-state claims |
| Privacy | Expiry before purge, purge/open race, copy not extending retention, revoked ownership/scope/configuration, cross-user IDs, non-interactive approval denial and current quotas |
| Compatibility | Explicit false versus omitted flags, queued settings edits, macro/user defaults, legacy retained rows, schema migration, redacted detail responses and immutable macro output |
| UI | Run-detail lifecycle states, disabled actions, receipt polling, ACP navigation hydration, account/workspace switch, refresh and desktop/mobile layout |

Use deterministic unit/integration tests with fake ACP adapters, clocks and real
repository fixtures. Add property-based lifecycle tests for invariants under generated
operation ordering. No external agent/LLM calls are required for core regressions;
an adapter integration smoke test must verify actual session-scoped capture and stop
on each runtime enabled for this path. Keep unsupported runtimes fail-closed.

Before implementation completion: scoped pytest, relevant frontend tests/typecheck,
format/lint, fresh OpenAPI contract verification, touched-Python Bandit in the project
venv, code review and clean diff checks. Record environment limitations, do not bypass
checks, and obtain a new human-written Change Summary for the implementation PR.

## ADR Check And Approval Gate

ADR required: yes. Proposed
[ADR-051](../ADR/051-chat-macros-acp-history-only-restore.md) records owner-bound,
history-only restore with durable runtime-operation recovery. It supplements, not
supersedes, ADR-003 (Jobs), ADR-016 (ACP persistence), ADR-018 (new ingress governance),
ADR-041 (Scheduled Agent certification) and ADR-050 (separate native chat forks).

The written spec and Proposed ADR require requester review. Approval permits the
implementation plan, not immediate application changes. TASK-13379 remains In
Progress until implementation, verification and finalization are complete.
