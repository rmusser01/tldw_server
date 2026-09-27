# Chat Macros ACP Fork Execution And Retention

Date: 2026-09-27
Task: TASK-13379
Status: Written spec approved 2026-09-27; implementation not started.

The requester approved the architecture, history-only continuation model, and
the source-review corrections in conversation, then explicitly approved the revised
written spec and ADR on 2026-09-27. This document refines the ACP
slice of the [original Chat Macros design](../superpowers/specs/2026-07-03-chat-macros-design.md).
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

### Runtime Owner And Cross-Process Access

Each runtime generation has one control owner, identified durably by adapter,
runtime-owner identity and transport epoch. Session ID alone is not an attach
contract: current local runner ownership and Sandbox stdin queues are process-local;
Redis output fanout does not provide bidirectional control.

The eligible adapter must expose a bounded, authenticated owner-routing contract
for prompt, cancel, close, permission responses and session updates. An API worker
must reach the Jobs-created runtime's existing owner through that contract, not
call its own `get_runner_client()` and assume it owns the session. Attach resolves
the owner and establishes control/stream access; it never creates a second agent or
resends initialize to an already initialized connection. Command identities and
stream cursors are scoped to session/generation/epoch, preventing request-ID
collisions across attached consumers. Current authorization is checked at ingress
and the control owner; possession of a receipt or internal address grants no access.

The owner records events independently of browser subscribers. UI updates are
non-destructive views of that ordered stream; reconnect detects gaps and rehydrates
from authorized durable history instead of consuming the recorder's queue. Owner
loss or stale epoch rejects further commands until adapter reconciliation proves
safe reattachment or termination. A persisted handle is not sufficient proof.

The first-runtime proof gate below must identify and exercise a concrete transport
and deployment topology. Limit changes to this adapter's control/attach boundary;
do not introduce a general runtime mesh. If existing infrastructure cannot satisfy
the contract with a bounded change, split the prerequisite into its own reviewed
task rather than silently broaden this feature or claim cross-process support.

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
launch. Eligibility includes background execution gates, enforced agent restrictions,
cross-process owner access, reliable turn-scoped text capture, safe prompt bootstrap
and a verifiable stop boundary. This slice must not enable a runtime solely because
it advertises fork support.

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

Persist a distinct conversation-activity anchor for macro-linked history. Existing
ACP `last_activity` metadata touches, policy/budget updates and DB close/eviction
timestamps are not this anchor. Advance it only for durably captured actual turns;
restore copies inherit it. Never infer fresh conversation activity from maintenance.

Evaluate expiry inside the ACP history-read/copy transaction, then recheck before
publishing a newly created restored session. Serialize purge with these operations.
If expiry wins after a runtime was created, stop that runtime, do not expose copied
history, and preserve only cleanup receipts. Periodic maintenance is physical
reclamation, not the authorization boundary.

Failed and cancelled attempts follow the same retention intent, keeping only
conversation content actually captured. Before a successful retry, superseded
attempts must be confirmed stopped. Only the selected latest attempt is the branch's
reopen target. Superseded copies may be reclaimed under the reference-safe rules
below; they are not an independently promised attempt archive. Do not create an
attempt browser or combine failed attempts into one invented conversation.

For temporary branches, purge scratch conversation copies after verified stop.
Retained transcripts become unavailable on expiry even before physical purge.
Minimal branch IDs, lineage IDs, status, usage and the original macro output remain
subject to existing macro-run retention. Expiry of ACP history does not promise
deletion of the already-posted macro result. Logs and audit receipts contain no
raw transcript or secret configuration.

### Cumulative Storage And Reclamation

This path cannot be enabled without positive finite server-configured per-owner
and service-wide limits for persisted macro-linked history bytes, session-copy
count and runtime-operation receipt count. Missing, zero or unlimited limits make
it unavailable. Existing token/time/concurrency limits and per-event queue bounds
are not cumulative storage limits. A negative retention window disables age-based
purge only; it never disables these capacity checks.

Count all macro-owned persisted copies, including active/temporary copies,
superseded heads and copies awaiting cleanup, plus their reserved growth. Measure
serialized conversation payload bytes, not estimated tokens. Enforce reservations
atomically in ACP storage before copy/create/dispatch, including bounded maximum
new-turn capture and control receipts needed for teardown. Release unused capacity
after durable accounting. Concurrent admissions must not oversubscribe a cap.
If a turn exceeds its reserved bound, cancel/stop, preserve bounded partial evidence
and mark history unavailable; do not silently trim content and call it Saved.

After publishing a durable latest-head reference, reclamation may delete an old
copy only when it is stopped, no live operation or content-bearing branch reference
needs it, and cross-store reconciliation confirms the replacement reference.
Provenance and lineage IDs alone do not pin transcript payloads. Reference checks
serialize with copy/read/restore; a crash between stores keeps the old copy until
verified reconciliation. Preserve minimal lineage IDs without ancestor payloads.
Never garbage-collect an unresolved runtime's handles to make room. Maintenance is
batched Jobs work, not a timer per transcript.

At capacity, reject new storage growth with `retention_capacity_exceeded` before
launch where possible. Do not evict another branch's promised latest history,
silently turn retained work temporary, or let `auto` bypass this privacy/storage
decision. Lowering a cap below existing usage blocks new growth until safe
reclamation; it does not authorize silent truncation or delete cleanup evidence.

Completed receipts have a finite server-configured replay window. Reclaim them
only after their generation is terminal, teardown is verified, cross-store
references are reconciled and the window expires. Never age out pending or
`recovery_required` receipts; reserve their space at admission and block new work
when capacity is exhausted. Stale generation/revision preconditions must reject
old requests even after receipt deletion, without an unbounded tombstone registry.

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
lock. Concurrent retries for the same operation/generation reuse its receipt. A
stale worker cannot overwrite a newer head or publish a second runtime. Reopen, close, expiry
and cleanup serialize on that branch generation. Prompt admission also participates
in these fences. Current ACP concurrency/budget gates remain additional constraints;
linked runtime capacity follows the teardown-aware accounting below.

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

### Runtime Capacity And Maintenance

Before any linked runtime creation, atomically reserve a durable runtime slot under
the applicable owner and service-wide ACP limits. Integrate with current ACP
admission so ordinary active sessions and linked reservations share applicable
limits without counting a linked runtime twice. Serialize concurrent branch,
owner, API and Jobs admissions; a status-count check followed by creation is not
a reservation. Idempotent operation replay reuses its existing slot.

Creating, active, stopping and unknown generations occupy their slot. Release it
only after proven non-creation or confirmed runtime stop and owned-resource
teardown. Lease expiry, local await failure, a DB closed status or a terminal
receipt projection does not prove release. Startup/reconciliation restores this
accounting before admitting new linked work. History expiry/purge and owner
deletion do not free an uncertain runtime's slot or erase its cleanup evidence.

For linked sessions, inactivity TTL, maximum session duration, budget exhaustion
and admin close all record stop intent and route through the same fenced,
owner-routed stop/cleanup service. They must not merely mark a DB row closed or
swallow a runner failure and report teardown. Maintenance may reclaim history
independently, but capacity remains reserved until teardown is verified. Keep this
integration scoped to linked-session lifecycle and the shared admission boundary;
do not overhaul unrelated ordinary ACP maintenance.

### Prompt Admission And Bootstrap Fencing

There is at most one in-flight prompt per linked ACP session, across Jobs workers,
API processes and browser tabs. All linked-session prompt ingress uses the same
durable owner/generation claim; ordinary ACP routes cannot bypass it. The claim
assigns a stable turn identity before recording the user turn or dispatching. A
duplicate operation reuses its receipt; different concurrent prompt operations
return typed `prompt_in_progress`, not an implicit queue of stale user input.

Every linked-session REST, WebSocket and worker prompt supplies a bounded,
caller-stable idempotency key, scoped to owner, session, generation and operation
kind. Workers persist or deterministically derive it from the logical branch turn;
browser clients retain it through acknowledgement loss and reconnect. Assign the
receipt and turn identity before recording or dispatching. Store a fingerprint of
canonical supported prompt input, not prompt text, secrets or tool arguments in
the receipt. Reusing a key with different input is a typed conflict. Intentional
identical prompts with different keys remain valid after the previous turn finishes.

After current authorization, look up and replay an existing receipt before new
prompt admission, including after its in-flight claim was released. A completed
receipt returns its recorded outcome and turn/session references, never dispatches
again or duplicates transcript payload in control storage. Pending or unknown
receipts return polling/recovery state. Content referenced by a receipt still
passes current expiry/access checks. This sequential-retry rule is separate from
the single-in-flight concurrency fence.

Expose owner-authorized prompt receipt/status lookup to all three ingress paths.
After a lost acknowledgement, retry with the same key or poll that receipt; never
generate a fresh key merely because the response was lost. Missing or malformed
keys fail closed for linked sessions before any user-turn write/dispatch. Existing
ordinary ACP sessions retain their current prompt API compatibility. Receipt GC
follows the finite replay-window and terminal-generation/verified-teardown rules
above. Bind every retry to its original session/generation; a closed or reclaimed
session request cannot be retargeted to a newer restored runtime.

The first prompt atomically claims bootstrap under that same fence. Never let two
callers both send saved context or mark it consumed from a browser-side flag.
The claim remains held through the confirmed terminal response, ordered event
drain and durable turn/receipt persistence, including partial/cancelled output.
A timeout or expired lease with unknown dispatch does not make another prompt
admissible. Recover or stop the generation before any new dispatch.

Close/cancel records stop intent first, denying new prompt admission. Cancellation
and its final event drain run through the current owner; cleanup waits for that
turn's capture boundary or records unavailable history and recovery-required
shutdown. A stale prompt worker cannot clear stop intent or release a newer claim.
A failed or uncertain first-bootstrap turn is not retried in place: stop/reconcile
that runtime before a fresh restore from verified latest history.

## Conversation Capture And Restore

ACP `session/prompt` can return only a stop reason. Assistant content arriving in
`session/update` is part of the conversation and must be collected by session and
turn before queues are cleared. Do not share a destructive polling queue between
the UI and the recorder; recording must not depend on an attached browser.

Persist ordered user/assistant text exactly once per turn using stable turn/event
identity. ACP updates need not contain a turn ID, so the control owner associates
ingress with the single claimed turn and durably assigns an epoch-scoped sequence.
Assign that identity before fanout; owner-transport replay must preserve it.
Unidentified adapter replay cannot be deduplicated by guesswork. Duplicate delivery
uses that identity, never a text hash: identical text deltas can be legitimate
repeated output. An adapter must establish an end-of-turn stream barrier before
admitting another turn. Late/ambiguous events are quarantined and make integrity
unavailable rather than being assigned to the next prompt. A prompt result alone
is not evidence that its event stream has been fully drained.

Record partial assistant text on interruption and mark the turn outcome;
do not fabricate an empty assistant message. A capture overflow, missing event,
unsupported content block or interrupted persistence makes history `unavailable`
until integrity is established. Do not label incomplete history Saved. Apply
configured prompt/event limits and the cumulative reservations above; no unbounded
transcript buffer or retained-copy accumulation.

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
in this slice, matching the existing macro capability restriction. Eligibility is
an explicit allowlist of tested adapter/backend/agent-version configurations, not
a promise about arbitrary ACP commands or advertised capabilities.

Deny tool, terminal, filesystem, search/git and MCP execution at every applicable
boundary. Python permission-request denial is insufficient: the Go runner can
handle downstream RPCs locally, and agents may have their own tools or direct
process I/O. Verify the specific agent's tool-disable configuration and runtime
isolation against bypasses, including direct host/workspace access, agent-initiated
subprocess launch and unapproved network/MCP access. Necessary provider traffic
and runtime assets use narrowly allowed channels; arbitrary user-configured
executables are not eligible. Include targeted `tools/tldw-agent` and Sandbox boundary changes when
that supported path requires them. Prompt instructions are not enforcement.

Record the approved configuration and negative-test evidence; capability/version
or launch-configuration changes invalidate eligibility until reverified. An adapter
unable to enforce these restrictions stays unavailable. Never grant tools from
arbitrary macro YAML. Requests requiring interactive approval are denied/cancelled
promptly with a typed reason, not left waiting for an unattached UI. Reopening
interactively uses current ACP approval UI and policy for new user turns, never old
grants or macro-supplied permissions; that mode is distinct from background launch.

Validate agent availability, current workspace/cwd, MCP configuration and allowed
egress again. Historical settings are identifiers/provenance, not trusted launch
payloads. If configuration cannot be safely reconstructed, fail explicitly. Current
quota and per-session budget gates apply to every new runtime. Normal ACP inactivity
and session-duration limits apply after reopening through the linked cleanup
service; retention does not extend them.

This is explicit user-dispatched macro work, not Scheduled Tasks Agent execution.
Do not route scheduled jobs through this API, change certification gates, or claim
this ordinary transcript mechanism satisfies scheduled-mode non-disclosure rules.

## API And UI Contract

Extend existing run detail with structured, sanitized branch lifecycle metadata:
selected execution strategy/fallback reason, history status/replay eligibility,
expiry, runtime status/generation, history revision, latest session reference,
active operation ID and permitted actions. Do not expose cleanup handles,
permission snapshots or raw transcript content in that projection. Legacy
`retained` is a compatibility projection, not proof of saved history; old rows with
only a true boolean are not automatically Saved.

Add `POST /api/v1/chat/macros/runs/{run_id}/branches/{branch_id}/open-acp`.
Require a bounded idempotency key, `expected_history_revision` and
`expected_generation` from run detail for starting a new runtime. Bind the receipt
to owner, branch, those preconditions and operation kind. Each admitted creation
operation advances generation before enqueue, including one that later fails
without creating a runtime or writing a turn. Generations never reset or reuse
values. Within the receipt replay window, reusing a key for different input returns
conflict. Replay an existing receipt before considering new creation; if its runtime
is now closed or its
creation definitively failed, return a typed conflict requiring refreshed detail
and a new key, not a stale active ID. Within one active generation, different keys
still converge to the same currently authorized session without replaying history,
after checking key conflicts and current authorization. An outdated precondition
can never start a new runtime or
overwrite a newer conversation head. After completed receipt GC, reject old
generation/revision requests before treating a key as a new operation; refresh
detail and submit a new key for an intentional new reopen. Idempotency-key replay
is guaranteed within the finite receipt window; generation fencing prevents an
expired old request from becoming a new creation after that window.

New creation is Jobs-backed and returns its durable receipt for polling. A ready
receipt or existing authorized active runtime may return 200 directly. Before
enqueue, generate a globally unique Jobs idempotency key from the stable,
server-unique receipt ID and durably bind it to one owner/domain/queue/job-type
identity. Never use the raw client key as the Jobs key: Jobs creation deduplication
does not include owner.
Persist and reuse the exact Jobs key on admission retry/reconciliation; do not
change generic Jobs uniqueness rules for this feature. Reconcile lost
acknowledgements with the existing scoped Jobs
`get_job_or_archived_by_idempotency_key` lookup; finding a job resumes polling or
recovery for that same job, never a second create.

Validate the returned or looked-up active/archive Job against the expected owner,
receipt ID, branch, generation, domain, queue and job type before using it. A
correlation mismatch is a typed conflict/recovery condition, not permission to
poll, cancel or run another owner's Job, or enqueue a fresh duplicate.

Only proven admission rejection/rollback with no committed job is a known
pre-launch failure. An exception, timeout or temporarily absent lookup is not
proof of rollback while admission may still be unresolved. Unknown admission
remains pending/recovery-required with its reservations and identity preserved.
Do not issue another job/key or release safety claims merely because enqueue did
not return. Retry admission only after positively establishing non-admission and
with the same scoped identity; worker creation uncertainty follows the runtime
recovery contract. Repeated reconciliation failure is visible, bounded recovery.

| Response | Meaning |
| --- | --- |
| 200 | Authorized active/restored session ready; returns session ID and generation |
| 202 | Creation/admission reconciliation in progress; returns operation ID and existing run-detail polling URL |
| 404 | Missing/not-owned branch or source |
| 409 | Not retained, expired, not restorable, prompt in progress, cleanup pending, recovery required, stale precondition or conflicting idempotency input; typed reason |
| 403 | Authenticated owner's current permission revoked |
| 429 / 503 | Quota/storage capacity or unavailable-runtime/service admission; safe retry metadata without blind re-dispatch |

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

### Ordinary ACP Route Compatibility

Macro-linked session detail, events, artifacts and other transcript-bearing reads
use one shared current-authorization and expiry guard. Apply it to stream replay,
live content delivery and admin/health loaders where they expose transcript
content, not just the restore endpoint or first prompt. An already-open runtime
must not expose expired saved bootstrap before its first turn. Serialize durable
reads with purge; long-lived streams recheck before delivering content, and client
state must discard invalidated transcript/bootstrap rather than serve stale caches.
Sanitized lifecycle/lineage metadata may remain visible under current policy,
but expired raw messages/events may not. Existing live-session ownership checks
remain in force; durable-owner authorization for stopped-history restore does not
replace them globally.

Generic ACP forks of macro-linked sessions are unsupported in this slice. Reject
them server-side with typed `linked_session_fork_unsupported` before copying
history or allocating a runtime, and disable the corresponding UI action. Normal
unlinked ACP forks are unchanged. Supporting descendants would require a separate
reviewed design inheriting owner/origin, retention, capacity and cleanup rules;
do not introduce a general descendant registry to make the ordinary fork route work.
History-only reopen never claims checkpoint, rollback or filesystem restoration;
other existing ACP capabilities remain governed by current policy for the new
runtime and do not restore historical native state.

## Migration And Implementation Boundaries

Migrate through existing DB_Management schema/version mechanisms. Add nullable
references and explicit defaults; backfill only from verified ACP owner/state and
transcript data. Unknown legacy lifecycle is unavailable, not guessed successful.
No transcript duplication or inferred runtime resurrection during migration.

Changes will be limited to Chat Macros runner dispatch/admission/parser/settings,
macro DB/repository models, ACP lifecycle/capture/restore integration, governed API
schemas/routes, and shared frontend macro/ACP navigation controls. Regenerate OpenAPI
types/fingerprint with CI-matched dependencies if public schemas change. Reuse
existing Jobs, ACP quota/policy, DAO and UI patterns. Include targeted shared ACP
admission, linked-session maintenance/read guards and generic-fork denial; preserve
ordinary unlinked API behavior. Targeted Go runner restrictions
and one adapter's cross-process control/attach boundary are included only where
required by the first-runtime proof; no unrelated ACP refactor or general agent
orchestration subsystem.

## First-Runtime Proof Gate

The implementation plan must start with a bounded feasibility/proof stage, before
broad lifecycle/UI implementation. Its exit criterion is at least one real eligible
adapter/backend/agent configuration, not an empty set of enabled runtimes. Fake
adapters are necessary regression fixtures, not safety or feasibility evidence.

Record the exact agent/backend versions, validated launch configuration, enforced
restrictions, owner transport/topology, event barrier and scoped shutdown evidence.
Demonstrate a Jobs worker creating the child and a separate API process attaching,
prompting, receiving captured text, cancelling/closing and handling current
permission responses. Exercise owner loss/restart and stale-epoch rejection without
creating a replacement while an old runtime is uncertain. Background negative
tests attempt denied RPCs, agent-local tools/direct process I/O and unapproved
network/MCP access; expected denial must be enforced outside the model prompt.

The same configuration must demonstrate history-only bootstrap, single in-flight
turn capture, verified child teardown and parent isolation. Interactive continuation
uses freshly evaluated policy, not the background restriction or a copied grant.
If no real configuration passes, required ACP remains unavailable and the feature
cannot be declared complete. Document failures and split any broader transport or
isolation dependency for review; do not ship an allegedly complete path with zero
supported runtimes. Every additional enabled configuration needs equivalent proof.

## Verification And Exit Criteria

| Area | Required evidence |
| --- | --- |
| Dispatch | Real ACP fork/prompt routing; server capability checks; identical frozen source cuts; explicit pre-launch auto fallback; required ACP failures never run chat-native |
| Owner transport | Jobs/API in separate processes; attached prompt/cancel/close/permission routes; independent UI/recorder streams; owner loss, reconnect gaps and stale epochs |
| Restrictions | Actual supported agent/backend negative tests for downstream Go RPCs, agent-local tools/direct process I/O and unapproved MCP/egress; unsupported configurations never launch |
| Capture | Stream-only responses, interleaved children, polling/UI consumers, partial turns, duplicate delivery, legitimate repeated deltas, late events, overflow, persistence failure and rich-content rejection |
| Prompt fencing | Concurrent tabs/API/worker prompts; cross-ingress key reuse; completed-prompt lost acknowledgement and sequential retry; same-key/different-input conflict; missing/malformed keys fail before writes; intentional identical new turns; bootstrap claimed once; close/cancel during dispatch/drain; unknown outcomes never permit lease-based replay |
| Lifetime | Completion/failure/cancellation/timeout stop children; parent remains usable; linked TTL/duration/budget/admin close use verified teardown; close/destroy failures stay pending; worker restart resumes cleanup |
| Runtime capacity | Atomic concurrent branch/owner/API/Jobs admission; ordinary active plus linked reserved capacity; replay does not double-count; creating/stopping/unknown slots survive lease expiry, DB closure, history purge and restart; release only on proven non-creation or verified teardown |
| Recovery | Concurrent workers/opens, lost enqueue/create acknowledgement, same client key across owners yields distinct receipt-derived Jobs keys, exact active/archive Job correlation and mismatch rejection, proven rollback versus unknown admission, claim expiry, stale writers, crash at every cross-store boundary; no blind prompt replay or duplicate children |
| Restore | Closed source owner authorization; no first-turn bootstrap duplication; multiple continue/close/reopen cycles preserve latest history and lineage; no checkpoint/tool-state claims |
| Privacy | Expiry before purge and before first prompt on an open runtime; detail/events/artifacts/stream/admin/health content guards; purge/open/read races; metadata/policy/budget/close touches do not change conversation anchor; genuine captured turns advance it; revoked ownership/scope/configuration, cross-user IDs, non-interactive approval denial and current quotas |
| Storage | Finite owner/global byte/copy/receipt reservations, concurrent cap admission, bounded capture, disabled age purge, safe superseded-head GC, lowered limits, completed receipt GC/stale-request rejection and unresolved-handle preservation |
| Compatibility | Explicit false versus omitted flags, queued settings edits, macro/user defaults, legacy retained rows, schema migration, redacted detail responses, immutable macro output; linked generic forks denied without allocation and unlinked prompt/fork behavior unchanged |
| UI | Run-detail lifecycle states, disabled actions including linked generic fork, prompt/reopen receipt polling after lost acknowledgement, ACP navigation hydration, expired cache invalidation, account/workspace switch, refresh and desktop/mobile layout |

Use deterministic unit/integration tests with fake ACP adapters, clocks and real
repository fixtures. Add property-based lifecycle tests for invariants under generated
operation ordering. No external agent/LLM calls are required for core regressions;
real-adapter proof tests must cover the first-runtime gate and every configuration
enabled for this path. Keep unsupported runtimes fail-closed. Documentation approval
does not itself certify any runtime; this proof has not yet been performed.

Before implementation completion: scoped pytest, relevant frontend tests/typecheck,
format/lint, fresh OpenAPI contract verification, touched-Python Bandit in the project
venv, code review and clean diff checks. Record environment limitations, do not bypass
checks, and obtain a new human-written Change Summary for the implementation PR.

## ADR Check And Approval Gate

ADR required: yes. Accepted
[ADR-051](../ADR/051-chat-macros-acp-history-only-restore.md) records owner-bound,
history-only restore with durable runtime-operation recovery. It supplements, not
supersedes, ADR-003 (Jobs), ADR-016 (ACP persistence), ADR-018 (new ingress governance),
ADR-041 (Scheduled Agent certification) and ADR-050 (separate native chat forks).

The requester approved the written spec and ADR on 2026-09-27. The
[implementation plan](../superpowers/plans/2026-09-27-chat-macros-acp-retention-implementation-plan.md)
must preserve the first-runtime proof gate; approval is not evidence that any
adapter meets these contracts. Execution follows the requester's chosen plan
workflow. TASK-13379 remains In Progress until implementation, verification and
finalization are complete.
