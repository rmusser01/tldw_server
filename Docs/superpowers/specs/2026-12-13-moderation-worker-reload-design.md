# TASK-13950.205: Refresh persisted moderation policy in standalone workers

## Contract

Workers sharing the API's policy files should apply a stable persisted edit on
the first gateway policy resolution after a five-second polling interval.
Idle processes do no work. This bounds polling frequency, not filesystem
latency. An in-flight call, including its output stream, keeps its original
policy. No cross-host replication, config-path discovery, or propagation of
unpersisted API settings is implied.

## Integration

Opt standalone entry points into worker mode explicitly. Ordinary registration
(including API startup) wins in either order until unregister. Under the
registration lock install one hook pair, never downgrade API mode to worker,
and detach the worker cache on API promotion or removal. A late refresh can
only finish on its detached cache, never write the API singleton. Re-registration
starts a new lifetime. Preserve the existing shared remover contract.

After exemption, caller-moderated and re-entry checks, refresh before the
enabled check. Apply existing surface, user and Guardian precedence to one
captured snapshot. Cache the result (including skip) on the gateway call for
post-call and the entire stream. Cover post-only resolution as well.

## Concurrency and publication

Use one worker cache per active registration, not per thread or loop. The
first eligible call is due immediately. A short state lock protects the
deadline, published reference and shared in-flight future. Load outside the
lock. Schedule the next attempt five monotonic seconds after completion,
including failure. Publish before releasing waiters. A synchronous caller
can take over a queued load, preventing starvation in a saturated executor.
Only one caller can start it. Async callers join without blocking a thread;
cancelling a waiter does not cancel the load. Executor rejection or cancellation
before start must release waiters and follow the normal failure/retry path.
Never hold the state lock across await, I/O, matching or stream iteration.

Compare the three configured file
signatures (device, inode, nanosecond mtime and size) with the last successful
load. Include creation and atomic replacement. Stat before and after each
candidate load, including bootstrap. Reject a moving target and retry next
interval. Writers must replace files atomically: metadata polling cannot
distinguish intentional clearing from a temporary empty in-place write, or
detect an in-place rewrite preserving every signature field. Separate file
replacements are not a distributed transaction.

## Publish or retain

Reuse the configuration, parsing and compilation logic behind
`ModerationService.reload()`, not a second policy implementation. The current
manual reload mutates live fields and some loaders swallow errors. For automatic
refresh, build an isolated candidate containing global policy, surface flags,
sanitized user overrides, runtime settings and signatures. Do not call the
mutating manual reload or use loaders that suppress errors. Read each file at
most once per attempt. Reject read errors, invalid JSON, invalid recognized
values or override shapes and unstable signatures. Compile with the existing
compiler, not duplicate parsing rules. Publish by one reference assignment;
never mutate published collections. No watcher thread or new dependency.

**Legacy rules:** At bootstrap, retain existing compiler skip semantics for
individual rejected blocklist lines and report degraded status. Track their
exact text and multiplicity in memory only. A candidate may retain or remove
those rejects but must not introduce new ones. Compare multisets, not line
numbers or counts alone. Shrink the allowance on successful publication.
This lets unrelated valid edits through without grandfathering new mistakes.
Unknown file formats and malformed override documents are not legacy lines.

**No prior snapshot:** distinguish optional absence (only FileNotFoundError
on first observation) from failure. If no usable snapshot exists, refuse
eligible calls through the existing input/output resolution failure paths
until a successful retry. Never cache a disabled fallback. This is an explicit
standalone-worker startup behavior change, not a change to API startup.

An absent optional file at startup remains optional. If a previously loaded
file disappears, retain the last good snapshot and retry on the next interval.
To intentionally clear persisted rules, write an empty blocklist or an empty
JSON object. Do not advance successful signatures on failure. A restored file
with the old signature must still be checked while recovery is pending.

## Admin visibility

On first failure or degraded load, log a sanitized warning and submit a
Moderation Review item using the existing moderation_engine /
moderation_engine_failure pair, unspecified phase, needs_review and escalate.
Use a fixed excerpt and allowlisted file kind, reason and disposition
(unavailable, retained, legacy). No exception text, paths, patterns, file
signatures, policy data or identities. Use a distinct reload key per kind,
reason, disposition and five-minute UTC bucket for cross-worker deduplication.
Suppress repeats locally while the same episode persists; a changed failure
or worsening disposition starts a new episode. On reporting failure, emit a
sanitized error and retry at most once per minute while unhealthy. Never
replace an enforcement result. Report recovery once in logs, reset suppression
and leave administrator decisions untouched. Document the shared review-store
requirement. Do not count these events as regex failures.

## Verification

Use a fake monotonic clock and temporary files. Exercise a real worker gateway
hook with a stub provider: allow a term, replace the blocklist, advance time,
and verify refusal before provider dispatch. Cover both override files, initial
absence, same-mtime replacement, removal, explicit clearing, malformed and
unreadable files, recovery, edits during loading, simultaneous callers, and
one policy per stream. Verify unchanged files do not recompile and calls
inside the interval do not stat. Verify API-only settings survive. Update
the worker guidance in Moderation-Guardrails.md and run scoped Bandit.
Also verify mixed sync/async contention, cancellation while loading, loop
responsiveness, both registration orders, removal during refresh, cold failure,
legacy reject replacement, incident redaction, deduplication and store outage.
See the [implementation plan](../plans/2026-12-13-moderation-worker-reload.md).

## Review amendments (binding)

1. Remember every observed-present file kind for the registration lifetime,
   even before a successful snapshot. Probe all three before parsing. Invalid
   startup followed by deletion stays unavailable until restored.
2. For post-only resolution, cancellation before a stream wrapper takes
   ownership must close the original source without reading it, preserve
   cancellation even on close failure, and never double-close.
3. Bootstrap with configuration and evaluation limits only; neither loading
   nor evaluating a worker policy may initialize the tolerant API singleton.
   Test actual persisted API payloads as well as legacy supported values.
4. Captured hooks retain the original registration through removal and API
   promotion. Detach by replacing the registered pair, not by clearing a
   captured cache. Old removers cannot unregister a new lifetime.
5. Prepare the incident schema at standalone bootstrap, outside policy
   locks. Unavailable storage is observable but does not prevent enforcement.
   Retry preparation after outage with the same bounded reporting cadence.
6. Async contenders share one in-flight refresh per registration across
   loops; only its owner consumes an executor slot. Cancellation of a waiter
   cannot cancel the refresh. Prove unrelated executor work still runs.

## ADR check

ADR required: no. This changes local refresh timing, not the policy boundary
in [ADR-025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md) or
the execution safeguards in [ADR-097](../../ADR/097-moderation-killable-stdlib-regex-execution.md).
