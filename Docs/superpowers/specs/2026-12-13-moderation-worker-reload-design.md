# TASK-13950.205: Refresh persisted moderation policy in standalone workers

## Contract

Workers sharing the API's policy files should apply a stable persisted edit on
the first gateway policy resolution after a five-second polling interval.
Idle processes do no work. This bounds polling frequency, not filesystem
latency. An in-flight call, including its output stream, keeps its original
policy. No cross-host replication, config-path discovery, or propagation of
unpersisted API settings is implied.

## Integration

Opt standalone workers into refresh at gateway hook registration. Keep API
startup and ordinary registration unchanged. Preserve idempotent registration
and cleanup; a worker running inside an API process must not replace the API's
in-memory policy. Check before resolving the base policy, including when the
previous policy is disabled, then apply existing user, surface and Guardian
rules. Do not poll per token or per regex evaluation.

Use a monotonic deadline per service. When due, serialize refresh under the
service lock and recheck the deadline. Compare the three configured file
signatures (device, inode, nanosecond mtime and size) with the last successful
load. Include file creation and atomic replacement. Capture the initial
signatures around the first load so an edit before the first poll cannot be
mistaken for already-loaded data. A changed signature during loading leaves
the snapshot dirty for the next interval.

## Publish or retain

Reuse the configuration, parsing and compilation logic behind
`ModerationService.reload()`, not a second policy implementation. The current
manual reload mutates live fields and some loaders swallow errors. For automatic
refresh, build a strict candidate from the configured blocklist, user overrides
and runtime settings. Read each file once. Reject read errors, invalid JSON or
override shapes, rejected blocklist rules and unstable signatures. Publish
the complete validated state and signatures together under the same lock used
to capture policy inputs. Never hold this lock across provider or regex work.
Async hooks must keep disk reads and compilation off the event loop using
existing offload facilities; no dedicated watcher thread or new dependency.

An absent optional file at startup remains optional. If a previously loaded
file disappears, retain the last good snapshot and retry on the next interval.
To intentionally clear persisted rules, write an empty blocklist or an empty
JSON object. Do not advance successful signatures on failure. Emit a sanitized
operator warning once per failure episode with file kind and reason, never
paths, user IDs, patterns or contents. Report recovery and allow future warnings.
Keep startup, explicit API reload and regex execution failure behavior unchanged.

## Verification

Use a fake monotonic clock and temporary files. Exercise a real worker gateway
hook with a stub provider: allow a term, replace the blocklist, advance time,
and verify refusal before provider dispatch. Cover both override files, initial
absence, same-mtime replacement, removal, explicit clearing, malformed and
unreadable files, recovery, edits during loading, simultaneous callers, and
one policy per stream. Verify unchanged files do not recompile and calls
inside the interval do not stat. Verify API-only settings survive. Update
the worker guidance in Moderation-Guardrails.md and run scoped Bandit.

## ADR check

ADR required: no. This changes local refresh timing, not the policy boundary
in [ADR-025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md) or
the execution safeguards in [ADR-097](../../ADR/097-moderation-killable-stdlib-regex-execution.md).
