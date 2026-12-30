# Sandbox

## Current Feature Set

- Purpose: isolated execution with sessions, queued runs, idempotency, artifact streaming, and capability-driven runtime admission.
- Core runtimes:
  - `docker`
  - `firecracker`
  - `lima`
  - `vz_linux`
  - `vz_macos`
  - `seatbelt`
  - `worktree`
- Capabilities:
  - Create and destroy sessions
  - Queue runs with TTL and capacity limits
  - Stream run events over WebSocket
  - Serve guarded artifact download URLs
  - Expose runtime discovery with preflight reasons, host facts, and supported trust levels
  - Expose admin-only read-only diagnostics for cross-runtime readiness and
    macOS VZ operator troubleshooting

## Reconnecting to a run stream

The WebSocket stream replays up to 100 recent frames from the current worker.
Heartbeats consume sequence numbers but only appear live. The `from_seq`
query parameter includes the requested frame if it remains in history.
Live delivery then continues in publication order. Slow subscribers can
lose older frames when their queues fill.

Each worker retains this history for five minutes after the first `end`
event. Explicit hub closure releases history immediately. Reconnecting
after expiry or on a different worker may return no history.

## Runtime Model

- `docker`: general-purpose default runtime with existing interactive support.
- `firecracker`: VM-oriented Linux scaffold; real execution is blocked until host containment is implemented.
- `lima`: VM path with strict networking unavailable; empty additional networks do not disable Lima’s default network.
  For real Lima sessions and runs, omit `base_image` or request `ubuntu:24.04`,
  `ubuntu-24.04`, or the native Ubuntu 24.04 cloud image URL returned by Lima
  admission. Other sources return HTTP 422 with `unsupported_lima_image`.
  The reported `base_image` is the selected architecture-specific URL.
  `image_digest` stays unset because this mutable source has no verified digest.
  Explicit fake execution still accepts arbitrary image labels.
- `vz_linux`: Apple `Virtualization.framework` Linux guest runtime on prepared Apple silicon macOS hosts, with real helper-backed boot, guest command execution, and session VM reuse when helper/template readiness passes.
- `vz_macos`: Apple `Virtualization.framework` macOS guest scaffold on Apple silicon macOS hosts.
- `seatbelt`: host-local process isolation runtime for conservative trusted macOS workflows, compatibility-gated by deprecated `sandbox-exec`.
- `worktree`: host-local VCS-level isolation runtime for trusted and standard workflows, backed by temporary git worktrees and Linux `unshare` readiness checks where applicable.

Trust-level rules:

- `untrusted` requires a VM runtime.
- `docker`, `seatbelt`, `worktree`, and the `vz_macos` scaffold reject `untrusted`, even if a preflight advertises it.
- `seatbelt` defaults to `trusted` only; `standard` requires `TLDW_SANDBOX_SEATBELT_STANDARD_ENABLED=1`.
- `worktree` supports `trusted` and `standard`, not `untrusted`.
- `vz_linux` can admit `untrusted` when its effective preflight passes; `vz_macos` is not eligible.

## Redis stream fan-out

Set `SANDBOX_WS_REDIS_FANOUT=true` to relay run frames between workers.
When enabled, `/api/v1/sandbox/health` and `/api/v1/sandbox/health/public`
require a confirmed channel subscription and a successful Redis ping.
The `redis.connected` field reflects the listener. The `redis.ping_ok` and
`redis.ping_ms` fields report the separate probe when connected.

Local delivery continues during a Redis outage. The worker retries with
backoff up to ten seconds between attempts. Redis Pub/Sub does not replay
frames missed while disconnected.

## Technical Notes

Security correction (TASK-15411): real Firecracker preflight reports
`firecracker_host_containment_not_implemented`; configuring a binary or wrapper
does not prove jailer-equivalent containment. Lima strict denial is unsupported:
[`networks: []` does not disable its default user-mode network](https://lima-vm.io/docs/config/network/user/).
Both runtimes remain unavailable for real strict execution until their missing
enforcement is implemented and tested on prepared hosts.

Docker allowlists authorize IPv4 destination addresses, across ports/protocols.
Resolving a hostname pins addresses; it does not authorize an HTTP Host or TLS
identity, and other services on a shared address remain reachable. An owned
chain with a terminal DROP attaches ahead of existing INPUT/FORWARD rules and
is read back before releasing the workload startup gate. IPv6 and extra
container networks are rejected. Live firewall changes by another host
administrator still require operational coordination.

Docker collects stdout/stderr concurrently in bounded chunks and uses bounded
daemon log rotation. Lima drains guest output to a capped log. Publication
truncates at the shared output budget; collection continues draining to avoid
pipe deadlocks. Docker PID, workspace, and descriptor limits use the stricter
trust/admin profile. Writable host bind mounts are rejected because this runner
cannot enforce their workspace quota.

Cancellation returns `true` only after queued dispatch is fenced or backend
termination is confirmed. An unconfirmed request retains its active phase and
capacity, and sends no terminal WebSocket event. Backend identifiers and host
ownership survive in the store; Docker can recover a container by its owned
name/label, and VZ can terminate a persisted VM identifier on the same host.
Host process cancellation still requires its owning worker; persisted PIDs
are diagnostic identities, not authorization to signal a potentially reused
PID. Expired dispatch leases do not release admitted workload capacity.
Unconfirmed cleanup requires retry or operator reconciliation.

- `SandboxOrchestrator` owns session/run lifecycle, queueing, idempotency, and artifact storage.
- `SandboxService` is the integration point for policy admission, runtime preflights, execution dispatch, and runtime discovery.
- Runtime capability snapshots are collected in `runtime_capabilities.py`.
- Subsystem-wide sandbox rules now live in `Docs/Sandbox/sandbox-architecture-doctrine.md`.
  Future runtime work should reference that doctrine for:
  - layered readiness and source-of-truth ownership
  - canonical vs compatibility artifact paths
  - audit and provenance expectations
  - lifecycle and reconciliation rules
- The full-module roadmap lives in
  `Docs/superpowers/specs/2026-05-02-sandbox-module-roadmap-design.md`.
  It sequences remaining work across API, orchestrator, runtimes, security,
  admin, and CI without treating every runtime as equally mature. Its current
  queue is status-rebaselined after the initial VZ Linux stability slices, so
  use it to distinguish completed foundations from the next host-gated evidence
  work.
- The runtime capability inventory lives in
  `Docs/Sandbox/sandbox-runtime-capability-inventory.md`. It classifies each
  runtime's current trust, network, lifecycle, recovery, diagnostics, and CI
  support states without treating host availability as a security guarantee.
- The public Sandbox API quick guide lives in
  `Docs/API-related/Sandbox_API.md`. It is the concise external-facing contract
  for runtime discovery, run/session responses, admin diagnostics, and explicit
  repair/cleanup surfaces.
- macOS operator notes live in `Docs/Sandbox/macos-runtime-operator-notes.md`
  and remain the source of truth for prepared-host `vz_linux` helper,
  image-store, smoke-test, and repair workflows.
- The sandbox security policy matrix lives in
  `Docs/Sandbox/sandbox-security-policy-matrix.md`. It records the trust,
  network, workspace, user, artifact, helper/request allowlisting, and audit
  contracts that policy admission and future runtime work should preserve.
- macOS scaffolding currently includes:
  - a Unix-socket helper client plus protocol models in `macos_virtualization/`
  - frozen helper contract docs in `tools/macos-vz-helper/`
  - a first-party Swift helper daemon that now serves the helper protocol over a real Unix socket
  - migrated `tools/tldw-agent/` guest mode that now serves the first request/response guest protocol over a generic stream transport
  - a filesystem-backed manifest/image-store contract in `image_store.py`
  - a real helper-backed `vz_linux` runner with ephemeral execution plus session VM reuse
  - a fake-backed `vz_macos` runner
  - a real trusted-only `seatbelt` runner that stages a run-local workspace and launches through `sandbox-exec`

Current limitations:

- `vz_macos` real `Virtualization.framework` execution is not implemented yet.
- `vz_linux` requires helper/template readiness and reports `execution_mode=real` when the helper-backed boot and guest execution path is available.
- `vz_macos` still requires helper/template readiness plus `*_FAKE_EXEC=1`; otherwise discovery reports `real_execution_not_implemented`.
- Strict allowlist networking is not implemented for `vz_linux`, `vz_macos`, `seatbelt`, or `worktree`.
- `vz_linux` VM creation is fail-closed at both Python admission and helper
  protocol layers: only `network_policy=deny_all` is accepted, and the helper
  records the accepted policy in VM metadata/status details. The helper also
  rejects malformed direct `create_vm` requests before boot, including
  unsupported runtimes, invalid VM ids, non-absolute or NUL-bearing paths,
  symlink leaf paths or user-controlled symlinked parent components, oversized
  metadata, and out-of-range startup timeouts. Root-level macOS compatibility
  prefixes such as `/tmp` and `/var` are allowed and subsequent components are
  still checked. The current Virtualization.framework configuration does not
  attach a network device.
- `vz_linux` passes `SANDBOX_MAX_LOG_BYTES` to helper `exec_guest` as
  `max_output_bytes`, clamped to the helper protocol ceiling of 256 MiB, and
  also uses the effective cap when publishing stdout/stderr frames. Rebuilt
  images with the updated `tldw-agent-guest` enforce the cap inside the guest
  and terminate noisy commands when observed output exceeds it. The helper still
  applies host-side response capping as defense in depth and fallback for older
  images. Guest-side streaming remains follow-up work.
- `vz_linux` helper VM status details include guest-agent readiness metadata
  when available: `guest_version`, `guest_workspace_root`,
  `guest_capabilities_known`, and `guest_capabilities`. These fields are
  diagnostic only; old images that omit capabilities remain accepted and are
  reported as guest-agent compatibility `unknown`. Diagnostics classify concrete
  mismatches, such as a non-`/workspace` guest root or known capabilities missing
  the required `exec` capability, as `mismatch`; same-session VM reuse treats
  that explicit mismatch as unhealthy and provisions a fresh VM.
- `vz_linux` artifact capture is bounded by `SANDBOX_MAX_ARTIFACT_FILE_BYTES`
  and `SANDBOX_MAX_ARTIFACT_TOTAL_BYTES`. Oversized or over-budget artifacts
  are skipped without failing an otherwise successful run, and aggregate skip
  counters are recorded in `resource_usage` and audit metadata without raw
  artifact paths.
- `seatbelt` discovery may be `available=True` while `strict_deny_all_supported=False`; deny-all is a best-effort host policy claim, not a VM-grade guarantee.
- `seatbelt` control files and isolated `HOME`/temp dirs live outside the writable workspace and are removed after each run.
- `seatbelt` real execution still depends on deprecated `sandbox-exec` and may be blocked by an enclosing sandbox even on macOS hosts.
- `vz_linux` supports session VM reuse through persisted VZ session-control
  metadata; `vz_macos` does not. Reuse is generation-aware: the Swift helper
  reports a per-process `helper_instance_id` and `helper_started_at`, Python
  persists those values with the session-control row, and a later run reuses the
  VM only when live helper status, ownership/session metadata, and helper
  generation still agree. Helper unavailable or protocol mismatch fails closed
  and preserves the row; reachable stale VM truth or generation drift clears the
  row before provisioning a fresh VM.
- `vz_linux` admin diagnostics include reconciliation data comparing persisted VZ session-control rows against live helper VM state.
- `vz_linux` admin diagnostics also include a read-only image-store block that correlates persisted run manifests and dry-run GC classifications with reconciliation/helper state.
- `vz_linux` also exposes `GET /api/v1/sandbox/admin/macos-image-store/cleanup-plan` for read-only GC action planning and `POST /api/v1/sandbox/admin/macos-image-store/cleanup` for explicit admin cleanup, which defaults to `dry_run=true`; unfiltered mutating cleanup requires `confirm_all=true`.
- `vz_linux` admin diagnostics now also project an additive
  `startup_warning_summary` field from the app-owned startup warning registry;
  low-level diagnostics collection remains app-agnostic.
- `vz_linux` admin diagnostics include a read-only `observability` block with
  helper stdout/stderr log pointers, per-VM serial log pointers, guest readiness
  details, and helper-provided resource counters when available. Current helper
  resource snapshots are configured VM facts plus uptime, not live CPU/RSS/I/O
  utilization telemetry. Diagnostics report file existence and byte sizes only;
  they do not read log contents.
- `vz_linux` admin diagnostics include a read-only `recovery_summary` block
  derived from reconciliation, image-store, and observability diagnostics. It
  reports recovery posture, issue codes, counts, and existing dry-run-first
  admin endpoint pointers without re-querying helper state or mutating data.
- `vz_linux` repair is explicit and admin-only through `POST /api/v1/sandbox/admin/macos-reconciliation/repair`; diagnostics do not mutate state.
- `vz_linux` repair defaults to dry-run, skips active sessions, can delete stale or unhealthy inactive persisted session-control rows when requested, and can terminate orphan helper VMs only when `terminate_orphaned_vms=true` is explicitly requested, helper metadata proves `owner=tldw` and `runtime=vz_linux`, and the ownership record remains eligibility-complete. Eligibility-complete means `run_id` and `created_at` are present, and `session_id` is also present when `session_mode=true`.
- `vz_linux` orphan VM diagnostics split live unreferenced helper VMs into `owned_orphaned_vm`, `unknown_orphaned_vm`, and `foreign_orphaned_vm`. Only ownership-eligible `owned_orphaned_vm` records can be terminated automatically; unknown, foreign, and legacy generic orphan records are reported but skipped by automated repair.
- Helper unavailable or protocol mismatch conditions fail closed and block mutating repair.
- Startup warning policy is narrower: helper protocol mismatch blocks startup,
  while helper unavailable and reconciliation drift remain warnings only.
- Orphan VM termination is not automatic repair behavior; operators should inspect the dry-run plan before running mutating repair.
- The generic admin startup warning endpoint is `GET /api/v1/admin/startup-warnings`.
  It exposes current-process warning records only; there is no
  cross-process aggregation or persistence in this slice.
- `tools/macos-vz-helper/scripts/vz-helperctl.py` is the preferred operator helper lifecycle command for `check`, `build`, `sign`, `start`, `status`, `restart-drill`, `stop`, `plist`, `launchd`, and `smoke`; it can generate launchd plist scaffolding and run explicit launchd operator actions but does not install or load services automatically.
- helper-backed template validation now distinguishes canonical bundles from
  raw-disk compatibility mode through `boot_mode` and `validation_strength`.
- `SandboxImageStore` persists template manifests under
  `<root>/templates/<runtime>/<template>/manifest.json`, records artifact
  size/SHA-256 metadata plus optional bundle provenance, persists run clone
  planning manifests under `<root>/runs/<run_id>/manifest.json`, and exposes
  dry-run run-directory GC planning with candidate reasons that distinguish
  planning-only manifests, fully materialized inactive runs, and legacy run
  directories without a persisted manifest. Template manifests are OCI-aware
  metadata scaffolding: current canonical bundles remain
  `artifact_format=tldw_bundle`, while optional OCI fields can describe a
  future source image without changing helper boot.
- When `TLDW_SANDBOX_IMAGE_STORE_ROOT` is configured, `vz_linux` can also
  resolve `spec.base_image` as a registered image-store `template_id` instead
  of a raw path, provided the template record has a stored `source_path`.
- `seatbelt` is intentionally conservative and should not be treated as equivalent to a VM boundary.
- Real host `vz_linux` smoke coverage should normally be run through
  `tools/macos-vz-helper/scripts/vz-helperctl.py smoke`; the lower-level
  fallback remains `tools/vz-linux-image/scripts/run-host-e2e-smoke.sh`. The
  underlying pytest module remains opt-in through
  `tldw_Server_API/tests/sandbox/test_vz_linux_real_host_e2e.py` and requires
  `TLDW_SANDBOX_VZ_LINUX_E2E=1`,
  `TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE=<value>`,
  `TLDW_SANDBOX_IMAGE_STORE_ROOT=<path>` when that value is a registered
  template id,
  `TLDW_SANDBOX_MACOS_HELPER_SOCKET=<socket>`, `SANDBOX_ENABLE_EXECUTION=1`,
  and `SANDBOX_BACKGROUND_EXECUTION=0`.
- Real helper-daemon smoke coverage is opt-in through `tldw_Server_API/tests/sandbox/test_macos_virtualization_helper_daemon_host_gated.py` and requires `TLDW_SANDBOX_MACOS_HELPER_DAEMON_SMOKE=1`.
- Manual host failure drills are available through
  `tools/vz-linux-image/scripts/run-host-e2e-smoke.sh --include-failure-drills`
  or the host-gated workflow's `include_failure_drills` dispatch input. These
  drills are disabled by default and currently verify that a drill-owned stale
  session VM is replaced before the next same-session command completes.
- Manual helper lifecycle restart checks can be run through
  `tools/macos-vz-helper/scripts/vz-helperctl.py restart-drill` after the helper
  has been started through the managed wrapper. This is a local operator drill,
  not launchd automation or host reboot validation.
- Manual LaunchAgent lifecycle checks can be run through
  `tools/macos-vz-helper/scripts/vz-helperctl.py launchd ...`. The command
  supports explicit `status`, `bootstrap`, `kickstart`, and `bootout` actions,
  expects dry-run inspection before mutation, and only writes plist/runtime
  scaffolding when `--write-plist` and `--create-dirs` are passed.
- The host-gated CI acceptance policy for real `vz_linux` smoke lives in
  `Docs/Sandbox/vz-linux-host-gated-ci-acceptance-policy.md`. It defines
  manual/nightly gates, expected skips, artifact upload expectations, branch
  allowlisting, and blocking regression criteria for prepared Apple silicon
  runners.

## Operations And Development

- Main API surface: `tldw_Server_API/app/api/v1/endpoints/sandbox.py`
- Main schemas: `tldw_Server_API/app/api/v1/schemas/sandbox_schemas.py`
- ACP integration: `tldw_Server_API/app/core/Agent_Client_Protocol/sandbox_runner_client.py`
- Recommended validation endpoints:
  - `/api/v1/sandbox/health`
  - `/api/v1/sandbox/runtimes`
  - `/api/v1/admin/startup-warnings`
  - `/api/v1/sandbox/admin/runtime-diagnostics`
  - `/api/v1/sandbox/admin/operator-status`
  - `/api/v1/sandbox/admin/macos-diagnostics`
  - `/api/v1/sandbox/admin/macos-image-store/cleanup-plan`
  - `POST /api/v1/sandbox/admin/macos-image-store/cleanup`
  - `POST /api/v1/sandbox/admin/macos-reconciliation/repair`
  - `/api/v1/sandbox/runs`

`/api/v1/sandbox/runtimes` is the summarized discovery surface used by clients and ACP.
Each runtime entry includes `available` for current host truth and
`implementation_state` for roadmap maturity (`supported`, `unsupported`,
`scaffold`, `host_gated`, or `not_applicable`), so clients do not infer security
or maturity guarantees from availability alone.
Runtime entries also preserve raw preflight `reasons` for operator diagnostics
and expose additive `normalized_reasons` for stable client grouping across
runtime-specific failures.
`/api/v1/sandbox/admin/runtime-diagnostics` is an admin-only read-only operator
summary derived from the same discovery data. It groups every runtime by
readiness posture, preserves raw and normalized reason codes, exposes
host-local isolation warnings, and identifies runtimes with explicit repair
support. When the app startup-warning registry is available, it also includes
the same compact `startup_warning_summary` used by macOS diagnostics. Today
repair support remains scoped to `vz_linux`; this summary does
not add generic repair or reconciliation behavior for Docker, Firecracker, Lima,
`seatbelt`, `worktree`, or `vz_macos`.
`/api/v1/sandbox/admin/operator-status` is an admin-only read-only consolidated
operator projection over those existing sources of truth. Its top-level payload
includes `source`, `overall_status`, `overall_severity`, `summary`, `sections`,
`recommended_actions`, and `notes`; common sections include
`runtime_readiness`, `macos_vz`, `image_store`, `reconciliation`, `evidence`,
`security_boundaries`, and `startup_warnings`. It does not start or stop helpers,
run repair, run image-store cleanup, launch real VMs, install launchd services,
or create image/evidence directories. Treat it as dashboard triage, then drill
down through `/api/v1/sandbox/admin/runtime-diagnostics`,
`/api/v1/sandbox/admin/macos-diagnostics`,
`/api/v1/sandbox/admin/macos-image-store/cleanup-plan`, and dry-run-first repair
or cleanup endpoints.
Run status responses preserve raw `phase`, `message`, and `exit_code` while
adding additive `status_reason_code` for stable client grouping of queued,
completed, timeout, cancellation, policy, runtime-unavailable, nonzero-exit, and
limit-applied outcomes.
`/api/v1/sandbox/admin/macos-diagnostics` is an admin-only diagnostics surface for
operator troubleshooting and exposes helper/template readiness details that are not
included in the public discovery payload, plus reconciliation data for persisted
`vz_linux` session-control rows versus live helper VM state, and image-store
correlation for persisted run manifests and dry-run GC candidates. It is
read-only and now includes helper/serial log observability plus a compact
`startup_warning_summary` field projected from the current-process startup
warning registry. The response also includes `recovery_summary`, a read-only
operator projection over the already-collected reconciliation/image-store/
observability blocks that classifies recovery posture as healthy, action
recommended, or unavailable.
`/api/v1/admin/startup-warnings` is the generic admin-only companion surface for
the same startup records and returns full current-process warning items plus
grouped counts.
`POST /api/v1/sandbox/admin/macos-reconciliation/repair` is the separate
admin-only repair surface. Repair defaults to dry-run. It reads persisted
controls and counts of queued, starting, and running work in a single snapshot.
Before deleting a stale or unhealthy control, the store checks that the session
is still idle and the control still identifies the same VM.
Repair can terminate orphan helper VMs only when
`terminate_orphaned_vms=true` is explicitly requested and the reconciliation item
is ownership-eligible. Ownership-eligible means helper metadata proves
`owner=tldw`, `runtime=vz_linux`, a non-empty `run_id`, a non-empty
`created_at`, and a non-empty `session_id` when `session_mode=true`.

### Queued runs after restart

The request process holds the executable run spec. SQLite and PostgreSQL save
the queued status and its queue entry in one transaction. The entry stores
only the run ID, owner, priority, enqueue timestamp and ordering metadata.
Recovery never replays commands or persists the run environment.

After `SANDBOX_QUEUE_TTL_SEC` (default 120 seconds, minimum 1), the next
expiry check marks an abandoned queued run `failed` with reason
`queue_ttl_expired` and releases its slot in the same transaction. Checks
run on orchestrator startup, before submissions (including idempotent
retries) and worker claims, on queued status polls and during background
maintenance when enabled. A live claim defers expiry until its lease lapses.
Starting and running work is unaffected. To retry a failed run, submit a new
request with a new idempotency key.

The internal dequeue helper orders entries by descending priority and FIFO
within a priority. SQLite breaks timestamp ties by row ID. PostgreSQL adds
`run_queue.enqueue_order` on upgrade and retains existing entries. The original
insertion order of older tied timestamps cannot be reconstructed. Dequeue
leases a queued run for 30 seconds, so worker loss leaves it available after
lease expiry. Metadata-only entries with no corresponding run status retain
their legacy pop behavior.

### Artifact publication and quota repair

Workers sharing a Sandbox store must see the same artifact root. Set
`SANDBOX_SHARED_ARTIFACTS_DIR` to a volume that supports native file locks and
atomic renames. Keep the owner lock files at the root in place. Writers, TTL
cleanup, session teardown and quota repair serialize per owner. Update all
workers together so every writer observes the same lock.

Publication stages one file at a time in `<owner>/runs/.artifact-pending`,
outside the downloadable tree. A replacement reserves the size difference
under the per-run and per-user limits, then renames the staged file into place.
A retry after a failed run completion can replace the same file without paying
for it twice. Lowering a quota still permits equal-size or smaller replacements.
Downloads read disk and the listing cache keeps only sizes.

An interrupted worker can leave a reservation and an unpublished file. The
same slot marks unfinished cleanup until the file removal and quota debit
both succeed. The next write, cleanup or reconciliation measures the owner's
published files before clearing an abandoned stage or cleanup marker.
Reconciliation skips incomplete scans and unavailable roots, retaining the
prior charge until a complete scan succeeds.
A confirmed empty owner on an available volume can be repaired to zero.

Selected configuration knobs:

- Queue and idempotency:
  - `SANDBOX_QUEUE_MAX_LENGTH`
  - `SANDBOX_QUEUE_TTL_SEC`
  - `SANDBOX_IDEMPOTENCY_TTL_SEC`
- Output and artifacts:
  - `SANDBOX_MAX_LOG_BYTES`
  - `SANDBOX_MAX_ARTIFACT_FILE_BYTES`
  - `SANDBOX_MAX_ARTIFACT_TOTAL_BYTES`
  - `SANDBOX_MAX_ARTIFACT_BYTES_PER_RUN_MB`
  - `SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB`
- macOS scaffolding:
  - `TLDW_SANDBOX_MACOS_HELPER_SOCKET`
  - `TLDW_SANDBOX_MACOS_HELPER_LOG_DIR`
  - `TLDW_SANDBOX_MACOS_HELPER_READY`
  - `TLDW_SANDBOX_MACOS_HELPER_PATH`
  - `TLDW_SANDBOX_IMAGE_STORE_ROOT`
  - `TLDW_SANDBOX_VZ_LINUX_AVAILABLE`
  - `TLDW_SANDBOX_VZ_LINUX_TEMPLATE_READY`
  - `TLDW_SANDBOX_VZ_LINUX_TEMPLATE_SOURCE`
  - `TLDW_SANDBOX_VZ_MACOS_AVAILABLE`
  - `TLDW_SANDBOX_VZ_MACOS_FAKE_EXEC`
  - `TLDW_SANDBOX_VZ_MACOS_TEMPLATE_READY`
  - `TLDW_SANDBOX_VZ_MACOS_TEMPLATE_SOURCE`
  - `TLDW_SANDBOX_SEATBELT_AVAILABLE`
  - `TLDW_SANDBOX_SEATBELT_FAKE_EXEC`
  - `TLDW_SANDBOX_SEATBELT_STANDARD_ENABLED`
