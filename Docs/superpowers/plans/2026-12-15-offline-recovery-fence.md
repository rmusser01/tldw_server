# TASK-13246: Offline recovery fence

ADR required: yes. [ADR-121](../../ADR/121-workspace-tool-profile-admission.md) requires fresh authority after replacement. Implement the local participant portion of the [recovery requirements](../../Design/2026-12-10-conversation-tool-preference-reader.md#production-recovery-requirements), not a protected restore path or deployment approval.

1. Test interruption, stale controllers, exclusion with surviving processes, cold verification and exact roster release in Services/test_recovery_fence.py. Implement a POSIX control directory outside restored data in app/core/recovery_fence.py. Serialize controller changes and require a durable, unique generation and evidence for each step.
2. Test and wire the API lifespan, HTTP/WebSocket gate and Jobs manager. Require fresh process identity, including after fork. Deny new work during drain; existing leases may finish. Exercise the production guard with disposable resources only.
3. Verify failure cases and default compatibility, run static checks and independent Superpowers review. Document trusted inputs, unsupported topologies and remaining operator evidence. Never register preference schema, mount preview, write bindings or dispatch tools.

## Operational contract

**Do not deploy this as the sole recovery barrier.** The implementation covers cooperating API and JobManager processes sharing one trusted local POSIX filesystem. No deployment is configured by this change. The operator still owns the recovery inventory, authoritative evidence and infrastructure exclusion. The interlock grants no permission to recover protected preference state.

### Preconditions

- Provision a stable, private, non-restored parent directory on a host with working directory and file `flock`, atomic rename and directory fsync. No network mounts, path swaps, writable ancestors, remapped mounts or snapshots of the control directory. Do not clone, roll back, replace or reset the directory. Its owner alone controls transitions; run trusted workers under a separate account in the shared group. Ensure group inheritance for newly published files and directory traversal. Workers can write slot files, so this is not isolation from a hostile worker.
- Set `TLDW_RECOVERY_DIR` to the same absolute control directory in every participating process **before startup**, including the operator. Omission retains existing behavior for ordinary deployments. Partial rollout, missing environment on a replacement process and old images are not protected. Freeze configuration, stop automatic replacements and prevent bypass independently at the service manager, storage and network layers.
- Use a fixed inventory of processes, not threads. An API process hosting embedded Jobs uses one slot. No prefork database initialization, live reload, shared worker identities or autoscaling. Python fork hooks drop inherited lock descriptors; non-Python clients and raw forks are not participants. Require ASGI lifespan. Do not depend on public health paths to supervise cold verification: external traffic, including health, is refused while fenced.
- Stop admission upstream before requesting drain. Ordinary calls to the controller use nonblocking locks; contention is refusal. An error is never evidence that a transition happened or that it did not. Re-read state and verify reality before acting. Keep a durable external record of each operator, operation, target, generation, revision, evidence and decision; the local state file is not an audit log.

### Operator interface

Use `Controller(Path(...))` from `tldw_Server_API.app.core.recovery_fence` in a trusted local operator process. There is no HTTP override. `initialize(slots)` creates a new closed directory once, after external exclusion of existing installations. `state()` returns the current generation, revision, phase, roster, slot count and evidence references. For each transition call `advance(observed_revision, phase, evidence)` using the exact reviewed revision. Evidence is the lowercase SHA-256 of a separate operator-verified record; the module checks format, not the truth or signature of that record. Never automatically advance on a successful return, timeout or lock release.

| Phase | Required independent check and local enforcement |
| --- | --- |
| draining | Block new ingress and scheduling upstream. Advance to draining to abort or close a released generation. Existing synchronous admissions hold a shared lock through their operation. New Jobs admissions and claims stop; already leased work can renew and finish. Reconcile incomplete work and outgoing effects. Stop and join all consumers. |
| excluded | Enforce storage and credential exclusion, seal post-exclusion history and check the full roster. Every local lifetime slot must be free. A new generation invalidates old participants. |
| replacement window | For an already approved, ordinary restore only, enter `with controller.replacement(observed_revision):` in the synchronous operator thread. This consumes the revision and holds exclusive control. The shared SQLite and PostgreSQL helpers still enforce their own refusal and target checks. Inspect their result: an error string is not success. Every exit leaves admission closed, including interruption. Check for surviving external subprocesses before takeover. |
| replaced, then reconciled | Re-read the revision after mutation. Verify artifact and target identity independently, then reconcile authoritative history, stale grants, Jobs UUIDs, attempts, external queues and effect outcomes. These transitions record operator attestations, not automatic data repairs. |
| cold | Start the isolated roster. Only this phase allows new process enrollment. Each participant holds a slot until exit and generates a random identity. Match the logged process identities against independent supervisor evidence; slot occupancy alone is not readiness. |
| verified | Require successful lifespan, fresh registry and owner-store evidence, role and capacity checks, and post-startup reconciliation. Supply `roster=[...]` to `advance` with the exact verified incarnation IDs. All slots must be occupied and match. |
| released | Require an explicit owner decision for the same roster and revision. Recheck slot locks and identities at release, then on admission. Loss of a peer closes new traffic and claims. Drain and repeat the offline cycle for any replacement. |

### Limits

- The recovery check covers ASGI lifespan, HTTP entry, WebSocket connect and inbound messages through DrainGateMiddleware. It does not preempt running handlers, revoke external effects, stop import-time work or terminate idle connections. Jobs gating covers JobManager initialization, its connection helper and the guarded admission, claim, retry, continuation and rescheduling paths, not arbitrary driver calls or direct SQL. No active traffic is permitted during cold verification.
- The control directory cannot fence independently launched processes, infrastructure automation, raw file copies, volume swaps, legacy tools or Compose rollback. Disable those paths externally. A local checksum is not authentication or anti-rollback. Never infer that an excluded roster, valid digest or acknowledged phase proves external exclusion. Lost state, host loss, conflicting evidence, failed takeover or uncertainty about outstanding work requires continued external isolation and owner review.
- No live deployment, cross-host recovery, protected restore, external approval authority or production readmission is certified. A separate recovery decision and topology-specific proof remain necessary. Schema registration, preview routing, binding writes and live dispatch stay off.

## Verification record

All three local implementation steps above completed. The external release prerequisites remain open.

- With project conftests disabled, addopts cleared and telemetry disabled, the recovery fixture (excluding PostgreSQL), SQLite restore and offline handoff suites, WorkerSDK, prepared WorkerSDK, SQLite prepared disposition, backup-name validation and drain allowlist cases passed: 304 passed, one deselected, three warnings.
- The official PostgreSQL fixture plugin with PostgreSQL required and automatic Docker startup disabled ran the ten managed PostgreSQL archive/target cases and the deselected active Jobs lease test: 11 passed, one warning. The local PostgreSQL 18 fixture was disposable. This is not a serving-role test.
- Superpowers reviewed the Jobs and ingress paths, restore exclusion and fork behavior. Regressions exercise lost peers, interrupted replacement, retained descriptors, a claim racing drain, active lease renewal and terminal completion, queued work, secondary admissions, new and established sockets, malformed state, and lost configuration. No full fleet, live user data or production worker was involved.

### Pre-publication review on dev e530bc6b3ab

A retryable failure is not necessarily a requeue. The initial guard refused terminal failure for an exhausted lease during drain on both SQLite and PostgreSQL. The corrected failure lifecycle checks the actual transition inside the transaction. A requeue requires admission through commit; refusal rolls back the update without changing the lease or retry count. Exhausted failure and quarantine can complete. The two backend regressions passed after correction and Superpowers confirmed the fix.

The focused run of both active-lease cases plus ten PostgreSQL restore cases passed all 12. Counts overlap the broader selection. Ruff and compilation passed on seven Python paths. The new module passed focused mypy; failure_lifecycle.py retains the same no-any-return on cur.rowcount as the base. Raw Bandit reported 59 findings (51 test assertions, five test subprocess calls, one test subprocess import and two existing production lines) and no scanner errors.
