# UserProfiles Standalone Owner Reconciliation

Owner: TASK-13001.5, WP5 Task17 qualification blocker I5.
The requester approved this focused design in chat on November 7, 2026:
an outer Services-owned context owns cold AuthNZ/provider startup and
live-loop cleanup; polling workers borrow verified services; pre-existing
app resources remain untouched, with success/failure/cancellation and
borrowed-owner tests. The existing Stage2 spec and public contracts still bind.

## Evidence And Intent

The actual Chatbooks worker starts a periodic provider task through the old
standalone profile initializer and full AuthNZ startup. Its body returns while
that task is pending; the fixture later tries to drain it after its owner loop
stops. Exact pre-Task17 BASE and removal snapshots reproduce this with the
same path collection and only the actual worker case selected. The matched
creation/cancellation trace establishes this ownership boundary, not a BYOK
cause or a Task17 removal regression. Passing isolated files is insufficient.

## Approved Approach

Use a focused Services-owned async lifetime at both real standalone process
entrypoints. Polling functions themselves read and validate the capability on
the canonical container pool; they do not bootstrap AuthNZ, provision schema,
or take cleanup authority over borrowed services.

The outer lifetime records actual creation/ownership, not merely absence of a
profile root. Cold startup publishes one verified pool-bound capability only
after owner schema/seed readiness. Before its event loop stops, the lifetime
quiesces its worker, boundedly drains only its owned provider work, revokes its
owned profile capability and closes only its owned pools. Apply the same rule
to startup failure, body failure and cancellation. Retain cleanup authority
for partially started resources and protect a replacement container/pool/task
from an older owner's cleanup. Cancellation remains cancellation; timeout or
failed drain must not silently clear tracking or claim successful shutdown.

An existing initialized app owner is borrowed without startup, invalidation,
provider shutdown or pool close. Existing but unready/ambiguous resources fail
closed rather than being adopted or replaced by a worker. Keep ASGI's existing
shutdown phases and canonical Provider_Credentials module identity.

## Alternatives And Bounds

A test-only preinitialized fixture can prove borrowing but leaves the real
cold standalone process unqualified. Unconditional cleanup in each polling
worker can stop shared app services. Both are insufficient substitutes for the
approved explicit outer owner and its matching cleanup.

No public route/body/header/audit, database schema, credential policy, Jobs vs
Scheduler choice, dependency, workflow, setting, timeout or fixture-drain
relaxation. No general background-service manager, sixth AppServices owner,
module-global profile cache, connection bridge or request-time DDL. Keep the
five canonical AppServices slots and the profile capability on its owning pool.
Existing zero-argument getters and legacy provider start/shutdown callers keep
their contracts; narrowly scoped internal handles may convey actual ownership.

## ADR Assessment

ADR required: no additional record for this bounded defect reconciliation.
Apply `Docs/ADR/021-services-lifecycle-startup-and-shutdown.md`'s focused
Services helpers, explicit handles, bounded cleanup and canonical container
rules, with Proposed ADR-107's verified profile capability. This does not turn
ADR021 into a general external-worker policy. Accepted ADR064/085 and Proposed
ADR-107/108 retain their status and rationale; no acceptance or supersession.

## Acceptance

Prove canonical container/post-seed pool/root identity, no lazy worker startup,
both actual standalone entrypoints, real periodic task drainage on a live loop,
startup/body failure and cancellation, borrowed owner survival, and stale-owner
cleanup after replacement. Preserve provider timeout/foreign-loop/fail-closed
controls and exact profile/lock/audit behavior. The historical actual-worker
collection discriminator and complete original affected selection must pass.
Then independent review must close I5; Task18's broader privacy/backend/
OpenAPI/security gates and all publication/merge gates remain separate.
