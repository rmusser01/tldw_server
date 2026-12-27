---
id: TASK-13164
title: Fence Personal Context privacy cleanup and global purge
status: In Progress
assignee:
- '@codex'
created_date: 2026-09-03 13:40
labels:
- personal-context
- sync
- privacy
- deletion
dependencies:
- TASK-13162
references:
- backlog/decisions/002-personal-context-profile-authority-sync-and-encryption.md
- Docs/superpowers/specs/2026-09-02-personal-context-ongoing-sync-design.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make restrictive Personal Context mutations immediately authoritative at every server read boundary while tracking replayable cleanup acknowledgments, and implement delete-everywhere generation fencing so old ingress or authority history cannot resurrect purged content.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every restrictive canonical mutation atomically records a version-bound content-free cleanup requirement before the new head is externally readable.
- [ ] #2 Derived context, search, summary, cache, tool, and index paths consult the restrictive head immediately and report cleanup complete only after server acknowledgment.
- [ ] #3 Global purge advances generation, destroys canonical and derived-readable content, terminalizes older source batches, and creates one deterministic new-generation barrier under canonical mutation serialization.
- [ ] #4 Older uncommitted ingress becomes stale_generation, older authority cannot stage behind the barrier, and Sync history is crypto-shredded to a minimal content-free acknowledgment ledger.
- [ ] #5 Server-initiated and client-initiated purge requests are signed, durable, idempotent, remain usable after ongoing-sync capability or continuity loss, and cannot recreate the old profile before acknowledgment.
- [ ] #6 Cleanup-interruption, cache invalidation, every purge interleaving, restart, stale-device, retention, and plaintext-canary tests pass.
- [ ] #7 ADR required: no new ADR; backlog/decisions/002-personal-context-profile-authority-sync-and-encryption.md governs privacy cleanup and purge fencing.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Current-dev integration candidate at 5fa4312345. Plan: verify explicit confirmed server deletion originates one content-free canonical publication; reconcile the exact authenticated Sync delivery and ACK against this base; qualify both peers. Preserve the direct-only erase capability from TASK-13169 while the signed-device authorization decision is open. ADR required: no for the confirmed-delete publication slice under the accepted Personal Context authority ADR and 2026-09-02 spec. A signed erase policy change would require a separate decision.
Owner authorized signed linked-device purge on 2026-12-04; ADR required: Docs/ADR/343-signed-personal-context-purge-authority.md. Keep the original confirmed endpoint and its direct cleanup unchanged. Exact signed requests commit a separate journal; Sync history cleanup must require exact applied control and all eligible linked-device ACKs.
Server #4391 review follow-up plan: add failing two-store regressions; reconcile only the exact pending fence during bootstrap and control delivery; qualify every retained replica under the existing canonical authorization lock; allow owner retries of the exact durable proof after revocation; serialize signed ACK identity with the first write. ADR required: no new ADR; ADR-343 already governs eligibility, exact retries and signed ACK retention. Keep direct deletion and ordinary ongoing v0 unchanged.
Server #4391 follow-up: bootstrap repairs only the journaled pending Sync fence and refuses new link custody while it is pending. Refuse fresh signed erasure unless every required active replica advertises personal_context_signed_purge_ack_version=1 and matches its reviewed key. Owner replay of the exact committed proof survives final device revocation, and concurrent signed ACK changes cannot supersede the first accepted identity. Focused purge and HTTP/store regressions passed; touched production Bandit found no issues. ADR-343 applies; two-repo live HTTP verification and all remote writes remain with the parent.
Rebased onto current dev; renumbered ADR-121 to Docs/ADR/343-signed-personal-context-purge-authority.md to resolve collision with 121-workspace-tool-profile-admission.md; added bootstrap_personal_context crash-recovery release of completed signed purge fences and HTTP 503 retryable/sanitized error mapping in purge_personal_context_everywhere.
Review follow-up 2026-12-25: revoking the last device that owes a signed purge ACK now finishes the cleanup, and the typed confirmed purge resumes an interrupted one. An active relay lease and a busy Sync database return retryable 503 codes; stale generations and mismatched ACKs return 409, a mixed ACK 400. The purge receipt no longer has a foreign key to its barrier publication, which the relay retires after a later purge. ADR required: no new ADR; ADR-343 records the revocation and offline-device behavior. The Chatbook half (tldw_chatbook#4004) is still open, so this task stays In Progress.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
