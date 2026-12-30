---
id: TASK-17871
title: Scope conversation_clusters by client_id with PostgreSQL RLS and atomic reconciliation
  (#5189)
status: Done
labels:
- backend
- security
- chat
- rls
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive review of PR #5189 found Critical cross-tenant cluster metadata corruption under PostgreSQL RLS (conversation_clusters lacks client_id/RLS so Tenant A clustering zeroes every other tenant's clusters and clobbers shared cluster IDs), plus Important findings: concurrent topic_label overwrite in assign_cluster_to_conversations, non-atomic 4-step reconciliation + PG connection bypass + centroid/title wipe in upsert_conversation_cluster, and scope_type mismatch in clear_empty_cluster_sizes. ADR required: no (enforces existing multi-tenant RLS and transaction ownership contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Migrate conversation_clusters to composite PK (client_id, cluster_id) on SQLite and PostgreSQL with FORCE ROW LEVEL SECURITY policy in pg_rls_policies.py
- [x] #2 Scope global_cluster_sizes, clear_empty_cluster_sizes (with scope_type='global' and NOT EXISTS), get_conversation_cluster, and upsert_conversation_cluster by client_id
- [x] #3 Run cluster assignment, size reconciliation, empty clearing, and metadata upsert atomically on one transaction connection while preserving custom title/centroid and guarding concurrent topic_label/version changes
- [x] #4 Add regression tests including SQLite multi-client isolation, concurrent topic_label preservation, custom title/centroid preservation, workspace scope_type isolation, and PostgreSQL RLS isolation
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #6012 review fixes: updated schema version pins (111/105) in test_pr3071_catalog_reconciliation.py, removed f-string in pg_rls_policies.py (clears Bandit B608) and scoped to current_schema(), converted PG v110->v111 conversation_clusters migration to in-place ALTER/PK-swap preserving OID & role GRANTs with single-tenant title/centroid backfill and pg_has_role ownership check, enforced unconditional client_id filter in assign_cluster_to_conversations, and moved _UNSET_TOPIC_LABEL below imports.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5189 Critical cross-tenant conversation_clusters metadata corruption under PG RLS and Important reconciliation bugs: migrated conversation_clusters to composite PK (client_id, cluster_id) in SQLite v104->v105 and PostgreSQL v110->v111 with FORCE ROW LEVEL SECURITY tenant policy in pg_rls_policies.py; scoped global_cluster_sizes, clear_empty_cluster_sizes (with scope_type='global' and NOT EXISTS), get_conversation_cluster, and upsert_conversation_cluster by client_id; executed assignment, size counting, retirement, and metadata upsert atomically inside one db.transaction() while preserving custom title/centroid and guarding concurrent topic_label/cluster_id edits. Verified with 44 passed (test_chacha_structure_pins.py, test_conversation_enrichment_conflicts.py, test_chat_conversation_enrichment.py) + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
