# ADR Inventory Reconciliation - 2026-09-25

**Related task:** TASK-13356
**Baseline:** `origin/dev` at `a2f5e1b816` (2026-09-25)
**Scope:** Recheck the unresolved June inventory rows and proposed ADRs. The 2026-06-03 inventory's search counts and task numbers are historical, not a current repo-wide census.

**Task references:** The [task-reference reconciliation](2026-09-25-adr-task-reference-reconciliation.md) records ten Git-verified historical renames and preserves unresolved reference evidence.

## Current Dispositions

| Item | Evidence reviewed | Disposition and next action |
| --- | --- | --- |
| INV-009 / INV-012, Evaluations persistence | `EvaluationsDatabase` uses SQLite TEXT or PostgreSQL JSONB for structured fields and converts primary CRUD values. Unified reads can return raw backend values. | [ADR-120](../120-backend-aware-evaluations-persistence.md) records the current persistence boundary under TASK-15914. The older SQLite-only claims remain historical. |
| INV-014, Evaluations run ownership | The core run service starts a local task tracked by the runner. The recipe API enqueues a Jobs entry, and the recipe worker updates the Evaluations run and report. | [ADR-135](../135-evaluations-execution-ownership.md) records the split under TASK-16027. The embedded async decision describes the historical core path. |
| INV-022, TTS/STT preset storage | `Docs/Design/Audio_Presets_Ownership_2026_05.md` records the accepted per-user Audio API/Media DB decision; TASK-12356 and TASK-12363 are Done. `audio/audio_presets.py`, the audio router, and Media DB `audio_presets` storage exist. | The June "needs owner review" disposition is stale. TASK-13357 backfilled the implemented ownership boundary as ADR-047. ADR-011's older follow-up remains historical text. |
| INV-029, `SecretManager` adoption | Application references to `Security.secret_manager` still appear only in that helper; the ACP `TriggerSecretManager` is a separate implementation. | Keep repository-wide `SecretManager` adoption inventory-only. Define an implementation slice with explicit migrations or exemptions before claiming centralized lookup. ADR-027 and ADR-028 already cover the separate crypto and restricted-pickle rules. |
| ADR-029, static PyPI WebUI bundle | ADR status is Proposed; TASK-15075 completed planning only. `tldw_Server_API/app/main.py` has no `/ui` static mount. | Leave Proposed. Recheck release implementation and package artifact gates before an acceptance decision. |
| ADR-040, moodboard/Studio Sync | The ADR file says Accepted; TASK-13007 records requester approval of the written design and remains In Progress for implementation. | Correct the ADR index to Accepted. Design acceptance does not imply implementation completion. |
| ADR-043, managed llama.cpp snapshots | The ADR file says Accepted and is present in `Docs/ADR/`, but absent from the index. | Add its index entry in numeric order. |

## Next Review

INV-022 is covered by ADR-047, and INV-014 by ADR-135. `SecretManager` adoption needs its own implementation work before promotion. ADR-029 remains Proposed pending release implementation evidence.
