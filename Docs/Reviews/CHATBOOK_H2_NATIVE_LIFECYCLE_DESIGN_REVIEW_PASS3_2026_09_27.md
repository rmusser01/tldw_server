# H2 native asset lifecycle: requested additional design review

Date: 2026-09-27
Task: TASK-13261.12
Current source baseline: server dev `f4bcc9bd70b12e2aae71d1633bff0053946d0314`.
The clean local design branch was rebased onto this dev before review.
The requester approved the written spec, then requested this additional review.

Artifacts: [revised specification](../Design/2026-09-27-native-fork-storage-asset-lifecycle-design.md),
[ADR-051 (now ADR-056)](../ADR/056-native-chat-asset-byte-and-quota-lifecycle.md).
The [earlier two-pass record](CHATBOOK_H2_NATIVE_LIFECYCLE_DESIGN_REVIEW_2026_09_27.md)
remains historical evidence of the previous findings and their resolution.

## Scope and method

Two independent read-only reviewers audited physical/quota/topology and
representation/erasure/Jobs/migration seams. The coordinator checked actual source
contracts and the final document delta. No application edits or runtime tests were
performed. This is design qualification; L1–L9 runtime evidence remains pending.

## Confirmed findings and corrections

| ID | Severity | Failure scenario | Correction in the spec | Evidence gate |
| --- | --- | --- | --- | --- |
| R4 | P1 | A worker sharing PostgreSQL but using a different or missing local root reports absence while another host retains the file | Persist verified physical authority/root generation; one authoritative host per qualified local root initially; authority-bound routing plus handler checks; missing/wrong root blocks cleanup | L3 |
| R5 | P2 | Fixed logical-byte reservation permits unbounded staging/assembly before final-size verification | Immutable bounded transfer layout, pre-write chunk/index/offset/cumulative checks, bounded reads and assembly ceiling, idempotent chunk retries | L3/L5 |
| R6 | P2 | Older API/import/generation workers republish data after a new instance completes erasure | Coordinated writer drain/upgrade before handler enablement; old epoch-less queued work fenced; rollback cannot ignore active native/erasure records | L9 |
| R7 | P1 | Crash after owner closure but before graph purge strands admission when no candidate cleanup work exists | Versioned AuthNZ execution receipt before executing; durable epoch phases and phase Jobs/discovery for zero-candidate, accepted-unbound and completion-awaiting-ack states; existing execute resumes durable state | L7/L8 |
| R8 | P2 | Graph and sync-log cleanup leaves chat excerpts and late outputs in independent macro run/branch records | Redact owned chat-derived execution copies independent of graph presence; persist original admission epoch at run capture and fence late/resumed output; preserve unrelated authored templates | L7 |
| R9 | P2 | Atomic storage has no valid backing for embedded DB images or unavailable markers and could cast opaque source revisions into integers | Exclusive file/embedded/unavailable backing with truthful null/no-byte cases; child-local counters allocated separately from reviewed opaque source revisions; complete typed manifest/remapping | L1/L4 |

Source evidence under `tldw_Server_API/app/`:

- R4: `core/DB_Management/chacha/native_fork_schema.py:51` lacks physical authority;
  `core/Jobs/worker_sdk.py:816` selects by domain/queue/owner/type;
  `core/Sync/v2/blob_store.py:39` automatically initializes its local root.
- R5: `core/Sync/v2/blob_store.py:43` lacks transfer bounds and `:99` assembles
  through EOF; bounds instead live in `core/Sync/v2/service.py:6363`.
- R6: `core/DB_Management/chacha/conversation_store.py:411` is an existing writer
  without the future admission protocol.
- R7: `services/admin_data_subject_requests_service.py:609` publishes executing
  before inline handlers at `:624`; `api/v1/endpoints/admin/admin_data_ops.py:794`
  rejects executing request retries.
- R8: `core/DB_Management/ChaChaNotes_DB.py:6058` has independent macro run rows;
  `core/Chat_Macros/context_snapshot.py:69` captures excerpts;
  `core/Chat_Macros/repository.py:260` persists context and `:463` stores output;
  `api/v1/endpoints/chat_macros.py:365` exposes saved runs.
- R9: `api/v1/schemas/native_fork_schemas.py:52` permits null unavailable hash;
  `core/DB_Management/chacha/native_fork_schema.py:83` requires claim hash and
  `:102` requires claim backing; `core/DB_Management/chacha/message_store.py:236` produces opaque
  source revisions rather than child counters.

## Hardening improvements

- Hold the candidate guard through verification and reserved-to-prepared transition;
  byte writers reject prepared/adopted state. Retain guard files to avoid inode races.
- Keep allocation/released-key authority independent of removable quota configuration
  and retired pools; configuration recreation includes active native charges.
- Mixed-category DSR recovery keeps acknowledged results; uncertain old outcomes become
  visible blockers instead of repeating erasure on newly admitted data.
- Legacy executing DSRs are not guessed to be safe new-protocol unbound requests.
- Migration preflight preserves incompatible rows and qualified repair access; new
  migration/RLS catalogs do not alter historical five-table schema recognition.
- Later generic inline-image/message edits must maintain owned backing and manifest
  fences atomically, or reject until qualified.

## Rereview and verification

Erasure/representation reviewer: no remaining confirmed P1/P2 findings after repairs.
Physical/quota/rollout reviewer: no unresolved P1/P2 design findings after repairs.
The remaining minor ADR wording was corrected to retain released-key tombstones
permanently after settlement. Both review scopes are clean.

Documentation checks and final commit are recorded in TASK-13261.12. Runtime
qualification, compilation and Bandit are not applicable to this Markdown-only review;
they remain required for implementation. No public capability is enabled by the review.
