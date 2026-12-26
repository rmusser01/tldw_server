# Claim Ledger · Durable owner reviews and rechecks

**Phase 2A · Accepted storage design · 2026-12-17 · TASK-17812**

**ADR check.** ADR required: yes. ADR path: [Docs/ADR/359-workspace-claim-review-authority.md](../ADR/359-workspace-claim-review-authority.md). Deciding which records can establish owner approval creates a durable persistence and access rule. The owner accepted ADR-359 for TASK-17813. No additional ADR is required for implementing this rule.

**Recommendation.** Keep private verification runs and review history beside the native Studio card in ChaCha. Recheck the saved version on the server before enabling decisions. Preserve the existing [read-only ledger](../Guides/Research_Workspace_Claim_Ledger.md) when there is no trusted run. TASK-17813 implements the storage boundary. TASK-17814 connects the owner API, live Media and Jobs. TASK-17815 connects these routes to the saved Studio table viewer.

**Scope.** Standard owner-created Studio `data_table` outputs first. Exclude literature templates, the separate Data Tables product, unsaved drafts and recipient views. Sharing a workspace does not transfer owner rights. Disagreement Explorer, briefs and publication remain later phases. Requirements L4–L7 and the Phase 2 plan are in TASK-16534, local planning commit `af3b9e67d06`. The planning files are `Docs/Product/Research_Workspace_Evidence_and_Interactive_Briefs_PRD.md` and `Docs/superpowers/plans/2026-12-17-research-workspace-evidence-and-interactive-briefs.md` in that commit.

| Requirement | Owner outcome | Design reference |
| --- | --- | --- |
| L4 | Review one checked occurrence and see its history. | [Decision transaction](#decision-transaction) |
| L5 | Correct a draft and request a bounded new check. | [Rechecks and failure recovery](#rechecks-and-failure-recovery) |
| L6 | See when a check no longer describes current evidence. | [Evidence, coverage and continuity](#evidence-coverage-and-continuity) |
| L7 | Download a private worksheet with access filtering. | [Owner API](#proposed-api-and-ui-contract) |

## Owner decisions

| Question | Accepted default | Cost or limitation |
| --- | --- | --- |
| What makes a report reviewable? | Explicit owner recheck of the exact saved version. No backfill from client reports. | Existing tables need a new check that may incur provider cost. |
| When may a decision survive? | Only an unambiguous, untouched occurrence in a targeted run on the **same** version, with a visible link to the original event. Every new version or restore starts pending. | Even a title-only save requires renewed review in the first release. Cross-version carry can be evaluated once reliable edit lineage exists. |
| What can count as evidence? | A current, uniquely resolvable passage in the bound owner-visible source. Document-level matches remain inspectable. | A verified row may still be ineligible for approval. |
| How long do records live? | Keep successful runs and decisions with the card, purge on hard deletion. Discard abandoned staging after the bounded recovery window. Keep private reasons out of worksheets by default. | Private history increases storage and backup size. Source removal can make an old passage impossible to reconstruct. |
| Which concurrent recheck wins? | First eligible completed result committed against the same ledger revision. A fresh human action also changes that revision. | Different requests may spend provider work concurrently. A losing result requires a fresh request. |

The owner accepted these defaults for schema implementation. In particular, retaining event history without copying source text and requiring new review after edits are deliberate product choices.

## Phase 2B backend plan · TASK-17814

**ADR check.** ADR required: no new ADR. [ADR-359](../ADR/359-workspace-claim-review-authority.md) governs owner scope and rechecks. Use ADR-018 for request admission, ADR-058 for exact completion and ADR-080 for checkout ownership.

| Stage | Goal and exit test | Status |
| --- | --- | --- |
| 1 | Exercise authenticated routes and live Media changes with failing tests and a real isolated Jobs store. | Complete |
| 2 | Pin server inputs, stage bounded verification attempts and publish only exact current completions. Test replay, lost callbacks and stale work. | Complete |
| 3 | Wire owner routes and worker, verify permissions, coverage and existing Studio and Jobs behavior. | Complete |

### Operating the Phase 2B backend

The [owner routes](../../tldw_Server_API/app/api/v1/endpoints/workspace_claim_ledger.py) use the workspace user and database dependencies, the optional `X-TLDW-Expected-User-ID` guard and `media.read`. The [command schemas](../../tldw_Server_API/app/api/v1/schemas/workspace_claim_ledger.py) reject extra fields, including actor, model, verdict and evidence. Local reports remain read-only. No client report is promoted on enrollment.

1. Read or enroll the exact saved `artifact_version_id`. Take `ledger_id`, `run_id` and `revision` from the server. The first check requires `scope` set to `full` and a null `run_id`.
2. For a recheck or decision, send those identifiers, the version, `expected_ledger_revision` equal to the returned revision, and a fresh lowercase canonical UUID in `operation_id`. Use the identical body to recover a lost response. A targeted recheck requires `scope` set to `targeted` and a nonempty list of distinct current `occurrence_ids`. Only untouched findings on the same version can retain a decision. Use the origin IDs on an inherited row to retrieve the original history.
3. Poll using the operation ID and `ledger_id`. Only `installed` identifies a committed run. Refresh the ledger before acting. A decision takes `expected_review_version` from the row and one of `approve`, `reject`, `flag` or `reopen`. A flag requires a reason. After a conflict refresh and ask the owner to reevaluate the action.

[Live evidence](../../tldw_Server_API/app/core/Research_Workspace/claim_evidence.py) uses all selected workspace Media documents, with at most 120 sources and 8 MiB of UTF-8 content in total. The saved Markdown must map to at most 120 whole-row assertions within the existing Claims limits. The verifier uses the server's Claims provider and model settings. Mismatched or truncated reports fail. Exact passages are rehydrated from authorized current content. An ambiguous excerpt without a verified locator cannot support approval. A stale snapshot omits all occurrences. When a table or its sources are outside these limits, or a source is unavailable, the stale snapshot and the 422 answer carry a fixed `reason` or `code` such as `too_many_rows`, never source text.

[Recheck admission](../../tldw_Server_API/app/core/Research_Workspace/claim_recheck_jobs.py) requires enforced Jobs leases. The server runs the existing Research Workspace output worker unless `RESEARCH_WORKSPACE_OUTPUT_JOBS_WORKER_ENABLED=false`. In sidecar mode it runs only where that variable is `true`, because no sidecar entry runs it. Keep it on the same `RESEARCH_WORKSPACE_OUTPUT_JOBS_QUEUE` as the API (default `default`). If using a Jobs type allowlist, include `research_workspace.claim_recheck` in `JOBS_ALLOWED_JOB_TYPES` or the research workspace domain list. Stopping the shared worker also stops output generation and leaves submissions queued. For rollback, set `RESEARCH_WORKSPACE_CLAIM_LEDGER_ENABLED=false` and restart: the routes then answer 404, queued rechecks wait and nothing is installed. Without enforced leases a recheck is refused with 503.

The [worker](../../tldw_Server_API/app/services/workspace_claim_recheck_worker.py) checks account activity, security lock and Media permission before verification and installation. Recovery scans a page of up to 25 completed jobs per minute in the recent 24-hour window. An identical POST can also repair a missed callback. The [private store](../../tldw_Server_API/app/core/DB_Management/chacha/workspace_claim_rechecks.py) rejects installation 24 hours after reservation. Jobs admission receipts last another 30 days. Installation or supersession removes staged findings. The next staging write for that owner clears expired candidates. Hard deletion still cascades.

[Route and worker tests](../../tldw_Server_API/tests/Research_Workspace/test_claim_ledger_api.py) exercise the Jobs lifecycle against real SQLite Jobs and both SQLite and PostgreSQL owner stores. A real SQLite Media test moves an installed source to trash and verifies that its passages disappear. The Claims report test uses the actual serializer and stubs the judge. No test calls an external model.

### Studio owner controls · TASK-17815

ADR check. ADR required: no new ADR. [ADR-359](../ADR/359-workspace-claim-review-authority.md) governs native owner authority. ADR-145, ADR-165 and ADR-166 govern the connected workspace and saved versions. Keep owner results in memory only.

| Stage | Goal and exit test | Status |
| --- | --- | --- |
| 1 | Reproduce missing controls on a native saved table. Test scope, stale evidence, decisions, history and rechecks before implementation. | Complete |
| 2 | Reuse the Studio account guard and existing ledger. Require a fresh, mapped run for decisions and preserve local read-only behavior. | Complete |
| 3 | Exercise the full route on desktop and mobile, run regressions and document owner actions and limitations. | Complete |

[Studio](../Guides/Research_Workspace_Claim_Ledger.md) loads the owner projection through the [scoped client](../../apps/packages/ui/src/services/workspace-claim-ledger.ts) only for a native personal table. The saved artifact and authenticated scope must still match after every response. The [review hook](../../apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/hooks/useClaimReview.ts) keeps responses and retries in the open viewer. It clears private evidence and history on a stale or unexpected response, an account change or loss of access. A missing answer keeps them, marked as possibly out of date. Source changes and window focus trigger a new read. An excerpt that refers to a locally removed or deselected source stays hidden even while server selection updates are pending.

The UI offers full-table and single-row rechecks. Confirmation precedes enrollment or submission. Polling distinguishes execution from installation and stops when the viewer closes. Retrying a lost write uses the original operation ID. A conflict requests a new snapshot and requires another explicit decision. Whole-output review, editing, sharing and publication are independent. See the [component tests](../../apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/__tests__/ClaimLedger.owner.test.tsx) and [desktop and mobile workflows](../../apps/tldw-frontend/e2e/workflows/research-workspace.spec.ts).

### Downloading an owner worksheet · TASK-17816

The Studio client calls `GET /api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}/ledger/worksheet` with five required query fields. Send `format` as `json`, `csv` or `md` and pin `artifact_version_id`, `ledger_id`, `run_id` and `expected_ledger_revision` to the displayed current run. The download uses the same owner, expected-user, read-rate and Media guards as the ledger. It never consumes the browser's report or visible row subset.

The [worksheet projection](../../tldw_Server_API/app/core/Workspaces/claim_worksheet.py) maps the stored findings to the saved assertions and validates the live passages. It exposes workspace source IDs and half-open character ranges. It excludes snippets, user identities, reasons, raw verifier output and runtime settings. It marks the sheet `draft` unless all rows are supported and approved with complete, issue-free coverage. An inherited action keeps its original run and occurrence references. `reviewed` grants no authorization.

The server buffers a bounded attachment and rechecks the native head, every selected source, the verification policy and durable account access before delivery. A changed revision or source returns 409. A missing card returns 404. A source that is missing, in the trash or not the owner's returns 422 with the code `source_unavailable`, which does not say which of those it is. Revoked Media permission returns 403. No partial sheet, automatic retry, import path, export reference or change to artifact acceptance follows. These checks do not create a transaction across databases. A downloaded copy describes its run at the time of export.

[Encoder tests](../../tldw_Server_API/tests/Workspaces/test_claim_worksheet.py) exercise quoting, hidden formula prefixes and Markdown escaping. [API tests](../../tldw_Server_API/tests/Research_Workspace/test_claim_ledger_api.py) exercise both owner databases, mid-render revocation, decision conflicts and the independent artifact export gate.

## Phase 2A implementation

[SQLite 105 and PostgreSQL 111](../../tldw_Server_API/app/core/DB_Management/chacha/workspace_claim_review_schema.py) create six empty tables. Upgrading a database leaves existing reports read-only. The [workspace store](../../tldw_Server_API/app/core/DB_Management/chacha/workspace_claim_reviews.py) exposes these internal operations through `db.workspace_store.claim_reviews` under the authenticated owner scope.

| Call | Contract |
| --- | --- |
| `head` and `enroll` | Read the live identity or explicitly enroll an expected native version. The returned head supplies write preconditions. Its run ID alone does not establish current support. |
| `install` | Accept a normalized server completion and fresh input fingerprints. Validate the saved bytes, table mapping, source membership and base revision before recording the immutable run. This first implementation handles a full table of at most 120 units, one assertion per row. It refuses ambiguous mappings and oversized tables. |
| `occurrences` and `history` | Require matching current inputs. Return a bounded current view or page events in review order. A stale mapping raises a conflict. |
| `decide` | Record the event and receipt and advance the revision atomically. Return the original event ID on an exact authorized retry. Never write the native artifact or its portable snapshots. |

**Trust boundary.** [CheckedRun and Inputs](../../tldw_Server_API/app/core/Research_Workspace/claim_ledger.py) are internal values. Never bind them from a request or deserialize them from Studio reports. The store checks the ChaCha associations and compares supplied fingerprints. The integrating service must independently authorize and resolve Media, verify unique passage offsets against the actual input, and authenticate the persisted successful Jobs attempt before calling the store. Phase 2B connects those checks through the private reservation and candidate tables.

[Store tests](../../tldw_Server_API/tests/Research_Workspace/test_claim_review_store.py) use actual ChaCha transactions and synthetic server completions. [Rule tests](../../tldw_Server_API/tests/Research_Workspace/test_claim_review_rules.py) cover transitions and table agreement. Native saves and soft deletion invalidate the current pointer in the same transaction. Hard deletion removes the ledger and its dependents. The accepted lifecycle and rollout requirements below also apply to future integrations.

## Existing implementation and reuse

Inspected at `6179d3b5701`, including the Phase 1 route tests. The right column describes proposed changes. Paths below link to existing code.

| Existing behavior | Reuse and required addition |
| --- | --- |
| [Workspace endpoints](../../tldw_Server_API/app/api/v1/endpoints/workspaces.py) call `get_chacha_db_for_user`, check the expected user, and rate-limit reads and writes. Studio history calls `_require_artifact_owner` and returns private, non-cacheable responses. | Reuse those checks. Load the live workspace and exact personal card inside each store operation. Never derive the actor from `owner_id` or the body. |
| [Workspace store](../../tldw_Server_API/app/core/DB_Management/chacha/workspace_store.py) increments `version` on updates, computes `artifact_version_id` as `{artifact_id}:v{version}`, checks the expected version on update and inserts an audit row. Hard deletion removes the versions and card. | Bind to both native identifiers and a new, non-reusable private ledger ID. Decisions must leave the artifact version unchanged. A recreated `v1` must never recover prior decisions. |
| [Client codec](../../apps/packages/ui/src/store/workspace-artifact-codec.ts) saves `data` inside `version_metadata.workspaceClient`. The API accepts review fields. [Projection](../../tldw_Server_API/app/core/DB_Management/research_studio_projection.py) restricts portable state. [History](../../tldw_Server_API/app/core/DB_Management/research_studio_history.py) restores to a new native save. | Treat metadata as display input. Keep new records outside both history formats. Reuse owner, visibility and size predicates from [native Studio reads](../../tldw_Server_API/app/core/DB_Management/research_studio_exchange.py) without requiring Sync enrollment. |
| [Generator](../../tldw_Server_API/app/core/Research_Workspace/artifact_generation.py) uses `_table_units` to pair headers with cells and falls back to a content check. [Verification](../../tldw_Server_API/app/core/Claims_Extraction/artifact_verification.py) runs document-only checks, caps input and serializes `report.claims` plus `unitResults`. [Generation route](../../tldw_Server_API/app/api/v1/endpoints/research_workspace.py) converts Media rows to documents and rejects failed generation with 422. | Extract and share the unit builder. Call the verifier directly without regeneration. Add server coverage, evidence binding and input fingerprints. An unsuccessful check of an existing saved table is a finding. Generation rejection stays unchanged. |
| [Media reviews](../../tldw_Server_API/app/api/v1/endpoints/claims.py) and [their history](../../tldw_Server_API/app/core/DB_Management/media_db/runtime/claims_review_read_ops.py) use numeric Media claim IDs. Workspace sources also have their own review states. | Borrow history presentation. Neither system identifies a checked occurrence in a Studio version. Never write a Media verdict, source review or whole-card review as a side effect. |
| [Study receipts](../../tldw_Server_API/app/core/DB_Management/chacha/research_study_store.py) scope operation IDs by owner and workspace and lock selected associations on PostgreSQL. [Source revision triggers](../../tldw_Server_API/app/core/DB_Management/chacha/research_source_schema.py) track membership, position, selection and Media changes. [Preview](../../tldw_Server_API/app/core/Workspaces/source_preview.py) checks current Media visibility before opening an optional document version. | Reuse the receipt, association checks and authorized version lookup patterns. Add an independent content digest. A preview is bounded and cannot establish the complete verifier input. |
| [Output Jobs](../../tldw_Server_API/app/core/Research_Workspace/output_jobs.py) create a pending card. [Their worker](../../tldw_Server_API/app/services/research_workspace_output_jobs_worker.py) resolves the owner and opens user stores. [Data Tables publication](../../tldw_Server_API/app/core/Data_Tables/publication.py) validates the stored completed attempt and recovers missed callbacks. | Reuse the worker setup and completion protocol. A recheck operates on an existing card. Give it a dedicated job type and private result staging. No placeholder artifact or Media write. |
| [ClaimLedger](../../apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/ClaimLedger.tsx), [report adapter](../../apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/claim-report.ts) and [EvidenceDrawer](../../apps/packages/ui/src/components/Option/ResearchWorkspace/EvidenceDrawer.tsx) handle filtering, row jumps, missing coverage and workspace-only preview. | Preserve native report display. Overlay authoritative decisions only from a matching owner response. Clear cached review data on account, workspace, ledger or version changes. Keep the existing artifact-level controls independent. |

## Worked example

A saved version `table:v7` has 12 rows. Ten were fully checked and eight approved. Searching for the two pending checked rows must still show 12 expected, ten checked and eight approved. Two identical percentages remain separate occurrences.

An owner flags row 4 while a recheck of row 9 is running. The flag commits and advances the ledger revision. The older recheck cannot install a snapshot that drops the flag. A fresh row 9 check can link the untouched row 4 flag to its original author and time. If a save changes the heading from “Output (%)” to “Error rate (%)”, `table:v8` starts pending. Restoring the old Markdown as `v9` also starts pending. The owner can still inspect the history of `v7` subject to current access.

## Storage contract

Use the owner's ChaCha database. Put DDL and all queries under `tldw_Server_API/app/core/DB_Management/chacha/` in `workspace_claim_review_schema.py` and `workspace_claim_reviews.py`. Put normalization, eligibility and transition rules in `core/Research_Workspace/claim_ledger.py`. These logical records describe keys, ownership and transaction boundaries.

Let `L` be the composite key `(owner_id, workspace_id, artifact_id, ledger_id)`. Use the server's canonical owner string, opaque server-generated UUIDs and server UTC timestamps. Include the full parent scope in every unique key, foreign key, lookup and delete. Scope child records by `L` even if a UUID looks globally unique.

The ledger identifies one lifetime of a saved card. An operation records a request, a run records an installed check, and a decision records an owner action. A recheck can have several worker attempts but can install at most one run.

```mermaid
erDiagram
    NATIVE_CARD ||--o| LEDGER : enrolls
    LEDGER ||--o{ OPERATION : receives
    OPERATION ||--o{ CANDIDATE : stages
    OPERATION ||--o| RUN : installs
    RUN ||--|{ OCCURRENCE : covers
    OCCURRENCE ||--o{ DECISION : accumulates
    OPERATION ||--o| DECISION : appends
```

| Record | Key and minimum data | Invariant |
| --- | --- | --- |
| `workspace_claim_ledgers` | PK `L`, unique `(owner_id, workspace_id, artifact_id)`, nullable `current_run_id`, monotonic `revision`, `created_at` | One private identity per enrolled native card. FK `(workspace_id, artifact_id)` to `workspace_artifacts(workspace_id,id)` with cascade. Revision starts at zero. Only server code advances it. |
| `workspace_claim_operations` | PK `(L, operation_id)`, kind, canonical request fingerprint, pinned version, base run and revision, target IDs, source and policy fingerprints, optional Jobs UUID, immutable outcome reference or terminal conflict, creation and recovery deadline | A client-generated operation UUID identifies one intent across retries. Decision and recheck keys share this namespace. No queue state, worker lease or provider payload here. |
| `workspace_claim_runs` | PK `(L, run_id)`, operation ID, parent run, native version number and ID, content digest, parser and policy versions, source manifest, requested scope, verifier verdict, coverage counts and issues, checked time, exact completion receipt reference | Immutable once installed. Unique `(L, operation_id)` for installed runs. Keep a pointer to the current run in the ledger. The installed run is independent of Jobs retention. A prior-version pointer is historical until a valid run matches the live card. |
| `workspace_claim_occurrences` | PK `(L, run_id, occurrence_id)`, unit key and display ordinal, optional verifier claim ID and ordinal, assertion and context digests, status, issue codes, bounded evidence references and digest, origin run/occurrence and original check time | One row per assertion occurrence. Missing units get an explicit unchecked entry. Preserve ambiguous and unmapped findings as non-approvable diagnostics. Never make statement text, row index or claim ID a unique key. |
| `workspace_claim_decisions` | PK `(L, run_id, occurrence_id, review_version)`, unique event UUID within `L`, previous event reference, action, optional reason, actor, timestamp, operation ID | Append-only until purge. One direct event per decision operation. Initial pending has version 0 and no event. Derive current action from the highest version or an explicit inherited reference. |
| `workspace_claim_candidates` | PK `(L, operation_id, attempt_id)`, Job UUID, canonical candidate digest, bounded normalized findings, immutable manifest, expiry | Invisible scratch records for retry-safe cross-store completion. Never returned by ledger or export reads. Remove after successful install or expiry. |

A run references its operation. Occurrences reference their run and decisions their occurrence. Link prior events and inherited occurrences within the same ledger. Keep the unique parent keys needed for composite references on both engines. Guard the current pointer with a conditional update and same-scope run lookup in one transaction. Index run history by `(L, artifact_version_id, checked_at, run_id)`, occurrences by `(L, run_id, unit_ordinal, occurrence_id)`, decisions by their primary key and candidates by expiry. Page history with a stable time and ID cursor. Bound collection sizes before loading JSON and validate stored structures on read.

### Creation, identity and access

1. An authenticated GET is side-effect free. If there is no private ledger, return the live version and `uninitialized`. Phase 1 details stay available. On the first explicit recheck Studio enrolls the owner’s card via `POST …/ledger` with the expected saved version. Lock and check the native card, then insert or return its existing ID. This small handshake is an addition to the roadmap. It avoids eager backfill and lets every subsequent command name the exact card lifetime.
2. Require the expected account, authenticated owner and active, non-deleted workspace without a pending system operation. Recheck tenant membership in the store, including PostgreSQL `workspaces.client_id`. Accept only visible, completed, personal, supported, unredacted cards. Reject removed, restricted, malformed, template and unsupported content. A field supplied by the client cannot establish ownership. Use the existing non-disclosing missing-resource response for foreign targets.
3. Resolve the actual card and audit version together. Require matching workspace, artifact, version number, `artifact_version_id` and recomputed content. Treat IDs as opaque. A mismatch or missing audit snapshot blocks writes. Scope identity to `ledger_id` even on identical content after deletion. A stale operation naming a retired ledger must fail before creating a job.
4. Preserve the raw saved content digest separately from meaning-bearing fingerprints. Hash versioned, canonical UTF-8 JSON with SHA-256, sorted object keys, explicit types and ordered arrays. Reject ambiguous encodings, non-finite numbers and malformed locators. Never normalize signs, units, decimal precision or negation. Keep digests private.

### Evidence, coverage and continuity

- Derive expected rows independently from the saved Markdown. Compare verifier and viewer mappings. If optional structured `data.table` disagrees, the parser falls back to a single content unit, or empty or escaped cells break alignment, show the issue and withhold exact coverage and approval. A table row is one whole-row assertion today. A missed assertion becomes a pending addition on a new draft before it can be checked.
- Capture ordered source association IDs, association versions, Media IDs and stable Media identities, exact document revisions where available, the exact text field and byte digest used, and `workspaces.source_revision`. Resolve the requested selection against current owner-visible membership. A changed revision triggers a fresh comparison. Reuse requires proof of continuous association. If a delete and re-add cannot be distinguished, reset. Do not silently substitute a summary, another capture or a global Media result.
- The policy digest binds the parser, extraction and verification rules, verifier model and revision, evidence matching rules, limits and supplied context. Credentials and raw prompts stay outside the ledger. Include every source supplied to the verifier in the dependency set, even if it was never cited.
- Preserve all nine [verification statuses](../../tldw_Server_API/app/core/Claims_Extraction/artifact_verification.py). Join `report.claims[].claim_id` to `unitResults[].claim_ids` and validate both directions. Missing, duplicate, unknown, skipped, truncated and failed checks remain incomplete. Report expected units, fully checked units, assertions and effective decisions separately. A refuted unit can be fully checked. An empty claim list cannot certify completeness.
- Current table limits are 120 units per call, six claims per unit and 2,000 characters per unit. Read the verifier's limits at runtime. Preserve cap flags and omitted units. For larger inputs, use bounded, explicitly targeted follow-up checks and keep the original denominator. Never concatenate partial verdicts into a fabricated producer verdict.
- Resolve evidence `doc_id` and snippet against the pinned authorized input. Store the source reference, revision, exact passage digest and validated locator with coordinate system. [EvidenceReport](../../tldw_Server_API/app/core/Claims_Extraction/verification_report.py) permits absent offsets. For exact text matches use zero-based Unicode code point ranges with an exclusive end in the pinned input, and verify the extracted substring again on read. A missing or repeated snippet without a trustworthy unique locator remains document-only. Rehydrate from authorized content on demand. Do not persist snippets, entire reports, provider responses or raw rationales in the new records. Reconstruct checked wording from retained version content and verified offsets or row keys. When reconstruction fails, show “Details unavailable”.
- Compute freshness on open, before dispatch, on completion, on decision and before worksheet export or future publication. Distinguish current, changed, unavailable and unknown. Missing dates display “Date unknown”. Equal Media IDs do not prove freshness. A lost permission suppresses the excerpt and dependent private detail immediately on the next read and prevents reuse.

**Targeted runs are complete views.** Construct a new manifest for all expected units. Resolve each selected occurrence to its whole verification unit. Rechecking a row replaces all assertions in that row, including siblings. Show the expanded scope before submission. Reset decisions on the rechecked units, even when supported again. For untouched occurrences require one-to-one identity plus equal assertion, context (headers, units and qualifiers), evidence, source scope and policy digests, the same native version and current access. Link the original check and last effective event, preserving their time and actor. Keep the new local review version at zero until its first direct action. Resolve links to the original record to avoid unbounded chains. Mark missing or ambiguous dependencies pending. Recount coverage from the combined view. If a source or policy was shared across every check, all affected units require a recheck.

## Decision transaction

The initial review state is `pending`. An authorized owner may approve, flag or reject a pending occurrence and may reopen any decided occurrence to pending. To replace a decision, reopen first. Require a nonblank reason for flag and allow a reason on other actions. Proposed limit is 1,000 characters of plain text. Reject unsupported actions, spoofed actor fields and invalid transitions. Keep machine status immutable.

Approval requires a currently `verified` assertion, a fully checked unit, a resolvable supporting passage, current inputs and no blocking ambiguity. Other pending rows can still exist. A reason cannot override a machine finding. Any changed input or decision invalidates an earlier completeness attestation. Even a fully approved ledger grants no publishing capability.

1. Authorize the live target and check for a matching operation receipt. Fingerprint the command kind, scope, version, run, expected revisions, occurrence, action and exact reason or recheck selection. An identical replay returns the original immutable outcome with current access filtering, even if the original success advanced the revision. Changed payload under the same ID returns 409. Do not return a cached sensitive response. Rejected validation or authorization attempts create no receipt. Once accepted, a key stays bound even if the job later fails.
2. Resolve relevant Media dependencies outside the write transaction. Start a short DB Management transaction. Serialize writers in workspace, artifact, ledger and ordered association order. Use PostgreSQL row locks and SQLite write serialization with a conditional revision update. Repeat authorization, receipt lookup, native content, source revision, association and current-run checks under that lock.
3. Compare `expected_ledger_revision` and `expected_review_version` against current values. Append event `n+1`, link the previous effective event, advance the ledger by compare-and-set and persist the receipt in that transaction. A failed comparison or uniqueness race rolls everything back. Reload the receipt to distinguish exact replay from conflict. A second tab gets the conflict and a reload option.
4. Media may change between the last external read and commit. The decision describes the pinned input only. Revalidate before returning a current approval and on each later use. If the evidence changed, retain the event as historical and withhold effective approval. Never hold a ChaCha transaction or checkout across model work.

## Rechecks and failure recovery

Use a dedicated `research_workspace.claim_recheck` Jobs type, with a registered owner worker and startup hook. Reuse the [Jobs manager](../../tldw_Server_API/app/core/Jobs/manager.py), [receipt-backed admission contract](../../tldw_Server_API/app/core/Utils/jobs_operation_contracts.py), [worker SDK](../../tldw_Server_API/app/core/Jobs/worker_sdk.py) and [startup registration pattern](../../tldw_Server_API/app/services/startup_content_jobs_pollers.py). Follow [ADR-003](../ADR/003-jobs-vs-scheduler-default.md), [ADR-058](../ADR/058-jobs-completion-row-identity.md) and [ADR-080](../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md).

[Jobs resource policy](../../tldw_Server_API/app/core/Jobs/resource_policy.py) currently registers the Claims cluster rebuild contract. The ledger uses ordinary owner-scoped, receipt-backed operations. Different requests may execute concurrently. Only one may install against a given base revision. If exclusive per-card admission becomes necessary, extend Jobs under [ADR-094](../ADR/094-jobs-resource-admission-and-domain-publication.md) in a separate decision. Do not implement a second queue in ChaCha.

| Step | Durable action | Recovery or refusal |
| --- | --- | --- |
| 1. Pin | Authorize and capture the actual version, base run, ledger revision, source manifest, policy and selected occurrence IDs. For bootstrap require a full check. Insert the operation and request fingerprint in ChaCha. | Validate IDs server-side and reject empty, duplicate or out-of-scope targets. An exact retry resumes the same reservation. No model work on GET. |
| 2. Admit | Use `JobManager.admit_idempotent_operation` with an owner-scoped digest of ledger and operation ID, exact request fingerprint and validated payload. Persist the returned Jobs UUID on the operation by conditional update. | A crash between stores is recoverable by replay of the same admission within the receipt lifetime. A worker that races the binding can recover it from the verified receipt or retry. Never blindly submit a second paid operation after receipt expiry. |
| 3. Verify | The worker checks owner, job type, UUID, current operation and input pins. Load immutable inputs, release DB resources and call `verify_generated_artifact_against_sources` with the selected explicit units and resolved documents. | Enforce Jobs quotas, provider policy and existing moderation bounds. Stop on drift or cancellation. Distinguish a completed negative result from a provider, transport or parser failure. |
| 4. Stage and complete | Write a private candidate for this exact attempt, then request Jobs completion with locked UUID and live lease enforcement. The small result contains only opaque candidate and operation references, digest and attempt binding. | Every retry uses a distinct attempt. Exclude even private receipt fields from public Jobs projections. No text, secrets or reasons in queue payloads, results, events or logs. A rejected completion or canceled attempt cannot install its candidate. |
| 5. Install | Read the persisted successful completion. Validate job ID, UUID, owner, type, operation, candidate digest and completion-token binding as in `Data_Tables/publication.py`. Re-resolve source content. In one ChaCha transaction repeat the binding checks, insert run and occurrences, advance the head and revision conditionally and store the installed run ID on the operation. | A duplicate callback returns the recorded run. A newer decision, edit, restore, source change or competing install causes a conflict. Late candidates remain invisible. Jobs completion alone does not mean the ledger changed. |
| 6. Reconcile | The completion callback and a bounded recovery pass use the same installer. Owner status can report awaiting installation until reconciled. | A lost callback or crash after completion requires no second verifier call. If the exact receipt is unavailable, fail closed. Retain the previous run with accurate freshness and expose a safe retry reason. |

Validate a **successful verifier response** independently of its verdict. Refuted, contested or incomplete claims can be installed and reviewed, without accepting a rejected generation. Outages, unusable responses, lost leases and canceled attempts leave the head intact. Preserve a safe failure code on the operation for diagnosis. Cancellation cannot reverse committed Jobs completion. An owner action or edit that wins before installation can still prevent adoption.

The staging window is 24 hours after reservation, bounded by authoritative Jobs receipt and result retention. Reject work outside the window, purge orphaned candidates and keep the operation outcome so an expired retry cannot create new work. Require a new operation ID for a deliberate restart. The Jobs store owns retries, cancellation and leases. Recovery never guesses completion from worker progress.

**Receipt details.** Use `IdempotentOperationCommand` with an opaque ledger-scoped `operation_scope` equal to the Job’s `batch_group`. Leave the ordinary Job idempotency key unset. Use lowercase SHA-256 digests, an explicit UTC expiry and exact payload matching. Keep only immutable references and fingerprints in the operation, sufficient to reproduce the same bounded admission payload. Check for an existing operation before recalculating new defaults. A recurring owner-scoped recovery pass may repair a missing Job reference from the matching receipt. If no admission exists, only an explicit owner retry can initiate paid work.

## Proposed API and UI contract

All routes are relative to `/api/v1/workspaces/{workspace_id}/artifacts/{artifact_id}`. Use dedicated Pydantic schemas, owner dependencies, the expected-user guard, read/write rate limits, Media authorization and [route policy registration](../ADR/018-resource-governance-endpoint-policy-and-route-map.md). TASK-17814 implements the first six routes. TASK-17815 integrates the first six in Studio. TASK-17816 implements the worksheet route and Studio downloads.

| Method and path | Inputs and result |
| --- | --- |
| `GET /ledger` | Require the exact native version in the query. Return a private, non-cacheable snapshot with state `uninitialized`, `pending`, `current` or `stale`. A current snapshot includes the entire bounded table, findings, rehydrated passages, review versions, timestamps and coverage counts. Missing run means recheck required. |
| `POST /ledger` | Enroll the expected version once. Return opaque ledger ID and revision. No generation, decision or job. |
| `GET /ledger/{occurrence_id}/history` | Require ledger and run IDs, bind to the named version, page events for that occurrence with the `after` review version. Follow the origin IDs separately for inherited decisions. |
| `POST /ledger/{occurrence_id}/decisions` | Require ledger ID, saved version ID, run ID, expected ledger and review revisions, operation ID, action and optional reason. Return committed event ID and current ledger head. |
| `POST /ledger/rechecks` | Same ledger, version, run (nullable on first check), expected ledger revision and operation ID. Require full scope or bounded occurrence IDs. Return 202 with the operation ID, job UUID, state and any installed run ID. On an exact replay return the original reference or outcome. |
| `GET /ledger/rechecks/{operation_id}` | Require the ledger ID in the query. Return the Jobs state until completion, then the installation state, including awaiting installation, superseded, expired or installed with a run ID. |
| `GET /ledger/worksheet` (2C) | Pin ledger, run, version and revision. Require explicit JSON, CSV or Markdown. Recheck freshness before sending. Preserve identifiers and statuses, neutralize CSV formulas, escape Markdown and mark incomplete sheets as drafts. Omit inaccessible text, secrets, provider configuration and reasons by default. No import or authorization path. |

Return 409 for a stale write or changed payload and 422 for malformed scope or impossible transitions. Retain established authentication, owner-denial, missing-resource and quota behavior. Do not expose another user's job or object existence. Use `Cache-Control: private, no-store` for sensitive reads and responses. Refresh after conflicts without silently replaying an approval.

Corrections edit the native artifact through a new version with optimistic locking. The save path must validate Markdown and any structured representation together. Wording edits, removals and missed facts appear in the new draft. Evidence corrections select an authorized passage and trigger a new bound check. A client-selected excerpt alone cannot become support. Include manual assertions and proposed passage bindings in the validated input manifest before enabling those controls. Display added, removed, changed and unchecked units before review. L4–L6 depend on this storage contract. L7 consumes only an authorized projection. A completeness attestation and any later publication authorization belong to a separate phase.

## Lifecycle, migrations and rollback

| Event | Required behavior |
| --- | --- |
| Edit, restore, Sync import or replacement | A different version never inherits a current head. Verify the live version and digest even if a mutation bypassed the normal editor. Mark a restore as fresh review work. Keep [Studio history](../ADR/165-studio-artifact-history.md) and [text projection](../ADR/166-studio-text-history.md) allowlists unchanged. |
| Share, clone, export or Chatbook exchange | No new tables, raw events, candidates, reasons or private findings in generic projections. A clone starts without a ledger. Treat imported reports as Phase 1 data. Test that private content cannot escape through metadata, Job status or previews. |
| Source deletion, permission loss or replacement | Revoke effective use on observation. Keep only authorized historical references, never fall back to global Media. Re-added sources need fresh proof. No evidence text in the review store. |
| Workspace soft delete or card removal | Respect existing [deletion admission](../ADR/293-ordinary-workspace-soft-deletion.md). Hide history and reject dispatch and installation while unavailable. Invalidate the head and advance the ledger revision in the owning mutation so restoring visibility cannot revive old approvals. |
| Hard delete or account purge | Cascade private children within native deletion, including candidates, reasons and receipts. Check both workspace and direct artifact deletion paths. A late worker cannot recreate a ledger. Retained opaque Jobs references carry no permission. Include owner data erasure and backup expiry tests. |
| Operator backup and restore | Include private rows only in protected owner database backups. Restore with the original owner mapping. Invalidate heads and outstanding operations before enabling writes. Revalidate access and require a fresh run. Never import a backup as worksheet evidence. |

**Migration plan.** Follow [Studio schema and RLS](../../tldw_Server_API/app/core/DB_Management/chacha/research_studio_schema.py). [CharactersRAGDB](../../tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py) now targets SQLite 105 and PostgreSQL 111. The upgrades from 104 and 110 have separate steps in [SQLITE_STEPS](../../tldw_Server_API/app/core/DB_Management/chacha/migrations/sqlite_steps.py) and [POSTGRES_STEPS](../../tldw_Server_API/app/core/DB_Management/chacha/migrations/postgres_steps.py) with corresponding [structure pins](../../tldw_Server_API/tests/DB_Management/test_chacha_structure_pins.py). Verify fresh bootstrap, upgrades, required constraints, indexes and ownership policies in the matching [bootstrap](../../tldw_Server_API/app/core/DB_Management/chacha/schema_bootstrap.py) and SQLite validation paths. Advance the version only after success.

Use per-owner SQLite with foreign keys enforced. On PostgreSQL enable and force row-level security on **every** private table with owner predicates for reads and writes using `app.current_user_id`. Missing owner context denies access. Use the authenticated tenant for native joins. Follow [operation scope](../../tldw_Server_API/app/core/DB_Management/chacha/operation_scope.py) and `@owns_chacha_checkouts` for worker and recovery entry points, releasing each checkout before external calls. Keep database operations serial within an operation. No migration scans client metadata for authority. No cross-database foreign keys.

**Rollout.** Deploy additive empty tables and disabled writes first. Verify both engines, then enable the worker, owner APIs and finally the Studio controls for opted-in owners. Report local aggregate conflicts, failures, stale discards and queue latency without content or identifiers. To roll back, disable new submissions and decisions, fence installation including recovery, drain or cancel Jobs and return Studio to Phase 1. Retain data and receipt guards. Do not lower schema versions in place. If an old binary rejects a newer database, restore a tested compatible backup or use a forward repair.

## Implementation and verification gates

Implementation plan for TASK-17813 under TASK-16534. Stages 2A.1 and 2A.2 are complete for the storage layer. TASK-17814 implements the Phase 2B backend. TASK-17815 implements the Studio controls. TASK-17816 implements Phase 2C. The initial verification included 17 storage cases, 8 rule tests and 73 regression tests. The storage suite covered 94% of statements in the three new production modules. Keep exchange, clone and worksheet restrictions covered when changing those integrations.

| Stage | Deliverable and tests to write first | Exit gate |
| --- | --- | --- |
| 2A.1 · Identity and migrations | Add `tests/Research_Workspace/test_claim_review_store.py`. Exercise empty, upgrade, rollback and missing-policy failures on SQLite and PostgreSQL. Use the repo PostgreSQL fixture. Collide owner, workspace, card and operation IDs. Recreate a deleted card with identical content. | No cross-owner reads or writes, no inherited approval, both engines reject partial schema. |
| 2A.2 · Decisions and isolation | Race two independent connections against one revision. Inject failure between event, head and receipt. Test exact retries, altered requests, forged legacy grounding, spoofed actor, restore, redaction, deletion, clone and worksheet exclusion. Extend [native history](../../tldw_Server_API/tests/Sync/test_research_studio_history_owner.py) and [exchange](../../tldw_Server_API/tests/Sync/test_research_studio_history_exchange.py) tests. | Exactly one committed outcome per operation. Native artifact version and portable bytes stay unchanged after a decision. |
| 2B · Rechecks and owner UX | Add API and worker tests with fake providers. Exercise crashes before admission, after admission, before completion and after completion. Race lease loss, cancellation, stale callbacks, two requests, changed Media under one ID and owner revocation. Property-test reordered duplicates, header changes, caps and missing mappings. Repeat desktop and mobile flows with stale tabs. | Only a validated completed attempt can advance the matching head. Every conflict is visible, and failed work cannot hide stale evidence. |
| 2C · Worksheets | Test all formats, exact JSON IDs, formula prefixes, restricted references, reason omission, draft labeling and a source change mid-export. | The owner receives one consistent authorized snapshot. Reimport cannot authorize anything. |

### Phase 2C · Owner worksheet implementation plan (TASK-17816)

ADR check. ADR required: no new record. [ADR-359](../ADR/359-workspace-claim-review-authority.md) already permits a private worksheet with no review or publication authority.

| Stage | Goal and success criteria | Tests | Status |
| --- | --- | --- | --- |
| 2C.1 | Define one allowlisted snapshot with exact IDs, row locations, source ranges, decisions and draft status. | JSON round trip, CSV prefixes, Unicode, Markdown escaping and private field exclusion | Complete |
| 2C.2 | Require a current owner run and validate access again before returning any bytes. | SQLite and PostgreSQL downloads, lost permissions, mid-render changes, rejected artifact gate | Complete |
| 2C.3 | Download the full worksheet from the current owner view only. | Scoped requests, conflicts, account changes, desktop and mobile downloads | Complete |

### Erasing an account's workspaces · TASK-17737

A data-subject erasure has a `workspaces` category. It hard-deletes every workspace the account owns, so its ledgers, comparisons, notes and history go with it, and it ends the shares of those workspaces. Both admin screens offer the category.
