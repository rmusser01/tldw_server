# Index a copied Research Workspace source for vector search

TASK-12020.45 | Proposed for review | [Clone contract](2026-08-25-shared-workspace-clone-jobs-design.md)

## Outcome and scope

A recipient opens an independent copy, sees what is searchable, and explicitly chooses whether to send a source's text to their configured embedding provider. Text search and citations remain available during indexing and after failure. Neither cloning, opening, status polling nor retrying a clone starts indexing.

The requester chose an explicit **Index for vector search** action and one durable Job per source using the existing media ingest worker without Redis. My proposed first release puts this in each owned source's existing details/actions, not on the shared original or in a new banner. No bulk command, new provider selector, second status feed or automatic retry of a terminal failure. A confirmed copy is an ordinary owned workspace: publication clears temporary markers. The command works on eligible owned media sources including copies, never on a share ID. No dependency on continued access to the original, its provider or its vectors.

## Approaches and ADR check

- **Selected:** use the media ingest worker's existing ability to run embeddings, with a distinct Jobs type. Local installations need no new service. This adds work to the ingest queue and requires careful admission and verification.
- Calling the existing Media embeddings API would reuse dispatch but require Redis Streams even on otherwise local setups. Running inside clone would couple publication to provider availability and consent. A second worker adds operational complexity.
- ADR required: yes, [proposed ADR-351](../../ADR/351-workspace-source-vector-indexing.md). Follow ADR-003. Do not repurpose the ADR-022 Redis pipeline, activate ADR-060 or use the legacy embeddings Jobs worker. Reuse generation ordering in Media (proposed ADR-123).

## Interaction

    Source details / Harbor report
    Text ready     Citations ready     Vector search: Not indexed
    [Index for vector search]

    Index Harbor report?
    Provider: <recipient provider>     Model: <model>
    This sends this source's text to <provider> for embedding.
    [Cancel]  [Index for vector search]

Show whether a remote service may receive text; do not promise local processing from a provider name alone. No request on cancel. Disable repeat submission during admission. Show queued, processing, verifying and ready inline; show "Text search still works. Vector indexing failed." with Retry when appropriate. For connectivity loss, refresh authoritative state before retrying. Explain disabled configuration or unavailable text without offering an ineffective action. Use translated accessible names, keyboard focus return and polite status changes. Avoid per-poll announcements. Switches of user, server or workspace discard confirmations and late responses. Shared With Me describes vector readiness **at copy time**; live status belongs to the opened target.

Do not infer active indexing from missing vectors. In the [live copy check](../../Development/shared-workspace-clone-live-acceptance-2026-09-13.md), a source with no job showed 75% and "Processing 1 source" despite vector search being unconfigured. Test the API, source row and footer together: unavailable, idle and unknown states have no invented progress or indexing spinner. Only evidence of active work warrants processing counts and continued job polling.

## Admission and recovery

Extend the canonical owned Workspace source status envelope with optional vector details: state, safe provider/model labels, opaque revision of the offered source and processing configuration, and permitted action. Never include endpoints, credentials or raw provider errors. An older server without the field does not offer the command.

POST /api/v1/workspaces/{workspace_id}/sources/{source_id}/vector-index accepts the displayed revision and, only for retry, the failed job UUID. Resolve current authenticated owner, active published workspace, exact source, visible target media and bounded text/chunk snapshot server-side. Require workspace write authority and the Media endpoint's embeddings.create permission, rate limit, configured provider support and admin policy. Do not trust a supplied owner, media ID, text, model or URL. Reject stale offers (409, refresh), unavailable processing (503), or inaccessible targets using existing Workspace errors. A queue outage must not return accepted. Return the canonical source/job view (202 for active admission, 200 for terminal replay).

Use media_ingest/default, job type workspace_source_reindex. Bind identity to owner, workspace, source, target media, content revision and effective configuration. Use a deterministic initial key and a deterministic successor key derived from the exact preceding failed or cancelled job UUID. Check predecessor ownership, identity and terminal state; duplicate commands replay that attempt, never advance another one. Reject unrelated or stale retry IDs. Use Jobs uniqueness and exact owner-scoped retrieval including archives, not an in-memory lock or a latest-500 scan. Preserve the accepted generation on duplicate admission. Do not widen the VN/Embeddings-only retry helper. No content, secrets or raw exceptions in Jobs. Generic job creation/replay must not bypass authorization or consent.

## Worker and verification

Extend both dispatch checks of media_ingest_jobs_worker. Use persisted owner scope, supported provider overrides, lease renewal and cancellation. Revalidate active membership, exact content and approved configuration before the provider call and publication. Reject changed/deleted targets, invalid leases and unapproved provider fallback. Use bounded batches, the recipient's stored source chunks in canonical order and existing embedding runtime. Reuse Media's reserved generation and complete replacement API in the persistent recipient Chroma collection. No legacy fire-and-forget helper, new vector namespace, stub or implicit fallback. The ingest worker must share the API's storage and provider configuration. Document standalone and embedded setup; unsupported stores/configurations remain text-only.

Read back the existing target collection in bounded pages under Media's publication guard. Require the current generation, exact expected positive set of chunk IDs, matching media, text and model metadata, and finite nonzero vectors of the configured dimension. Never infer success from a provider response, insertion count, empty success, stale media flag or a superseded generation. Verify already-published work before repeating a provider call after restart. Do not promise exactly-once external requests across a crash. On configuration change, stale publication or uncertain verification, withhold readiness. Never allow an older job to mark a newer generation failed or ready.

Project current state through Workspace status, preserving extraction, FTS and citation flags. Match job identities exactly; show bounded progress and sanitized failure reasons. Mark vector_search ready only for verified current sources; a mixed workspace remains needs_indexing while any in-scope source needs work. Use not_configured where meaningful. Keep the historical clone outcome and omissions unchanged. Do not add Chroma scans to normal status reads. Use durable proof bound to target revision/configuration and generation, not job retention alone. The implementation plan must specify the proof store and indexed attempt lookup, limits, and handling of stale verification before coding.

## Decisions after independent review

These are proposed implementation choices, not additional requester requirements:

- **Visibility:** verify the new snapshot inside Media's generation replacement guard after writes and tail cleanup but before committing the published record or discarding the previous snapshot. Readers using that guard must not see unverified replacements. A failed check restores the prior generation using existing recovery; an interrupted restore blocks reads pending recovery. Never label the failed replacement ready. Scope the extra verifier to this path and test concurrent search.
- **Repair:** a generation can lose its proof after a successful job. A confirmed readback mismatch on explicit recheck or recovery invalidates that proof. A transient storage error is unknown, not evidence of loss; offer recheck without billing. For confirmed loss, offer an explicit Rebuild using the same provider disclosure. Permit one successor of the current successful job only for that invalidated generation. Include predecessor UUID and generation in the deterministic repair key. Concurrent requests replay the same repair and an old request cannot supersede a newer valid publication. Never mutate historical job results. Check existing vectors first on recovery to avoid repeating a paid call.
- **Scope:** follow Workspace retrieval selection, including implicit all. Show "Vector search for selected sources" with verified/selected counts. A nonempty selection is ready only if every selected source is verified; report unsupported or missing items as blockers separately, never as indexed. No selection is not ready. Unselected sources retain their individual indicators and do not prevent readiness for the selection. Recompute on selection changes without starting jobs. No change to existing text query capability gates.

## Acceptance

1. SQLite and native PostgreSQL: exercise duplicate admission, competing retries, archived receipts, owner and role isolation, stale revisions, disabled policy, worker restart/cancel and publication races. Verify no Redis or undocumented worker dependency.
2. Exercise missing, partial, wrong-owner, wrong-model, zero and stale vectors, supersession, successful readback, mixed readiness, safe errors and preservation of text/citations. Test provider changes at confirmation and dispatch.
3. Cover accessible controls and cache isolation in Vitest. Run live FastAPI, Jobs worker, persistent Chroma, local embeddings and WebUI via CDP. Clone a source with a distinctive passage, open the copy, confirm no automatic embedding, exercise failure and retry, reload, then retrieve the target passage with vector-only search scoped to recipient media IDs and lexical fallback disabled. Assert no original or sibling hits. Check generated API contracts, documentation, lint, Bandit and independent review.
