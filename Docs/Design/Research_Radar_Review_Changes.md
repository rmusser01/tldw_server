# Cited review changes in Research Studio

[RR-10](../Product/Research_Radar_PRD.md) · [Phase 5G](../superpowers/plans/2026-12-20-research-radar.md) · TASK-16942

## Decision

Prototype one suggested revision to an explicitly selected private report. Show the exact saved passage, proposed replacement and both attributed source passages. Let the author dismiss the suggestion or accept it into a temporary draft after a fresh check. Never edit the supplied artifact. Leave the prototype out of the production Studio tree.

**ADR check.** ADR required: no. [ADR-145](../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md) governs server authority and evidence integrity. [ADR-165](../ADR/165-studio-artifact-history.md) and [ADR-166](../ADR/166-studio-text-history.md) retain native history and restore semantics. This experiment has no persistence contract, migration, public API, background task or provider. Reassess the authority and concurrency rules before adding any write.

## Dependency check

- [TASK-16534 planning snapshot](https://github.com/rmusser01/tldw_server/blob/af3b9e67d06/Docs/superpowers/plans/2026-12-17-research-workspace-evidence-and-interactive-briefs.md) orders verification, durable owner review, scoped comparison and brief preparation before publication.
- Inspected `codex/read-only-claim-ledger` at `de788f99468`. Its [owner review decision](https://github.com/rmusser01/tldw_server/blob/de788f99468/Docs/ADR/348-workspace-claim-review-authority.md) binds decisions to a native version, verification run and occurrence. The [Studio client](https://github.com/rmusser01/tldw_server/blob/de788f99468/apps/packages/ui/src/services/workspace-claim-ledger.ts) supports saved tables. Its [comparison draft decision](https://github.com/rmusser01/tldw_server/blob/de788f99468/Docs/ADR/349-workspace-private-comparison-drafts.md) is proposed. Neither branch snapshot supplies a production authority for applying two reviewed passages to a saved report here.
- These references are pinned by commit and file name. Parallel branches reuse ADR numbers, including 348 for the Claim Ledger and the proposed Radar trends decision. Reconcile numbering at integration without changing accepted rationale.

## Evidence boundary

Only a completed native report draft with the current runtime account and workspace origin is eligible. Bind the selected range by Unicode code point offsets and exact text. A host must supply an owner-authorized comparison with two distinct current, machine-verified, human-approved source occurrences. Preserve each version, review revision and passage locator. Render source text literally. Never derive approval from a generated card, client review metadata, a search ranking or a citation count.

The prototype uses synthetic responses at the future reader boundary. It checks shape and consistency locally. A same-text version change, changed approval, changed run, changed source revision, changed selection, missing permission or unavailable recheck invalidates acceptance. The author must see a fresh proposal before retrying. Never append quotes, decisions or private review history to saved artifact metadata, local storage, Sync, shared views or exports.

## Prototype review · TASK-16943

Bind the proposal to the runtime account that initiated the comparison read. Check that binding separately from the report origin, including on acceptance. Two accounts can have identical local workspace, report and version IDs. The host must discard responses after switching accounts and must never stamp cached results with the active account. The runtime key is private to the client. It carries no server permission. Reject identifiers with surrounding whitespace so aliases cannot bypass the distinct-source check.

After acceptance, move keyboard focus to the unsaved draft heading. Keep the full report available in reading order without announcing the entire document as a status update.

## Try the offline example

With Bun and the frontend dependencies installed, run this from the repository root.

```sh
bun apps/tldw-frontend/scripts/preview-radar-review.mjs > /tmp/radar-review.html
```

Open the HTML file in a browser. The example supplies one selected report and two fictional studies. It makes no network requests.

1. Compare the saved claim with the proposed revision. Match each numbered citation to its quote and location.
2. Choose **Accept into draft**. The example rechecks both sources and shows the full revised report, including the unchanged paragraphs before and after the claim. **Discard draft** clears the in-memory copy.
3. Choose **Reset example**, accept again and select **Simulate a source change**. The suggestion, source passages and draft disappear. Reset to start a fresh comparison.
4. Choose **Dismiss** to leave the original untouched. Reloading also clears the draft.

To retire the example, remove the local HTML file. The production client has no entry point or feature flag to disable.

## Release gate

Do not register a production entry point until server-owned comparisons can rehydrate both live sources, recheck access, approval and the selected report version together, and invalidate on account, workspace, source or review changes. A future save must revalidate at commit, reject concurrent changes and create a new version through Studio history only after a separate explicit save. Verify revocation, deletion, restore, replay, cross-owner isolation and conflict recovery on that integrated branch. Publication and systematic-review completeness remain outside this feature.
