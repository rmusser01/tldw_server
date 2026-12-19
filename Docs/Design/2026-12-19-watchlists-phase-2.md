# Watchlists phase two · creation confidence and recovery

The [original review](../Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md) and TASK-16443 found that a visible result and a submitted operation could differ. TASK-16896 follows a run from user intent through recorded results. Use an immutable build for measurement, disposable local data for integration and explicit scope for writes. Simulated user actions measure discoverability risks only.

## Decisions

- Use the original browser protocol on the merged base. Keep the 18 independently scored attempts separate from the 78 exploratory attempts. Preserve the underlying evidence outside the application.
- Exercise the scheduler and local artifacts using an isolated delivery destination. Never route a test to a real recipient. Verify visible keyboard focus and listen for missing names using accessibility snapshots. Only claim coverage for devices and assistive technology actually used.
- Treat an interrupted run or retry as uncertain. A repeated key must be scoped to the authenticated owner, operation and inputs. Replays cannot issue another write. Deliberate repeats have distinct keys. Never infer successful delivery from a queued request.
- Separate alert matching from notification outcomes. Empty filters and zero matches have different meanings. Avoid persisting sensitive content in diagnostic records.
- Exercise real rule matchers and report evidence. A reviewed suggestion requires a separate save. Regeneration can preserve membership without reproducing the text. Display only verified provider metadata before the user chooses audio.
- Evaluate demand and consequences before proposing new revision, digest or saved-view workflows. Avoid inferring preferences from model traces.

## ADR assessment

ADR-141 governs navigation. Proposed ADR-307 describes account scope, evidence and review. Proposed ADR-322 governs scheduler ownership. ADR-069 applies to API contracts. No new decision is needed for measurement, tests or explanatory copy. Proposed [ADR-335](../ADR/335-watchlists-interactive-operation-receipts.md) covers operation receipts and evaluation records. Scheduler task admission under proposed ADR-155 alone cannot cover an interrupted interactive request.
