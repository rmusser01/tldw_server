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

## Next product decisions

The 96 sessions covered creation and recovery. They did not measure demand for the features below. Validate the proposed order with people who use recurring reports.

| Priority | Workflow and user question | What exists | Decision and validation |
| --- | --- | --- | --- |
| 1 | Compare revisions. Which sources or review decisions changed? | The report evidence endpoint returns included item IDs, source links and review state. The revision test retained both links while a review flag changed. Exclusion previews may be truncated. | Prototype a read-only comparison of two authorized snapshots. Separate added and removed IDs from changed review state and template version. Mark missing evidence as unavailable. Ask readers to explain the changes before sending a revision. |
| 2 | Reuse a saved view. Can my filtered Updates become a monitor? | ItemsTab restores server presets with a local fallback. A preset can include search, review and queue state. A monitor has separate feed, filter, schedule and delivery settings. | Test copying supported filters into an unscheduled draft with a preview and an explicit list of omitted conditions. A saved view can contain time-relative or personal criteria. Editing it should never silently change recipients or a running monitor. Verify inclusion boundaries and time zones with the user before activation. |
| 3 | Combine alerts. Will a daily digest include every match? | Scheduled written briefings already support a daily cadence. NotificationService separately batches hourly or daily in a bounded in-memory buffer. A batch can lose items at restart or when full. | Keep scheduled reports available. Defer an alert digest delivery promise until owner isolation, durable retention, restart recovery, limits, retry behavior and opt-out are specified. Simulate a crash before and after sending and reconcile each item before launch. |

These are recommendations. A live link between a view and a monitor or a durable delivery mechanism would require its own design and ADR assessment.
