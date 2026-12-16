# ADR-307: Watchlists draft ownership and report provenance

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** not backfilled
**Decision owner:** Watchlists maintainers (review pending)
**Related task:** TASK-16348
**Related spec/plan:** [Watchlists creation review](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md)

The [ADR-141 Watchlists navigation and ownership boundaries](141-watchlists-cadence-ia-and-ecosystem-boundaries.md) continue to apply.

## Decision

Keep browser drafts opt-in, temporary and account-scoped, require explicit item membership for reports spanning runs, and keep suggestions and trials separate from writes.

## Context

A page can outlive the current login. Drafts may reveal interests, recipient addresses and source information. A single run cannot describe the provenance of a combined report. A model's interpretation is also insufficient authority to create a subscription.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Automatically save every field indefinitely on the device | Creates avoidable exposure on shared devices. |
| Copy articles into a synthetic collection run | Changes historical counts and breaks links to original runs. |
| Let model output specify a rule payload | Could silently alter scope, routing or activation. |

## Consequences

A user can explicitly save selected fields to session storage for up to 24 hours. Require a known account, server, Watchlist and editor scope before offering recovery. Keep credentials out of the draft. Storage is browser-readable, subject to browser session restoration and unavailable on other devices. A restored draft requires another explicit action to submit.

Combined reports use an existing primary run for compatibility. Validate every input against the user's Watchlist and retain its original run and monitor in the evidence. Do not inherit a single monitor's delivery or processing plan for the whole selection.

For optional assistance, send the user's question to the selected provider on request. Accept only editable literal phrases. Offer a separate test and require an explicit save after review. Record notification attempts according to what the notifier actually reports. A queued notification cannot prove receipt.

## Follow-up

Review server-side encrypted drafts separately if recovery after closing the browser becomes a requirement. Keep the API fingerprint synchronized under ADR-069.
