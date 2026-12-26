# ADR-335: Check generated Chat and Notes color utilities

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** not backfilled
**Decision owner:** Frontend maintainers
**Related task:** TASK-16819
**Related spec/plan:** [Chat and Notes review, CC-12 and N25](../Design/2026-10-02-notes-chat-ux-review.md)

## Decision

Run the existing CC-12 check for missing Tailwind output across Chat and Notes as a required frontend test for the WebUI and extension.

## Context

Tailwind silently omits unknown utilities. In CC-12 this left the Improve prompt menu transparent. A theme can also define a color for one client only. Reading files from a test does not create a module dependency, so selecting tests by changed imports can miss regressions.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Search source text for color names | This matches prose and imports and misses variants and mixed-case names. |
| Check only the theme's color keys | Prefixes such as `text-` also cover valid typography utilities. Tailwind handles these and opacity modifiers. |
| Promote the design drift report to a required check | Choosing among styles that produce CSS requires separate policy review under [ADR-098](098-advisory-ui-design-drift-reporting.md). |

## Consequences

The guard reuses the static style parser and asks each client's Tailwind compiler for the named base utilities. It reports missing selectors with file and line information. Classes assembled at runtime, arbitrary values and variant availability are outside this check. A custom CSS class using a guarded utility prefix needs a distinct name to avoid ambiguity.

The design drift report stays advisory. A generated palette color or arbitrary font size can still warrant design review without failing this test.
