# ADR-166 — Complete text history for Studio

**Status:** Accepted

**Date:** 2026-12-11

**Backfilled from:** not backfilled

**Decision owner:** Research Studio workspace owner

**Related task:** TASK-12464.16.11 and Chatbook TASK-1602.16.11

**Related spec/plan:** [Studio history](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/sync-v2.md#saved-studio-versions-and-restore). Extends [ADR-165](165-studio-artifact-history.md).

## Decision

Extend saved Studio artifact history to mind maps, timelines and data tables. These are the three remaining text types in the web Studio catalog. Transfer the saved text and source links on the Studio artifact selection. A mind map can also carry literal Mermaid source in `data.mermaid`. A table can carry `data.table` with text headers and equally wide rows of text cells. Apply the same validation and size limits to each version. Use a plain text preview and never run a renderer, generator, spreadsheet formula or publication action from sync or history.

## Context and alternatives

Sending only the rendered text would lose the original diagram or cell values. Sending arbitrary client state could disclose job details and specialist IDs. Use only the two explicit structures above. The separate Data Tables service and its generation, storage and export lifecycle remain independent. The existing per-card version and conflict rules apply without new storage or enrollment.

## Consequences

Chatbook can save the three types from pasted text and edit synced structured fields. The current output, prior saves and restores travel together on upgraded clients. Older readers hold unknown kinds.
