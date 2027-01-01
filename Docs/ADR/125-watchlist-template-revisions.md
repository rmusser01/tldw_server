# ADR-125 Publish Watchlist template revisions through one index

**Status:** Proposed
**Date:** 2026-12-02
**Backfilled from:** None
**Decision owner:** Watchlists maintainers
**Related tasks:** TASK-15721.1491 and TASK-15721.1492

## Decision

Keep templates in `WATCHLIST_TEMPLATE_DIR`. Publish a revision by atomically replacing its template's `<name>.meta.json` index after writing the body. Each version header records its number, format, description, timestamp and the SHA-256 digest of its UTF-8 bytes. Bodies are named by digest within each template, so an earlier reader cannot retrieve different bytes after a deletion and recreation. A native file lock serializes edits, first-time upgrades and deletion for each name across server processes.

## Context

An edit could publish a body before its version and description. A format change could remove the previous body first. Two editors could also allocate the same version. The legacy sidecar embedded historical bodies, so listing available versions read the complete history.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Lock and replace the legacy body and sidecar individually | A server interruption between renames still exposes a mixed revision. |
| Publish the complete history in a single JSON file | Header queries must read historical bodies and each edit rewrites those bytes. |
| Store templates in a database | Moving the configured file store into a database adds a migration and changes backup tooling. |

## Consequences

Back up the entire template directory, including hidden files. The index is the commit point. A failed edit can leave a staged body that readers ignore. A retry can reuse its version number. Deletion removes the committed index and revision bodies under the same lock.

Raw Markdown/HTML templates and legacy sidecars remain readable. On the first available read of a single-format template with inline history, or the next edit to a legacy template, the server stages its existing bodies and preserves their revision numbers, descriptions and timestamps. A read-only directory can continue using the legacy representation. Existing raw files stay in place so readers that already opened the old metadata can finish. After conversion, make edits through the template API and stop older server processes before upgrading a shared directory.
