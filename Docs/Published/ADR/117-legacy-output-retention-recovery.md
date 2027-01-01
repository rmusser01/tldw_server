# ADR-117 — Resume admitted output retention cleanup from its owner row

**Status:** Proposed

**Date:** 2026-11-30

**Decision owner:** Collections and Outputs maintainers

**Related task:** TASK-15721.1121

## Decision

For manual and scheduled legacy retention purges, Collections keeps the original owner and output ID until the requested file disposition and cleanup of links from live TTS history entries complete. A nullable field records the admitted request, its file identity and a unique token. Every later purge resumes that work under the original file policy.

## Context

Removing a file, updating TTS history and committing a Collections deletion can fail independently. A scan can also race with a valid retention extension. Collections and Media can use the same SQLite file, different databases or a shared PostgreSQL backend.

## Consequences

The purge rechecks the current deadline under a row write lock before admitting work. A retention extension that commits first protects the output. Admission hides the output from ordinary reads and clears the selection deadlines, so passive read-time retention cannot drop the retry locator. The ID continues to identify the same output through completion. Audiobook usage is adjusted once in the admission transaction.

A file is unlinked only if the request asked for removal and the regular file still matches the original identity under the owner’s output directory. A missing file already satisfies removal. Cooperating retention workers serialize decisions about a shared owner filename. A deliberate keep transfers protection for that exact file generation to the other current references. When all of them request removal, the last responsible worker unlinks it once. Transient filesystem errors before identification leave the live deadline available for fresh admission or renewal. An unsafe path retains its locator. A later sweep preserves a changed file identity. External programs writing directly to the directory do not participate in the database lock.

Both purge entry points clear links from the affected owner’s live TTS history entries. A noncreating Media session verifies whether a SQLite database and native history table already exist. An absent store or table satisfies this step for an output with no previously observed history. Database and permission errors defer disposal. Once a live link has been observed, the cleanup records that fact before delivery and waits through a disappearing database or table. A bounded history update and recheck of the output token protect new history if a competing worker finishes and SQLite reuses the output ID. Additional links observed after delivery leave the original output available for another sweep. The Media update runs outside the Collections write transaction, including deployments that colocate the tables. Only the worker that deletes the original row reports its removal.

This rule governs retention in the legacy output store. The draft Reading ownership and output-file journal in [PR #2903](https://github.com/rmusser01/tldw_server/pull/2903) remains responsible for its activated storage namespaces and owned Reading artifacts.

## Alternatives considered

A best-effort unlink after hard deletion loses the locator on failure. Keeping a live row throughout exposes missing bytes after partial failure and allows a later request to change the first request’s effects. A separate generic operation journal duplicates the prospective publication authority and requires migrating independent writer operations.
