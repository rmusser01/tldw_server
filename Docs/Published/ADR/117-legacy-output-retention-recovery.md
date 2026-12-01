# ADR-117 — Resume admitted output retention cleanup from its owner row

**Status:** Proposed

**Date:** 2026-11-30

**Decision owner:** Collections and Outputs maintainers

**Related task:** TASK-15721.1121

## Decision

For manual and scheduled legacy retention purges, Collections keeps the original owner and output ID until the requested file and history effects complete. A nullable field on the output records the admitted request, its file identity and a unique token. Every later manual or scheduled purge resumes that work under the first request’s options.

## Context

Removing a file, updating TTS history and committing a Collections deletion can fail independently. A scan can also race with a valid retention extension. Collections and Media can use the same SQLite file, different databases or a shared PostgreSQL backend.

## Consequences

The purge rechecks the current deadline under a row write lock before admitting work. A retention extension that commits first protects the output. Admission hides the output from ordinary reads and clears the selection deadlines, so passive read-time retention cannot drop the retry locator. The ID continues to identify the same output through completion. Audiobook usage is adjusted once in the admission transaction.

A file is unlinked only if the request asked for removal and the regular file still matches the original identity under the owner’s output directory. A missing file already satisfies removal. Cooperating retention workers serialize decisions about a shared owner filename. A deliberate keep transfers protection for that exact file generation to the other current references. When all of them request removal, the last responsible worker unlinks it once. Transient filesystem errors before identification leave the live deadline available for fresh admission or renewal. An unsafe path retains its locator. A later sweep preserves a changed file identity. External programs writing directly to the directory do not participate in the database lock.

Scheduled cleanup also clears the original TTS artifact links. It bounds delivery by the linked history IDs before rechecking the output token. This protects new history if a competing worker finishes and SQLite reuses the output ID. Additional links observed after delivery leave the original output available for another sweep. The Media update runs outside the Collections write transaction, including deployments that colocate the tables. Only the worker that deletes the original row reports its removal.

This rule governs retention in the legacy output store. The draft Reading ownership and output-file journal in [PR #2903](https://github.com/rmusser01/tldw_server/pull/2903) remains responsible for its activated storage namespaces and owned Reading artifacts.

## Alternatives considered

A best-effort unlink after hard deletion loses the locator on failure. Keeping a live row throughout exposes missing bytes after partial failure and allows a later request to change the first request’s effects. A separate generic operation journal duplicates the prospective publication authority and requires migrating independent writer operations.
