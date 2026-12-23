# ADR-342 Scope Watchlist template revisions to the authenticated account

**Status:** Proposed
**Date:** 2026-12-13
**Backfilled from:** None
**Decision owner:** Watchlists maintainers
**Related task:** TASK-15721.1490
**Related spec/plan:** [Template revisions](125-watchlist-template-revisions.md) and [Watchlists API](../API-related/Watchlists_API.md)

## Decision

In multi-user mode the server stores every editable Watchlist template, its sidecar, revision bodies and lock under `WATCHLIST_TEMPLATE_DIR/.owners/<numeric user ID>/`. It gets the ID from the authenticated account or the scheduled briefing owner. The release defines the shared read-only templates. Only an operator deploying a reviewed release can change them.

## Context

The writable root historically held both shipped defaults and custom files. Neither a filename nor the presence of a copy in an account's Collections database identifies the author. Publishing the contents of that root or assigning them to the first reader would expose bodies, history and composer metadata. [ADR-125](125-watchlist-template-revisions.md) governs how each directory publishes revisions.

## Alternatives considered

| Option | Reason for rejection |
| --- | --- |
| Treat root files with familiar names as published | A prior edit can replace the content under a shipped name. |
| Import every file into each account | This distributes the same private content to unrelated users. |
| Allow an account administrator to modify shared files | The current API has no explicit privilege for publishing a reviewed shared template. |

## Consequences

Account IDs must remain stable across restores. Backups must include hidden directories and files. Multi-user Collections seeds only from the release catalogue and gives those copies distinct provenance. Editing a personal Collections copy has no effect on the shared catalogue.

Older Collections rows with `seeded_from` set to `watchlists_templates` remain in place and are hidden in multi-user mode, including prior local edits to those imports. They still reserve their Collections names. A published Watchlist template remains available through the Watchlists API. Independent personal Collections rows retain their normal visibility. This change cannot recall copies in previously generated reports.

## Deployment and rollback

1. Stop all workers and back up the configured directory, including hidden entries, and the Collections databases. Use the same root and account database across workers. Never run old and new workers against the same directory during migration.
2. Multi-user mode ignores ownerless root files. Leave records with uncertain authorship untouched. Confirm an owner from independent records before copying anything. Resolve any collision with a published or existing private name before copying.
3. With workers stopped, create the verified account's `.owners/<ID>/` directory with service-only permissions. Copy the chosen template's raw `<name>.md` or `<name>.html` if present and all its `.<name>.*.rev` files. Copy `<name>.meta.json` last if present. Keep the originals. Never copy a lock. Verify the current and earlier versions as that account after restart.
4. To undo an individual migration, stop workers, preserve any new private edits in a separate backup, then restore that account directory from the pre-migration backup. To return to single-user mode, first restrict access to the sole operator. Single-user mode continues using the original root and can read the old Collections rows. Preserve the private subdirectories for a future return to multi-user mode.
