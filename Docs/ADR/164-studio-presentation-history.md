# ADR-164 — Research Studio presentation version history

**Status:** Accepted

**Date:** 2026-12-11

**Backfilled from:** not backfilled

**Decision owner:** Research Studio workspace owner

**Related task:** TASK-12464.16.9 and Chatbook TASK-1602.16.9

**Related spec/plan:** [Studio files](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/sync-v2.md#research-studio-files) and [editable presentations](163-editable-studio-presentations.md)

## Decision

Save the version history inside the workspace JSON presentation. The initial saved deck is version 1. Each distinct saved project state adds one version. A restore saves the chosen state as the new current version, keeping intervening versions available. A repeat save of the current state adds no duplicate. Version numbers describe the order in the chosen project history. The independent card revision still guards writes, including restore. Card metadata, source links, PDF and PPTX files, drafts and the separate Slides library and its own revisions are outside this history.

## Context

Several edits can happen between syncs. The current file, native card revision counters and transfer receipts alone cannot recover those intermediate slides. A card referencing a saved Slides version starts with that exact projection. Existing standalone JSON projects start with their current contents. There is no reconstruction of previously discarded saves.

## Contract

Keep current slides and their referenced assets at the top level. When present, `history.versions` is a nonempty array of prior decks in oldest-first order, each containing only title, optional description and theme, and ordered slides. A prior slide may reference a current asset or one in the optional `history.assets` map. Store each digest once across both maps. Validate every version, media type, link and digest. Reject nested history, extra assets and incomplete projects. Keep the combined structure within 4 MiB and the complete file within 128 MiB. Reject an oversized save without trimming versions.

Construct or check the extension of the current history under the existing owner write guard. Replication installs the validated whole file exactly once. A conflict requires review of the whole project, including its history. Do not splice competing lists by version number. Ordinary presentation copies should contain only current slides and current media.

## Alternatives considered

Local card audit rows omit edits from other devices and have unrelated version numbers. Separate per-version transfers need a commit protocol to ensure every version and asset arrives together. Full nested files repeatedly encode large identical media.

## Consequences

The existing Studio files enrollment includes prior text and unlinked media, including in owned shared workspaces. Removing a slide or link is reversible and does not erase prior versions. The authorized project file carries all versions. Clients unable to validate history must hold the file for upgrade. Restore does not change access grants or write to a separate Slides project.
