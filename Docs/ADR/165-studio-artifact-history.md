# ADR-165 — History and restore for saved Research Studio outputs

**Status:** Accepted

**Date:** 2026-12-11

**Backfilled from:** not backfilled

**Decision owner:** Research Studio workspace owner

**Related task:** TASK-12464.16.10 and Chatbook TASK-1602.16.10

**Related spec/plan:** [Studio exchange](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/sync-v2.md#research-studio-files), [files](161-research-studio-files.md) and [presentation history](164-studio-presentation-history.md)

## Decision

Keep an ordered history of distinct, completed Studio snapshots on the same workspace card. Cover summaries, reports, comparisons, flashcards, quizzes, audio and video overviews, generated images, PDF and PPTX presentations. JSON presentation projects retain their existing embedded deck history. The first available saved snapshot is version 1. Start with the current eligible output on upgrade. Never publish private server audit rows retroactively.

The current native card revision guards preview and restore. Restore an older saved state as a new draft revision, retaining intervening versions. Repeating an identical state adds no duplicate. Include title, rendered content and type, summary, preview, structured items, source coverage, mapped references and verified file descriptor if any. Keep access, review state, independent exports, generation settings, publication handles, learner records and specialist owners outside the portable history. Respect the current owner, workspace, draft, redaction and visibility checks. Removal still exchanges only a tombstone.

## Context

Several saves can happen before the next exchange. Native counters and transfer receipts cannot reconstruct those states. Server audit entries can contain internal or sensitive fields. A previous file must remain available after replacement and must be bound to the same owner and card.

## Contract

A live Studio record may include a nonempty `history` list of prior artifacts in oldest-first order. Require the same kind and validate every snapshot and translated reference like the current artifact. Keep the complete record within 4 MiB. Keep each original within 128 MiB, and distinct originals within the existing 256 MiB staging budget. Refuse overflow without dropping versions. Older readers that cannot validate a timeline must hold it for upgrade. Use the existing separate Studio files selection and authenticated transfer. Send each digest once, current first then first use in history. Bind every chunk to its ordered manifest and conditional mutation or observed head. Commit the complete verified record with the receipt. Retry cannot append duplicate states. A review decision selects the entire timeline, including prior media.

Chatbook stores prior snapshots in the existing workspace artifact JSON and retains referenced chunks in the same transaction. The server stores owner-private history alongside the native workspace artifact, separate from client-writable metadata. Both sides translate source and Media identities through the acknowledged workspace association when exchanging. Missing or conflicting dependencies hold the affected record.

## Alternatives considered

Replaying native audit logs would expose local-only data and couple unrelated version numbers. Embedding binary data in every revision would duplicate originals and exhaust the scan budget. Independent version transfers would permit partially visible history after interruption.

## Consequences

Studio sync includes prior content for enrolled owners, including their shared workspaces. Replacing a file retains its old bytes. Ordinary exports still contain the selected current output. Existing clients need the history contract before exchanging revised cards. Restore does not run a generator or publish to another library.
