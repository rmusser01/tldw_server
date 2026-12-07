# Reference Manager Import Sync Design

This is the canonical design-doc location for the reference-manager import/sync feature.

The fuller working specification and implementation plan remain in:

- `Docs/superpowers/specs/2026-03-30-reference-manager-import-sync-design.md`
- `Docs/superpowers/plans/2026-03-30-reference-manager-import-sync-implementation-plan.md`

The feature adds a provider-neutral reference-manager integration layer, starting with Zotero, so users can link an account, select collections as sources, and continuously import newly added references into workspace storage with metadata fidelity and non-destructive local retention.

The importer checks the provider binding, DOI and content hash in that order. When all three miss, it compares the title, first author and year against the latest active version of each active media item in the owner's catalog. It reads candidates in pages ordered by descending media ID, so simultaneous exact metadata matches resolve to the largest ID. Older records participate directly from their stored metadata. A missing metadata title falls back to the media title.

Metadata comparisons ignore case, Latin accents, and differences in punctuation or whitespace between words. They preserve letters and significant marks in other scripts. A fingerprint requires all three fields.
