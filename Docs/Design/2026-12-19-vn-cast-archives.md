# Two-character VN backups (TASK-16050.3)

1. Export a tldw.vnpack.v2 file with stable lead and guest keys, original IDs for remapping only, and per-sprite membership. Keep shared assets, variant metadata, bytes and the v2 runtime manifest. Validate the same structure during preview. V1 remains the single-actor format.
2. Restore into a new pack. Require an explicit existing local lead and guest, confirm both in the destination database before staging and at publication, and bind resumed imports to the original mapping. Reuse checksum validation, hidden checkpoints, review semantics and cleanup. Reject updates to existing casts and embedded character creation to avoid guessing identities.
3. Offer both target IDs in the workbench, retain the selection in retry receipts and test remapping, missing actors, duplicates, mismatched formats, recovery and v1 behavior.

ADR check. ADR required: no. ADR-020 and ADR-094 govern the existing owner-local database and Jobs publication. The new version of the backup follows the explicit remapping design in 2026-12-17-vn-pack-cast.md without changing authority, persistence or worker ownership.
