# ADR-159 — Native Prompt Library exchange

Accepted December 10, 2026 for TASK-12464.15. The paired Chatbook design is ADR-381, Manual sync for Prompt Library artifacts.

The authenticated user's Prompt Library owns the synced UUID and current artifact. Its SQLite database is also the product owner when PostgreSQL supplies authentication. The web **Prompts → Home library** and the ordinary Prompts REST endpoints read and edit these rows. Prompt Studio and browser-local custom prompts have independent storage and lifecycle. [Prompts workspace boundaries](147-prompts-workspace-ia-canonical-library-sync-and-ecosystem-boundaries.md)

Advertise `prompt_artifacts_v1` for per-device selection on a personal trusted home. Persist the native artifact change, its authored revision and its conditional-write receipt in the same transaction. Include keyword-only revisions and recoverable Trash in the exchange. Compare full ancestry after a restored backup. A matching UUID on first link or a branch that has diverged requires a device review. Distinct UUIDs cannot acquire each other's active name.

Preserve original definition text and both text lanes, including null and empty strings. Both products have a schema version 2 recipe. The definition identifies which editor can change it. Other readers show the authored text, preserve the definition and permit metadata edits. Each product retains its own historical snapshots and may restore a snapshot as a new edit to the current artifact. Runtime recipe inputs and execution results stay outside this contract. [Native exchange](../../tldw_Server_API/app/core/DB_Management/prompt_artifact_exchange.py) · [Prompt Library routes](../../tldw_Server_API/app/api/v1/endpoints/prompt_artifact_sync.py)
