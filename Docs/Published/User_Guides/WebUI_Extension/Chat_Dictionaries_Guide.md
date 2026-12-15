# Chat Dictionaries Guide

## What This Feature Does

Chat Dictionaries let you transform text before model processing using literal or regex-based entries. Typical uses:

- Expand abbreviations (`BP` -> `blood pressure`)
- Normalize terminology (`ETA` -> `estimated time of arrival`)
- Apply style/roleplay text conventions

## Quick Start with Starter Templates

When creating a new dictionary, choose an optional **Starter Template**:

- `Medical Abbreviations`
- `Chat Speak Translator`
- `Custom Terminology`

Templates prefill example entries so you can edit instead of building from zero.

## Organize Dictionaries with Category and Tags

Use dictionary metadata fields in create/edit:

- `Category`: one broad grouping (example: `Medical`, `Roleplay`, `Product`)
- `Tags`: free-form searchable labels (example: `clinical`, `abbreviations`, `support`)

Dictionary creation and JSON import accept up to 20 distinct tags of 40 characters each. Tags are trimmed and deduplicated without regard to case. Older oversized tags appear within these limits when you read the dictionary. Reading preserves the stored values.

## Entry cooldowns during live processing

A positive cooldown applies to one entry across all chats in your dictionary catalog. For example, after an entry with a 60-second cooldown replaces text, processing that entry in another chat must wait for the same 60 seconds. The entry can run again at the exact expiry time. Set the cooldown to zero to allow immediate reuse.

Only an accepted replacement starts the cooldown. A missed match or a proposed change rejected for exceeding the token budget leaves the timer unchanged. The optional chat ID identifies the activity record.

## Keyboard Shortcuts

- `Ctrl/Cmd + N`: open **New Dictionary**
- `Ctrl/Cmd + Enter`: submit open dictionary or entry form
- `Ctrl/Cmd + Shift + V`: open validation panel and run validation (entry manager)

Notes:

- Shortcuts are ignored while typing inside text inputs/textareas.
- `Cmd` works on macOS, `Ctrl` on Windows/Linux.

## Regex Helper (Entry Authoring)

When entry type is `regex`, use these common patterns:

- `.*` means any text
- `\b` means word boundary
- `(group)` creates capture groups you can reuse as `$1`, `$2` in replacement text

Example:

- Pattern: `\bKCl\b`
- Replacement: `potassium chloride`

Regex safety:

- Client-side syntax checks run while authoring.
- Server-side validation is also used to catch unsafe patterns (including ReDoS-style risks).

## Composition (Include Other Dictionaries)

Dictionaries support include semantics through `included_dictionary_ids` (API-level metadata):

- Included dictionaries run before the including dictionary.
- Include cycles are rejected.
- Includes are validated against existing dictionary IDs. Use positive whole numbers or integer strings. Ordered lists, comma-separated IDs and JSON lists preserve the first occurrence of each ID. Fractional IDs and booleans are rejected.
- For the text processing API, omit `dictionary_ids` to use the active catalog or pass `[]` to apply no dictionaries.

This allows a base dictionary plus specialized overlays without duplicating entries.

For an ordered preview, send `dictionary_ids` to `POST /api/v1/chat/dictionaries/process`. An explicit `token_budget` limits the size of the evolving text across all selected dictionaries. A replacement that reaches the limit exactly can succeed. If a replacement would exceed the limit, processing stops and returns the text from before that replacement. Unmatched input passes through unchanged, even if it already exceeds the limit.

When the request omits `token_budget`, each dictionary uses its configured default, including applicable defaults from its included dictionaries. Activity records show the effective limit for each pass.

## Version History and Revert

Version snapshots are stored for dictionary lifecycle actions (create/update/import/reorder/clone/revert). You can:

- List history: `GET /api/v1/chat/dictionaries/{dictionary_id}/versions`
- Read one revision: `GET /api/v1/chat/dictionaries/{dictionary_id}/versions/{revision}`
- Revert to revision: `POST /api/v1/chat/dictionaries/{dictionary_id}/versions/{revision}/revert`

Revert restores the saved entry order, literal text, timing settings, and timestamps. Saved entry IDs remain valid for activity history and entry updates. Older revisions that omit an entry ID receive a new ID for that entry. If another dictionary owns a saved ID, the server rejects the entire revert.

JSON and Markdown imports publish the dictionary, entries and both revisions together. Imports are active by default. Pass `activate: false` to create an inactive dictionary that stays out of automatic text processing from its first revision.

## Export Guidance

- Use `JSON` export/import for full fidelity (metadata + advanced entry fields).
- Markdown export is useful for human-readable sharing but may not preserve every advanced field with the same fidelity as JSON.
