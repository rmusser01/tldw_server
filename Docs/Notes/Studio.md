# Notes Studio edits and diagrams

`POST /api/v1/notes/{note_id}/studio/regenerate` accepts the note's current `expected_version` and an optional `current_markdown`. Omit `current_markdown` to rebuild from the saved note. An explicit empty string clears the sections and keeps the note title.

Text before the first section becomes an Introduction when the note also has section headings. If Introduction already exists, Studio uses the first available numbered heading, starting with Introduction 2, so the existing section keeps its identity and diagrams. Headings inside fenced or indented code stay in their section. A cue item that starts with code remains a separate item.

When an author renames a heading, a unique unchanged body identifies the original section and preserves its kind and ID. Regeneration keeps a saved diagram when its selected sections still have the same IDs, order, titles, kinds, and content, including stored whitespace. Renaming, editing or removing a selected source clears the diagram so you can generate it again.

`POST /api/v1/notes/{note_id}/studio/diagrams` generates from the selected section IDs. Each ID may contain up to 128 characters, including spaces. Studio matches exact stored IDs first. When the companion or sidecar changes during generation, the request returns HTTP 409. Fetch the current state at `GET /api/v1/notes/{note_id}/studio` before retrying. If the diagram adapter reports a generation error or yields an empty diagram, the request returns HTTP 400 and the last accepted diagram remains available. With no provider selected, the built-in generator supplies a deterministic diagram.

Historical sidecars that the database migration flagged for repair retain their original contents. Studio returns HTTP 409 for a regeneration or diagram request until that record has been repaired.
