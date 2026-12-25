# Flashcards

The Flashcards module supports study-card import/export and scheduling helpers,
including Anki APKG packaging, structured Q&A import, asset references, SM-2 and
FSRS schedulers, and study assistant utilities. API CRUD lives in the
flashcards endpoint and DB adapters; this package holds portable card logic.

## Creating cards through MCP

`flashcards.create` and `flashcards.create_bulk` accept a front and back without a deck in an unscoped session. In a workspace, supply a deck that belongs to that workspace. Each card accepts up to 50 tags of up to 64 characters each. The card and its keyword links commit together, including the entire batch for bulk creation. Both `flashcards.tags.get` and the REST tags endpoint return the stored keyword spelling.

## Start Here

- APKG import/export: `apkg_importer.py` and `apkg_exporter.py`.
- Scheduling: `scheduler_sm2.py` and `scheduler_fsrs.py`.
- Structured imports and study helpers: `structured_qa_import.py`,
  `study_assistant.py`, and `asset_refs.py`.
- API endpoint and schemas: `app/api/v1/endpoints/flashcards.py`,
  `app/api/v1/schemas/flashcards.py`, and `app/api/v1/schemas/study_packs.py`.
- Tests: `tests/Flashcards/` and `tests/StudyPacks/`.

## Responsibilities

- Convert flashcard rows into Anki-compatible `.apkg` collections.
- Parse supported `.apkg` exports back into server-side cards/decks.
- Normalize structured question/answer imports.
- Compute review scheduling metadata for SM-2 and FSRS-style flows.
- Resolve card asset references without coupling card logic to storage internals.

## Review scheduling

FSRS decks use the FSRS-6 default weights in py-fsrs 6.3.3. A review updates
stability and difficulty using the rating and time since the previous review.
The deck's target retention determines the interval, bounded by its maximum.
Optional fuzz spreads due dates deterministically by card UUID and interval.
The due queue, cram list, and saved rating use the same calculation.

Existing cards keep their stored stability and difficulty. Cards without memory
bootstrap from their scheduling snapshot on first review. The saved state includes
the model version and predicted retrievability on the scheduled due date.
New, learning, and relearning cards continue to use the deck's shared steps.

## Module Map

- `apkg_exporter.py` creates Anki collection SQLite files and ZIP packages.
- `apkg_importer.py` reads Anki packages and normalizes notes/cards.
- `structured_qa_import.py` validates structured text/JSON card imports.
- `scheduler_sm2.py` and `scheduler_fsrs.py` compute review state transitions.
- `study_assistant.py` contains service helpers for study sessions.
- `asset_refs.py` validates and normalizes media references on cards.
- `flashcard_schemas.py` holds the flashcard generation request models, re-exported by
  `app/api/v1/schemas/flashcards.py`.

## How It Connects

- The flashcards endpoint owns HTTP shape, AuthNZ dependencies, and DB access.
- REST and MCP edits that change the model or front validate the resulting card.
  A cloze front must contain a numbered deletion marker such as `{{c1::answer}}`.
- MCP `flashcards.decks.list` reports the total for the active owner, workspace
  and deletion filters. On the final page, `has_more` is false and `next_offset` is null.
- StudyPacks can generate flashcards and enqueue background study-pack jobs.
- File/asset storage is handled by adjacent storage and DB modules, not by the
  APKG helpers directly.

## Study assistant history

Flashcard and quiz-question contexts read the newest eight messages by default and present them in chronological order. In the Python context builders, zero requests an empty history and a negative limit requests the complete thread. The ordinary storage pagination method starts at the oldest message.

Both response routes generate the reply before opening the turn's write transaction. The user message, assistant message and updated thread are published together. Each successful pair increases the thread's message count and version by two. Concurrent requests may generate replies from the same history. An expected version lets only the matching turn publish and produces HTTP 409 when another writer has advanced the thread. A failure to save either message keeps the prior thread intact so the client can retry with its original version.

## Extension Points

- Add import formats in `structured_qa_import.py` or a new focused parser module.
- Add scheduler variants behind explicit scheduler names and deterministic tests.
- Add APKG media support by extending `asset_refs.py` and the APKG pack/unpack
  paths together.

## Text import limits

`POST /api/v1/flashcards/import` accepts delimited text. Its optional header
and blank lines do not count toward `FLASHCARDS_IMPORT_MAX_LINES`. The JSON
upload endpoint at `/api/v1/flashcards/import/json` accepts an array, an object
with an `items` array, or one JSON record per nonblank line. Both endpoints
count each attempted record, including invalid records, and return one
truncation error when more records are present. TSV errors use physical line
numbers. JSON errors use one-based record indices.

`FLASHCARDS_IMPORT_MAX_BODY_BYTES` limits each complete HTTP body to 64 MiB
by default, including multipart framing. Exceeding it returns HTTP 413. The
effective value is available as `max_body_bytes` from
`GET /api/v1/config/flashcards-import-limits`. JSON uploads must use UTF-8.
Invalid card fields yield a row error while other valid cards can import.
`FLASHCARDS_IMPORT_MAX_FIELD_LENGTH` measures UTF-8 bytes. For a list of
tags, the budget includes one space between adjacent tags.

## Importing APKG archives

`POST /api/v1/flashcards/import/apkg` skips invalid notes and reports their
indices in `errors`. The server validates referenced images before writing.
`FLASHCARDS_APKG_MAX_MEDIA_BYTES` limits both mapped archive bytes and the
total image bytes stored for accepted cards. An image used in multiple fields
of one card counts once. Each additional card gets its own copy.

The accepted cards, new decks, images and tag links commit together. Invalid
archive or media content returns HTTP 400. A database write failure rolls back
the import, so retrying a failed write leaves no partial set to clean up.
Uploading a successfully imported archive again creates additional cards.

## Testing

- APKG package behavior: `tests/Flashcards/test_apkg_exporter.py` and
  `tests/Flashcards/test_apkg_importer.py`.
- Endpoint/DB behavior: `tests/Flashcards/test_flashcards_endpoint_integration.py`
  and `tests/Flashcards/test_flashcards_db_assets.py`.
- Scheduling and imports: `tests/Flashcards/test_scheduler_fsrs.py`,
  `tests/Flashcards/test_flashcards_scheduler_schema.py`, and
  `tests/Flashcards/test_structured_qa_import.py`.

## Gotchas

- APKG generation builds a SQLite collection inside a ZIP archive; keep file
  handles and temporary paths scoped tightly.
- Large decks can use substantial memory. Add streaming/temp-file coverage before
  expanding media-heavy export paths.
