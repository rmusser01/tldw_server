# Wave 14 log: Notes Graph, Notes and Chatbooks data (2026-12-11 to 12-12)

Wave 14 is in "Waves 12–17: finishing the workstream" in
`../2026-11-12-ux-burndown-plan.md`. It is mostly backend. Its one frontend
change, the Graph toolbar's Updated filter, doesn't touch the #3132 drafts'
files. Two lanes (14A and 14B) were built in parallel from `44a07ccc53` and
joined one commit at a time. Two review rounds followed, then the gates.

Per the plan's process rule, this log doesn't change the plan's Status table
or decisions.

## 14A: the Notes Graph

- **W7-2: the graph is built off the event loop** (`256faf949a`, fixed in
  `fdb184bf50`).
  - `/graph` and `/neighbors` now run `generate_graph` in a worker thread.
  - The worker releases a checkout only if it took the checkout itself: on
    Postgres, when no ChaCha operation is open.
  - Inside a request, the worker shares the request's `ConnectionState`, and
    the middleware returns that state.
  - On SQLite, the worker thread keeps its connection, as `notes.py`'s
    `_run_db_call` does. That avoids a WAL checkpoint on every request.
- **#3558: filtering the graph by date** (`5f1de0b9a7`, `56f1bf02bd`, fixed
  in `f7d0e1e26e` and `3fcac872f2`).
  - **Query parameters.** No query string could carry the nested
    `time_range`. It is replaced by flat `time_start` and `time_end` query
    parameters on both routes.
    - A bound without an offset is read as UTC.
    - A reversed window, a bound outside the UTC range, or the old
      `time_range*` spellings get a 422.
  - **Seeding.** A graph with no seed note over the All-notes cap is seeded
    from the newest notes in the window. On Postgres, that query is limited
    to the owner.
  - **Response.** A windowed response echoes `time_filter`.
  - **Semantic filter.** The projection filter compares instants:
    `julianday` on SQLite and `timestamptz` on Postgres.
  - **The Updated filter.** The toolbar gains an "Updated" filter (Any time,
    past week, month, 3 months, year).
    - It works alongside the tag filter and over the cap.
    - On a server that can't filter by date, it turns itself off with a
      notice, and never shows a filter as active when the server ignored it.

## 14B: Notes and Chatbooks data

- **W5-4 and W5-5: semantic records** (`a46ba28580`, extended in
  `9221637866`).
  - A change that only moves a note's version keeps the note's semantic
    vectors. The indexed chunks are rebound to the new version with a
    compare-and-swap in the note write's transaction.
  - During a rebuild, the active generation (the one being searched) also
    advances.
  - Any change to the title or body still re-embeds the note.
- **W5-6: single-tag link and unlink** (`b0e6a51b89`, fixed in
  `bb8a4b85e4`).
  - Outside Sync v2, the routes now advance the note's version, but only
    when the set of links actually changed.
  - They do it with an in-place `version = version + 1` in the relink's own
    transaction, so a concurrent edit no longer turns a relink into a 409.
  - Under Sync v2, these routes still record a `notes.keyword_link`
    relationship. Advancing the note's revision there is Wave 12c's work.
- **W7-9c: shorter list payloads** (`fc17a4affb`, `24692f3260`).
  - The notes list and search take `content_preview_chars` (0–10,000) to cut
    each body. Search snippets are still built from the whole body.
  - Every listed note carries `content_truncated`.
  - The descriptions say: fetch the note before editing it, and never save a
    cut body back.
- **W5-3: Chatbooks conflicts by id [42]** (`11e772c84d`, refined in
  `275ab0c01a` and later).
  - In every format version, an archive chat that has an id now conflicts
    only with the local chat that has that id. Before, chats were matched by
    title unless the archive was format 1.1 or later.
  - Two different chats that share an automatic title no longer collide.
  - **Re-imports.** Imported chats get new local ids, so importing the same
    archive twice would duplicate every chat. When the id doesn't match, the
    importer therefore also checks the owner's live chats with the same
    title (up to the 20 newest). A re-import must match the ordered roles,
    text and bundled images. The importer checks image MIME types and
    SHA-256 digests after the text matches, so identical captions can
    accompany different photos. Legacy chats without ids still match by
    title within the importing account. Both lookups use the conversation
    store (TASK-16363).
    - Chats created earlier in the same import never count.
    - One local chat can't match two archive chats.
  - **Why ids aren't kept** (recorded here as part of decision 42). A chat's
    id is its Sync v2 identity:
    - a reused id could alias history that the Sync log has for a purged
      chat, or for a chat another dataset holds;
    - on Postgres the id is a primary key shared across owners;
    - the existing id-keeping import already refuses while Sync v2 is
      active.

    A provenance table would be the complete fix. It can come after Wave
    12's migrations.

## Review

- **First review: "with fixes".**
  - CRITICAL: on Postgres, the off-loop build released the request's shared
    connection state, so every semantic graph silently came back as
    `vector_unavailable`.
  - Re-importing an archive duplicated every chat, even under SKIP.
  - The OpenAPI artifacts had not been regenerated.
  - Minor items: the semantic window compared text, out-of-range bounds gave
    a 500, only one generation advanced, a relink could give a 409, and
    there was no truncation signal.
- **Second review, of the fixes: "with fixes".**
  - Chats created earlier in the same import could be matched by later ones
    and skipped silently. Fixed in `ad1f2f2513`: chats this run wrote are
    excluded from the fingerprint match.
  - Minor items:
    - fork lineage after a fingerprint skip (`f69a369d3f`);
    - the missing job warning (`e66ff9556b`);
    - a stale comment (`e24aafcd3a`);
    - the `content_truncated` schema, now required (`fde06d2c3e`);
    - `notes_graph_suggestions.py` still closing the request's connection,
      now through `_release_worker_checkout` (`1e35d69ad5`).
- **Third review, of those fixes: "ready to merge".** Minor items:
  - **Twin chats paired crosswise on a re-import** (`1323187d8d`). Within
    the 20-chat window, the oldest match now wins, so each twin pairs with
    the copy it made.
  - **A fork's message link was lost when its parent was skipped by id**
    (`83398a34fe`, existed before). The fork keeps the archive's message id
    when that message belongs to the parent chat that was kept.
  - **The title-only path ignored chats this import wrote** (`5436217298`,
    existed before). In an archive without chat ids, a second chat with the
    same title was skipped or renamed. A chat this import wrote no longer
    counts as the conflict.

Every fix has a regression test that failed first.

## API

- **Changed parameters and fields.**
  - `/notes/graph` and `/notes/graph/neighbors`: new `time_start` and
    `time_end` query parameters, and `time_range` is gone (the `TimeRange`
    schema goes with it). The neighbors GET body loses `time_range`.
  - The notes list and search: `content_preview_chars`, and a new
    `NoteListItem` with `content_truncated`.
- **Regenerated artifacts** (`30892d927e`). The OpenAPI artifacts were
  regenerated once. The seven new entries in `paths.d.ts` are routes dev
  already had but whose path union was never regenerated; exporting the
  unchanged base gives the same seven.

## Gates

Python 3.12 on SQLite and Postgres. The base is `44a07ccc53`, run in
another worktree. The machine was under heavy load from other projects
throughout.

- **Backend suites on the final head** (`5436217298`):

  | Suite | Result |
  |---|---|
  | Notes_Graph | 1649 passed, 1 failed |
  | Notes | 561 passed, 4 failed |
  | Notes_NEW | 649 passed |
  | ChaChaNotesDB | 1497 passed, 1 failed |
  | Chatbooks | 660 passed, 1 failed; 127 rerun serially, all passed |
  | Chatbook e2e and integration | 14 passed, 9 skipped, 7 failed |
  | OpenAPI contract artifacts | 25 passed |
  | `tests/lint` | 16 failed |

  Every failure also fails on the base:
  - **Notes Graph:** the local pgvector extension's version is refused.
  - **Notes:** `test_notes_api_integration.py`'s list and search mocks
    predate Wave 10's `pinned_first` argument.
  - **ChaChaNotesDB:** a Postgres migration-authority test hits a schema
    check first.
  - **Chatbooks:** `test_native_conversation_metadata_write_failure_rolls_back`.
  - **e2e:** the Sync v2 restore and full-account media round-trip tests.
  - **lint:** the 16 failures have the same names on the base.
- **Postgres reachability.** Under that load, the test plugin's 1.5-second
  reachability probe sometimes missed, and every Postgres test in that
  worker then errored. Those files were rerun serially.
- **Frontend:**
  - shared hooks and `lint:ui` are clean;
  - `tsc` gives 41 ui errors and 0 web errors, the same file by file as the
    base, and the same again after the OpenAPI regeneration;
  - the Notes-scoped Vitest run passed all 3372 tests;
  - the extension's duplicate-key and locale-coverage checks pass.
- **pre-commit** over `44a07ccc53..HEAD` passes.
- **Merge:** the branch merges cleanly with dev (`c347e1c797`), whose new
  commits since the base are UI-only and don't touch the API.

## Left open

- **Provenance table.** A source-id record for imported chats would
  replace the fingerprint fallback. It needs a ChaChaNotes migration and
  should come after Wave 12's.
- **Synced metadata.** A synced update that changes only a note's metadata
  still leaves its semantic record on the old version, through the Sync
  apply path. That belongs to Wave 12c.
- **Revisions under Sync.** Under Sync v2, link and unlink don't advance the
  note's revision (also Wave 12c).
- **Payload cut.** `content_preview_chars` cuts bodies at the endpoint, so
  the database still reads whole bodies.
- **SQLite index.** The window query uses `julianday(...)`, which can't use
  `idx_notes_last_modified` on SQLite. That is fine at per-user scale.
- **Hand-built archives.** Only manifest keys are claimed before chats are
  matched, not each chat's own `id`. An archive whose keys differ from its
  chat ids could let an earlier twin take, by fingerprint, the local chat a
  later chat owns by id. The exporter keys chats by id, so real exports
  aren't affected.
- **Twins written in the same millisecond** have equal `created_at`, so
  they pair by id.
- **Large imports with one shared title.** The candidate query's limit grows
  with the number of chats in the import, so many chats titled, say, "New
  chat" read O(n²) id rows in total.
- **`notes_semantic_index.py:171`** still closes its connection per request.
  That existed before this wave and isn't on the paths Wave 14 changed.
- **Closing issues.** #3558 is closed by hand after the merge, because `dev`
  isn't the default branch.
