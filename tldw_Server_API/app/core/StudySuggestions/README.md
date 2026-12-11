# StudySuggestions

StudySuggestions builds review suggestions from quiz and flashcard activity. The package adapts quiz and flashcard records into topic evidence, normalizes topic labels, builds stored snapshots, exposes actions against suggestions, and queues refresh jobs when study content changes.

## Start Here

- `snapshot_service.py` builds, stores, serializes, and refreshes suggestion snapshots.
- `topic_pipeline.py` and `topic_aliases.py` normalize topic labels and derive suggestion topics.
- `quiz_adapter.py` and `flashcard_adapter.py` extract evidence from quiz and flashcard domains.
- Related API surface: `app/api/v1/endpoints/study_suggestions.py`.
- Related tests: `tests/StudySuggestions/`.

## Responsibilities

- Extract suggestion evidence from quizzes, quiz attempts, flashcards, and flashcard review sessions.
- Normalize, alias, and deduplicate topic labels before they become suggestion keys.
- Build snapshots of study suggestions with evidence, strengths, weaknesses, and timestamps.
- Persist snapshots and expose actions such as refresh and dismissal through endpoint flows.
- Queue background refresh jobs from flashcard and quiz update paths.
- Serialize job status and snapshot responses for the study suggestions API.

## Module Map

- `snapshot_service.py` - snapshot creation, storage, refresh, serialization, and job status helpers.
- `topic_pipeline.py` - topic derivation pipeline.
- `topic_aliases.py` - topic label cleanup, aliasing, and deduplication.
- `quiz_adapter.py` - quiz evidence adapter.
- `flashcard_adapter.py` - flashcard evidence adapter.
- `actions.py` - suggestion action helpers.
- `jobs.py` - refresh job payload and enqueue helpers.
- `types.py` - shared dataclasses and types.

## Topic identity across refreshes

Unicode topic slugs use lowercase NFC text. Letters, numbers, and attached combining marks survive, and punctuation or spaces separate words. Thus `Cafe\u0301` and `Café` share the key `general:café`, while `心脏` and `肾脏` remain distinct. Keys containing Unicode use `norm-v3`. When the namespace and Unicode slug exceed the 256-character snapshot limit, the key uses `namespace:sha256:<digest>` with a digest of the complete normalized key. This preserves differences beyond the display limit. ASCII keys and aliases retain `norm-v2` and their existing fingerprints.

A saved follow-up opens using its frozen snapshot key and normalization version. On refresh, the service reuses an older follow-up when its recorded labels identify one current topic. If several current topics share the old ASCII key, each gets its own follow-up. Saved topic selections and label edits carry over to matching topic IDs. Ambiguous selections drop out and manual labels carry over.

## How It Connects

- `app/api/v1/endpoints/study_suggestions.py` exposes snapshots, refresh, and suggestion actions.
- `app/api/v1/endpoints/flashcards.py` and `app/api/v1/endpoints/quizzes.py` enqueue suggestion refresh work after study activity changes.
- ChaChaNotes provides quiz, flashcard, review-session, and snapshot storage.
- StudyPacks can create flashcards that later feed suggestion snapshots.

## Extension Points

- For a new evidence source, add an adapter beside `quiz_adapter.py` and `flashcard_adapter.py`, then wire it into `topic_pipeline.py`.
- For topic normalization changes, update `topic_aliases.py` and add focused tests in `tests/StudySuggestions/test_topic_pipeline.py`.
- For new actions, inspect `actions.py`, `snapshot_service.py`, and the study suggestions endpoint tests.
- For refresh scheduling changes, update `jobs.py` and `tests/StudySuggestions/test_study_suggestions_jobs_worker.py`.

## Testing

- `tests/StudySuggestions/test_study_suggestion_adapters.py`
- `tests/StudySuggestions/test_topic_pipeline.py`
- `tests/StudySuggestions/test_study_suggestion_storage.py`
- `tests/StudySuggestions/test_study_suggestion_schemas.py`
- `tests/StudySuggestions/test_study_suggestions_endpoints_api.py`
- `tests/StudySuggestions/test_study_suggestions_jobs_worker.py`
- `tests/StudySuggestions/test_flashcard_review_sessions.py`

## Gotchas

- Snapshot quality depends on stable quiz and flashcard anchors; adapter changes should preserve enough evidence for the UI and tests.
- Topic aliasing happens before deduplication, so alias rules can merge suggestions that originally came from different sources.
- Refresh jobs are often triggered from adjacent study modules, so enqueue failures should be handled without breaking the original quiz or flashcard operation.

## Refresh status

Polling checks the authenticated owner's Jobs queue for the newest processing refresh, then the newest queued refresh. A failed refresh can supersede a ready snapshot when it targets that snapshot or has newer activity. The snapshot lookup reads the newest active ID and creation time.

Jobs indexes new refreshes at admission and updates their lookup identity on payload replacement. The first poll after an upgrade classifies existing eligible rows for that owner and queue in transactions of up to 128 rows. It preserves job activity timestamps and producer batch receipts. Rows written by an older process enter the same repair path. Encrypted legacy payloads use the configured primary and secondary read keys. When neither can decrypt a row, the next key configuration can retry it.
