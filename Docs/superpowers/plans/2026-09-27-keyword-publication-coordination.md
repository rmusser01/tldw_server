# Keyword Publication Coordination Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Remove the real workspace auto-tag/keyword-merge race with one product DB publication boundary and preserve canonical identity, transaction, and Sync contracts.

### December 14 integration checkpoint

1. **Backend reconciliation (local checkpoint):** integrate `25533c141b1` on
   `651e415f89a`. Preserve the default personal profile and Notes restore
   barrier, the conversation intent journal and deferred checkpoints. Only
   the fenced journal and its recovery may share a product publication.
   Verify local rollback, journal retry and Workspace isolation on SQLite
   and native PostgreSQL.
2. **Draft integration (pending):** retain PR #3020 head `332a95cd288` as
   an ancestor, including message, metadata and settings fences. Reconcile
   canonical Workspace APIs, generated contracts and UI state against dev.
   In particular, port the content-write lock and deletion checks to
   `chacha/workspace_store.py`, not the retired ChaCha facade methods.
   Check source create/update/review/delete/selection/reorder, artifact
   create/export-reference/update/delete and note create/update/delete.
   Retain transaction-connection validation for message writes. Test both
   orders of admission versus deletion and reject a borrowed checkout.
3. **Combined acceptance (pending):** repeat database, clone, deletion and
   affected frontend checks on the combined tree. Recheck remote ancestry
   and head before any push. Do not enable routes or discard either input.

**ADR assessment:** [ADR-312](../../ADR/312-converge-native-notes-chat-sync-histories.md)
and [ADR-313](../../ADR/313-permanent-notes-purge-barriers.md) continue to govern
native Sync and purge barriers. Incoming publication and capture records are
renumbered 319 and 320 to avoid collisions on dev. No additional decision
is needed for the integration.

**Architecture:** A private ChaCha coordination context owns fresh transactions or joins already-admitted ones. PostgreSQL uses existing Notes dataset authority fencing before a stable owner/schema advisory lock; SQLite retains per-file writer serialization. Overlapping identity, relationship, projection, and lifecycle writers participate; local tagging computes outside publication and revalidates its input inside it.

**Tech Stack:** Python, existing ChaCha stores and operation scopes, SQLite, psycopg/PostgreSQL, pytest and official PostgreSQL fixtures, Ruff, Bandit, Backlog CLI.

**Spec:** `Docs/superpowers/specs/2026-09-26-keyword-publication-coordination-design.md`

**Approved Addendum:** [Connection Controls](../specs/2026-09-27-keyword-publication-connection-controls-addendum.md).
Task 2 revision below was approved for execution by the user. Preserve
the previously selected subagent-driven execution method.

**Tracking:** TASK-12020.50.2, parent TASK-12020.50; existing draft PR #3020.

**ADR check:** No new ADR for Task 2C. [ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md)
governs native owner dispatch; [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
and [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)
still govern storage routing and checkout ownership. This work adds no authority.

## Global Constraints

- Preserve current unpublished edits; no reset, destructive cleanup, or unrelated refactor.
- Stable lock namespace: `tldw:chacha:keyword-publication`; no release/version suffix.
- PostgreSQL admission wait budget: five seconds; preserve stricter caller deadlines.
- SQLite `client_id` is a device label; do not introduce owner rejection from it.
- Guard admission does not authorize a caller or bypass existing owner/RLS predicates.
- Each PostgreSQL publication transaction admits one verified storage owner.
  Multi-owner atomic publication requires separate approval and authority design.
- Sync authority precedes product admission; never append envelopes while holding product admission.
- Accepted Sync envelopes are immutable; semantic merged-identity reason: `keyword_merged`.
- Guard-busy local tagging reason: `publication_busy`; success only after owner commit.
- Existing unadmitted/raw/native transactions reject before writes and keep pending work.
- Computation and optional clustering scheduling stay outside the publication transaction.
- No generic savepoint/retry framework, new dependencies, authority redesign, historical mirror backfill, route aliases, or route enablement.
- Owned-workspace routes remain disabled; full Sync/clustering certification remains separate.
- No CI cancellation, merge, or fabricated human-authored Change summary.
- Stop after three failed attempts at an issue; record the evidence and reassess.
- Publication controls apply only while armed; ordinary transactions, callbacks,
  pool/reset policy, AuthNZ/RLS and row factories retain existing behavior.
- SQLite publication requires `isolation_level=None` and legacy transaction
  control; explicitly pin `sqlite3.LEGACY_TRANSACTION_CONTROL` on Python 3.12+.
- PostgreSQL publication requires `autocommit=False` and reported
  `standard_conforming_strings=on`; reject incompatible modes unchanged.
- Driver version floors are Python >=3.12 (user change 2026-09-28), psycopg >=3.1, sqlglot >=25; do not
  raise a floor or add a dependency to hide an uncovered command path.
- All actual connection factories provide capability; no late opaque wrapping,
  generic cursor registry, savepoint stack, SQL sandbox, or private-hook assumption.

## Review Focus

| Input or failure mode | Required behavior and owning checkpoint |
| --- | --- |
| Cached SQLite control SQL and a prior authorizer that denies settlement | Reauthorize on admission; preserve the denial; no silent callback replacement or healthy uncertain checkout. Task 2A tests cache and cleanup failures. |
| An authorizer reenters control while the owner settles | The exact owner permit does not authorize callback control; reject before driver effects and roll back rather than report success. Task 2A callback test. |
| Idle but incompatible autocommit or PG parsing mode, including indirect mode changes | Reject fresh entry unchanged; active change becomes rollback-only and cannot permit later hidden COMMIT. Tasks 2A/2B mode tests. |
| A retained cursor/context, restored custom factory, or foreign execution uses the same connection | Consult the live fence and capability history; no stale token or permit reuse. Tasks 2A/2B retained-handle tests and Task 2C execution-owner test. |
| A wrapper script or multi-statement command begins with a valid mutation | Refuse the whole command before the first mutation; ordinary scripts still work when inactive. Tasks 2A/2B script tests. |

## Existing Checkpoint And Environment

The December 4 reconciliation uses the separate `codex/task-12020-50-2-dev`
worktree at dev base `5fa43123456383e31e949d80b95891f5fa9b0a39`. The October
location and commands below are historical. Rebuild the dev environments on
Python 3.12 and 3.13 and use the repository test container helper and official
temporary PostgreSQL database fixtures. Preserve the current mandatory
psycopg-pool and ChaCha operation ownership from
[ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) as
the [approved publication rule](../../ADR/319-keyword-publication-native-owner-dispatch.md)
is carried forward. The draft worktree remains the source for later writer
integration and its unresolved acceptance cases.

Worktree: `/Users/macbook-dev/.codex/worktrees/shared-workspace-dev-integration/tldw_server2`.
Branch: `codex/shared-workspace-dev-integration`. Prior send checkpoint:
`332a95cd288fa7a1750522b318b18e66aa45b2c8`.

Current local tagging matrix: 59 passed, one real PostgreSQL merge deadlock.
Selected Sync suite: 13 passed. These results predate this plan and are not
completion evidence. Preserve the corrected actual-commit fault and all existing
rollback/ownership cases. Do not skip the deadlock regression.

Activate a canonical actual Python3.12+ validation environment before every
acceptance session. The working-root `.venv` is Python3.11 and no longer proves
the user-approved minimum. Current canonical312/313 environments and measured
checkpoint evidence are recorded in the binding continuation plan; operational
packaging/CI/Docker minimum migration remains separate TASK-13393.

```bash
source /tmp/tldw-publication-full-py312-20260929/bin/activate
export POSTGRES_TEST_PORT=5434
export TLDW_TEST_NO_DOCKER=1
export TLDW_TEST_POSTGRES_REQUIRED=1
```

Use `pg_database_config`, `DatabaseBackendFactory`, and the official isolated
per-test database lifecycle. Confirm the existing service is reachable before
claiming parity. Do not replace the fixture or interfere with another session's
PostgreSQL service. Use fresh `--basetemp` directories under the platform's
`tempfile.gettempdir()` approved root for isolated runs (macOS does not allow
literal `/tmp` DB scratch paths by default). Retain logs/JUnit under
`/tmp/keyword-publication-*`; do not loosen the DB path allowlist for tests.

## File And Interface Map

Production paths below are relative to `tldw_Server_API/app/`:

| Path | Responsibility |
| --- | --- |
| `core/DB_Management/chacha/keyword_publication.py` (new) | Stable lock-key derivation, fresh-owner/admitted-join context, phase-aware busy translation, transaction-bound admission state. |
| `core/DB_Management/chacha/operation_scope.py` | Admission state disposal with the existing captured checkout; no new connection owner. |
| `core/DB_Management/ChaChaNotes_DB.py` | Small private delegates, transaction exit rollback-only enforcement, outer lifecycle/flashcard admission. |
| `core/DB_Management/backends/base.py`, `backends/postgresql_backend.py` | Sanitized typed lock-wait classification without driver diagnostics/chaining. |
| `core/DB_Management/backends/publication_control.py` (new) | Minimal private driver-facing protocol and fixed control error; no ChaCha imports or second admission owner. |
| `core/DB_Management/backends/sqlite_backend.py`, `backends/postgresql_backend.py` | Factory-created private connection/cursor controls; live admission reference and inactive pass-through behavior. |
| `core/DB_Management/chacha/keyword_store.py` | Identity/survivor resolution, merge/rename/deletion/link participation, canonical desired sets, touched flashcard mirrors. |
| `core/DB_Management/chacha/note_store.py`, `conversation_store.py` | Lifecycle/scope publication and composed keyword helpers. |
| `core/DB_Management/chacha/organization_sync_store.py` | Early product admission for direct projection; immutable replay identity validation. |
| `core/Sync/v2/materializers/notes_organization.py` | Typed semantic conflict mapping after product rollback; preserve existing apply protocol. |
| `core/Notes_Graph/suggestion_local_mutations.py`, `core/DB_Management/chacha/note_graph_suggestion_store.py` | Admit local graph actions before product/acceptance locks while retaining dataset authority. |
| `core/Chat/conversation_enrichment.py` | Separate owned read preflight, compute, and atomic local publication; canonical results and postcommit trigger. |

Private interfaces to implement and use consistently (method signatures include
`self`; tuple variadics below are type annotations, not unfinished bodies):

| Owner | Exact Signature Or Base Type |
| --- | --- |
| `CharactersRAGDB` | `_keyword_publication(self, *, owner_client_ids: tuple[str, ...] \| None = None) -> AbstractContextManager[Any]` |
| `CharactersRAGDB` | `_require_keyword_publication(self, conn: Any, *, owner_client_id: str \| None = None) -> None` |
| `backends/base.py` | `LockWaitTimeoutError(DatabaseError)` |
| `ChaChaNotes_DB.py` | `KeywordPublicationBusyError(ConflictError)` |
| `ChaChaNotes_DB.py` | `MergedKeywordIdentityConflict(ConflictError)` |
| `KeywordStore` | `resolve_desired_keywords(self, conn: Any, texts: list[str]) -> list[dict[str, Any]]` |
| `KeywordStore` | `refresh_flashcard_keyword_mirrors(self, conn: Any, card_ids: tuple[int, ...], *, prior_order: dict[int, tuple[int, ...]], identity_replacements: dict[int, int] \| None = None) -> None` |
| `chacha/keyword_publication.py` | `_publication_lock_keys(schema_name: str, owner_client_ids: tuple[str, ...]) -> tuple[tuple[int, int], ...]` |

The PostgreSQL owner comes from verified storage binding, never request input.
The private owner tuple can only confirm that owner; duplicates collapse and
additional or mismatched owners are rejected before the mutation body.
Define the two domain exceptions beside `ConflictError` in `ChaChaNotes_DB.py`.
Import the private context lazily in its ChaCha delegate; the new context module
uses `TYPE_CHECKING` for the DB type and imports domain errors only on invocation.
Do not add a static context-module/ChaCha import cycle or move the existing error
hierarchy as an unrelated refactor. The backend subtype stays in `backends/base.py`.

`resolve_desired_keywords` returns active row dictionaries containing existing
`id`, `keyword`, and `sync_id` fields, deduplicated by ID in requested order.
Mirror refresh preserves mapped prior ID order, derives remaining names from
active links, and uses canonical name/ID ordering only as the documented fallback.
Capture prior order before identity mutation. Merge supplies the verified source
ID to final survivor ID mapping in `identity_replacements`; otherwise a deleted
source ID cannot retain its intended position. An already-present target keeps
its original position. Rename changes names without moving IDs; inactive IDs
without a replacement disappear. Restore uses current active links and the
documented fallback where prior ordering is no longer recoverable.

Admission state is one private record stored on the existing connection state
(explicit operation or legacy thread-local state): connection identity, fresh
generation token, the verified PostgreSQL owner and lock key, and
rollback-only flag. It must not outlive that transaction/checkout. Do not build
a separate registry, pool, scheduler, or mutex hierarchy.

## Concrete Caller And Lock Ledger

This is the initial verified ledger, not a claim that a text search proves
complete participation. Stage 1 closes direct-SQL and caller-composition coverage.

| Entrypoint | Required order/change | Acceptance owner |
| --- | --- | --- |
| `KeywordStore.add_keyword`, `rename_keyword`, `soft_delete_keyword`, `merge_keywords` | Fresh entry/join before lookup or row locks; merge keeps sorted keyword-first/FK exception. | Tasks 2-3 |
| `KeywordStore.link/unlink_*`, `NoteStore.link/unlink_note_*`, `CharactersRAGDB._manage_link` | Outer entry/join before subject/keyword locks; lower helper verifies admission. | Task 3 |
| `CharactersRAGDB.add_flashcard`, `add_flashcards_bulk`, `update_flashcard`, `set_flashcard_tags`, `_sync_flashcard_keyword_links`, `_flashcard_owned_keyword_id` | Admit before card/deck locks when touching tags; resolve IDs and JSON mirror together. | Task 3 |
| `CharactersRAGDB.delete_workspace`, `hard_delete_workspace` | Authority/admission before parent claim and child enumeration/deletion; one product transaction. | Task 4 |
| `ConversationStore.soft_delete_conversation`, `restore_conversation`, `hard_delete_conversation`, `upsert/tombstone_conversation_from_sync` | Admit lifecycle/scope changes before subject/FK work; retain history and parent fences. | Task 4 |
| `NoteStore.update_note`, `soft_delete_note`, `delete_note`, `restore_note`, `upsert/tombstone_note_from_sync`; keyword collection lifecycle | Admit before lifecycle changes, including content/title invalidation reads; preserve owner/version policy. | Task 4 |
| `NotesOrganizationSyncStore.apply_resource`, `apply_relationship` | Existing durable Sync authority, then fresh product entry/join, then product locks; late `before` callback cannot acquire admission. | Task 5 |
| `LocalSuggestionMutations.create_keyword`, `link_keyword` | Dataset-authority fence before product guard; acceptance/subject checks after admission. | Task 6 |
| `NotesGraphSuggestionStore._set_dataset_scope`, `_require_dataset_scope`, `guard_acceptance_in_transaction`, finalization | Existing legacy SHARE authority fence precedes publication guard; repeated checks cannot acquire a new conflicting authority lock late. | Task 6 |
| `mirror_openwebui_folder_for_conversation` in `core/Chatbooks/openwebui_folders.py` | Local composed keyword/collection operations use admitted context; Sync branch releases product admission before capture. | Task 6 |
| `core/WebClipper/service.py`, `core/Notes/Notes_Library.py` | Convert real composed transactions; single calls use store entry. Preserve capture/outbox ownership. | Task 6 |
| `api/v1/endpoints/notes.py`, `chat.py`, `flashcards.py`; MCP notes/flashcards implementations | Inspect composed create/import/bulk/tag flows; move outer ownership before product locks, preserve error/status semantics. | Task 6 |
| `core/StudyPacks/generation_service.py::_persist_generated_cards`, `CharactersRAGDB.convert_quiz_remediation_questions`, `api/v1/endpoints/study_suggestions.py` card creation | Preserve real tag creation and relationship/mirror atomicity; move composed transaction entry before card/deck work. | Tasks 3, 6 |
| Sharing clone/bootstrap/import callers | Classify native workspace note JSON separately from the ChaCha keyword graph; prove isolated paths or admit actual graph writes. | Tasks 1, 6 |
| `_publish_local_workspace_tags`, `auto_tag_conversation` | Owned read preflight ends before compute; fresh publication admission then parent/conversation/history fence. | Task 7 |

PostgreSQL entry takes the existing `note_task_scope_authority` SHARE fence
before owner advisory keys. This reuses the Notes Graph authority-before-product
pattern, avoids a callback framework, and makes later same-transaction dataset
checks reentrant. Resolve the actual table schema rather than trusting a raw
search-path label. Current supported runtime schema must contain the authority
table; do not silently omit a required fence on a partially migrated DB.
Schema migration coordination remains its existing separate lane. If actual
caller inspection proves a conflicting authority mode cannot fit this order,
stop before code and record that dependency for design review.
In particular, `NotesGraphSuggestionStore.reserve_canonical_scope` takes SHARE
ROW EXCLUSIVE and writes authority rows. It remains a separate authority phase;
never call it from inside a publication transaction or upgrade SHARE after the
product guard. Stage 1 must prove binding and graph acceptance composition do
not introduce that edge. This is a table-level fence and can block other owners
during authority transitions; no whole-transaction owner-parallelism claim follows.

The Task 1 review identified a concrete note-lifecycle/binder inversion: note
mutation can lock `notes` before invalidation reads authority, while the task
binder locks authority before `notes`. Task 4 must move each participating
lifecycle outer owner to the mandatory authority-before-product entry, including
composed Task 6 callers. An ordinary borrowed transaction cannot be upgraded
after a subject lock; reject it without touching pending work and migrate its
real outer caller. Preserve invalidation's refusal to acquire a late authority
upgrade. Prove the ordering with an actual binder versus note-lifecycle
two-session PostgreSQL test using content/title `update_note` and its actual
invalidation path, not only a publication-helper test. The ledger's minimum
ACCESS SHARE exclusion analysis does not weaken this plan's mandatory SHARE
prefix: retain the stronger early SHARE needed by local graph acceptance.
No verified
concurrent-binder exclusion is assumed, and analogous TaskStore compatibility
tests are not direct MoodboardSyncStore coverage.

## Stage 1: Admission And Transaction Contracts

**Goal:** One testable private boundary with safe classification and ownership.
**Success Criteria:** Real timeout, nesting, rollback, disposal, and key behavior pass.
**Tests:** Redaction unit suite plus new real-backend publication contracts.
**Status:** Complete (2026-12-11). Task 1 and the Task 2 admission checkpoints
are independently reviewed and verified on both supported local runtimes.
Stage 2 has not started; no writer or route activation was part of this
checkpoint. Work remains unpublished under TASK-12020.50.2.

### Task 1: Close The Ledger And Add Sanitized Lock Errors

**Files:** Modify `tldw_Server_API/app/core/DB_Management/backends/base.py`,
`tldw_Server_API/app/core/DB_Management/backends/postgresql_backend.py`; test
`tldw_Server_API/tests/DB_Management/unit/test_postgresql_error_redaction.py`.
Update this ledger and the Backlog task with newly identified composed callers.

**Consumes:** Existing redaction fixtures and the driver classification point.
**Produces:** `LockWaitTimeoutError`; confirmed authority/caller inventory.

- [x] Run the direct writer/caller searches below and classify every hit as
  fresh owner, admitted join, projection, lifecycle cascade, or proven isolated
  data. Record actual methods and existing tests, not just filenames.

```bash
rg -n '(_manage_link|link_.*_to_keyword|unlink_.*_from_keyword|add_keyword|merge_keywords|set_flashcard_tags|_sync_flashcard_keyword_links)\(' tldw_Server_API/app
rg -n '(INSERT INTO|DELETE FROM|UPDATE).*(note_keywords|conversation_keywords|collection_keywords|flashcard_keywords|chacha_keywords)' tldw_Server_API/app
rg -n 'with .*transaction|db_transaction\(' tldw_Server_API/app/core/Chatbooks/openwebui_folders.py tldw_Server_API/app/core/Notes_Graph/suggestion_local_mutations.py tldw_Server_API/app/core/WebClipper/service.py tldw_Server_API/app/api/v1/endpoints/notes.py tldw_Server_API/app/api/v1/endpoints/chat.py
```

- [x] Extend the existing failing-cursor fixture with actual psycopg exceptions
  for `55P03`, `57014`, `40P01`, and generic failure. Assert the first raises the
  new type with no secret text/cause/context; other classes retain their own
  sanitized behavior. Use the existing `_backend`, `_exception_chain_text`, and
  `_capture_messages` helpers rather than inventing a test backend.

```python
with pytest.raises(LockWaitTimeoutError) as caught:
    backend.execute("SELECT private_marker", connection=connection)
assert caught.value.__cause__ is None
assert caught.value.__context__ is None
assert "private_marker" not in _exception_chain_text(caught.value)
```

- [x] Run `python -m pytest tldw_Server_API/tests/DB_Management/unit/test_postgresql_error_redaction.py -q`.
  Confirm new behavior fails, not setup/import collection.
- [x] Add only the sanitized subtype and classification branch at the existing
  post-catch raise point; do not re-chain the original driver error.

```python
class LockWaitTimeoutError(DatabaseError):
    """A redacted SQLSTATE 55P03 refusal to wait for a lock."""

# Store the fixed-code boolean in the existing catch, raise outside it.
lock_wait_failure = sqlstate == "55P03"

# At the existing redacted-failure raise point, outside the driver catch:
if lock_wait_failure:
    raise LockWaitTimeoutError("PostgreSQL lock wait timed out")
```

- [x] Rerun the redaction suite and existing uniqueness/RLS error regressions.
  Record results and review the exact exception-type diff before Task 2.

Task 1 evidence: 40 passed, 4 warnings, no skips on SQLite and actual PostgreSQL;
Ruff clean, production Bandit zero findings. Independent spec and quality review
approved after ledger-only fixes for the lifecycle/binder handoff and precise
Moodboard evidence labeling. This does not certify later runtime coordination.

### Task 2: Fresh Owner Entry, Admitted Join, And Cleanup

**Files:** Create `core/DB_Management/chacha/keyword_publication.py`; modify
`core/DB_Management/ChaChaNotes_DB.py`, `core/DB_Management/chacha/operation_scope.py`;
create `core/DB_Management/backends/publication_control.py`; modify
`core/DB_Management/backends/sqlite_backend.py` and
`core/DB_Management/backends/postgresql_backend.py`.
Extend the already-created `tldw_Server_API/tests/DB_Management/test_keyword_publication.py`;
create `tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py`.
Named existing regression files are listed in each checkpoint below.

**Consumes:** `LockWaitTimeoutError`, existing transaction managers/checkouts.
**Produces:** `_keyword_publication`, `_require_keyword_publication`,
`KeywordPublicationBusyError`, transaction-generation and rollback-only behavior.
Define `MergedKeywordIdentityConflict` in the same existing domain-error section
here; Task 3 consumes it rather than defining another incompatible exception.

Execution finding (not a completed contract): real raw savepoint and transaction
restart characterization passes on both backends and shows existing connection
identity, managed depth, and driver transaction-status signals unchanged. Six
initial publication tests are intentionally RED because the private entry is not
implemented. A fresh guard may establish stronger state than these legacy
validators; however, manager/disposal hooks alone cannot observe intermediate
raw controls on SQLite. Verify a supported enforcement mechanism before claiming
generation safety. Do not silently replace the contract with a documentation-only
prohibition, or broaden backend interception without an explicit scope ruling.

At the earlier checkpoint, independent blocker review agreed that narrow
publication-active connection/cursor controls could fit the no-generic-framework
constraint, but required a design addendum and approved file-scope expansion.
The approved requirements cover retained raw handles,
all direct settlement/control APIs and implicit script commits; preserve existing
SQLite authorizer decisions rather than replace unknown callbacks, and cover all
PostgreSQL connection creation paths. Ordinary transactions remain unchanged.
The user approved the written adjustment on 2026-09-27. The
[written addendum](../specs/2026-09-27-keyword-publication-connection-controls-addendum.md)
passed independent re-review. The user subsequently approved this plan revision.
SQLite Task2A is now reviewed complete after the owner-dispatch correction and
final runtime gate. PostgreSQL controls are not implemented. Tasks 3-9 have not
started and retain their existing dependencies.

### Task 2 Interfaces And State Ownership

Keep the original ChaCha signatures above. Use these minimal private driver-facing
types in `backends/publication_control.py`:

| Type or method | Contract |
| --- | --- |
| `PublicationControlError(DatabaseError)` | Fixed message `Keyword publication control is not allowed`; no SQL, diagnostics or exception chain. |
| `PublicationControl` (typing Protocol) | Reference to the one admission record, not another state container. |
| `allow_control(self, connection: Any, operation: str) -> bool` | Every public control refuses, including during private owner settlement. It cannot borrow owner authority. |
| `validate_generation(self, connection: Any) -> bool`, `acquire(self, connection: Any) -> Any` | Check the actual pinned generation/execution and active phase; poison native transaction loss. Acquisition cannot probe or replace a live checkout during a native dispatch. |
| `refuse(self) -> None` | Attribute refusal; preauthorization failure is sticky rollback-only. Later effect-free refusal cannot rewrite an already authorized settlement. |
| `authorize_owner(self, connection: Any, operation: str, decision: int = sqlite3.SQLITE_OK) -> bool` | Atomically check private owner eligibility and record final COMMIT authorization with the prior policy decision. Authorization is not durable outcome proof. |
| `dispatch_scope(self, connection: Any) -> AbstractContextManager[None]` | Fence public native dispatch against reentry without resetting the enclosing refusal attribution. |
| `owner_began`, `commit_authorized`, `native_outcome` | Single-record owner/authorization facts and verified `pending`, `committed`, `rolled_back` or `unknown` outcome; unknown checkout is discarded. |
| `control_violation` (read-only bool property) | Refusal attributable to the current driver dispatch, not a sticky "some earlier command failed" flag. Distinguish an unrelated prior-authorizer denial; generation rollback-only stays sticky separately. |
| `callback_scope(self) -> AbstractContextManager[None]` | Invoke a tracked callback without owner control privileges; restore only the prior callback-depth state, never clear rollback-only. |

Driver subclasses reference admission only through
`_publication_control: PublicationControl | None`. Driver-local callback,
capability and dispatch-refusal bookkeeping is allowed; it is not copied
admission/authorization state or a global registry.
The concrete `_PublicationAdmission` lives in `chacha/keyword_publication.py` and
implements that protocol. Store its single reference on existing ConnectionState
or legacy thread-local state; its fields are actual connection, generation token,
execution key, verified owners, lock keys, phase, rollback-only, and narrowly
scoped native-dispatch/owner-operation/callback-depth bookkeeping. Refusal attribution follows the
current dispatch; clearing that attribution never clears generation failure. Reuse
`ConnectionState._execution_key()` for thread/task identity. Do not copy owner
or authorization state onto the driver or create a parallel registry.

The admission record's private
`owner_control(self, connection: Any, operation: str) -> AbstractContextManager[None]` tracks
only `start`, `commit`, `rollback` or `dispose` for the current execution and
phase. It is never yielded to application work. Drivers normalize structured
transaction actions into those names; savepoint/script/mode/callback-replacement
attempts do not receive owner authority. Only private helpers invoke native
owner operations; no public dispatch is exempted by the owner state. SQLite
authorizers record refusal and return
`SQLITE_DENY`, not an escaping Python callback exception. Direct driver methods
raise the fixed backend error; the ChaCha boundary maps it to a fixed
`CharactersRAGDBError` outside the driver catch. No control error maps to busy.

### Task 2A: SQLite Actual Admission And Connection Controls

**Goal:** Actual SQLite publication is fenced without changing inactive behavior.
**Status:** Complete (2026-09-29), SQLite checkpoint only. The approved
[owner-dispatch correction](../specs/2026-09-28-keyword-publication-owner-dispatch-design.md)
supersedes the ambient-permit/adapter-provenance mechanism while preserving the
original observer assertions. All four binding-plan stages and final review are
clear; measured acceptance is in the
[binding implementation plan](2026-09-27-keyword-publication-sqlite-bindings.md#final-sqlite-acceptance).
Task2B is the next checkpoint, not implemented by this closeout.
**Files:** The new protocol and private publication module, SQLite backend,
ChaCha delegates/managers, shared factory/operation lifecycle, the two sibling
close callers and publication/binding/final-fix regression files.
**Produces:** Shared admission record/protocol and working SQLite fresh/join/
settlement controls. PostgreSQL remains fail-closed until Task 2B, not falsely
reported as admitted. Do not activate keyword writers or commit a partial gate.

- [x] Extend `publication_db` without replacing its official-fixture lifecycle.
  Add SQLite-only `test_retained_raw_controls_do_not_settle_publication`,
  parameterized over native commit/rollback, SQL BEGIN/COMMIT/END/ROLLBACK,
  SAVEPOINT/ROLLBACK TO/RELEASE, context exit and close. Retain the actual handle
  and cursor before entry. Inside real `_keyword_publication`, insert a pending
  workspace row; catch the refusal; prove an independent connection still sees
  the old whole-row snapshot and cannot acquire the SQLite writer lock. On exit,
  require complete owner rollback and fresh-generation reuse.
- [x] Add `test_sqlite_script_is_refused_before_first_effect`,
  `test_cached_control_is_reauthorized_on_entry`,
  `test_prior_authorizer_survives_publication_and_cleanup`, and
  `test_authorizer_cannot_reuse_owner_settlement_permit`. Assert no first script
  mutation, no implicit commit, unchanged callback allow/deny/ignore behavior,
  and refusal before callback-driven control takes effect. Repeat cache checks
  across two admitted generations. A prior callback's unrelated denial must not
  be reported as publication busy/control failure, including after the caller
  caught an earlier control refusal in the same generation. Keep the generation
  rollback-only while attributing each subsequent refusal accurately.
- [x] Add `test_incompatible_sqlite_modes_are_rejected_unchanged`, covering
  legacy isolation changes and Python 3.12+ actual boolean autocommit modes.
  Snapshot configuration and pending rows before rejected entry. Add inactive
  method/script/savepoint/context/callback-change regressions alongside it.
- [x] Run the new tests and record precise RED reasons: an absent private entry
  is a contract failure, not evidence that a new guard refused an actual command.
  Distinguish it from fixture/import failures. Keep the four historical
  raw-control characterizations unchanged; they intentionally use ordinary,
  unfenced transactions. Use independent direct backend connections for SQLite
  observers, never another alias of the same thread-local pooled connection.

```bash
python -m pytest tldw_Server_API/tests/DB_Management/test_keyword_publication.py tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py -k sqlite -q
```

- [x] Implement the protocol/error and `_PublicationAdmission`; wire SQLite
  fresh entry, admitted join, strict failure state and sole-manager settlement.
  Use private `_PublicationSQLiteConnection` through pool and direct `factory`
  paths, explicitly preserving legacy mode when Python exposes that parameter.
  Compose the tracked authorizer, reinstall it before starting a generation to
  expire cached permissions, and fence direct methods/properties/context/script
  paths. Retained cursors still consult the live authorizer. Reject unknown
  capability/provenance before starting; never replace an opaque callback.
- [x] Keep the existing outer manager as sole settlement owner. Preserve its
  ordinary path; while publication is active, failures cannot be swallowed into
  successful commit. Verify transaction end, retire references only after
  settlement, and discard an uncertain checkout through existing invalidation.
  Do not weaken path validation, logging redaction, or per-file BEGIN IMMEDIATE.
- [x] Rerun SQLite publication tests plus `test_sqlite_shared_backend_registry.py`,
  `unit/test_sqlite_pool_pruning.py`, `unit/test_sqlite_backend_error_sanitization.py`
  and `test_transaction_error_logging_backends.py`. Record pass/failure/skip
  counts and run scoped Ruff/Bandit. Request a fresh focused spec/quality review
  of this checkpoint before Task 2B; full Task 2 remains incomplete.

Final frozen acceptance: 483 publication cases pass on actual Python 3.12,
actual Python 3.13 and the SQLGlot 25 floor, including all 18 new final-fix cases.
Named compatibility 146 on 3.12 and 121 on 3.13 includes official ordinary PG
fixtures, not PG publication. Zero failures/errors/skips; production Bandit 0,
Ruff 0 new (11 inherited), scoped formatting clear, shards new_uncovered=0.
Whole-Task2A review plus one consolidated fix and same-reviewer scoped re-review
are clear. Parent task remains In Progress and its acceptance criteria stay
unchecked. PostgreSQL2B/2C, all writer/consumer integration and route activation
remain outstanding; no commit/push or CI actions were performed.

Task 2A clarification from actual settlement evidence: enabled SQLite
trace/progress callbacks are incompatible with publication. Reject admission
before owner SQL without changing their registrations; refuse registration
changes while active. Cover ordinary preservation, explicit idle removal/reuse,
and rollback-only after active replacement attempts. See the addendum's
Settlement-Time Callback Eligibility section; no post-COMMIT reporting workaround.

### Task 2B: PostgreSQL Controls And Guard Admission

**Goal:** All PG creation paths fence actual commands before dispatch and admit
with the approved authority/advisory order and bounded wait.
**Status:** Complete for checkpoint progression (2026-09-30), not completeTask2
or writer activation. Independent correction re-review is SPEC CLEAR / QUALITY
CLEAR: trusted cursor-local private codecs, atomic lifecycle reservation and
pg_catalog-qualified private operations address the measured defects; four owned
formatting regions are clean. Final primary724cases pass with0failure/error/skip.
Alternate3.13 has248pass/2deliberate originalSQLite-only skips; SQLGlot25 has
246pass/2inheritedAuthNZ import failures/2same skips. All157newPG and45named cases
pass both. Full floor/runtime acceptance remains Task2C's gate; see
TASK-12020.50.2.1 for the unchanged AuthNZ import blocker. Passing pre-fix suites
are historical evidence only. Final freeze/report/re-review remain in this
plan's ignored SDD directory; no partial commit/push or writer activation.
**Files:** PostgreSQL backend, private publication module, ChaCha manager/wrapper,
both publication tests; existing fallback/reset/redaction regression files.
**Consumes:** Task2A's exact protocol, single state record and closed public /
private native-owner dispatch boundary, plus Task1's `LockWaitTimeoutError`.
Do not reintroduce an ambient public owner permit or infer settlement from
transaction disappearance. No alternate admission record is introduced.

- [x] Add PG variants of retained native/SQL control tests using the official
  fixture. Before every refused command, insert pending work in an actual
  admitted transaction. An independent checkout must observe no committed rows
  and a still-held authority/advisory guard. Include native transaction contexts
  created before entry, two-phase methods, mode setters, named/server/custom
  cursors, external pipelines and stream/copy paths. Check rejection before
  psycopg bookkeeping changes; foreign cursor issuance permanently taints
  publication eligibility for that checkout even after factory restoration.
- [x] Add `test_pg_lexical_mode_refusal_preserves_configuration`,
  `test_pg_indirect_lexical_change_forces_rollback`,
  `test_pg_multistatement_refuses_before_first_effect`, and
  `test_pg_wrapper_script_refuses_before_split`. Cover off/unknown mode at entry,
  SET/SET LOCAL/SET SESSION/RESET/RESET ALL, parameterized `set_config`, and
  ordinary/escape/dollar-quoted strings with comments, mixed case and semicolons.
  Assert no first mutation and no hidden COMMIT. Include bytes/Composable inputs
  and supported executemany; never render data parameters into classifier SQL.
- [x] Add `test_pg_all_creation_paths_have_publication_capability` for configured
  pool, constructor fallback, and direct backend connect. The December dev base
  requires psycopg-pool; the retired on-demand no-pool path is not restored.
  Pair factory-hook assertions with actual PG command refusal; mocked flags
  alone are not capability evidence. Test inactive custom/native/mode
  behaviors and unchanged reset/RLS/row-factory contracts.
- [x] Run the new PG tests and save RED evidence, distinguishing missing PG
  capability from observed unsafe driver control and setup/collection failures.
  Reuse the existing container and official isolated databases; do not start or
  stop another session's service. Any PostgreSQL-unavailable skip blocks parity.

```bash
python -m pytest tldw_Server_API/tests/DB_Management/test_keyword_publication.py tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py -k 'postgresql or pg' -q
```

- [x] Implement private `_PublicationPostgreSQLConnection` and
  `_PublicationPostgreSQLCursor` at every named factory without losing configure,
  fallback or tenant-reset hooks. Fence native contexts at entry, including
  retained ones; reject unsupported active paths before driver state changes.
  Use the existing SQLGlot PG tokenizer for whole-command classification and
  documented parameter status for the parsing-mode invariant. Check that
  invariant before/after dispatch and before commit; owner rollback must still
  be available after a mode violation. Do not assume a private psycopg hook is
  stable; stop with exact evidence if the documented extension points fall short.
- [x] Implement the original key/schema/authority/advisory/budget steps below
  before claiming PG admission. For publication only, have the existing outer
  PG manager issue explicit BEGIN under its exact start permit after the fresh
  check; retain ordinary implicit-start behavior outside publication. Arm before
  that owner start, acquire SHARE before
  advisory/product work, and permit only sole-owner settlement. Refuse active
  `BackendConnectionWrapper.executescript` before splitting. Unknown callback or
  advanced-mode coverage fails closed; do not silently certify an uncovered path.
- [x] Rerun PG publication tests plus `test_pg_pool_reset_clears_tenant_state.py`,
  `unit/test_postgres_pool_fallback.py`, `unit/test_postgres_transaction_manager.py`,
  `unit/test_postgresql_error_redaction.py` and `test_chacha_postgres_transactions.py`.
  Run scoped Ruff/Bandit and request a fresh focused review before Task 2C.

### Task 2C: Cleanup, Execution Ownership, And Complete Task 2 Gate

**Goal:** Complete every original Task 2 contract and the addendum acceptance
matrix before enabling the first writer family.
**Status:** Complete (2026-12-11). Independent source review and the final
runtime matrix cleared the local gate at dev base `5fa4312345`. The parent
task remains In Progress. No authority change or writer activation is included.

Historical checkpoints:
Native cursor-iteration correction is independently SPEC/QUALITY CLEAR: all12
new cases pass on actual3.1 and current3.3 on Python3.12/3.13. Final primary253
passes; alternate260passes/two originalSQLite-only PG skips. Actual3.1 full
selection initially had251passes/two executemany internal-pipeline failures,
zero errors/skips. The bounded batch compatibility correction subsequently passed
actual3.1/current3.3 matrices, but independent review identified caught native
adapter partial commit and then callback StopIteration completion ambiguity.
The shared rollback-only correction and minimum native-completion correction are
now implemented and frozen; round2 source SPEC is clear. Fresh full SQLite
verification passes508/508 on each actual Python3.12 primary, supported3.13 and
Python3.12/SQLGlot25 minimum profile:1524 total pass, no failures/errors/skips.
Original QUALITY correction review is source clear and bounded SQLite evidence
clear on the finalized evidence; no new actionable scoped source finding.
These are the October results. The December 4 port restores the dedicated
PostgreSQL 18.6 fixture and runs the matrix at dev `5fa4312345`. After the first
parallel schema bootstrap exhausted the default lock table, the dedicated
instance was restarted with `max_locks_per_transaction=512`.

| Profile | Full matrix | Targeted rerun |
| --- | --- | --- |
| Python 3.12.13 / psycopg 3.3.9 | 307 passed | 4 passed |
| Python 3.12.13 / psycopg 3.1.20 | 304 passed, 3 failed | 5 passed |
| Python 3.13.6 / psycopg 3.3.9 | 305 passed, 1 failed, 1 setup error | 6 passed |

All profiles collected the same 307 cases with no skips, and the targeted
reruns passed every initial non-pass. The Unicode property test hit Hypothesis's
slow-generation health check on two profiles. One fixture failed during a
schema migration statement timeout. The psycopg 3.1 batch cases needed a
driver-native test oracle for a `None` row; production behavior did not change.
Separate checkout smoke passed two tests per profile on the SQLite cache-fix
snapshot. The final standalone SQLite suite passed all 582 cases with no
failures, errors, or skips, including the six cases that had timed out while
the PostgreSQL matrix was running. This verifies the current publication
checkpoint, not full Task 2C.

The requester approved one verified PostgreSQL owner per publication on
December 4. No participating
caller requiring atomic writes for distinct owners was found. The verified
binding and keyword RLS cover one storage owner, and immutable Sync provenance
is dataset-specific. This requires no new ADR or runtime authority changes.
The new execution, settlement, and retirement cases are implemented. The
SQLite floor profile passed 606 of 608 cases initially and the two subprocess
timeouts passed isolated reruns. Five focused SQLite cases passed on Python 3.13.
The 68-case non-live subset passed at the parser floor. PostgreSQL fixture
setup was previously blocked, including a 300-second schema setup timeout.
On December 10, the dedicated fixture was restored and the native canary
and focused Python 3.13 and psycopg 3.1 profiles passed. The 880-case combined
run passed 877, skipped two inapplicable SQLite-only cases on PostgreSQL, and
hit one SQLite subprocess timeout. No PostgreSQL case failed. After separating
the SQLite subprocess startup cap from the 15-second native timeout, all 68
tests in the affected file passed. The matched reports cover all 878 applicable
cases with unchanged production code; a single clean post-fix combined run was
not performed. Fresh independent sign-off remains open before writer work.

On December 11, independent review found two SQLite lifecycle gaps. Native
tests reproduced an interrupted start holding the writer lock and admission
on a checkout already proceeding to native close. The corrections release
the interrupted checkout while preserving the original exception, and
serialize attachment and close reservation without holding the lock during
native disposal. The first combined run then exposed an alternate SQLite
factory regression: the pool binding was set in the default constructor
rather than at checkout registration. Moving it to registration preserves
both factories and leaves standalone direct connections unbound. All 192
focused SQLite cases passed, and independent review cleared the follow-up.
The final Python 3.12 combined run passed 881 of 883 cases, with the two
expected SQLite-only PostgreSQL skips and no failures or errors. The
inventory retains all 880 prior cases and adds three lifecycle cases.
The final Python 3.13 binding and control run passed 770 of 772 cases with
the same two expected skips and no failures or errors. Its case IDs and
outcomes match the corresponding subset of the combined run.

The exact psycopg 3.1.0 binary extra cannot resolve on CPython 3.12. Upstream
first shipped those wheels in [psycopg 3.1.12](https://www.psycopg.org/psycopg3/docs/news.html#psycopg-3-1-12).
The Python 3.12 / psycopg 3.1.12 / SQLGlot 25.0.0 native checks passed 34
version-sensitive cases across two runs, with no skips. This includes
composed-query rendering and retained-iterator cleanup. No pin or supported
Python version changed.

| Local profile | Python / SQLite | psycopg / libpq | SQLGlot | Result |
| --- | --- | --- | --- | --- |
| Final combined | 3.12.13 / 3.50.4 | 3.3.9 / 18.6 | 25.0.0 | 881 passed, 2 expected skips |
| Final binding and control | 3.13.6 / 3.49.1 | 3.3.9 / 18.6 | 30.38.0 | 770 passed, 2 expected skips |
| CPython 3.12 binary floor | 3.12.13 / 3.50.4 | 3.1.12 / 16.0 | 25.0.0 | 34 passed, no skips |

All PostgreSQL runs used PostgreSQL 18.6 and psycopg-pool 3.3.3. The expected
skips are the PostgreSQL parameters of
`test_sqlite_raw_transaction_is_not_adopted` and
`test_sqlite_join_requires_current_connection_and_generation` (SQLite only).
The six new test files are covered by existing CI shards. The coverage
guard still reports the same eight inherited gaps at the pinned dev base;
none are added by this task, and no CI gate was changed or bypassed.

Exact evidence/reviews remain in this plan's SDD directory
under task-2C-iteration-*, task-2C-batch-atomicity-* and
task-2C-batch-completion-*, and the dev reconciliation report records final
runtime evidence. Task 3 is next; no writer work has started on this checkpoint.
**Files:** Existing Task 2 production/test scope, operation cleanup and named
transaction/operation regressions; no Tasks 3-9 writer edits.

- [x] Add `test_owner_permit_cannot_cross_execution`,
  `test_settlement_failure_discards_uncertain_checkout`, and
  `test_retirement_never_reuses_admission`. Use actual admitted connections and
  thread/task execution identities, not a hand-injected flag. Commit failure
  invokes only owner rollback; rollback/dispatcher-cleanup failure discards the
  handle, cannot report success, and cannot leave a stale token on pool return.
  Verify lease-protected operation disposal and complete whole-row rollback.
- [x] Finish the original fresh/join/owner/key/property/timeout tests below;
  do not duplicate or remove their assertions. Ensure authority/advisory busy
  mapping remains phase-aware and ordinary row timeouts/deadlocks/cancellation
  remain distinct. Each checkpoint updates the same Backlog task/SDD ledger.
- [x] Resolve the PostgreSQL owner entry contract. One verified owner per
  publication was approved. The gate continues to exercise same-owner joins
  and fresh and nested refusal of extra owners, independent keys, and
  collision behavior. It does not require or claim atomic multi-owner
  publication. Any such future caller requires a separately approved
  authority design; do not infer it from owner strings or admin flags.
- [x] Resolve and verify the inherited SQLGlot 25 AuthNZ dependency tracked as
  TASK-12020.50.2.1. On Python 3.12.13, the guard, managed boundaries, and normal
  and minimal app startup checks passed 246 cases with SQLGlot 25.0.0 and 246
  with 30.38.0, with no skips. The independently reviewed compatibility change
  recognizes the verified AST differences without changing the dependency
  floor, authorization policy, or opaque-command rejection.
- [x] Run the combined selection from the activated project venv and PG
  environment. See the December 11 final combined result above.

```bash
db_tests=tldw_Server_API/tests/DB_Management
python -m pytest -q \
  "$db_tests/test_keyword_publication.py" \
  "$db_tests/test_postgresql_publication_controls.py" \
  "$db_tests/test_publication_connection_controls.py" \
  "$db_tests/test_sqlite_publication_bindings.py" \
  "$db_tests/test_publication_final_fix.py" \
  "$db_tests/test_publication_sibling_close.py" \
  "$db_tests/test_chacha_postgres_transactions.py" \
  "$db_tests/test_chacha_operation_scope.py" \
  "$db_tests/test_transaction_error_logging_backends.py" \
  "$db_tests/test_pg_pool_reset_clears_tenant_state.py" \
  "$db_tests/unit/test_postgres_pool.py" \
  "$db_tests/unit/test_postgres_transaction_manager.py" \
  "$db_tests/unit/test_postgresql_error_redaction.py" \
  "$db_tests/unit/test_sqlite_pool_pruning.py" \
  "$db_tests/unit/test_sqlite_backend_error_sanitization.py" \
  "$db_tests/test_sqlite_shared_backend_registry.py"
python Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml
```

- [x] Record actual Python/SQLite/psycopg/SQLGlot versions and exact skip reasons.
  Python 3.12+ autocommit cases must execute on a real supported runtime, not a
  fabricated attribute on an unsupported interpreter. Run new binding/control
  contracts on actual local 3.12 baseline and supported 3.13 before Task 2 completion.
  Existing CI full-suite DB_Management shards must later include and execute the
  new file on Python 3.12/3.13, but CI is not a substitute for this unpublished
  checkpoint. Verify exact tests and skip counts without weakening or cancelling
  gates. Alternate interpreter presence alone is not runtime test evidence. If
  version-sensitive verification cannot run locally, record the exact blocker and
  keep Task 2C incomplete rather than claiming it passed or advancing to writer
  integration. Do not infer compatibility with
  the minimum psycopg/SQLGlot versions from current installed versions alone;
  any version-dependent hook needs a real supported-version contract or an
  explicit stop for scope review, not a silent raised version floor.
- [x] Run Ruff and venv Bandit on all touched production paths, separately
  classifying test-only findings. Check tracked and untracked whitespace. A fresh
  independent review must approve actual connection control, sole ownership,
  supported-version evidence/limits and every original Task 2 invariant. Only
  then mark Task 2 complete and proceed to Task 3. No partial commit/push while
  the preserved whole-workstream merge regression remains unresolved.

### Original Task 2 Contracts

- [x] Added a dual-backend `publication_db` fixture using `pg_database_config`
  and `DatabaseBackendFactory` like `test_workspace_auto_tagging.py`. Start an
  independent `chacha_operation` for each worker, close DB checkouts and the
  official backend pool during teardown. The concrete ownership test below is
  already present and RED at the prior checkpoint; preserve it while extending
  the cases. This check marks test creation, not passing implementation:

```python
def test_unadmitted_outer_transaction_is_not_upgraded(publication_db):
    db = publication_db
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction():
            db.upsert_workspace("pending", "Pending")
            with pytest.raises(InputError):
                with db._keyword_publication():
                    pytest.fail("late admission must reject before body")
            assert db.get_workspace("pending") is not None
            raise RuntimeError("caller rollback")
    assert db.get_workspace("pending") is None
```

- [x] Extend existing fresh success and swallowed-fault tests with admitted
  nested join, wrong/extra owner, foreign
  connection, raw/native pending writes, swallowed nested error, commit fault,
  operation disposal, savepoint rejection, and connection reuse cases. Use
  whole-row snapshots to prove borrowed work and failed publication are unchanged.

```python
with pytest.raises(CharactersRAGDBError):
    with db._keyword_publication():
        try:
            with db._keyword_publication():
                db.upsert_workspace("partial", "Partial")
                raise RuntimeError("strict publication fault")
        except RuntimeError:
            pass
assert db.get_workspace("partial") is None
```

- [x] Add property-based pure key tests: duplicate owner permutations produce
  one stable sorted key set; compatible application-version labels are not
  key inputs; schema aliases resolve to the same actual namespace; forced hash
  collisions conservatively serialize rather than admit another owner's data.
- [x] Add real two-session guard waiting, shorter timeout preservation, state
  cleanup after failed admission, post-admission row timeout classification,
  distinct noncolliding owner keys, and SQLite same-file/device-label tests.
  Observe lock admission through events/database state, not timing sleeps.
- [x] Initial run of `test_keyword_publication.py`: six RED missing-entry
  failures, four ordinary raw-control characterizations passed, no skips.
  Evidence: `/tmp/task2-publication-red-20260927.xml` and corresponding log.
  New Task 2A/2B cases still require their own RED/green runs; this is historical
  evidence, not proof of the revised controls.
- [x] Implement stable hashed key derivation, ordered deduplication, the
  authority SHARE fence, and phase-aware five-second lock budget. Use trusted
  schema resolution and parameterized advisory keys in this DB layer:

```python
def _publication_lock_keys(
    schema_name: str, owner_client_ids: tuple[str, ...],
) -> tuple[tuple[int, int], ...]:
    keys = set()
    for owner in owner_client_ids:
        payload = json.dumps(
            ["tldw:chacha:keyword-publication", schema_name, owner],
            ensure_ascii=True, separators=(",", ":"),
        ).encode("ascii")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        keys.add((
            int.from_bytes(digest[:4], "big", signed=True),
            int.from_bytes(digest[4:], "big", signed=True),
        ))
    return tuple(sorted(keys))

# Resolve on the fresh owned transaction before taking subordinate locks.
schema_row = conn.execute(
    "SELECT n.nspname FROM pg_class c "
    "JOIN pg_namespace n ON n.oid=c.relnamespace "
    "WHERE c.oid=to_regclass(?)",
    (db._map_table_for_backend("keywords"),),
).fetchone()
if schema_row is None:
    raise SchemaError("Keyword publication schema is unavailable")
conn.execute("SELECT pg_advisory_xact_lock(?, ?)", lock_key).fetchone()
```

Import only standard-library `hashlib` and `json` for this key function. Verify
the authority and participating product tables resolve to the intended supported
schema; quote catalog-derived identifiers using the existing backend identifier
mechanism, not string interpolation of request data. Set and restore lock timeout
transaction-locally around mandatory authority/advisory admission. Use one
monotonic five-second deadline for the entire key set, not five seconds per key;
each acquisition gets only the remaining budget or a stricter prior lock timeout.
Do not replace `statement_timeout`. Missing authority tables fail closed, not busy.

- [x] Implement fresh-owner versus joined-admission checks, transaction-bound
  failure state, and outer exit rollback-only enforcement. Keep the existing
  outer transaction manager as the sole commit/rollback owner. Clear state in
  commit, rollback, failed acquisition, and checkout retirement paths.
  Invalid join checks happen before entering the mutation body and do not mark
  a rejected caller's existing transaction rollback-only. A failure within an
  admitted mutation body does mark its generation rollback-only; clear neither
  that marker nor its generation on nested exit.
- [x] Run the new contracts plus `test_chacha_postgres_transactions.py`,
  `test_chacha_operation_scope.py`, `test_transaction_error_logging_backends.py`,
  and operation-scope disposal regressions. Independently review the shared
  transaction changes before writer integration.

## Stage 2: Participating Writers And Canonical Identity

**Goal:** Every overlapping writer joins before subordinate locks; mirrors and
Sync semantics are correct, without hiding behind a helper-only repair.
**Success Criteria:** Ledger entries are covered by behavior/race tests; local
identity/mirror and canonical projection contracts pass on real backends.
**Tests:** Keyword, flashcard, lifecycle, Notes Graph, import, MCP, and Sync groups.
**Status:** Complete locally (2026-12-14). Tasks 3-6 include the Task 5
Workspace capture follow-up. Provisioning remains internal.

### Task 3: Keyword Graph, Desired Sets, And Flashcard Mirrors

**Status:** Complete in the isolated worktree. Task 2C's frozen inputs matched before starting.
Eight existing merge/tag cases passed on SQLite and native PostgreSQL at
the Python 3.12 baseline before any Task 3 writer edits.

**SQLite acceptance follow-up (2026-12-11):** Admitting the real keyword and
flashcard writers revealed deferred FTS5 maintenance inside native commit.
The current authorizer denies that internal SQL during settlement. With the
unchanged guard, both the searchable keyword and punctuation-only keyword
regressions fail; the transaction rolls back without publishing base or index
rows. An initial FTS5 merge command did not flush row totals for tokenless
input and was withdrawn. An isolated native experiment on Python 3.12 and
3.13 verified that a fixed internal pre-commit checkpoint flushes both terms
and totals without publishing before outer commit or preventing outer
rollback. The user approved one fixed private pre-commit checkpoint. See the
[owner-dispatch design](../specs/2026-09-28-keyword-publication-owner-dispatch-design.md#sqlite-fts5-pre-commit-checkpoint)
for its exact limits. ADR-319 still governs: this uses the same private owner,
not a second authority or a public transaction operation. Public savepoints
and ordinary SQL during settlement remain prohibited. The native verification
below closes the SQLite follow-up.

**Files:** Modify `chacha/keyword_store.py`, `chacha/flashcard_store.py` and
the shared keyword relationship helpers in `ChaChaNotes_DB.py`;
change the NoteStore delegates only if needed. Test `test_local_keyword_merge_survivor.py`,
`test_flashcard_tag_rows_backends.py`; create
`tldw_Server_API/tests/DB_Management/test_keyword_publication_writers.py`.

**Consumes:** Admission context/require method from Task 2.
**Produces:** `resolve_desired_keywords`,
`refresh_flashcard_keyword_mirrors`, admitted graph/flashcard mutations,
and local use of the existing `MergedKeywordIdentityConflict` with a
sanitized fixed reason.

**ADR check:** No additional ADR. The writers consume the approved
admission contract in ADR-319; no durable storage, authority, or route
contract changes. Sync projection and composed caller changes remain in
Tasks 5 and 6, respectively.

- [x] Add real RED cases for alias/source/target resolution, ordinary restore,
  merged-source rename/restore conflict, invalid/cyclic/cross-owner survivors,
  empty desired sets, false writes, and ID-based deduplication. Do not bypass
  the actual keyword creation/merge methods.

```python
source = db.add_keyword("Old")
target = db.add_keyword("New")
db.merge_keywords(
    source_keyword_id=source, target_keyword_id=target,
    expected_source_version=db.get_keyword_by_id(source)["version"],
)
with db._keyword_publication() as conn:
    desired = db.keyword_store.resolve_desired_keywords(conn, ["Old", "New", "Old"])
assert [(row["id"], row["keyword"]) for row in desired] == [(target, "New")]
```

- [x] Add touched-card mirror tests for source+target already linked, target
  absent, rename, soft deletion/restore, malformed legacy order, and injected
  mirror/actual commit failure. Assert links, JSON, card versions, and keyword
  tombstones together; unrelated historical cards remain unchanged.

```python
def test_merge_updates_touched_card_mirror_without_reordering_target(tags_db):
    db = tags_db
    card = db.add_flashcard({"front": "Order?", "back": "Stable"})
    assert db.set_flashcard_tags(card, ["Old", "Keep", "New"])
    source = db.get_keyword_by_text("Old")
    target = db.get_keyword_by_text("New")
    db.merge_keywords(
        source_keyword_id=source["id"], target_keyword_id=target["id"],
        expected_source_version=source["version"],
    )
    assert json.loads(db.get_flashcard(card)["tags_json"]) == ["Keep", "New"]
    assert {row["id"] for row in db.get_keywords_for_flashcard(card)} == {
        db.get_keyword_by_text("Keep")["id"], target["id"],
    }
```
- [x] Run those new tests and record RED before changing production paths.
  The focused SQLite selection had 22 expected failures, including
  merge-source restoration, stale mirrors, and missing borrowed-transaction
  refusal. Separate RED cases confirmed the invalid-chain and strict
  change-log failures on the same pre-edit implementation.
- [x] Move identity/link and flashcard outer operations to fresh entry/join;
  `_manage_link` and direct SQL helpers verify admitted scope. Retain owner/RLS
  predicates, merge's sorted keyword locks, ordinary version conflicts, and
  strict failure propagation. No implicit restoration of merge tombstones.
- [x] Resolve/deduplicate complete desired sets before link differences and
  update touched mirrors in the same transaction. Reuse the current survivor
  resolver rather than implementing another chain walker:

```python
with db._keyword_publication() as conn:
    desired = db.keyword_store.resolve_desired_keywords(conn, requested_tags)
    desired_ids = {row["id"] for row in desired}
    canonical_tags = [row["keyword"] for row in desired]
```

- [x] Migrate the existing successful outer-flashcard rollback test to an
  admitted outer context. Add a separate rejection test for the old ordinary
  transaction entry; do not remove its rollback assertion or weaken the behavior.
- [x] Run the three named suites and keyword CRUD/literal-search regressions.
  Review identity, mirror ordering, and false-return semantics separately from
  Task 2's transaction review.

Independent writer review reproduced stale card versions, retained SQLite
unlink regressions, ambiguous legacy aliases, repeated per-tag scans, raw
mirror driver errors, and parser-depth failures. The follow-up uses SQL version
predicates for edit, delete, and schedule reset; preserves the SQLite unlink
no-op; resolves indexed spellings before one owner-scoped fallback scan per
bulk operation; rejects ambiguous fallback matches; and normalizes mirror
faults without changing route or authority behavior. Focused writer review
verification passed 14 live PostgreSQL cases plus one SQLite unlink case.
The separate reset race was reproduced and added to the integrated run.

**Final verification:** Python 3.12.13 passed 649 combined SQLite writer and
owner-control cases. Python 3.13.6 passed the 25 focused native checkpoint and
commit-authorization cases. Native PostgreSQL 18.6 passed 86 broader cases
and the 35-case final writer rerun. JUnit reported no skips or failures in
these selections, and the final source/test hashes matched. Scoped Ruff,
Bandit, and whitespace checks passed. Independent review cleared the scoped
writer and owner-dispatch changes. Keep the parent task open; no commit,
push, or route activation was made at this checkpoint.

### Task 4: Subject Lifecycle And Workspace Cascades

**Status:** Complete locally (2026-12-11).

**Files:** Modify `chacha/workspace_store.py`, `chacha/conversation_store.py`,
`chacha/note_store.py`, `chacha/keyword_store.py`, `ChaChaNotes_DB.py`, and
the standalone title reads in `chacha/note_graph_projection_store.py`;
extend `test_native_fork_workspace_lifecycle.py`, `test_keyword_publication_writers.py`,
and the live PostgreSQL `test_notes_tasks_postgres_compatibility.py`.
Reconcile the existing startup receipt, Note Studio DB, and note owner
transaction tests with the verified-owner rule. Bind UTC timestamp strings in
the existing suggestion and semantic writers, keeping the driver allowlist
unchanged. Preserve sharing cleanup in the existing DELETE handler after a
confirmed final cascade commit. Retest both existing clone-target
lifecycle suites. The dev checkpoint does not yet have the workspace
auto-tagging test module; use the existing local keyword writer here, then run
actual auto-tagging publication in Tasks 7-8.

**Consumes:** Shared admission and local graph methods from Tasks 2-3.
**Produces:** Outer-admitted delete/restore/scope transitions and atomic cascades.

**ADR check:** No new ADR. [ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md)
and [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)
govern publication/checkout ownership. [ADR-050](../../ADR/050-native-chat-fork-storage-lifecycle.md)
requires the existing native chat closure flag to stay committed before
enumeration, even on failure. The child mutations, receipt changes and final
parent mutation roll back together; the previously committed closure flag
remains available for a safe retry. No new authority or storage mode.

Implementation order: workspace/conversation lifecycle and subject rechecks;
note lifecycle and actual binder proof; collection lifecycle and integrated
native acceptance. Do not migrate Sync projection or live composed callers here.

- [x] Add deletion-first/writer-first commit and rollback races for workspace,
  note, conversation, and collection lifecycle. Check retained rows and FK
  relationships from an independent connection. Add a hard-workspace-delete
  fault between child removal and parent deletion; the child and final parent
  changes roll back together, retaining only the existing closure flag.
  Also exercise an actual task binder racing note mutation/invalidation on two
  PostgreSQL sessions: mandatory authority fencing must precede the note lock,
  so binder and lifecycle work cannot form the authority/notes inversion.
  Test refusal of an ordinary borrowed lifecycle transaction without altering
  its pending rows. Track the real composed caller migration in Task 6.
  Include content/title `update_note` even when no keyword list changes, because
  its invalidation lookup creates the identified late authority-read edge.
  Include `bump_note_version`: its semantic indexing lookup has the same
  late authority-read edge even when the note text is unchanged.

The hard-delete regression in
`test_native_fork_workspace_lifecycle.py::test_hard_workspace_delete_after_mutation_rolls_back`
faults after child removal and after the final parent write. Independent
readers see the original child, receipt, membership, project-root and
parent state, except for the previously committed closure flag.

- [x] Run lifecycle selections to demonstrate failures before moving admission.
  Native note-first and binder-first schedules waited on `notes` in all four
  cases. SQLite exercised missing subject rechecks, borrowed transaction
  adoption, and failure to mark a caller-owned generation rollback-only.
  Review reproduced two more native failures from unclosed standalone title
  and collection reads. Their owned read boundaries now use the existing
  `read_only=True` path without settling caller-owned transactions.
- [x] Enter admission before parent/subject claims, enumeration, or FK cascade;
  nested message/subject helpers join the existing owner rather than upgrading.
  For hard workspace deletion, move existing child work inside the same outer
  transaction. Keep public version/owner/system-operation fences unchanged.

```python
with self._keyword_publication() as conn:
    self._require_keyword_publication(conn)
    self._lock_workspace_for_content_write(conn, workspace_id)
```

For deletion itself retain its existing exclusive parent claim; the snippet
shows writer-fence integration, not replacing deletion with a shared lock.

- [x] Run lifecycle races, parent-before-child fencing, message history, and
  staged clone-target compatibility. Verify rollback also preserves parent
  version and prevents partial metadata/link changes.

**Verification:** The broad workspace/startup run passed 292 cases and had
11 intentional backend-specific skips. The three failures in that run used
old test contracts; all pass in the final four-case enumeration and
four-case archived restore/Sync reruns. Other completed selections include
39 adjacent conversation/startup cases, 12 cascade follow-ups, seven
settlement/API cases, 38 SQLite and 10 PostgreSQL clone-target cases, 37
SQLite writer and 18 native subject cases, and 45 focused Python 3.13 SQLite
cases. All four live binder schedules passed with a real pending suggestion
and FORCE RLS checks; the four full suggestion lifecycle cases and the
native semantic lifecycle also passed. Scoped static checks found no new
findings. The shard guard still reports the same eight inherited gaps; no
Task 4 test is newly uncovered.

**Rollout boundary:** Task 5 still owns direct Sync projection. The existing
Notes Tasks checklist update was confirmed to fail the new refusal rule
until its ordinary outer transaction is migrated in Task 6. Keep the parent
task open and do not merge, deploy, or activate this partial stack.

### Task 5: Direct Sync Projection And Semantic Conflict Mapping

**Status:** Direct projection and Workspace-scoped auto-tag capture verified locally
on SQLite and native PostgreSQL (2026-12-14).

**Files:** Modify `chacha/organization_sync_store.py`,
`core/Sync/v2/materializers/notes_organization.py` and, for admitted Sync
conversation projections, `chacha/conversation_store.py`; inspect lifecycle
materializers `notes.py`, `chat.py` for outer composition. The current dev
checkout also pairs accepted core notes with provenance in a single product
unit; admit that unit in `core/Sync/v2/notes_provenance.py` before its delegates
in `chacha/note_store.py` participate. Extend
`tests/Sync/test_sync_v2_notes_organization_materializer.py`,
`test_sync_v2_notes_organization_postgres_contract.py`, and
`tests/Notes/test_notes_organization_sync_surfaces.py`; add admitted upsert and
tombstone cases to `tests/ChaChaNotesDB/test_chacha_conversation_store.py` and
`tests/Sync/test_sync_v2_chat_materializer.py`.

**Consumes:** Admission, `MergedKeywordIdentityConflict`, canonical survivor APIs.
**Produces:** Early-admitted projection; explicit semantic conflict after rollback
without changing accepted envelope identity or retryable contention semantics.

**ADR check:** No new ADR. [ADR-031](../../ADR/031-notes-capability-sync-domains.md),
[ADR-034](../../ADR/034-durable-server-origin-sync-mutation-batches.md),
[ADR-050](../../ADR/050-native-chat-fork-storage-lifecycle.md), and
[ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md) govern
envelope identity, ordered Sync checkpoints, native receipts, and owner
settlement. Keep existing authority before product admission and product
settlement before advancing the Sync checkpoint.

- [x] Using the Notes organization materializer fixtures, create accepted
  merged-reference and merged-source restore envelopes with actual base state.
  Snapshot product and Sync rows before apply. Assert payload/object hashes stay
  unchanged, product mutation rolls back, apply status is conflict, and applied
  object revision/cursor does not advance. Reapply an already-applied envelope
  and verify its existing idempotent outcome is preserved.

In `test_sync_v2_notes_organization_materializer.py`, use its real accepted
envelope helpers for this minimum relationship replay case:

```python
def test_accepted_merged_keyword_reference_conflicts_without_retargeting(
    note_db, sync_store,
):
    domain = "notes.keyword_link"
    _seed_dependencies(note_db, domain)
    envelope = _stored_envelope(sync_store, domain)
    source = note_db.get_keyword_by_text("Dependency")
    assert source["sync_id"] == KEYWORD_ID
    target_id = note_db.add_keyword("Survivor")
    note_db.merge_keywords(
        source_keyword_id=source["id"], target_keyword_id=target_id,
        expected_source_version=source["version"],
    )
    result = NotesOrganizationMaterializer(note_db, domain).apply(
        envelope, store=sync_store,
    )
    stored = sync_store.list_envelopes_for_entity(
        "dataset-1", domain, entity_id=envelope.object_id, limit=10,
    )[0]
    assert result.status == "conflict"
    assert result.metadata["reason"] == "keyword_merged"
    assert stored.apply_status == "conflict"
    assert (stored.object_id, stored.payload_hash, stored.payload) == (
        envelope.object_id, envelope.payload_hash, envelope.payload,
    )
    assert sync_store.get_object_state("dataset-1", domain, envelope.object_id) is None
    assert _projection_count(note_db, domain) == 0
```
- [x] Run the materializer contract and save RED status evidence before changing
  the projection or exception mapping. Include actual PG guard contention.
- [x] Verify successful ready-Workspace capture (2026-12-14). ADR required:
  yes, [proposed ADR-320](../../ADR/320-workspace-tag-capture.md) restricts
  the new profile to one authenticated owner and Workspace. The native chat
  witness, missing keyword parents and link changes use ADR-034 batches.
  Preserve the complete personal domain group and same-dataset dependencies.
  No public enrollment or route changes.
- [x] On SQLite and native PostgreSQL, reproduce missing capture, then verify
  parent-first append, exact retry, removal/restore, adoption of a local link,
  unavailable access, rejected append, failure/resume and replaced-chat
  refusal. A failed projection retains the accepted group but not a new
  watermark. See [rollout guidance](../../Development/workspace-content-writer-fencing-2026-09-25.md).
  Red selections: t5-red, t5-batchred, t5-racred, t5-adoptred and t5-planred.
  Final selections: t5-final (Sync surfaces, materializers and batch) and
  t5-local (local tagging and operation lifecycle subset).
- [x] Replace direct projection's outer product transaction with admission before
  identity/subject reads and `before` callbacks. Preserve existing durable Sync
  authority and payload validation; lifecycle delegates must join admitted entry.
  Top-level projections must start outside product publication. Server-origin
  capture checks this before taking Sync authority, so it cannot checkpoint
  an uncommitted outer product transaction.
- [x] Before admitting Sync conversation upsert/tombstone, construct SQLite
  `deleted` binding values as exact integers `0`/`1` in `conversation_store.py`;
  retain native booleans for PostgreSQL. Keep conversion outside armed binding,
  not in the SQLite publication guard. Add actual admitted SQLite upsert and
  tombstone regression cases, plus PostgreSQL type/behavior parity; verify the
  caller does not fail the exact-native binding contract or silently lose a
  semantic conflict. Do not treat the existing ordinary-SQLite helper tests as
  publication evidence.
- [x] Catch only the typed semantic conflict after product rollback and report
  the existing conflict status shape; other exceptions retain their own handling:

```python
result = MaterializationResult(
    status="conflict",
    conflict_type="whole_object_conflict",
    message="Keyword identity was merged",
    metadata={"reason": "keyword_merged"},
)
```

The matching stored apply status is `conflict`; do not upsert applied object state
on this branch. Busy classification remains retryable, not a merge conflict.

- [x] Run Notes organization materializer, PostgreSQL contract, identity,
  bootstrap, coordinator/API/surface, and chat/note projection regressions,
  including the admitted conversation upsert/tombstone cases on both backends.
  Review the exact Sync status/transaction boundary before Task 6.

The scope of `keyword_merged` is a keyword with a persisted product redirect.
The current canonical merge batch ends with a plain source tombstone and a
relationship-set precondition; its receipt carries local integer IDs rather than
a portable survivor identity. No legacy inference or envelope migration is
part of this task.

Guarded retries recheck their current product prerequisite without restoring
changed local state or downgrading the already-applied envelope. A retry of a
superseded alias keeps its terminal status. Replay reads the durable apply
status under the existing Sync guard, not from a snapshot read before the
guard. A confirmed product commit can advance the Sync checkpoint even if its
connection is discarded during cleanup; an unconfirmed outcome cannot.

Evidence: `task5-note-lifecycle-sqlite-01` (146), the Python 3.13 materializer
run (33), `task5-note-cleanup-final-01` (5, including native PostgreSQL),
`task5-organization-projection-final-02` (106, including stale snapshot and
unprojected base coverage),
`task5-org-native-final-01` (3: authority wait, advisory wait, merged link),
`task5-org-native-post-review-01` (2: advisory wait and merged link),
`task5-replay-green-pg-01` (3 guarded normalization and retry cases),
`task5-server-origin-post-review-01` (28), `task5-batch-post-review-01` (30),
`task5-active-surface-final-01` (7), and the SQLite and PostgreSQL chat receipt,
settlement, and assistant-startup matrices. CLI logs and JUnit records are in
`/tmp/tldw-task-2c-dec10-TyJWW4`; the runs overlap and are not summed.
The 22-file source/test snapshot is recorded in `task5-verified-inputs.sha256`
in that directory.

The API/surface run (154 passed / 2 failed) exposed the two local variants of
`test_organization_only_patch_bumps_version_so_a_stale_patch_conflicts`. The
Sync-backed variants passed. The local `_sync_note_organization` still opens an
ordinary outer transaction: the keyword path reports a failed relink without
bumping the version, and the folder path cannot borrow publication for the
version bump. Keep these tests enabled for the Task 6 caller migration.

### Task 6: Migrate Real Composed Callers

**Status:** Complete locally (2026-12-13). See the
[writer audit](../../Development/keyword-publication-writer-ledger-2026-09-27.md#task-6-acceptance-audit)
for cross-caller evidence. This closes composed caller migration, not
Workspace Sync capture (Task 5) or local enrichment (Task 7).

**Final acceptance checks (2026-12-12 to 2026-12-13):**

1. **Verified** HTTP flashcard creation, single and bulk: SQLite and restricted
   native PostgreSQL passed version-one canonical tags, request-level rollback
   after the last attachment, retry and response order. Removed duplicate
   tag setters. SQLite also covered partial lookup and committed cleanup.
   Evidence: audit6-create-red, audit6-create-green and audit6-create-extra.
2. **Verified** HTTP flashcard PATCH, single and bulk: late replacement
   failure restores version, fields, links and prior attachment. Bulk item
   isolation, last-image detach rollback, retries and committed cleanup passed
   on SQLite and restricted PostgreSQL. Evidence: audit6-patch-red,
   audit6-patch-green and audit6-patch-final.
3. **Verified** local Notes collection create and update: SQLite and restricted
   PostgreSQL roll back late link/unlink faults with collection metadata.
   Alias resolution, stale membership edits, no-op versions, clearing,
   metadata-only preservation and committed checkout discard passed.
   Sync and separate note-save partial-success regressions passed.
   Evidence: audit6-coll-red, audit6-coll-verify and audit6-coll-api-final.
4. **Verified** the focused cross-caller selection and repeated writer scan.
   The three exit runs passed 67 distinct cases including 15 native PostgreSQL
   cases. These supplement the earlier per-caller runs below.

**Parent criteria:** AC1 and AC2 require local publication and stale-result
tests after Task 6. AC3 needs metadata/keyword/commit faults and postcommit
clustering. AC4 needs the tagging-specific borrowed-transaction and
global/Sync compatibility suites. AC5 requires full race evidence, review,
quality gates and disabled-route verification. AC6 remains open for local
publication. AC7 has component evidence for merge
refusal and transaction admission, but still needs final bounded-wait and
failure-path verification. No parent AC or DoD is certified by this audit.

**ADR check:** No new ADR. [ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md)
governs the existing publication owner and native settlement. The canonical
Sync path remains governed by [ADR-031](../../ADR/031-notes-capability-sync-domains.md)
and [ADR-034](../../ADR/034-durable-server-origin-sync-mutation-batches.md).

- [x] Reproduce the two local organization-only PATCH failures.
- [x] Cover stale and unchanged requests, canonical tag aliases, retained
  links on tag restoration, rollback after the version write, and a confirmed
  commit with checkout cleanup failure on both backends. Keep the active
  Sync API tests intact.
- [x] Admit before the note lock/version check and resolve canonical tags
  inside the transaction. Commit resulting tags/folders and the version bump
  together; preserve the existing partial-success behavior on separate note
  saves and do not open a product publication around Sync capture.
- [x] Rerun the local PATCH backend matrix and the Notes API/surface suites,
  review the scope, and record the checkpoint before other caller migrations.

**Notes PATCH verification (2026-12-11):** On Python 3.12.13, the Notes
organization API and surface suites passed all 158 cases, including the
previously failing local cases and the active Sync cases. The relink suite
passed eight SQLite and eight native PostgreSQL 18.6 cases; two separate
create/update partial-success API tests also passed. Bandit, compilation,
and diff checks passed. Ruff reported only the same three findings already
present in the Notes endpoint at the dev base. All 22 verified inputs from
Task 5 still match. Independent review cleared the follow-up: the endpoint
maps native errors after rollback, and the API regression checks both
organization fields before and after the stale request.

Run evidence (isolated `run-tests.zsh`, `py312` profile):
`task6-notes-patch-existing-red-01` and `task6-notes-native-error-red-01`
reproduce the original and error-mapping failures. The final pass logs and
JUnit files are `task6-notes-relink-backends-final-02` (relink backend suite),
`task6-notes-organization-regression-02` (organization API/surface suites),
and `task6-notes-partial-regression-02` (integration cases selected by
`-k surfaces_keyword_partial_failures`). The native tests exercise the same
relink helper as PATCH; the route tests cover SQLite local and active Sync.

**Notes Tasks checklist checkpoint.** Reuse ADR-319 publication and ADR-080
checkout ownership; no new authority or API contract. Preserve the legacy
and canonical Sync capture branches (ADR-031/034) and MCP per-item outcomes.

- [x] Reproduce the local create/status/delete failures on SQLite and the
  bound-task update failure on native PostgreSQL.
- [x] Prove the note version, task record, projections, activity and
  reconciliation state commit or roll back together on both backends, and
  that a later REST batch conflict rolls back a completed first mutation.
- [x] Admit before the first local graph/subject lock, including at the
  outer REST status batch. Close only owned scope preflight reads, and keep
  canonical capture outside product admission.
- [x] Rerun native binder, REST and MCP contracts plus active Sync regressions;
  record verification before migrating other callers.

Local create, projected update/delete, and the REST status batch now own
publication before the note write. Record-only changes keep their existing
ordinary transaction. Standalone reconciliation checks authority before
locking the note in PostgreSQL; a stale snapshot cannot rewrite the tasks.
Sync status items use their existing durable capture without an outer
product transaction; the local all-or-nothing REST batch does not extend
across separate Sync captures.

The isolated Python 3.12.13 `task6-checklist-acceptance-04` run passed all
16 cases without skips. It covers six REST cases on each real backend,
including late rollback, retry, preserved completion time and a confirmed
commit with checkout cleanup failure. Three additional native PostgreSQL
cases cover binder races, reconciliation row locking and owned preflight;
one active Sync case verifies capture starts without a product transaction.

The `task6-checklist-native-and-store-05` run passed all 115 native
compatibility and SQLite task-store cases. The broader
`task6-checklist-local-regression-04` run passed 307 cases, including
reconciliation, REST, Sync and MCP. Its sole failure was a source assertion
for the old bound-boolean SQL; the updated assertion retains the authority
predicate and checks the owned read, and passed in the task-store rerun.
Both `task6-checklist-review-06` cases passed after review strengthened the
Sync check to use the actual REST route and the PostgreSQL check to observe
authority before the note read. Scoped Ruff, compilation, Bandit and diff
checks found no issues; the Task 5 input hashes still match.

**Local Notes Studio regeneration checkpoint.** Use the existing ADR-319
admission and [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)
transaction ownership and keep
[ADR-040](../../ADR/040-synchronized-moodboards-and-studio-authority.md)
Studio scope authority. No new ADR. Do not change ADR-031/034 Sync replay or
capture, or migrate derived-note creation in this checkpoint.

- [x] Reproduce the local regeneration failure: both existing SQLite API
  cases are rejected before the sidecar write (HTTP 400, unadmitted writer).
- [x] Add a REST test that observes both pending writes, forces rollback,
  and proves a retry persists matching note and Studio revisions on SQLite
  and restricted native PostgreSQL.
- [x] Own local regeneration at the admission boundary before authoritative
  reads. Keep both writes and the result snapshot on that checkout and use
  resolved, transaction-local Studio scope for PostgreSQL RLS.
- [x] Verify the REST, Studio store, and active Sync regressions and record
  the results before moving to the next caller.

The local branch takes authority before the note lock, then reads the scoped
Studio row under its native write lock. It writes the note and Studio document
and constructs the result before settling the checkout. Only confirmed-commit
cleanup errors keep the prepared success; pre-commit failures roll back.

On Python 3.12.13, `task6-studio-atomic-red-02` reproduced the HTTP 400 on
SQLite and restricted native PostgreSQL. `task6-studio-api-final-04` passed 17
cases without skips, including a late failure after both writes, a retry of the
same version, and a confirmed commit that discards the checkout on each
backend. A two-connection native test uses a bound Studio dataset, verifies
that regeneration waits for the in-flight diagram writer, and checks that its
manifest survives in the response and stored row. `task6-studio-diagram-no-lock-red-02`
reproduces the overwrite with the row lock disabled only in the test process.

The broader `task6-studio-adjacent-01` run passed 917 cases (Studio service,
markdown and store; native tenancy and migration; active Sync and canonical
contracts). Its only failure was an older v60 test double that did not accept
the checklist resolver's `read_only` argument. The fixed test still checks the
legacy SQL and now checks that the authority read is owned; it passed on its
own and in `task6-studio-api-final-04`. Ruff, compilation and diff checks
passed; Bandit found no new issues relative to the dev baseline. Twenty-one
Task 5 input files are byte-for-byte unchanged; omitting only the Studio row
lock hunk reproduces the frozen hash of the twenty-second, `note_store.py`.

Independent review found no blocker to the atomicity contract. The native
row-lock test covers its concurrency finding. The review also identified a
raw native `BEGIN` failure before Studio writes could start. The later
OpenWebUI checkpoint addresses it at the shared PostgreSQL boundary.

**Local Notes provenance checkpoint.** No new ADR. Use ADR-319/080 for
transaction and checkout ownership and
[ADR-065](../../ADR/065-independent-notes-knowledge-provenance.md) for
independent evidence and immutable local acknowledgments. Preserve
ADR-031/034 active Sync capture and replay.

- [x] Reproduce the ordinary-transaction refusal for local sourced and keyed
  PUT/PATCH saves without changing their version or replay contract.
- [x] Prove keyed create and replacement at the API: fail after the note,
  provenance child, organization, and completed receipt writes; check
  rollback, then retry and replay on SQLite and restricted native PostgreSQL.
- [x] Use existing publication before claiming the receipt, with one owner
  for the note, child, response and receipt. Match confirmed-commit cleanup
  behavior from the earlier local checkpoints.
- [x] Verify that a sourced note linked to a chat message can admit on
  PostgreSQL after validating the link. Close only the owned read.
- [x] Verify that an overlapping local sourced PUT/PATCH with the same key
  replays the acknowledged result instead of reporting a stale parent.
- [x] Run the provenance API, store, and active Sync regressions and record
  results. Leave unrelated composed callers for later checkpoints.

The composed save claims the receipt before the first parent mutation and
uses its connection for the note, independent provenance, and acknowledgment.
The REST loader uses the existing admitted tag replacement by canonical ID;
a valid merged name resolves to its survivor. Requested tag and folder writes
and their acknowledgment reads participate in the same transaction. Plain
unkeyed saves and their best-effort organization behavior remain separate.
The message-link preflight ends only a newly owned read so it cannot leave
an implicit PostgreSQL transaction ahead of admission.

`task6-provenance-replay-race-red-01` reproduced both SQLite version
conflicts by pausing a retry after its receipt lookup missed, then committing
the winning request before releasing the retry. The admitted claim now
decides replay before the local sourced update checks the version.
`task6-provenance-replay-race-green-02` passed PUT and PATCH on both backends
with no skips and one note/provenance version advance per operation.

Independent review also found that a fallback parent lookup could hide a
completed receipt after deletion, and numeric version zero could select
create on a replacement. Both reproduce in
`task6-provenance-replay-followup-red-01`. The fallback now runs only after
the receipt claim, and only an omitted expected version means create.

`task6-provenance-api-final-03` passed 124 API and relink cases, including
plain-save partial keyword failures. `task6-provenance-store-sync-01`
passed 148 provenance and message-store, native migration/RLS, and Sync
lifecycle cases. No skips. Compilation and diff checks passed. Scoped Ruff
had only the three existing Notes endpoint findings; Bandit had only the
existing test credential fixture finding. No Task 5 inputs changed in this
checkpoint.

The final `task6-provenance-after-review-04` run passed 28 focused cases
without skips on Python 3.12.13. It rechecks all pending writes and rollback
on SQLite and restricted native PostgreSQL, confirmed-commit cleanup,
message links, a merged tag replacement, exact concurrent receipt replay
before and after note deletion, version-zero rejection, and restore/import
replay. `task6-provenance-atomic-red-01` shows that replacement was refused
and create dropped its tag before the migration; the PostgreSQL linked note
and merged tag failures reproduce in `task6-provenance-link-red-01` and
`task6-provenance-alias-red-01`. Independent re-review found no remaining
blocker in the changed path.

**Local WebClipper checkpoint.** No new ADR. Reuse ADR-319/080 for checkout
ownership, [ADR-036](../../ADR/036-web-clipper-external-identity-mapping.md)
for owner-scoped clip identity, and
[ADR-066](../../ADR/066-explicit-web-capture-and-refresh-snapshots.md)
for recoverable workspace promotion and refresh. Keep active Sync capture
and replay on their existing path.

- [x] Reproduce the existing local recapture refusal before writing a note.
- [x] Verify initial capture, recapture and inline enrichment commit or roll
  back the note, its clip document and the real semantic indexing work on
  SQLite and restricted native PostgreSQL with semantic indexing enabled.
  Check SQLite's legacy `sync_log` trigger separately; do not revive legacy
  Sync on PostgreSQL.
- [x] Admit local writes before authoritative reads. Keep attachment I/O,
  filing and workspace promotion after the canonical transaction as before.
- [x] Make final save status specific to its capture, not the clip's
  last-modified timestamp. Persist local analysis without replacing the
  budget. Return a retryable response for publication admission contention.
- [x] Recheck API, store, active Sync and promoted-workspace regressions and
  record acceptance before starting another caller.

On Python 3.12.13, `task6-webclip-after-review-01` passed 137 tests without
skips. The six SQLite and restricted native PostgreSQL fault cases observe
the updated note, clip document, semantic state and queued `index_note`
work on the write checkout. The same records revert to their pre-request
state after a fault, and retry commits them together. The SQLite cases
also check the legacy change-log trigger. Additional cases cover confirmed
commit despite cleanup failure, a retryable busy response, and interleaved
captures and enrichments. `task6-webclip-promoted-request-green-01` passed
the real native workspace promotion, replay and refresh test under separate
request scopes. No change to workspace source jobs, attachment atomicity,
or stale enrichment rendering is part of this checkpoint.

**Local Notes Graph tag acceptance checkpoint.** No new ADR. Apply
[ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md) and
ADR-080 to the local product transaction. Keep active Sync capture and the
existing claim, lease recovery, and replay contract.

- [x] Reproduce the unadmitted membership write using the actual local
  decision factory; observe a late failure after the real decision finalizer.
- [x] Own local tag product writes before resolving the current keyword
  and locking the acceptance and note. Keep any new keyword, membership,
  accepted decision, and completed receipt on that checkout.
- [x] Verify rollback and same-key retry on SQLite and restricted native
  PostgreSQL, including previously existing tags and merged-source refusal.
- [x] Verify independent note-fingerprint revalidation and response
  recovery after confirmed-commit cleanup failure.
- [x] Rerun focused graph decision, legacy lifecycle, and active Sync regressions.
  Leave related-note-only and other composed callers on their existing paths.

`task6-graph-tag-red-01` reproduced refusal at the ordinary transaction
boundary on SQLite and restricted native PostgreSQL. The admitted owner
precedes keyword resolution and the existing graph fence. A late failure
restores the product rows and keeps the original in-progress claim.
`task6-graph-atomic-observer-02` passed all four cases for a new or existing
keyword, with a separate checkout checking rollback and committed state
before the retry is replayed. Fingerprint change, merge survivor, and
confirmed-commit cleanup also passed on both backends.

The broader `task6-graph-tag-regression-01` run was interrupted during
native fixture setup after 29 completed cases with no failures. The old
note-edit/delete rollback test also reproduced the retired ordinary
transaction shape on its own; the same assertions with an admitted test
owner passed on both backends (8 cases in
`task6-graph-lifecycle-fixture-green-01`).

Independent review found no blocker. Its late-conflict follow-up verified
that a conflict after finalization first rolls back the keyword, membership,
and accepted acknowledgment, then completes the separate lease release as
pending. `task6-graph-tag-final-02` passed 24 focused local, native adapter,
and active Sync cases on Python 3.12.13 with no skips. Ruff, compilation,
Bandit, and diff checks passed.

**Local OpenWebUI folder-mirror checkpoint.** No new ADR. Reuse
[ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md) and
ADR-080 for publication and checkout ownership. Preserve the active Sync
capture and replay covered by ADR-031/034.

- [x] Reproduce partial local folder state after a fault at the real
  conversation-link write.
- [x] Admit the local mirror before resolving the hierarchy or keyword.
  Reuse canonical keyword survivor resolution and keep both links on the
  same owner. Keep the chat and message import outside that transaction.
- [x] Use a read owned by the selected ChaCha checkout for the worker's
  source-reference lookup. Do not depend on an ambient HTTP RLS scope.
- [x] Verify standalone commit, late rollback, and admitted caller rollback
  using separate readers on SQLite and restricted native PostgreSQL.
- [x] Recheck the actual importer, local retry and collision behavior, and
  active Sync before moving to another caller.
- [x] Verify that native `BEGIN` failures become optional folder warnings
  both before and after PostgreSQL enters the transaction.

`task6-openwebui-red-01` reproduced durable partial mirrors on both
backends after the conversation link was written. It also reproduced refusal
to reuse a merged folder keyword and a native source-reference lookup miss.
`task6-openwebui-worker-lookup-red-01` showed the resulting PostgreSQL
retry attempt duplicate messages instead of skipping the imported chat.
The local publication now resolves the survivor and owns all folder and
membership writes. A raw database failure rolls them back and reports a
sanitized folder warning without removing the chat or its messages.

`task6-openwebui-final-01` passed 53 cases without skips on Python 3.12.13.
The four standalone/outer-rollback cases observe pending writes and compare
committed state from a separate checkout on SQLite and restricted native
PostgreSQL. The suite also covers merged-keyword reuse, confirmed-commit
cleanup, the actual source DB import and duplicate retry, worker dispatch,
and active Sync capture, replay and append failure. Compilation and diff
checks passed. The four Ruff and two Bandit findings in unrelated conversation
store methods were reproduced at HEAD; no new finding was introduced.

Independent review found that a raw native `BEGIN` error still escaped the
importer's optional failure handler. `task6-openwebui-native-start-red-01`
reproduced it before and just after the native transaction started.
PostgreSQL publication start now normalizes driver errors without changing
owner-start tracking or settlement. The complete
`task6-openwebui-after-review-02` run passed 57 tests with no skips,
including both importer faults, a clean subsequent import, and the existing
native rollback and cleanup controls. Re-review found no remaining blocker.

**Local bulk Notes create checkpoint.** No new ADR. Reuse ADR-319/080 for
one publication per tagged item and ADR-065 for the existing compound
response and optional receipt. Do not change ADR-031/034 active Sync capture.

- [x] Reproduce a bulk item reporting success after a tag write fails.
  Observe the actual note and link writes, with valid siblings on both sides.
- [x] Route tagged local items through the existing atomic note and
  organization writer. Preserve item order, mixed-batch HTTP 207, and
  post-commit effects only for saved items.
- [x] Verify commit and late rollback on SQLite and restricted native
  PostgreSQL, including strict false-link handling, canonical aliases,
  and retry using the failed item's original note ID.
- [x] Use the prevalidated acknowledgment for a fresh, unkeyed tagged save
  without provenance; no second provenance read after commit. Preserve
  the policy recheck for active Sync and keyed/provenance responses.
- [x] Sanitize direct and wrapped database failures without hiding semantic
  conflicts or the publication owner's explicit unknown-outcome diagnostic.
- [x] Rerun scoped bulk, active Sync, reconciliation, and activity checks.
  Leave standalone and literal-import callers outside this checkpoint.

`task6-bulk-notes-red-01` reproduced four false-success cases: both SQLite
and restricted native PostgreSQL returned HTTP 200 when a second link raised
after writing or returned `False`. `task6-bulk-notes-green-01` passed those
four cases after the migration. Independent reads confirm that both siblings
commit with canonical links, the failed note and all of its new tags and
links roll back, and retrying that ID creates version 1. The rollback also
suppresses Companion activity for the failed item.

`task6-bulk-notes-ack-red-01` reproduced a committed note and tag falsely
reported as failed on both engines when the endpoint repeated provenance
attachment outside the transaction. A fresh, unkeyed tagged item without
provenance now uses its validated acknowledgment.

`task6-bulk-notes-storage-red-01` reproduced raw driver details in the
failed-item response on both databases. The compound note writer now
normalizes storage errors wrapped by the database facade. Independent
re-review found no remaining blockers.

`task6-bulk-notes-final-02` passed 32 cases with no skips on Python 3.12.13.
Coverage includes real SQLite and restricted native PostgreSQL commit,
rollback and retry, acknowledgment failures after commit, keyed and active
Sync replay, portable provenance, conversation links, rate limiting,
auto-title, Companion activity, and checklist reconciliation. Compilation
and diff checks passed. Ruff and Bandit reported only baseline findings.

**Local Notes import checkpoint.** Reuse ADR-319/080 and ADR-065; preserve
ADR-031/034 Sync capture. No new ADR.

- [x] Reproduce partial tagged creates, overwrites and copies after a late link failure.
- [x] Publish one imported row at a time, including explicit keyword clears,
  without falling back to a non-atomic copy after a keyword conflict.
- [x] Verify independent reads, sibling success, retry and replay on the
  relevant API paths, including SQLite and restricted native PostgreSQL.

`task6-import-red` reported success for all six interrupted writes.
`task6-import-green` passed all six new SQLite/native PostgreSQL cases,
including restoration of overwritten content and links and no orphan copy.
One existing mock still expected standalone tag lookup and a database-assigned
copy ID. After updating only that test, `task6-import-compat` passed all
20 compatibility cases, including active Sync, replay and activity.

**Local chat knowledge checkpoint.** No new ADR; reuse ADR-319/080
for publication and preserve ADR-031/034 active Sync.

- [x] Exercise rejected links and a failure after the optional card insert.
- [x] Publish note, canonical links and card on one admitted checkout.
- [x] Verify both engines and active Sync regressions.

`task6-chat-red` reached the card insert without either requested tag on
both engines. After changing the local transaction, `task6-chat-green`
exposed an implicit native transaction left by the message preflight.
The message and image getters now use owned read-only queries.
`task6-chat-final` passed 25 tests including independent rollback and retry
checks on SQLite and restricted native PostgreSQL, plus active Sync.
`task6-chat-messages` passed all 39 message-store tests.

**Local conversation PATCH.** No new ADR. Reuse ADR-319/080 and
preserve ADR-031/034 active Sync.

- [x] Reproduce partial metadata and link changes under injected failure.
- [x] Admit before updating the conversation and replacing canonical links.
- [x] Verify rollback, retry, clear and active Sync on the relevant paths.

`task6-conv-red` reproduced a false 200 on SQLite and a leftover
latest-message read transaction on native PostgreSQL. `task6-conv-green`
passed 66 cases including both backends, a late link exception, rejected
unlink, successful retry, stale-version conflict, clear and Sync preflight.

**Local MCP notes.create.** Reuse ADR-319/080, ADR-065 and ADR-031/034;
no new ADR. `task6-mcp-create-red` reproduced durable notes after a late
link exception on both engines. `task6-mcp-create-green` passed 12 tests,
including SQLite and restricted native PostgreSQL checks of late failure,
rejected links, canonical alias resolution and successful retry through
the MCP tool. Active Sync retains its separate capture and replay.

**Local MCP tag edits.** Reuse ADR-319/080 and ADR-031/034, no new ADR.
`task6-mcp-tags-red` reproduced persisted changes despite failure in all six
operation/backend combinations. One publication now owns each local edit
and response. Active Sync remains separate. `task6-mcp-tags-green` passed
18 tests including rollback after the second write, false write results,
retry and canonical membership on SQLite and restricted native PostgreSQL.
`task6-mcp-tags-remove` reran both removal cases with added checks for
retired and unknown keywords; both passed.

**MCP flashcards.tags.set.** Reuse ADR-319/080; no new ADR.
`task6-mcp-card-tags-red` reproduced committed changes after tool failure
on both engines. `task6-mcp-card-tags-green` passed 18 tests including
independent reads of the version, JSON mirror, links and keyword rollback,
canonical retry and clear on SQLite and restricted native PostgreSQL.

**MCP single and bulk flashcard creation.** Reuse ADR-319/080, no new ADR.
`task6-mcp-card-create-red` showed cards persisted after late tool failure
in all four cases. `task6-mcp-card-create-green` passed 22 tests covering
rollback and retry through both tools, ordered JSON, canonical links and a
mixed batch on SQLite and restricted native PostgreSQL. After updating
the cleanup test double and shared method references,
`task6-mcp-card-create-san-final` passed all 14 sanitization tests.

StudyPacks checkpoint (complete): verified tagged regeneration through the public
service, including rollback after supersession and independent reads on SQLite
and restricted native PostgreSQL. Generation, storage and provenance: 73 passed
on Python 3.12, including SQLite committed-cleanup acknowledgment.

Quiz remediation checkpoint: 15 service tests passed, including SQLite and
restricted native PostgreSQL late-insert rollback, canonical tags, retry and
existing-deck reuse. The conversion owns publication before reading active rows.

Study Suggestions follow-up checkpoint: verified tagged two-card commit and
rollback after bulk insertion on SQLite and restricted native PostgreSQL.
Independent reads include deleted decks. SQLite also covers incomplete batches,
deck-name collision retry and acknowledgment after committed cleanup failure.

Text flashcard import checkpoint: verified HTTP rollback after the second
row's tag writes, prior-row durability, canonical tags at version one and
retry on SQLite and restricted PostgreSQL. Both engines also passed untagged
rollback and committed-cleanup cache tests.

JSON flashcard import checkpoint: SQLite and restricted native PostgreSQL
reproduced deck leakage after a failed second JSONL row. The shared row
writer now preserves the first row at version one, rolls back the failed row
and its tags, and accepts its retry in a JSON items envelope.

APKG checkpoint: real two-row uploads on SQLite and restricted PostgreSQL
reproduced a leaked second deck. Verified per-row rollback, retained first
card, canonical JSON and links at version one, and retry. Separate tests on
both engines also fail after attaching a staged image and verify rollback
and reuse of the asset. Archive media staging stays outside row publication.

**Files:** Modify only ledger-confirmed sites in
`core/Notes_Graph/suggestion_local_mutations.py`,
`core/DB_Management/chacha/note_graph_suggestion_store.py`,
`core/Chatbooks/openwebui_folders.py`, `core/WebClipper/service.py`,
`core/Notes/Notes_Library.py`, `api/v1/endpoints/notes.py`, `chat.py`,
`flashcards.py`, and MCP notes/flashcard implementation modules.
Include ledger-confirmed `core/StudyPacks/generation_service.py`,
`CharactersRAGDB.convert_quiz_remediation_questions`, and
`api/v1/endpoints/study_suggestions.py` tag-bearing card creation paths.
On the current dev baseline, include the outer owners in
`core/Notes_Tasks/service.py` (local checklist projection),
`core/Notes/studio_service.py` (local regeneration), and
`core/Notes/provenance.py` (atomic note, receipt and child writes). Include
the notes API organization replacement that composes a note version bump.
Cover standalone and composed note creation at the same time: its semantic
dirty write needs scope authority before the insert, not a change to the
caller's commit ownership.
Tests: existing Notes Graph local-merge integration, OpenWebUI folder mirroring,
Notes API/bulk workflow, WebClipper, Notes Tasks/Studio/provenance, and MCP
CRUD/tags suites.

**Consumes:** Verified ledger and all earlier writer contracts.
**Produces:** Compatible API/import/graph/tool callers without late admission.

- [x] Verified the named graph, OpenWebUI, WebClipper, bulk Notes, MCP,
  StudyPacks, remediation and Study Suggestions checkpoints below. Graph
  refusal is covered by `test_local_acceptance_keeps_survivor_after_source_restore_is_refused`;
  revalidation by `test_local_tag_acceptance_rechecks_note_after_claim`.
  The OpenWebUI equivalent is `test_local_mirror_hierarchy_keyword_and_links_settle_together`
  with both last-link and outer-caller faults.
- [x] Add each caller's smallest failing behavior contract before editing it:
  local graph acceptance finalizes atomically, folder import links collection
  and conversation, clip capture retains outbox ownership, bulk notes creation
  links all tags, and MCP returns canonical results. Keep actual DB integration.
  Cover StudyPacks, quiz remediation, and study-suggestion tag-bearing creation
  through their real public callers; stored tag names, active keyword links,
  and rollback behavior must agree rather than persisting JSON-only tags.
  Explicitly migrate
  `test_local_acceptance_rechecks_survivor_after_source_restore`: its injected
  `add_keyword(source["keyword"]) == source["id"]` contradicts the approved
  no-implicit-merge-restoration contract. Assert that the attempted restore is
  refused or resolves to the existing survivor according to local command intent,
  and retain separate fingerprint-change/revalidation coverage. Do not simply
  delete the stale-source acceptance test or permit resurrection for compatibility.

In `test_openwebui_folder_mirroring.py`, retain the current caller's namespace
and ownership fixture while proving the joined outer rollback contract:

```python
def test_local_folder_mirror_joins_admitted_outer_transaction(folder_db):
    db, conversation_id = folder_db
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db._keyword_publication():
            result = mirror_openwebui_folder_for_conversation(
                db, conversation_id=conversation_id,
                namespace_segments=["OpenWebUI", "Atomic"],
                source_path_segments=["Papers"], source_folder_id="atomic-folder",
                metadata={"source": "test"}, owner_user_id="openwebui-folder-user",
            )
            assert result.conversation_keyword_linked
            raise RuntimeError("caller rollback")
    assert db.get_keyword_collection_by_name("Atomic") is None
    assert db.get_keywords_for_conversation(conversation_id) == []
```
- [x] Run one focused RED caller group at a time; do not patch unrelated failures
  without proving they are introduced or finding a tracked baseline task.
- [x] Migrate outer product composition before the first subject lock. Existing
  graph authority is fenced before publication and acceptance callbacks run
  inside admitted product work:

```python
with self.note_db._keyword_publication() as conn:
    guarded_mutation.before(conn)
    self.note_db._require_keyword_publication(conn)
```

Do not move an arbitrary callback before admission. The entry's fixed authority
fence permits existing dataset checks to repeat without a new reverse edge.
Sync-aware callers release product admission before durable envelope capture.

- [x] Rerun each caller suite, direct-SQL search, and ledger review. Classify
  clone's native workspace-note JSON as distinct from the ChaCha graph unless
  an inspected path actually touches keyword relationships. Do not add guards
  or conversions to isolated formats merely because they contain a `keywords` field.
- [x] Review all composed callers and verify no unadmitted fallback was added.
  Do not proceed to certification with an unclassified writer hit.

## Stage 3: Local Tagging And Race Closure

**Goal:** Finish the unpublished local slice against the shared admission boundary.
**Success Criteria:** The preserved local matrix is fully green with valid race
barriers; active-Sync/global behavior remains covered and accurately scoped.
**Tests:** Workspace tagging, operation lifecycle, independent-process races.
**Status:** Complete locally (2026-12-14). Tasks 7 and 8 verified. The
Task 9 publish gate remains separate.

### Task 7: Separate Preflight, Compute, And Local Publication

**Status:** Complete locally (2026-12-14). No new ADR; ADR-080 governs checkout
ownership and ADR-319 governs publication. See the
[writer ledger](../../Development/keyword-publication-writer-ledger-2026-09-27.md#task-7-local-workspace-tagging).
The initial SQLite selection (`t7-contracts`) failed five behavior cases before
implementation. The subsequent identity selection (`t7-identity-real`) exposed
device-label confusion and same-ID chat replacement on both engines. The
locked comparison now also includes the immutable source incarnation.

**Files:** Modify `core/Chat/conversation_enrichment.py` and
`core/DB_Management/ChaChaNotes_DB.py`; extend
`tests/DB_Management/test_workspace_auto_tagging.py`,
`test_conversation_enrichment_operation_lifecycle.py`, and
`tests/Notes/test_notes_organization_sync_surfaces.py`.

**Consumes:** Fresh/joined admission, canonical desired sets, busy/conflict types.
**Produces:** Atomic metadata+links, canonical result keywords, owned read preflight,
unchanged eligibility/manual readiness behavior, postcommit optional clustering.

- [x] Add RED cases proving computation runs after the owned read transaction
  closes, borrowed/native/raw work remains untouched, survivor aliases dedupe,
  and guard timeout returns `publication_busy`. Add real independent-connection
  history-edit/delete and manual-topic-change races.

```python
def test_workspace_tagging_reports_admission_busy(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    before = _snapshot(db)

    @contextmanager
    def busy_publication(**kwargs):
        raise KeywordPublicationBusyError("Keyword publication is busy")
        yield

    monkeypatch.setattr(db, "_keyword_publication", busy_publication)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason == "publication_busy"
    assert _snapshot(db) == before
```

This injection verifies result mapping only; Tasks 2 and 8 must prove the actual
backend deadline and rollback behavior without substituting a mock guard.
- [x] Run those selections before modifying the existing local patch.
- [x] Keep eligibility/no-message/manual exits before requiring Sync readiness.
  Pin the existing operation checkout, establish ownership before reads, close
  the owned read phase, and compute outside all publication locks. Do not
  rollback an implicit transaction solely because a driver says it is active.
- [x] Replace local publication's ordinary transaction with shared admission,
  retaining parent, owner/scope, history/version, and manual-override checks:

```python
with db._keyword_publication() as conn:
    parent = db.workspace_store.get_workspace(conversation["workspace_id"], conn=conn, for_update=True)
    if not _available_workspace(db, parent):
        return skipped("workspace_unavailable")
    state = db.conversation_resume_store.get_roleplay_resume_state(
        conversation["id"], conn=conn, lock_for_update=True,
        owner_client_id=db.owner_user_id if db.backend_type == BackendType.POSTGRESQL else None,
    )
```

After current snapshot validation, stage topic metadata and the complete canonical
desired set on this same connection. Return success/canonical keywords only
after the owner context exits successfully. Translate busy/failure after rollback;
strict nested errors cannot become success-like results inside a live owner.

- [x] Keep manual override watermark-only and optional clustering postcommit.
  Review the current active-Sync owner/parent preflight expansion against the
  approved local-only boundary; retain only behavior justified by compatibility
  tests and the admitted projection contract.
- [x] Run the full workspace auto-tag file, lifecycle group, global enrichment
  tests, and all selected canonical Sync cases; require zero PG-unavailable skips.

Python 3.12.13, SQLite 3.50.4 and native PostgreSQL with psycopg 3.3.9:
`t7-accept-a` (45), `t7-accept-b` (38), `t7-accept-c` (28) and
`t7-accept-cleanup` (2) passed without JUnit overlap, failure, error or skip.
71 Workspace tests (34 SQLite, 37 restricted PostgreSQL), 25 lifecycle
tests (13 PostgreSQL), 3 global and 14 selected Sync tests. The owner-change
race verifies RLS denial before an isolated admin writer transfers ownership;
the tagger remains restricted. Ruff and Bandit (excluding test assertions)
passed for the five Python files. The forward merge barrier now observes
admission attempts; reverse order and process-level proof remain Task 8.

### Task 8: Replace The Deadlock Barrier And Prove Cross-Process Coordination

**Files:** Extend `test_workspace_auto_tagging.py`, `test_keyword_publication.py`,
and `test_keyword_publication_writers.py`.

**Consumes:** Fully participating runtime writers and tagging integration.
**Produces:** Deterministic real-backend race evidence, not a test-only mutex.

- [x] Rewrite only the current circular merge test barrier: merger holds
  admission; tagger announces attempting entry; assert it has not reached
  parent/conversation locking; release merger; join both futures and verify
  canonical links and successful outcomes. Test the reverse ordering too.
- [x] Add merge/delete/projection/tag commit and rollback variants. Use bounded
  events and actual lock inspection rather than sleep-based success assertions.
  A test must not require the blocked writer to acquire a forbidden inner lock.
- [x] Add a spawned subprocess using the official fixture's existing DB target,
  not a new hand-built PG database. The child constructs its own backend and
  operation scope, attempts admission, reports entry/release through a pipe,
  and closes only its own checkouts. Keep credentials out of logs. Parent-owned
  fixture teardown waits for child exit.

**Implementation (2026-12-14):** The module-level `_process_publication`
uses a spawned interpreter and a duplex pipe. It opens its own checkout and
signals readiness **before** the parent acquires admission: cold-start DDL is
not evidence of contention. PostgreSQL uses the official per-test config,
the same owner and a completed PID read. The observer requires both an
ungranted advisory lock in `pg_locks` and the expected blocking backend in
`pg_blocking_pids`. SQLite uses a second device label on the same file,
requires a real busy result at 150 ms, then retries after settlement.
The parent cannot see the child's staged keyword until release and commit.
Both outcomes verify durable state, bounded IPC and clean child exit.

The two tagging orders cover both waiting through settlement and a shorter
deadline with explicit retry. Waiters verify the surviving tag set, migration
counts or stale snapshot result. A separate SQLite connection probes
`BEGIN IMMEDIATE` for a structured busy code. Projection and flashcard races
exercise the real guarded relationship callback, local merge, rename and
card tag methods. A stale Sync projection must conflict rather than silently
redirect; a reopened accessor checks link IDs and the card's JSON mirror.
These tests change no production policy (ADR-080 and ADR-319).

- [x] Run the three files with JUnit/log capture and record actual pass/skip/
  failure counts. Repeat the focused race selection to catch leaked admission
  state; repetitions are stability evidence, not additional unique tests.

**Verification (2026-12-14, Python 3.12.13, SQLite 3.50.4, psycopg 3.3.9):**
JUnit totals by unique class and test name, including parameter IDs:

| File | SQLite passed | Native PostgreSQL passed | Skipped |
| --- | ---: | ---: | ---: |
| test_keyword_publication.py | 14 | 12 | 2 |
| test_keyword_publication_writers.py | 47 | 45 | 0 |
| test_workspace_auto_tagging.py | 42 | 45 | 0 |

No failures or errors. The two existing SQLite-only raw transaction and
generation checks skip their PostgreSQL parameters; neither backend was
unavailable. Evidence: t8-guard, t8-tag, t8-wait, t8-writers, t8-writers-rest,
t8-tag-rest and t8-deadline. The latter also verified the strengthened
merge-first lock observation. Six additional native controls (shared five-second
budget, stricter deadlines, post-admission timeout, distinct and colliding
keys) and 21 error-redaction units passed. Across these groups: 232 distinct
passes. The t8-repeat selection passed all 61 overlapping race cases, not
counted again. Ruff and Bandit (excluding test assertions) passed on the three
files. This is local regression evidence, not independent review or rollout.

## Stage 4: Verification, Documentation, And Publish Gate

**Goal:** Review and verify the complete participating slice before publication.
**Success Criteria:** All selected gates pass, all remaining limitations are
explicit, and no helper-only intermediate patch is published.
**Tests:** Full affected groups, Ruff, scoped Bandit, shard coverage, diff checks.
**Status:** Verified locally with baseline exceptions (2026-12-14). See the [writer fencing and rollout guide](../../Development/workspace-content-writer-fencing-2026-09-25.md).
Existing ADR-080 and ADR-319 apply; no new architecture decision.

### Task 9: Complete The Evidence And Reviewable Checkpoint

**Files:** All earlier touched files; update
`Docs/Development/workspace-content-writer-fencing-2026-09-25.md`, this plan,
and TASK-12020.50.2. No route/config enablement.

**Consumes:** Completed ledger, writer/identity/status contracts, race evidence.
**Produces:** Verified implementation checkpoint, rollout instructions, accurate
Backlog/PR scope, preserved human-summary merge gate.

- [x] Run the full new/changed contract files and affected regression groups in
  isolated invocations, not one resource-unstable process. Core groups include:

```bash
python -m pytest tldw_Server_API/tests/DB_Management/test_keyword_publication.py tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py tldw_Server_API/tests/DB_Management/test_sqlite_publication_bindings.py tldw_Server_API/tests/DB_Management/test_keyword_publication_writers.py tldw_Server_API/tests/DB_Management/test_workspace_auto_tagging.py -q
python -m pytest tldw_Server_API/tests/DB_Management/unit/test_postgresql_error_redaction.py tldw_Server_API/tests/DB_Management/test_chacha_postgres_transactions.py tldw_Server_API/tests/DB_Management/test_chacha_operation_scope.py tldw_Server_API/tests/DB_Management/test_transaction_error_logging_backends.py -q
python -m pytest tldw_Server_API/tests/DB_Management/test_local_keyword_merge_survivor.py tldw_Server_API/tests/DB_Management/test_local_keyword_survivor_migration.py tldw_Server_API/tests/DB_Management/test_flashcard_tag_rows_backends.py tldw_Server_API/tests/DB_Management/test_flashcard_lifecycle_backends.py -q
python -m pytest tldw_Server_API/tests/Sync/test_sync_v2_notes_organization_materializer.py tldw_Server_API/tests/Sync/test_sync_v2_notes_organization_postgres_contract.py tldw_Server_API/tests/Sync/test_sync_v2_notes_organization_identity.py tldw_Server_API/tests/Sync/test_sync_v2_notes_organization_bootstrap.py tldw_Server_API/tests/Sync/test_sync_v2_chat_materializer.py tldw_Server_API/tests/ChaChaNotesDB/test_chacha_conversation_store.py -q
python -m pytest tldw_Server_API/tests/Notes/test_notes_organization_sync_surfaces.py tldw_Server_API/tests/Notes/test_notes_organization_sync_api.py tldw_Server_API/tests/Chatbooks/test_openwebui_folder_mirroring.py tldw_Server_API/tests/Notes_Graph/integration/test_suggestion_local_keyword_merge.py -q
```

Also run every ledger-confirmed caller suite, workspace clone/deletion fencing,
global chat enrichment, WebClipper/MCP, and staged clone-target compatibility.
Document true environment-dependent skips; no stale/failing contract is disabled.

- [x] Run touched-file Ruff and scoped Bandit in the venv. Include every touched
  production file, not just the enrichment module. Run the existing shard guard:

```bash
python Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml
git diff --check
```

Existing DB_Management directory coverage should include the new tests; verify
rather than assume. Record any baseline lint/security finding separately from
new findings and fix new findings before completion.

- [x] Request independent review of shared transaction changes, concrete caller
  ledger, Sync conflicts, mirrors, and race harness. Verify and address findings,
  then rerun their focused gates and the affected regression group.
- [x] Update writer-fencing documentation with exact results, fresh/borrowed
  transaction contract, stable namespace, canonical versus local behavior, and
  the required all-writer drain/restart checklist. Mark stage statuses and
  Backlog criteria only from evidence; parent task stays open for uncertified work.
- [x] Before committing, recheck the complete local tagging matrix is green,
  inspect staged paths, and ensure generated/PID artifacts are absent. Stage
  only this task's production/tests/spec/plan/Backlog/docs; no `git add .`.
  Commit without bypassing hooks, e.g. `fix(workspaces): serialize keyword publication (TASK-12020.50.2)`.
- [ ] Keep draft PR #3020 scope/status accurate. Push only the complete verified
  checkpoint under existing user authorization; never an intermediate guard-only
  repair. Merge remains blocked on normal review/checks and a human-authored
  Change summary. This plan does not authorize route enablement or merge.

### Task 9 Local Evidence (2026-12-14)

Base `5fa43123456`, Python 3.12.13, SQLite 3.50.4, psycopg 3.3.9,
psycopg-pool 3.3.3, SQLGlot 25.0.0. Used separate pytest processes and
temporary directories, the repository PostgreSQL plugin against a required
native cluster, and JUnit reports. Results below are **initial batch results**
plus follow-ups, not a claim that every initial invocation was green.

| Group | First result | Resolution |
| --- | --- | --- |
| Publication controls / caller regressions / direct Sync | 527 / 377 / 273 passed | Initial coverage; affected caller reruns below. |
| Clone, deletion and staged targets | 153 passed, 4 Jobs skips | All four PostgreSQL cases passed with RUN_JOBS=1. |
| PostgreSQL native controls | 182 passed, 1 failed | Hypothesis input-generation health check (1.07 s); Unicode property passed alone and with organization controls, unchanged. |
| Notes, graph, imports, Sync surfaces and global chat | 996 passed, 2 failed | Scoped fixture reads before later writes. All 23 suggestion lifecycle tests passed, including both failures. |
| Database regressions | 537 passed, 18 failed | Both parent-create cases passed, as did the eight organization/key checks and 15 ordinary transaction diagnostics. Require a live parent, use admitted rollback for organization writes and ordinary character writes for driver fault injection. |
| Workspace startup, lifecycle and API | 700 passed, 11 failed, 12 skips | Closed asset snapshot before deletion; two restore, ten authority/snapshot and eight replay checks passed. No status expectations relaxed. |
| MCP / WebClipper / history follow-up | 134 passed, 2 failed | Skip a redundant tag transaction for a new empty clip. Seven cleanup, resync and HTTP tag cases passed. |
| Final writer/admission and tagging/enrichment groups | 132 passed, 2 skips / 92 passed | Includes commit/rollback, merged IDs, both deletion orderings and actual SQLite contender refusal. |

Across these and focused review gates, latest result by JUnit classname and
parameterized test name: **4,070 passed, 14 skipped, zero unresolved failures**.
Every touched test module represented. Skips: two SQLite checkpoints on PG;
one fractional-revision test unsupported by PG integer storage; eleven
PostgreSQL-specific driver, preflight and row-lock cases on SQLite. No
backend-unavailable skips. Do not count repeated tests as additional passes.
Local evidence labels: t9-pub, caller, sync, clone, clone-jobs, pg-all, notes,
ws, db, post, tagging, writers, history, alias, links, clip-confirm,
restore-confirm, org-confirm, parent-confirm, graph-confirm, diag, authority,
replay (t9- prefix throughout). Test scratch databases are disposable.

Three independent read-only reviews covered admission/races, caller and
mirror semantics, and Sync/history composition. Follow-up reviews cleared
the fixes including ordinary PostgreSQL dispatch, owner revalidation,
direct SQLite contention and global watermark rollback. See Task 9 in
the ledger for ownership. No routing/configuration change; draft #3020
remains on its earlier branch. This count predates the Task 5 Workspace
capture follow-up above. Do not enable routes on this evidence.

Quality comparison on 123 Python paths versus tracked base files: Ruff
72 vs 78; Bandit excluding test assertions 44 vs 44, no new findings by
file/rule/diagnostic. Six test-only subprocess warnings were reviewed and
annotated at fixed interpreter/argument probes. Compilation and diff checks
passed. The shard guard still reports the same eight unrelated uncovered
files on both trees (5,727 vs 5,735 test files); none of the added files
is uncovered. These are baseline exceptions, not green repository-wide
gates. No change to the shard baseline or ignore list.

### Task 9 Integration Check (2026-12-14)

The local verification above does not certify integration with current dev.
Read-only merge previews at `e08bb26cf25` found 36 conflicting files against
`651e415f89a` and 34 against draft #3020 (`332a95cd288`). The draft has
eight commits outside this checkpoint. Do not force-push this branch over it.
The integration below reconciles dev's conversation tagging journal
(`9da41a8fef3`), native Sync selection and migration history (ADR-312).
The branch-local decisions now use ADR-319 (publication) and ADR-320
(Workspace tag capture). Preserve the draft's clone, UI and message fences.
No release, route activation or merge into dev is authorized here.

#### Integration worktree checkpoint (2026-12-14, in progress)

- Preserved the eight draft commits through a merge of `332a95cd288` into
  `20d7234e3a8`. All 42 conflicted paths resolved. ADR assessment: no new
  decision. Follow ADR-312/313: race the first admission lock, not a borrowed
  delete. After admission closes durably, PostgreSQL may refuse a writer
  immediately. The cascade remains a separate publication.
- Python 3.12.13, SQLite 3.50.4 and native PostgreSQL via psycopg 3.3.9:
  `int-race03` (4 passed) and `int-send01` (6 passed). Scoped checks:
  `int-bound03` (20 passed), `int-cloneunit01` (49 passed).
- UI runs: `store02` 295, `mgr02` 66, `owned05` 13, `header05` 132,
  `route02` 131 passed. These are focused results, not a full suite.
- Local merge `e40245335b3` retains PR #3020; `0822561b4ce` also retains
  `origin/dev` at `1c962ff70f0`. No branch rewrite. UI connection tests:
  71 passed. Shared typecheck: 33 diagnostics outside the integration paths.
- The first acceptance run exposed SQLite archive parameter rejection and
  a PostgreSQL savepoint inside publication. Use a typed SQLite value and
  conflict-targeted insert, then classify the visible winner without disclosing
  a hidden owner. Both new race cases failed before the fix. `freshgreen01`:
  14 passed, one SQLite-only test skipped on PostgreSQL.
- `syncdec14`: 311 passed (Sync materializers, guarded mutation, organization,
  provenance, notes tasks and conversation store). This run started before
  the final deletion and Sync watermark fixes. `maxread02`: both history
  reads and the 101-message cascade passed on both databases after scoping
  the Sync watermark read. PostgreSQL message log tests: four passed with
  both identifier columns; `pgdel02`: three injected failures passed.
- `apiw04`: 28 SQLite worker/status tests passed. `canc01`: seven native
  PostgreSQL worker cases passed. The deletion worker
  owns its checkout across both commits; an existing caller transaction is
  rejected. Cancellation no longer tears down an active publication. The
  admission fence persists after a failed cascade; all other rows roll back.
- The current shard guard flags 16 files, none added by this integration;
  the workflow and guard match dev. Publication remains blocked pending the
  remaining Task 9 groups and wider workspace API reruns on the final tree.
- `keyfull01`: 28 passed, two SQLite-only skips on PostgreSQL. Raw cascade
  errors after each message, conversation, quiz and deck write: eight passed
  per backend (`delraw01`, `delrawpg01`). Backend checkpoint `7c1c47038d2`.
- `changed03`: all 1,500 tests in the 38 changed UI files passed. Saved-view
  authority and retry handlers must belong to the render generation. Tests
  wait for the original request before switching account or availability,
  and exercise the actual prefill hook. Scoped ESLint passed. TypeScript
  output was identical to `int03` (33 errors outside the changed files).

#### Integration acceptance after `efe5cd390b0`

- `pubmat01`: 527 publication controls passed. `postmat01`: 169 passed
  across WebClipper, MCP flashcards and chat history. Separate pytest
  invocations used Python 3.12 with native PostgreSQL required.
- `clonemat01` failed the restricted test reader's note projection (SQLSTATE
  42501). Grant the disposable role SELECT on both joined tables, keeping
  RLS enabled. Assert the owner's positive read and the other tenant's
  denial. No production role changes.
- `clonemat02` added the Quick Note link suite and found an unadmitted
  canonical edit. `ql01` reproduced it on both backends. After moving local
  body edits under publication, `clonemat03` passed all 177 cases with
  `RUN_JOBS=1`. `qn01` passed 20 editor and restricted PostgreSQL cases.
  `qcombo02` passed 16 focused checks including late edits, rollback,
  retry and the SQLite second-device regression. These runs overlap.
- `racesD01`: nine passed, including both orderings of deletion and tagging
  on commit and rollback. Use the existing owner filter: PostgreSQL checks
  the tenant; SQLite attribution may change between devices in one file.
- ADR assessment: no new decision. Follow ADR-080, ADR-319 and ADR-320.
  The local write joins the existing authority model. Active Sync keeps
  the guarded canonical mutation and receipt replay.
- `surfmat01`: 257 passed, one failure (second SQLite device). After the
  owner-filter correction, `surfaceTag02` passed all 33 workspace-tag
  cases, including that failure, and `taglite01` passed all 46 selected
  SQLite/global enrichment cases. Do not count the reruns twice.

#### December 14 integration acceptance

- Integrated dev through `2b60336db09` without replacing PR #3020 history.
  `nativeTag3` passed all 46 PostgreSQL cases. `workLite5` passed 334
  non-PostgreSQL workspace API cases. Message edits may touch the version
  on their connection, but field changes still require publication.
- `chatGuard6`: 29 passed, including the standalone Unicode lock-key
  property and chat snippet rollback on both engines. Untagged card writes
  join an existing publication instead of attempting a forbidden savepoint.
- `reconcile7`: 39 passed. Rebuild Studio Markdown before claiming write
  locks, verify inputs under lock and reconcile the latest diagram in the
  same commit. WebClipper resolves merged names without relinking a survivor.
- Native PostgreSQL required, Python 3.12.13. These are overlapping
  runs, not an additive total or a claim of a single clean batch:
  - `nativePub3`: 182 passed. Hypothesis exceeded its generation health
    budget under load; the unchanged Unicode lock-key property passed
    separately in `chatGuard6`. No health check or test was disabled.
  - `writers6`: 104 passed; the two merged-alias WebClipper cases passed
    in `reconcile7`. `caller8`: 367 passed; the three Study Suggestions
    failures passed in `study9`, then `study10` passed all 46 with native
    receipt commit and rollback added. Retry the entire publication on
    a deck-name conflict, never just the deck inside a receipt transaction.
  - `db7`: 676 passed; both bounded tagging snapshot tests passed in
    `notes8`. That run passed 799 cases. Its 38 failures all passed in
    `v61seed` (65 passed) or `api9` (71 passed). Seed v60 fixtures without
    invoking a modern purge check. Keep the runtime identity guard intact.
  - `workspaceFinal`: 235 PostgreSQL API cases passed. Test publication
    contention before the parent row lock, prompt refusal on a closed
    parent, and failure of the driver's actual commit primitive.
  - `startup8`: 644 passed, 12 backend-specific skips. All ten failures
    passed on rerun (`owner15`: nine passed; `retry16`: 89 passed, two
    SQLite skips for PostgreSQL-only races). The renamed legacy restore
    test requires refusal after closure without blocking Sync projection.
    Use immutable ownership for the PostgreSQL parent fence. Recheck
    receipt changes before generic scope conflicts so only an owned,
    confirmed rollback permits one fresh admission attempt.
- Integrated dev through `47ff60e31fb` in `2d19524a0e5`. Regenerated the
  combined OpenAPI fingerprint; fingerprint and path-union checks passed.
  All 16 changed Python files compile. Ruff and Bandit flagged no new
  changed-line issues outside test assertions. ADR assessment unchanged:
  the existing owner and publication boundaries remain in effect.

## Dependencies And Parallelism

Execution is sequential across the shared production boundary: Task 1 -> Task 2
-> Tasks 3-6 -> Tasks 7-8 -> Task 9. Tasks 3-6 share DB/store files and lock-order
assumptions; do not have different agents edit them concurrently.
Task 2 runs 2A -> focused review -> 2B -> focused review -> 2C -> complete
independent gate, using the already-selected fresh implementer/reviewer method.
These checkpoints share files and are not parallel coding assignments. Read-only
review may overlap controller tracking work, not another production edit.

After Task 2's API is reviewed, independent agents can draft disjoint test cases
for keyword/mirror behavior versus Sync materialization, or perform read-only
reviews while the implementer works on another file. Integrate and verify one
writer family at a time. New caller discoveries require ledger/Backlog updates
before edits, not a second undocumented scope.

Use passing, independently reviewable checkpoints when possible, but the current
known merge regression prevents committing/publishing a falsely green partial
integration. Preserve work locally until the complete failing gate is resolved.

## Spec Coverage And Self-Review

| Requirement | Implementing tasks |
| --- | --- |
| Stable schema/owner keys, SQLite device-label behavior, bounded waits, sanitized errors | 1-2, 8-9 |
| Fresh owner/admitted join, rollback-only, savepoint rejection, generation/disposal cleanup | 2, 6-9 |
| Actual raw/retained controls, callback preservation/cache invalidation, eligible modes and sole owner permits | 2A-2C |
| PG whole-command parsing invariant, wrapper script refusal, all creation paths and inactive driver behavior | 2B-2C |
| Authority/product lock ordering and complete writer ledger | 1-6, 9 |
| Merge survivor/restore semantics, ID dedup, canonical results | 3, 5, 7-8 |
| Touched flashcard mirrors and ordering, no historical backfill | 3, 9 |
| Lifecycle/FK cascades and atomic hard deletion | 4, 6, 8 |
| Immutable Sync replay, typed semantic conflict, retryable busy versus failed | 1-2, 5, 8 |
| Owned read preflight, history/manual fences, postcommit trigger, global/ready Sync compatibility | 7-8 |
| Cross-process and both race orderings/rollback, no circular barrier | 2, 8 |
| Supported schema, all-writer cutover, no mixed unguarded workers | 1-2, 9 |
| Scoped security/lint/shards, accurate limitations, route/human merge gates | 9 |

Self-review completed on 2026-09-27 against the approved spec and current callers.
Corrections incorporated: lazy dependency direction for domain errors, explicit
merge-to-survivor inputs for ordered mirrors, bounded whole-admission waiting,
authority-binding phase separation, and migration of the existing implicit-restore
test contract. Interface declarations are documented signatures, not unfinished
function bodies. All stages were Not Started at self-review; the stage status
above records subsequently approved subagent-driven execution. The Stage 1
caller/lock ledger gate still precedes guard integration.
This document is an implementation plan, not evidence that its stages passed.

Task 2 revision self-review: each approved addendum section maps to 2A/2B/2C;
shared protocol names/state ownership are consistent across both drivers; the
five Review Focus rows each name their owning tests. Historical RED evidence
and all original contracts remain required. This revision is ready for user
execution; the user approved this revision. This does not authorize skipping
checkpoint reviews or enabling writers before the complete Task 2 gate.
