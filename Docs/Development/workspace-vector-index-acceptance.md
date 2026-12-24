# Workspace vector indexing: acceptance and rollback

TASK-12020.45, Task 7. [Proposed ADR-351](../ADR/351-workspace-source-vector-indexing.md)
governs this workflow. **Do not enable by default.** The following
procedure tests a separate deployment; it is not a production rollout.

## Run locally

Use Python 3.12 or later with the project's backend, persistent Chroma,
CPU sentence-transformers and test dependencies. Install the pinned apps
dependencies and provide Chrome. Cache the complete
`sentence-transformers/all-MiniLM-L6-v2` model in the local Hugging Face
hub first. The runner uses offline mode, local weights and a loopback
`local_api` endpoint, not the user's provider credentials. Use a dedicated
worktree with no other WebUI build or server running. The commands below start at the
repository root; with an absolute `PYTHONPATH` the runner works from anywhere.

```sh
source .venv/bin/activate
export CHROME_BIN='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
PYTHONPATH="$PWD/packages/tldw_profile_core/src:$PWD" python -m Helper_Scripts.Workspaces.vector_acceptance.run
```

Use the appropriate Chrome path on Linux. The command needs a POSIX
host and permission to bind local ports. It creates private temporary
storage, a fresh Chrome profile, synthetic non-admin accounts, a multi-user
SQLite backend, standalone clone and media workers, Next.js and a local
384-dimensional encoder. No Redis. Never target a user's deployment.
Before starting any service, the runner makes a production WebUI build for this
run's API address, with a 30-minute limit, then serves it with `next start`. A
development server is unsuitable: it drops and recompiles routes between steps.
The run uses the default outbound (egress) policy and sets no
`WORKFLOWS_EGRESS_*` override. The loopback encoder is reachable only because
its exact URL is the server's configured `local_api` endpoint
([ADR-030](../ADR/030-configured-local-llm-egress-policy.md)).
`--diagnose` in a terminal holds a failed fixture until Return. Logs,
browser artifacts and the fixture contain private data; do not post them.
Keep only sanitized pass/fail results and counts. The standalone Playwright
spec skips without the coordinator and is not independent proof.

Every storage default this workflow is known to use points into the private
directory, if it can be overridden.
Before each step and before the final stop, the runner fails if any process of
a service has a file open under the checkout's `Databases` or
`tldw_Server_API/Databases`. That check sees open files only, not ones already
closed. Production code has no override for these two:

- `Databases/notes_trash_retention.json`: the API writes it once, when absent.
- `tldw_Server_API/Logs/mediawiki_import.log`: importing the API opens it, and
  `TLDB_LOG_DIR` accepts only directories inside `tldw_Server_API`.

Return, Ctrl-C and SIGTERM stop the services and remove the private files.
SIGKILL or closing the terminal cannot. Clean up by hand: the runner printed
`Private runtime: <directory>`. Each service leads its own process group. Find
them by their command (`vector_acceptance/provider.py`, `uvicorn
tldw_Server_API.app.main:app`, `media_ingest_jobs_worker`,
`shared_workspace_clone_jobs_worker`, `build-with-profile.mjs`, `next start` or
`next-server`, Chrome with
`--user-data-dir=<directory>/chrome`), and confirm with `lsof -p <pid>` that
the process has files open in that directory before `kill -- -<pid>`. Another
run or a real deployment can have the same command. Then delete the directory
and the run's `apps/tldw-frontend/.next-live-tier-vector-*`.

## Required observations

1. Share two sources, copy both, select one. The recipient makes a second
   copy in the browser and opens it from **Shared With Me** by keyboard. No
   embedding submissions through copying, opening the copy, or keyboard
   cancellation. The original receipt describes the copy, not current
   retrieval readiness.
2. Introduce one provider outage at initial confirmation. Check that FTS
   still succeeds but scoped vector retrieval misses. Retry explicitly.
   Verify that the recipient can read the copy and exact job, while the
   owner and an outsider cannot. Restart the ingest worker. The replacement
   must refresh its own compatible heartbeat, checked 61 seconds or more after
   launch, when the stopped worker's presence has expired. Then reopen.
3. Verify coverage changes from one of two to one of one, desktop and
   narrow layouts, and recipient-only chunk citations. The CDP probe
   uses the retrieval API from the browser, not an LLM-generated answer.
   Independently require a vector hit through the scoped Media retriever
   at alpha 1, with no lexical fallback. Alpha 0 is the separate FTS control.
4. With services quiescent, remove just the synthetic target's native
   vectors. Require vector miss and FTS hit in a fresh process. Restore
   the exact rows before confirming damage; **Check index** must verify
   the same generation without any provider call. Repeat the loss, then
   repeat the browser retrieval request: it must return no documents or
   citations and report no lexical fallback. The source still says Ready,
   because status shows the last verified receipt and does not read rows.
   Then confirm damage. Only explicit **Rebuild** may create a new
   generation. Never reproduce this fault injection on real storage.
5. The runner compares the complete provider ledger before and after every
   action and restart. Each request records its arrival, then its outcome,
   with queries and indexing counted separately. Expected calls: one
   unavailable index call at the outage, one index call each for Retry and
   Rebuild, and one query call for each vector probe that has a receipt.
   Everything else, including the first miss and **Check index**, adds none.

## Operator controls

- The recipient needs `sharing.read` for clone access and
  `workspaces.sources.index` plus write access to the recipient-owned
  copy for indexing. Do not grant an administrator role. Revocation must
  take effect again at execution. No background indexing on clone.
  Indexing commands need a signed-in session. API keys that belong to an
  account are refused, whatever their scope or the account's permissions.
- Upgrade all readers and writers together. Use the same AuthNZ, signing
  keys, Jobs database, owner storage, persistent Chroma and embedding
  deployment on the API and worker. After validation only, set
  `WORKSPACE_VECTOR_INDEX_ENABLED=1` and include
  `workspace-vector-v1-default` in `JOBS_ALLOWED_QUEUES_MEDIA_INGEST`.
  A custom `MEDIA_INGEST_JOBS_QUEUE` needs both its base and matching
  `workspace-vector-v1-<base>` allowed. Never let generic or old consumers
  drain that reserved queue.
- Use either embedded normal ingest or
  `python -m tldw_Server_API.app.services.media_ingest_jobs_worker`,
  not a heavy worker. For standalone copy processing use
  `python -m tldw_Server_API.app.core.Sharing.shared_workspace_clone_jobs_worker`.
  Absent, stale or paused consumers are not permission to enqueue.
- The flag changes search in every workspace, not only in copies. While it is on,
  a workspace search that names its sources uses only vectors made by this
  feature. If even one named source is not indexed this way, such as one embedded
  by ordinary ingestion, the search gives text results only, and a search for
  vectors alone finds nothing. Indexing may cost money. A deployment whose
  embedding provider is not `local_api` cannot index at all, so leave the flag
  off there.
- Plan for one active attempt per owner, at most 1,024 chunks and 4 MiB
  per source, 32 KiB per chunk, 32 chunks or 128 KiB per batch, 60 seconds
  per call, ten minutes per attempt. Model and deployment limits can be
  lower. A failed dispatch may already have incurred a charge. Recheck
  is free; do not replay a paid attempt to diagnose missing storage.
- A chunk longer than the model can read is refused before any charge, with
  the reason `vector_chunk_too_long`. Text is never shortened. The limit
  counts UTF-8 bytes, because a token covers at least one byte:

  | Embedding model | Largest chunk |
  |---|---|
  | `sentence-transformers/all-MiniLM-L6-v2` | 254 bytes |
  | `sentence-transformers/all-mpnet-base-v2` | 382 bytes |
  | Any other `local_api` model | 512 bytes, or its configured window up to 32 KiB |

  **Sources imported with the default chunk size (400 words, usually 2 to
  3 KB) are refused with both named models.** Import with smaller chunks, or
  use a model with a larger window. State that model's vector width and window
  in `config.txt`, on the API and the worker, then restart both:

  ```ini
  [Embeddings]
  embedding_provider = local_api
  embedding_model = bge-m3
  embedding_api_url = http://localhost:8080/v1/embeddings
  embedding_dimension = 1024
  embedding_max_tokens = 8192
  ```

  `embedding_max_tokens` sets the `EMBEDDING_MODEL_MAX_TOKENS` entry of the
  configured model, which the embeddings API also honors. It can lower but not
  raise the limit of the two named models. A valid `embedding_dimension` also
  sets the width that ordinary retrieval storage expects. Take the numbers from
  the model and its server: too large a window lets the server refuse or
  shorten a chunk.
- The first start creates `.workspace-vector-storage-id` in
  `USER_DB_BASE_DIR`. It names this storage, so that a worker can finish an
  interrupted publication after a signing key rotation, a move or a restore.
  Keep it with the data in every backup and move. Never edit it, and never run
  two copies of the data against one Jobs database. The storage must support
  hard links. The API and worker logs name this file when it is created, or
  when it cannot be created or read.
- If that file or the publication journal is lost, no worker can finish an
  interrupted attempt, and its owner cannot index. Nothing releases it by
  itself. Stop the vector workers, wait for the lease to expire, then end that
  one Job as a Jobs administrator:

  ```bash
  curl -X POST "$TLDW_URL/api/v1/jobs/batch/cancel" \
    -H "Authorization: Bearer $ADMIN_TOKEN" -H "X-Confirm: true" -H "Content-Type: application/json" \
    -d '{"domain": "media_ingest", "job_id": 123, "force": true}'
  ```

  `affected` is 1 when it was released. The Job fails with the warning that the
  provider may have charged, and the owner can confirm a new index. Reading the
  status first undoes a write that the lost worker left unfinished. If status
  keeps saying that storage is unavailable, check the disk's free space, its
  permissions and the publication journal. If it persists, restart the API and
  the workers. A live
  lease, work not yet sent and other Jobs are unaffected. Use `"dry_run": true`
  to check first. With `JOBS_AUDIT_ENABLED=true`, off by default, the Jobs audit
  record names the administrator who released it.
- To roll back, close API admission first. Keep compatible workers available
  until outstanding jobs drain and interrupted publications are reconciled.
  Verify Jobs, publication journal and owner data together. Disable the
  consumer only after settlement. The previous release can still write the
  publication journal, which voids the workspace proof it replaces. For all
  other upgraded data, do not downgrade readers against upgraded
  data; restore a coordinated, compatible backup while quiescent if required.
  Keep admission disabled if the storage or generation cannot be verified.

## Recorded acceptance, 2026-12-23

Branch `codex/open-workspace-copy`, not pushed. It contains `dev` at
`f68165824d8` and pull request 3020 at `b8ea9f00059`, which must land first or
together with it. The live run used clean commit `0f65ef89bf6`. Its application
code is that of `87bda5600e4`; the two commits between change documents and a
Backlog task only. Two later code changes, `161072da8ae` and `e561411a32d`, are
covered by "Checks after the last review fixes" below; the full groups and the
live run were not repeated for them. Comparisons are with `dev` and 3020 merged without this
work. The feature flag stays off by default, and ADR-351 is still proposed.

Versions: macOS (Apple silicon), Python 3.12.13, Node 24.6.0, Chrome
159.0.8154.113, Next.js 16.1.4, chromadb 1.5.9, sentence-transformers 6.2.0,
torch 2.14.1, PostgreSQL 18.6.

### Live scenario

The command under "Run locally", with a production WebUI build and the default
outbound policy, passed every step, exit 0. Provider calls: 3 index (1 the
planned outage) and 7 query, matching the expected ledger at every step.

| Observation | Result |
|---|---|
| Copy and open in the browser, cancel by keyboard | 0 provider calls |
| Outage at first confirmation | text search hit, scoped vector miss, Retry offered |
| Retry, then worker restart | recipient reads copy and job; owner and outsider get 403 or 404 |
| Selection coverage | 1 of 2, then 1 of 1 Ready at 1440 px; details Ready at 390 px |
| Browser retrieval | recipient's copy only, chunk citations, no lexical fallback |
| Rows hidden | vector miss and text hit; still shown Ready, as documented |
| Exact rows restored | Check index keeps the generation, 0 provider calls |
| Loss confirmed, Rebuild | new generation, 1 index call, vector hit |

### Automated checks

SQLite and native PostgreSQL unless noted, no external provider, at
`87bda5600e4`:

- Changed and directly affected test files: 2,156 passed, none failed or skipped.
- Every other `tests/RAG_NEW` file and the wider Jobs tests: 5,445 passed, 3
  skipped, 6 failed. Three also fail without this work: two lease renewal
  routing tests and one pgvector parity test. Three are timing checks that
  passed when rerun. Claims race file, run alone: 43 passed.
- 375 more RAG and retrieval test files, run at `5339c91f941`, before the last
  storage and Jobs fixes: 7,592 passed, 66 failed. Seventeen were stale golden
  cases, since regenerated; the new file differs only by settings at their off
  values. No other failure was traced to this work: 20 also fail without it, and
  the rest pass alone or in their own files.
- Runner's own tests: 52 passed. Worker states absent, stale, paused, custom
  queue, embedded and old consumer are covered by
  `tests/Jobs/test_workspace_vector_worker_matrix.py`.
- Ruff and mypy ratchets, OpenAPI drift, shard coverage, embeddings call graph,
  Backlog ids and whitespace: clean. Bandit: 2 findings before and after.
- ResearchWorkspace, sharing and client UI suites at `1dd8b7f576b`, the last
  change to application UI code: 425 passed, 5 timed out under load. All five
  passed when rerun.

### Reviews

Fable reviewed the whole branch after the merge with `dev`, and every finding is
fixed. Opus then took over as the reviewer. It cleared the last Jobs commits,
`f1ce3ff64fd..61971f9834c`, after three more fixes, and on 2026-12-24 reviewed
how the merged fixes work together, the golden file and these documents. That
review led to three more changes. A status read now clears a write that a dead
process left behind, which otherwise hid the owner's way to index again. A store
that could not start, for example on a full disk, no longer stays locked until
the process restarts. The documents say what the flag does to workspace search.

### Checks after the last review fixes

Run on 2026-12-24 for `161072da8ae` (status read) and `e561411a32d` (failed start).

- Workspace status, commands, context, delivery and recheck suites, SQLite and
  PostgreSQL: all passed at `161072da8ae`.
- Shared vector storage, journal, compactor, claims and erasure suites at
  `e561411a32d`: 425 passed, 5 failed. Each of the five starts a second process
  and allows it about 15 seconds, on a machine at a load above 90. They fail
  without these changes too, and pass with longer waits and the same assertions.
- `tests/lint` at `e561411a32d`: the same 12 failures as before these two
  commits. Three tests first ran out of time on the busy machine. They and the
  files left unrun were run again with longer limits and the same assertions.
- Opus reviewed both commits and reported no open issue.

### Failures on the way

- An ordinary PostgreSQL role could not install the Jobs schema, even with the
  feature off. Found by the wider sweep and fixed.
- Two live runs on the final application code stopped on test timing, not on
  the application. The test opened the confirmation before the details dialog
  had taken focus; the first correction then expected the Close button to have
  focus after a reopening too, where focus goes to the dialog itself.

### Known limits

- **Required before enabling for users:** record which text chunks were made
  from (TASK-17775) and finish cleanup, bounds and cancellation (TASK-17776).
  Until the first, a rare edit sequence can offer a paid index of old text.
- `tests/lint` fails 12 tests, 11 of which also fail without this work. The other
  is an import from core into the API layer. Those checks do not run for pull
  requests into `dev`, but they block promotion to `main` (TASK-17772).
- The live run uses SQLite. PostgreSQL is covered by the automated groups.
  **Cancel indexing** is covered by automated tests, not by the live scenario.
- Accessibility was checked by keyboard, focus, names and descriptions, not with
  a full audit tool or a screen reader.
- The first time the details dialog opens, its focus lock starts a few
  milliseconds after it appears. A double tap queued into that gap could leave
  keyboard focus outside the confirmation until it is reopened. It lands on
  Close, never on the paid button. The ordering is in the dialog library.
