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

1. Share two sources, copy both, select one. No embedding submissions
   through clone, opening the copy, or keyboard cancellation. The original
   receipt describes the copy, not current retrieval readiness.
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
  provider may have charged, and the owner can confirm a new index. A live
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

Branch `codex/open-workspace-copy`, not pushed. The live run used clean commit
`bc7a9dcd0ca`. Its application code is that of `3d33af00519`; later commits
change only this scenario's browser test and Backlog tasks. Plan base
`93075031e79`, merge base with `dev` `fdd7a3a70b2`. The feature flag stays off by
default, and ADR-351 is still proposed.

Versions: macOS (Apple silicon), Python 3.12.13, Node 24.6.0, Chrome
159.0.8154.113, Next.js 16.1.4, chromadb 1.5.9, sentence-transformers 6.2.0,
torch 2.14.1, PostgreSQL 18.6.

### Live scenario

The command under "Run locally", with a production WebUI build and the default
outbound policy, passed every step, exit 0. Provider calls: 3 index (1 the
planned outage) and 7 query, matching the expected ledger at every step.

| Observation | Result |
|---|---|
| Copy, open, cancel by keyboard | 0 provider calls |
| Outage at first confirmation | text search hit, scoped vector miss, Retry offered |
| Retry, then worker restart | recipient reads copy and job; owner and outsider get 403 or 404 |
| Selection coverage | 1 of 2, then 1 of 1 Ready at 1440 px; details Ready at 390 px |
| Browser retrieval | recipient's copy only, chunk citations, no lexical fallback |
| Rows hidden | vector miss and text hit; still shown Ready, as documented |
| Exact rows restored | Check index keeps the generation, 0 provider calls |
| Loss confirmed, Rebuild | new generation, 1 index call, vector hit |

### Automated checks

SQLite and native PostgreSQL unless noted, no external provider, at
`3d33af00519`:

- Workspace commands, status, delivery and publication 212 passed; Jobs vector
  groups 145 and 104; retrieval 411; storage scope, journal rollback and clone
  snapshots 277; worker, status API and clone service 454; import and search
  filters 298; claims race 43. No skips in these groups.
- Whole `tests/Jobs` folder: 3,476 passed, 4 skipped, 2 failed. One also fails
  at the plan base. The other has a one-second limit, timed out under load, and
  then passed 6 of 6 on both commits.
- 247 more test files that use the changed shared code, run at `683057d0e31`:
  no failure caused by this work remains. The failures found there that were
  ours are fixed in `f4942b91523` and `3d33af00519`. The rest fail the same way
  at the plan base, fail only when certain older suites run first in the same
  process, or are timing tests that pass alone.
- Runner's own tests: 49 passed. Worker states absent, stale, paused, custom
  queue, embedded and old consumer are covered by
  `tests/Jobs/test_workspace_vector_worker_matrix.py`.
- Ruff and mypy ratchets, OpenAPI drift, shard coverage, embeddings call graph,
  Backlog ids and whitespace: clean. Bandit: 14 findings before and after, none
  new.
- ResearchWorkspace UI suites, at a commit with the same UI code: 54 failed under
  load against 37 at the merge base. Each extra failure passed when rerun.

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
- `tests/lint` fails 21 tests, all of which also fail without this work. It adds
  27 violations to them. Those checks do not run for pull requests into `dev`,
  but they block promotion to `main` (TASK-17772).
- The live run uses SQLite. PostgreSQL is covered by the automated groups.
  **Cancel indexing** is covered by automated tests, not by the live scenario.
- Accessibility was checked by keyboard, focus, names and descriptions, not with
  a full audit tool or a screen reader.
- The first time the details dialog opens, its focus lock starts a few
  milliseconds after it appears. A double tap queued into that gap could leave
  keyboard focus outside the confirmation until it is reopened. It lands on
  Close, never on the paid button. The ordering is in the dialog library.
