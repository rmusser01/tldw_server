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
- To roll back, close API admission first. Keep compatible workers available
  until outstanding jobs drain and interrupted publications are reconciled.
  Verify Jobs, publication journal and owner data together. Disable the
  consumer only after settlement. The previous release can still write the
  publication journal, which voids the workspace proof it replaces. For all
  other upgraded data, do not downgrade readers against upgraded
  data; restore a coordinated, compatible backup while quiescent if required.
  Keep admission disabled if the storage or generation cannot be verified.
