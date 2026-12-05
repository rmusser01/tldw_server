# Jobs SQLite bootstrap connection lifetime

**Task:** TASK-13260.278.18.83.151.
**Goal:** Close the connection owned by `ensure_jobs_tables` after its existing transaction finishes, on success and failure.
**Architecture:** Retain the existing transaction and legacy exception handling, capture only its owned connection, and retire it in an outer `finally`. This keeps a close failure outside the legacy archive-error catch. Tests observe actual SQLite connections for one private target, retain them across the verdict, and prove they reject SQL after bootstrap. Real metadata writes prove commit/rollback, and a separate live connection must remain usable.
**Spec:** Root-approved Task151 ownership/transaction requirements; unrelated agents' original Chat147/Claims149 REDs were bound before root released the production edit hold.
**Tech stack:** Existing Python 3.12 APPENV/approved overlay, pytest and SQLite; existing Python 3.11 Ruff/Black/Bandit. No new dependency.
**ADR check:** ADR required: no. Deterministic retirement of an already-owned SQLite bootstrap handle changes no database architecture, transaction policy or worker ownership. Existing ADR-059/084 govern task handling; accepted ADR-058/094 Jobs identity/publication semantics remain unchanged.

## Constraints

- Own only `app/core/Jobs/migrations.py`, the focused test module `tests/Jobs/test_jobs_bootstrap_connection_lifetime.py` (both under `tldw_Server_API`), this unique plan and the official Task151 record.
- Preserve every existing SQL/schema/migration/commit/rollback statement, all admission/security/budget rules and all existing tests.
- Do not close shared pools or live workers, call garbage collection, swallow close failures, create custom schemas or replace actual DB operations with fakes.
- No Git/index/ref/API/network/log/artifact action, model/SDK/cache/service/listener/browser/Docker/PG start or dependency install.
- Use explicit private SQLite paths, `RUN_JOBS=1`, no-Docker/offline/no-listener profile, named asyncio/timeout/mock plugins and original 300-second/thread watchdog. Root owns publication and other agents' compound/property qualifications.

## Stage 1: Bind ownership and baseline
**Goal:** Associate the task and exact source before edits.
**Success Criteria:** Official Task151 read; source and baseline static results saved; normal Jobs fixture/entry point source inspected. Confirm the production hold was released before changing production.
**Tests:** Source analysis and full production-module Ruff/Black/raw ignore-nosec Bandit baseline in the static-only environment.
**Status:** Complete

- [x] Root created Task151/In Progress before edits. Source tracing identifies `ensure_jobs_tables`' SQLite transaction context without explicit close.
- [x] Root released production hold after Chat147 seven causal failures and Claims149 three minimal real-property failures bound the unchanged source. This task still proves its own RED before production edits.
- [x] Original production source57,256B/SHA256 `164d5e2f25e78300e380e88e5fc719faf5b5fa1dbb995e47bf65fc2fca8c9214`; full tool results retained. Ruff0/exit0, Black inherited drift/exit1, raw ignore-nosec Bandit one inherited MEDIUM B608/zero errors/exit1. No zero-finding Bandit claim.

## Stage 2: Real-handle causal RED
**Goal:** Prove missing close independently of garbage collection and platform unlink behavior.
**Success Criteria:** Four cases cover direct bootstrap and actual JobManager constructor, each on success and injected failure. All run actual schema/migration work. A wrapper observes real connections only for the exact owned private DB, delegates all other connects unchanged, and retains handles for actual closed-connection checks; fixture cleanup owns only those handles plus its independent connection.
**Tests:** New complete `test_jobs_bootstrap_connection_lifetime.py`: `entry_point=[direct,manager]` and `failure=[False,True]`. Wrap the actual retry-admission migration helper, write private SQLite `user_version=151` inside its real transaction, then optionally raise the same retained RuntimeError. Readback151 on success/0 on failure proves commit/rollback; the unrelated live connection still executes SQL. The final real handle operation must fail before the fix because the connection remains open.
**Status:** Complete

- [x] Add tests before the production edit.
- [x] Actual4FAIL/6warnings/4.98s/natural exit1, all four at real `ProgrammingError` closed-handle verdict (the operation unexpectedly succeeded). Earlier actual metadata commit/rollback, retained exception identity, exact owned-handle count and unrelated connection survival checks passed. No garbage collection or fake connection was used. Original handles are explicitly retired by owned fixture cleanup after each failed verdict. Complete launch/final tool results are retained in session RAM `uat151FocusedOriginalREDLaunch` / `uat151FocusedOriginalREDCompletion`.

## Stage 3: Minimal owned close and causal GREEN
**Goal:** Close only the bootstrap-owned connection after transaction exit.
**Success Criteria:** Capture `conn = None` before the existing try, assign the actual SQLite connection inside it, retain its transaction as `with conn:`, and close only that handle in `finally` after the unchanged legacy catch. No SQL/body/except/log/raise mutation. All four real-handle controls and the added actual-close-fault control pass. Send the exact frozen production hash promptly for other agents' binding.
**Tests:** Same complete focused module plus the narrow real-connection close fault, original profile/watchdog. Static inverse must recover the entire original production bytes/AST after removing only the owned-handle capture/finally and restoring the original transaction opening.
**Status:** Complete

- [x] Initial one-context ownership change followed the four-case RED. At source `6ce433a84f76c916e52fe83b4a1f4e0056c4c2dce432d6d1ca4953efcb183e49`, focused4PASS/6warnings/5.86s/natural0 and complete three-module73PASS/6warnings/16.58s/natural0 were observed. This is a checkpoint, not final-source qualification.
- [x] Self-review found that the initial inner closing context could route a close failure into the legacy archive catch. Root authorized a narrow actual SQLite subclass close-fault test, which produced1FAIL/6warnings/14.79s/natural1: one owned close attempt was logged/suppressed, while the unrelated real connection survived. Launch and final failure/transport exit are retained; one intermediate header-only polling chunk was summarized then its RAM slot overwritten, so a full concatenated raw console is not claimed for this extra RED.
- [x] Production stayed frozen while Chat147 and Claims149 whole cohorts completed naturally on the earlier source. Root explicitly released both holds and approved the outer-finally refinement. All those earlier results retain their actual source binding and are not relabeled.
- [x] Final three-module cohort: 74 passed, 6 warnings, no skips/failures/errors, 16.34 seconds, natural exit0. It includes all five real lifetime/fault controls; earlier four-case/73-case checkpoints overlap and are not added. Production SHA256 `af1555680044638a3574b2a6f7fcb399ca6e91a5d72237e2eac8c03102e23aff` sent to root. Entire production byte/AST inverse, original transaction-body AST and original legacy-handler AST are exact.

## Stage 4: Connected scope, static review and publication handoff
**Goal:** Verify normal migration compatibility and freeze an independently reviewable unit.
**Success Criteria:** Full focused module and complete existing SQLite migration/compatibility modules pass naturally; production body/inverse proof exact; baseline/current Ruff/Black/Bandit disclosed. Independent root source review and normal publication recorded before combined AC3 closes. Other agents bind their manager/property cohorts to the exact production hash without redundant replay here.
**Tests:** Complete new focused test module, `Jobs/test_jobs_migrations_sqlite.py` and `Jobs/test_jobs_migrations_compat_sqlite.py`, no new marker/filter/timeout. Whole touched production/test static scans in the approved static-only environment; root independent source review.
**Status:** In Progress

- [x] Save full final natural tool results before compact summaries. Final launch/all polling chunks/final transport and combined output are retained in session RAM without overwritten chunks.
- [x] Preserve original module AST except the authorized owned capture/connect/transaction opening/finally. Inverting those changes recovers the entire original production bytes and AST; transaction body and every legacy except/log/raise statement remain exact. No SQL/schema/commit/rollback statement changed.
- [x] Freeze exact four paths/hashes and obtain root actual review. Root alone stages/publishes.
- [ ] Keep original full Claims29 failure attribution, Windows/native/full-CI/release/model outcomes bounded and open until actual evidence; remove only this own plan after every declared stage completes.

## Final local verification and review

The final complete command ran `test_jobs_bootstrap_connection_lifetime.py`, `test_jobs_migrations_sqlite.py` and `test_jobs_migrations_compat_sqlite.py`. It collected 74 cases and completed with 74 passed, 6 warnings, zero skips/failures/errors, 16.34 seconds and natural transport exit0. All five added controls are included; earlier focused4PASS and pre-refinement73PASS are overlapping checkpoints, not additional final evidence.

The four original new controls execute actual schema/migrations through direct bootstrap and the real JobManager constructor, on success and failure. Their exact private metadata writes commit to151 on success and roll back to0 on failure; the same exception is retained, an unrelated actual connection survives, and retained owned handles reject SQL after bootstrap. The fifth control executes the full actual bootstrap using a real SQLite Connection subclass whose first close alone fails. That exact close exception now escapes the unchanged archive catch. The fixture subsequently closes only its own synthetic fault handle through the real superclass; it neither collects garbage nor closes shared/live-worker resources.

Final production source is57,351 bytes/SHA256 `af1555680044638a3574b2a6f7fcb399ca6e91a5d72237e2eac8c03102e23aff`; focused test is4,027 bytes/SHA256 `d8345489e36ade31f91070e81dd0249a1d488d07b7961bcc8c4de28e81d81b2e`. Original production was57,256 bytes/SHA256 `164d5e2f25e78300e380e88e5fc719faf5b5fa1dbb995e47bf65fc2fca8c9214`. Complete byte and AST inverse is exact; the transaction body and legacy handler ASTs are also independently compared exact by the local static proof.

Static-primary Python3.11 final Ruff: production0/new test0, both exit0. Black: production retains inherited whole-file drift/exit1, with zero changed-line drift; new test passes/exit0. Raw `--ignore-nosec` Bandit: production retains one identical MEDIUM B608 finding/exit1, zero scan errors; new test has12 LOW B101 assertions/exit1, zero medium/high/errors. No suppression, baseline or SQL change. These are disclosed findings, not a zero-finding scan.

Root independent ACTUAL SOURCE review is CLEAR on the final production/test hashes. Root read the complete production delta and all five real-connection controls, accepted ownership and transaction/close ordering, and verified that close failures propagate beyond the unchanged legacy catch. Root accepted the74-pass local evidence and source/static proof as bounded to this unit. Proof is retained in session RAM `uat151RootActualSourceReview`.

The final process used APPENV3.12.13, the approved FastAPI dependency overlay, normal private Jobs fixtures, explicit empty `JOBS_DB_URL`, `RUN_JOBS=1`, named asyncio/timeout/mock plugins and original300/thread watchdog. No PG/Docker, model/SDK/cache/provider/browser/listener/service start, install, Git/index/ref, network, hosted API/log/artifact action or historical receipt replay occurred. The exact final invocation after APPENV activation was:

```sh
RUN_JOBS=1 TLDW_TEST_NO_DOCKER=1 AUTO_DOWNLOAD_MODELS=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
HF_HOME="$TMPDIR/task151-final-hf" SENTENCE_TRANSFORMERS_HOME="$TMPDIR/task151-final-st" \
XDG_CACHE_HOME="$TMPDIR/task151-final-cache" OTEL_SDK_DISABLED=true USE_OPENAI_MOCK_SERVER=0 \
OPENAI_API_KEY=sk-task151-synthetic-offline PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
JOBS_DB_URL= JOBS_DB_PATH="$TMPDIR/task151-final-jobs.sqlite" \
PYTHONPATH=/private/tmp/uat518-current-fastapi-556vb9if/dependencies:$PWD \
python -m pytest tldw_Server_API/tests/Jobs/test_jobs_bootstrap_connection_lifetime.py \
tldw_Server_API/tests/Jobs/test_jobs_migrations_sqlite.py \
tldw_Server_API/tests/Jobs/test_jobs_migrations_compat_sqlite.py \
-p pytest_asyncio.plugin -p pytest_timeout -p pytest_mock -p no:cacheprovider \
--basetemp="$TMPDIR/task151-final-20261203" -q --tb=short -ra
```

Normal publication is not yet observed, so this stage, combined task AC3 and DoD1 remain open. This source-backed ownership fix does not establish every historical SQLite warning's origin, a new Windows/native/full-Claims/full-CI/release pass, or unrelated Chroma qualification. Chat147/Claims149 cohort results remain bound to the earlier6ce433a8 context and are not relabeled as af155568 runs.

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.
