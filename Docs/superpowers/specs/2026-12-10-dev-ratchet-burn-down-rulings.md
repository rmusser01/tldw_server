# Ratchet burn-down — controller rulings (2026-12-10)

Owner approved taking on the dev ratchet drift ("yes", 2026-12-10). Source: `Docs/superpowers/specs/2026-12-10-dev-ratchet-burn-down-triage.md` (origin/dev dce61a70cb).

## Scope
- In: all 21 failing lint ratchet ids; the hidden release-only `test_raised_function_ceilings_carry_a_new_reason` (10 headroom entries, `--tighten`); the release-only rag-pipeline lane failures (`test_rag_pipeline_types` ×3 [#4103, shares the RAG-pin root cause], `test_knowledge_qa_live_regressions` ×6, `test_restricted_postgres_media_retrieval` ×2) — triage these in the plan; `test_post_verifier` ×7 is TASK-16154 (fold in if it is the same root cause as the hang, else leave to 16154 and say so).
- Out: the optional test-quality baseline shrink (156 clean / 18 lowerable rows) — later, separate.
- Before the release PR: one local pytest pass over the triage's "not verifiable read-only" list (controller runs it; not a plan task).

## Rulings on the (c) list
1. **Admin_Webhooks/config.py E2E loopback gate (#2855): OWNER RULED 2026-12-10 -> (b).** Register `TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK` in `GUARDED_TEST_SEAM_KEYS` (the startup guard refuses it in a production-like runtime) and delete the three test-signal conditions. Verify the startup refusal with a test before deleting them. In R11.
2. **Sandbox/service.py DOCKER_HOST/DOCKER_CONTEXT (#3398):** (b) if the service already holds (or cheaply builds) the Docker client at the fingerprint site — fingerprint the client's resolved `base_url`; otherwise (c) an entry with the reason "Docker's own client variables, hashed into a host fingerprint; not tldw settings". The plan decides from the code and states which.
3. **Workspaces/pty_terminal_manager.py (#4395):** (c) accepted — an entry `{"reads": 3}` with the reason "builds the child shell's environment from a safe allowlist so server secrets never reach user terminals", after the PTY limits and the enable flag move to a typed section. First try reshaping the copy so it needs no ceiling bump; take the entry only if that fails.
4. **(d) keyword self-test:** no change (clears with the main keyword test). The test-seam "GREATEST" hit: use the ratchet's `_NOT_A_SEAM` allowlist.

## Standing rules for every ratchet PR
- Owner 2026-12-10: rebase + `git push --force-with-lease` allowed on the ratchet burn-down branches (TASK-13950.231) only, never on an armed PR.
- Fix code, not baselines. A baseline edit is allowed only where the ratchet demands it (stale entry, count fell, a move), and each PR edits only its own rows. Any ceiling raise needs a ruling here first.
- PRs target dev, linear history (queue), armed with `gh pr merge N --auto --merge`; never merge directly or `--admin`.
- Backlog via backlog-py only; `check_backlog_task_ids.py` after every rebase.
- Local test evidence in each PR body (ADR-106: dev PR CI is sanity-only). Clean-subagent review before each PR. `test_quality_triage.py --enforce` must pass.
- Removed or moved symbols: `git grep -w` the tests that monkeypatch them and run every hit.
- Mirrored docs (Env_Vars, ADRs): `refresh_docs_published.sh` + the Docs/Published diff in the same PR.
- Disk: no pytest under 100 GiB free; one pytest at a time, `-n` ≤ 2; basetemp under `$TMPDIR` with `-p no:cacheprovider`; delete basetemps.

## Rulings on the plan (2026-12-10, controller)
5. **A move's destination row** (e.g. R11 cache.py/navigation, source_preview): covered by "a move" only when the same PR lowers the source row by the same amount (net zero across the two rows) and the PR body shows both numbers. Anything above net zero is a raise and needs a ruling.
6. **RL deletes `rag_unified._sync_retriever_overrides_to_pipeline`:** allowed only if the review shows no production path depends on it (it must be test-only plumbing); otherwise replace it with a fix that keeps production behaviour and stops the leak.
7. **Sandbox ruling 2 resolves to (c)** (the service shells out to the docker CLI; no client to fingerprint): take the entry with the ruled reason.

## Rulings on the plan review and dry-run (2026-12-10, controller)
8. **R5 Evaluations (dry-run B1, review I6): fix code, no layering raise.** Evaluations_DB stops importing the pydantic models: it takes and returns plain dicts and the service validates (the only `model_validate` is Evaluations_DB.py:1420). If the code shows that is not enough, move the two pydantic-only schema modules whole to a location both DB_Management and api/v1/schemas may import under the layering contract, repoint every importer, and leave no re-export shim. The plan states which, and resolves "repoint the domain owner" vs "no re-export" accordingly.
9. **Chains only where rows are shared.** R4, R6a, R7a, R7b serialize only if they edit the same layering row; distinct rows go in parallel and the later PR rebases (force-with-lease allowed). The plan lists, per baseline file, which rows each PR edits.
10. **Never run `--tighten` to write a baseline.** Run it (or the ratchet's measurement) to read the values, restore the file, then hand-edit only the PR's own rows (stale, headroom, trimmed). No `git checkout -p` (interactive; unavailable).
11. **vn_assets sites (dry-run I6):** R11 owns them and lands before R9c.
12. **flashrank (review Minor):** not dismissed as env-only. flashrank is a declared core dependency: install it into the local venv (uv, latest stable allowed by pyproject), run `test_rag_profiles` at origin/dev, and if it fails, it is in RL's scope.
13. **RL's batch allow-list row:** allowed only if the patch it admits is a legitimate test seam the plan names with its reason; otherwise drain the patch.
14. **starter_lists keyword fix:** casefold both sides (no lower() vs casefold() mix).
15. All other Important and Minor findings of the plan review and the dry-run: fix in the plan, or reject one with a reason the re-review can check.
16. **R7b stream closer (Revision 2 open item):** a ratchet fix must not change behaviour. Keep the awaited, bounded (≤50 ms) close of an unstarted sync stream unless the re-review shows the reused LLM_Calls cleanup daemon gives the same guarantee to the caller (the close has finished or timed out before the call returns). Otherwise R7b takes a move that keeps the await.
17. **R7a resolver destination (re-review m3):** core/Sandbox/, not core/MCP_unified (whose eager __init__ loads ~151 modules — a side-effect change for CodeGraph and the mcp_hub services).
