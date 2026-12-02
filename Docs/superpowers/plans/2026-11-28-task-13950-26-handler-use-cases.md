# Handler use cases (TASK-13950.26) Implementation Plan (v3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The three auto-router paths call one core selector; `create_chat_completion` and `persona_stream` become shells under 300 lines that delegate to core use-case functions; the watchlists purge and TTS-brief rules move to core; behaviour stays identical.

**Architecture:** Three stacks to `dev`, built one PR at a time. Each handler is split by the .24/.25 method, in three steps:
- helpers move verbatim first;
- a `rag_split` in-place rewrite then moves every local that crosses a planned boundary onto a per-call state object;
- statement spans and closures then move verbatim into core modules, proven by the committed AST check `Helper_Scripts/checks/move_check.py` (Appendix A).

Names that tests patch on an endpoint module stay bound there. Core reaches them through a deps proxy that looks each one up on the endpoint module at call time (D1, D11).

**Tech Stack:** Python 3.12, FastAPI, pytest, stdlib `ast`, `Helper_Scripts/rag_split/rag_split.py` (`shared`, `apply`, `verify`), the AST ratchets under `tldw_Server_API/tests/lint/`.

**Spec:** `backlog/tasks/task-13950.26 - Extract-chat-completion-use-cases-from-endpoint-handlers.md` (AC1-AC5). Also binding:
- the roadmap row `.26` in `Docs/superpowers/plans/2026-10-25-architecture-remediation-roadmap.md`;
- the git-ignored ledger in `.superpowers/sdd/2026-11-28-task-13950-26-handler-use-cases/`: `survey.md` (cited as §n), `progress.md` (rulings D1-D12), `plan-review.md` (C1-C2, I1-I10, M1-M16, DR1-DR4) and `plan-rereview.md` (N1-N3, M-a to M-f, DR5).

All line numbers are at `05a349201e` unless a step says otherwise.

## Global Constraints

### From the roadmap
- Every PR targets `dev`; this task ships as the ordered PRs below, each passing CI on its own.
- A new ratchet or pin lives in `tldw_Server_API/tests/lint/`, keys by module or qualname, fails on growth and on stale entries, ships a seeded self-test, and runs in backend-required's "Enforce CI contracts and code ratchets" step with a workflow-contract assertion.
- A baseline is raised only by a bump-with-reason entry whose value equals the measurement. Backend AST ratchets reuse `tests/lint/_ast_cache.py`.
- **Shims:** a move keeps a re-export at the old import path until `git grep` shows no importer and no string patch target uses it.
- Backlog edits use `tools/backlog-py` only (`PYTHONPATH=tools/backlog-py/src $PY -m backlog_py task …`, explicit ids); stage with `git add -A backlog/tasks`.
- Each PR carries a `## Change summary` (the owner waived ADR-004 sign-off for TASK-13950) and gets a clean-subagent `/superpowers:requesting-code-review` before merge. Never arm auto-merge.
- Moderation stays optional; the TASK-13950.25 golden (`tests/Chat/unit/test_chat_executors_golden.py`) passes unmodified in every PR.
- **Refusals propagate:** `LLMPolicyRefusal` stays an HTTP 400 (WS: an `llm_policy_refused` notice); it never becomes a fallback, an empty answer, a default router choice or a provider failure.

### Controller rulings (binding)
- **D1** Every name tests patch on an endpoint module stays bound and read there and is injected into the use case; pure helper moves keep a one-line re-export; retarget a name's patches only where cheap (about 15 sites or fewer), then `--tighten` the monkeypatch baseline.
- **D2** `llm_surface="chat.completions"` stays a literal in `endpoints/chat.py`; use cases take the surface as a parameter; R10's `EXEMPT_ID_MODULES` is not widened; the `_ORIGINAL_PERFORM_CHAT_API_CALL` identity check keeps working, with a test.
- **D3** Use cases raise existing typed errors or intrinsic-status `HTTPException`; the HTTP ladder (P24, `_provider_credential_http_exception*`) moves to `api/v1/utils/chat_http_errors.py`; api-layer helpers run in the handler; no new `core -> api`/`services` edge.
- **D4** `core/LLM_Calls/routing/auto_select.py:select_auto_route` serves all 3 paths with no behaviour change: the resolver keeps its non-atomic listing and no-402; per-surface router-call executors and re-raise tuples stay local; the shared extractors move there.
- **D5** No new required job and no `CHAT_EXECUTORS_GLOBS` edit; the one allowed CI edit is the `E2E_BACKEND_GLOBS` addition (C2 ruling), made by Task B, or by Task C for its own line if C lands first (the R1, R2, W1 order makes B first). Each PR merges only after the full Server CI suite is green or its failures are diffed and proved pre-existing on dev; local verification runs the endpoint suites it touches; characterization tests fill the gaps (error ladder; persona frame order). **Contingency (I6):** if #3680 or anything else stops a required step running on .26 PRs, run that step's list locally (M5 V2) before each merge and paste the output in the PR body.
- **D6** Out of scope, filed as follow-ups: character settings validation; `character_chat_completion` size; watchlists retention/audio defaults; the duplicated None-decision 503/400 mapping; resolver atomicity and 402. AC3 = the purge (one core function, all 10 sites) + the TTS-brief rule, with unit tests.
- **D7** Stacks S1 router + chat, S2 persona, S3 watchlists; one implementer at a time; order R1, R2, W1, C*, P*.
- **D8 / D8a** Pure moves may exceed 400 changed lines, others target about 600; a verbatim move proven by Appendix A is a pure move. Every extracted function stays under 300 lines, except a function moved whole and verbatim, which re-keys its `function_size` entry with reason `moved from <old key> (TASK-13950.26 PR <letter>)` at the same or a lower ceiling.
- **D9** `core/Persona` imports no fastapi `WebSocket` and no `api.*`; the session takes the core `WebSocketStream` and a small transport protocol; patched persona helpers arrive through the deps proxy.
- **D10** Temporary `function_size` raises with a reason (Tasks F, N) are allowed; Tasks J and R delete those entries.
- **D11 (amended)** A deps object reads the endpoint module's globals at call time, by attribute lookup on the module over an allowed-name list; it never captures values.
- **D12** The move-equivalence check ships as a committed script with a self-test that seeds async→sync, an added default, an added decorator, a module-level name rebinding, a renamed free variable and a dropped `nonlocal`, each asserted to fail. It lands in Task A, its first user, and later tasks run it. It does not apply to in-place rewrites: `rag_split verify` is the gate for Tasks F and N.

### Executor rules (verbatim)
- **Disk floor:** run `df -g /System/Volumes/Data` before each pytest; below 100 GiB free, no pytest; verify with direct scripts instead.
- **Pytest flags:** `-p no:cacheprovider --basetemp $TMPDIR/<name>`, then `rm -rf` that literal path; at most `-n 2`; one run at a time.
- **Pytest environment:** keys unset; `HTTP_PROXY` and `HTTPS_PROXY` set to `http://127.0.0.1:9`, and `NO_PROXY` to `localhost,127.0.0.1`; `PYTHONPATH=. TEST_MODE=true DISABLE_HEAVY_STARTUP=1`.
- **Forbidden pytest plugins:** never pass `-p pytest_asyncio.plugin` or `-p xdist.plugin`.
- **Forbidden git operations and tools:** no `git stash`, no `--no-verify`, no force push, no subagents, no /tmp.
- **No background waits:** no `while pgrep` loops.

### Project rules
- `PY=/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python`; the shell is zsh, so split lists with `${=VAR}`.
- New tests stub the LLM at `gateway._get_llm_registry` (pattern `tests/Chat/integration/test_gateway_policy_hooks_chat_endpoint.py:16-48`) or at a `core.*` attribute, never by patching an endpoint module attribute (the monkeypatch ratchet rejects new endpoint patch sites).
- Known local failures, confirmed against a dev baseline before dismissal: `test_runtime_package_discovery`; 3 in `test_merge_queue_gate_workflows`; 3 in `test_required_workflow_contracts`; `test_rg_route_map_lint` and `test_route_auth_ratchet` under `-n 2`.
- Bandit: `uvx --offline bandit -q <changed app files>`, no new findings; moved code keeps its `# nosec` comments.
- Before each PR, `gh pr list --base dev --state open --json number,title,files`; name in the body every open PR touching the same files (§8: #3503, #3437, #3611, #854, #3509 on `chat.py`; #3020 on `character_chat_sessions.py`; #2903 on `watchlists.py`; #3680 on `backend-required.yml`). The later side rebases, except for the manifest PRs F and N (M1).
- **Stacks:** a PR bases on its stack predecessor's branch while that is open, else on `dev`; merge bottom-up and run `gh pr edit <next> --base dev` before deleting a merged branch. A stacked PR gets no backend-required run until retargeted to `dev`, so D5's merge rule applies after the retarget. Update a non-manifest branch by merging `dev`; never merge `dev` into F or N, or into their stacked descendants, before they land (M1).
- `_moved_endpoint_code.py`, `path_classifier.py`'s globs and the pins file's dicts get entries from all three stacks: insert in sorted order, never at the tail.
- Commit subjects end `(TASK-13950.26 PR <letter>)`; messages end `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Streaming and non-streaming answers drift apart** (one branch persists twice, loses usage or alters the reply). Pinned by `test_stream_and_non_stream_return_the_same_reply_and_persist_once` (Task D, owned by J) and the .25 golden.
2. **An exception lands on the wrong status, or a refusal turns into a fallback** (the ladder moves; a bare `raise` after an await loses its exception; `LLMPolicyRefusal` reaches `except Exception`). Pinned by `test_each_exception_maps_to_its_status[*]` and `test_a_gateway_policy_refusal_is_a_400_and_never_reaches_a_provider[*]` (Task D, owned by G).
3. **Provider failover or the OpenAI-OAuth 401 retry runs twice, never, or on the wrong credential.** Pinned by the existing `test_chat_endpoint_simplified.py` tests Task J runs by name: `test_chat_completion_openai_oauth_auth_failure_retries_once[*]`, `test_streaming_oauth_retry_records_one_usage_row_for_the_successful_attempt`, `test_health_fallback_to_openai_oauth_refreshes_selected_provider_once`, `test_execution_fallback_to_openai_oauth_refreshes_nonstream_and_marks_active_handle`, `test_chat_completion_disables_provider_fallback_for_explicit_model`.
4. **Persona frames reorder, teardown leaks a task or DB handle, or a mid-connection patch stops landing.** Pinned by `test_persona_ws_frame_sequence_per_inbound_type[*]` and `test_persona_ws_teardown_cancels_owned_tasks_and_closes_the_db` (Task L) and C1's 9 `voice_socket` tests (Tasks O and R run them by name).
5. **Auto-routing reads two override generations.** Pinned by `test_select_auto_route_reads_no_provider_store` (Task A) and the existing `test_auto_routing_override_snapshot_atomicity.py` (2 tests, owned by B).

---

## Methods (each task names the ones it uses)

- **M1, state rewrite (Tasks F, N).** A manifest shaped like `c25c_nonstream_state.py`: `base`, `file`, `func`, `ctx`, `task: "TASK-13950.26"`, `prologue`, `imports`, `cells` (the partition, re-anchored per M4), `rewrite`, and for chat `publish`. Leave `pkg` and `facade` unset (the tool refuses `prologue`/`publish` under `pkg: ""`; nothing moves). Run `$PY -m Helper_Scripts.rag_split.rag_split shared --manifest <m> --hoist <a,b,c>` (comma-separated), copy every reported data name into `rewrite` as `<ctx>.<name>` (never an `except … as` name or a def-bound name), then `apply`, then `verify <m> --base <base ref>`, which must print `0 differences`. Commit the manifest alone (the verify-chain test refuses two manifests in one commit). If the tool refuses for a reason the manifest cannot fix, stop and report BLOCKED; do not edit the tool.
  - `rag_split verify` is the only gate for an in-place rewrite. Do not run `move_check.py` on F or N: it reports SCOPE, BODY and a false BIND there by design (M-f).
  - **Regenerate, don't merge (I5, N3).** If `dev` changes the endpoint file before the manifest PR lands, follow these steps in order, with no force push:
    1. Cut a fresh branch from the new `dev`, cherry-pick the PR's non-manifest commits, redo M1 there, and open it as the replacement PR.
    2. Retarget every open stacked descendant (G-J on F; O-R on N) to the replacement with `gh pr edit <child> --base <replacement branch>`, before anything is closed or deleted.
    3. Refresh each descendant, bottom-up: cut a fresh branch from its refreshed parent, cherry-pick only its own commits, re-run its own checks (MOVECHECK included), and open it as that descendant's replacement PR. Never merge the old branch.
    4. Close each old PR with a link to its replacement. Delete an old branch only after `gh pr view <n> --json state` shows it MERGED, or closed and superseded.
  - A manifest PR, or one of its descendants, that GitHub reports BEHIND while `dev` changed the endpoint file is regenerated by the steps above. It is never merged with `--admin` (M-b), because its merged state would never be verified.
  - Before F and before N, record in the PR body the state and files of #3503, #3437, #3611, #854, #3509 and of any open PR touching `persona.py`; prefer landing after those that touch the handler.
- **M2, verbatim move.** A moved def keeps its signature and body; a moved span becomes the body of the named function after an optional docstring. The only differences allowed are the ones the task's move-check spec (Appendix A) declares: `prepend` (leading parameters such as `st`), `sub` (name → expression, for injections and `st.` bindings), `lit` (`"chat.completions"` → `llm_surface`), `skip` (declared head/tail statements), `loop` (`continue`/`break` → `return False`/`True`) and `handlers` (an except ladder, or its first *n* clauses). The check also compares the def's type, arguments, decorators and return annotation, that no `sub` name is rebound in a nested scope, and that every free name resolves to the same object as at the base; a moved name that the source still uses is re-exported from it as `from <destination dotted module> import <name>`. Annotations on attribute targets (`state.x: T = v`) are dropped in moved code (Python never evaluates them; they may name an api module). Run `$PY Helper_Scripts/checks/move_check.py <base ref> $TMPDIR/t26-<L>-spec.json` from the repo root (all `OK`), paste its output in the PR body, and `rm -f` the spec.
- **M3, injection (D1, D11).** Each endpoint defines one deps proxy, `_ChatCompletionDeps` (`chat.py`) and `_PersonaStreamDeps` (`persona.py`), with a module singleton (`_CHAT_COMPLETION_DEPS`, `_PERSONA_STREAM_DEPS`): `__slots__ = ()`; `NAMES: frozenset[str] = frozenset({...})` (a literal); `__getattr__(self, name)` raises `AttributeError(name)` unless `name in NAMES`, and otherwise returns `getattr(_THIS_MODULE, name)`, where `_THIS_MODULE = sys.modules[__name__]` is bound at import (tests patch `chat_ep.sys`, so `sys` is not read later). It stores nothing, so every read sees the current value, including patches made on a live socket (C1). Core reads `deps.<name>` (chat) or `st.deps.<name>` (persona). A helper moves to core only if it is not patched on the endpoint, reads no patched name, imports nothing from `api.*` (fastapi types are fine; `core/Chat` already uses them) and calls only helpers that also move; otherwise it stays and joins `NAMES`. The pin `test_handler_use_case_code_reads_no_endpoint_patched_name_bare` (Task D) enforces this; when it fails, add the name to `NAMES`, and retarget only where a task says so.
- **M4, re-keys and anchors.** When a counter fires because code moved, give the destination an entry equal to its measurement with reason `"moved from <source app-relative path> (TASK-13950.26 PR <letter>)"` (raise an existing destination entry the same way), then run `$PY -m tldw_Server_API.tests.lint.<module> --tighten` for the source. Modules: `test_charactersragdb_delegated_callers_ratchet`, `test_env_read_ratchet`, `test_test_mode_branch_ratchet`, `test_service_singleton_ratchet` (getter calls, globals, module state) and `test_scope_predicate_ratchet` (`--write-baseline` for its re-key). `test_private_coercion_ratchet` has no CLI and exact counts; Task M edits it by hand. Each task lists the re-keys measured for it: the move was simulated on a scratch copy of the app tree and the repo's own counters were run, the DR3 method, which reproduces DR3's E and M numbers exactly. Never raise a source entry or add one for growth that is not a move. `function_size` is `--tighten`ed in every handler PR, and an entry goes when its function drops to 300 lines or fewer. Every new module holding endpoint code joins `MOVED_OUT_OF_ENDPOINTS` (`tests/lint/_moved_endpoint_code.py`) and `HANDLER_USE_CASE_MODULES` (Task D), in sorted position. At each PR's base, re-anchor every Appendix B/C row by its block and its first-statement text, never by an offset: Task E removes about 567 lines above the handler, and G removes the ladder.
- **M6, what `verify` and move_check cannot see (D16, D17).** Both tools prove text, not lifetime or lookup. Every PR that changes where code or a local lives checks, and reports, six things: (1) lookups by name (`locals()`, `vars()`, `dir()`, `globals()`, `inspect`, f-string `{x=}`); (2) lifetime: a closure stored on the object it captures, or an exception passed as an argument (its traceback holds the callee's frame, whose parameter holds the exception), is a reference cycle, and a private exception left in a frame local defeats `raise_detached_error`; prove it with a gc-disabled weakref test that passes at the base; (3) what an unset name or slot raises, and which `except` catches it (read it from the AST, not from the indentation); (4) late readers: streams, background tasks and callbacks that run after the handler returns; (5) completeness: move_check compares only the declared spans, so a statement between two spans disappears silently; check that every statement of the base function exists in the new function or a moved one; (6) tests that read source text: grep `ast.parse`, `read_text` and `getsource` on the moved file, run them, and give each guard a minimum-count assert so a move cannot leave it vacuous. A function that receives an exception drops it on the way out (`finally: del exc`).
- **M5, verification.** Commands, with `<L>` the PR letter:
  ```bash
  df -g /System/Volumes/Data      # Avail under 100 GiB: no pytest; run Appendix A and the AST pins with $PY directly
  for k in $(env | awk -F= '/_API_KEY=/{print $1}'); do unset $k; done
  export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 NO_PROXY=localhost,127.0.0.1
  export PYTHONPATH=. TEST_MODE=true DISABLE_HEAVY_STARTUP=1
  export BACKLOG_TASK_FORMAT_BASE=$(git merge-base HEAD <base branch>)
  # Focus sets (I7)
  FOCUS_CHAT="tldw_Server_API/tests/Chat tldw_Server_API/tests/Chat_NEW $(git grep -lE 'endpoints import chat|endpoints\.chat( |$|\.)|/chat/completions' -- 'tldw_Server_API/tests/**/test_*.py' 'tldw_Server_API/tests/test_*.py' ':!**/e2e/**' ':!tldw_Server_API/tests/Chat/**' ':!tldw_Server_API/tests/Chat_NEW/**' | tr '\n' ' ')"
  FOCUS_PERSONA="tldw_Server_API/tests/Persona tldw_Server_API/tests/DB_Management/test_persona_transcript_backends.py tldw_Server_API/tests/Personalization/test_companion_activity_adapters.py tldw_Server_API/app/core/MCP_unified/tests/test_persona_visuals_module.py $(git grep -lE 'endpoints import ([a-z_]+, )*persona|endpoints\.persona( |$|\.)' -- 'tldw_Server_API/tests/**/test_*.py' 'tldw_Server_API/tests/test_*.py' ':!tldw_Server_API/tests/Persona/**' | tr '\n' ' ')"
  # V1 focused suites (FOCUS per task). FOCUS_CHAT is about 181 files plus tests/Chat and tests/Chat_NEW; its wall time is unmeasured, so record it in the PR body. Tasks that run move_check.py add tldw_Server_API/tests/Helper_Scripts/test_move_check.py to FOCUS.
  $PY -m pytest -q -p no:cacheprovider --basetemp $TMPDIR/t26-<L>-1 -n 2 ${=FOCUS}; rm -rf $TMPDIR/t26-<L>-1
  # V2 the Enforce step's ratchets, both runs
  ENF=$(awk '/name: Enforce CI contracts and code ratchets/{f=1} /TASK-13950.7: WebSocket auth guards/{f=0} f && $1 ~ /^(tldw_Server_API\/tests|tools\/backlog-py\/tests)/ {print $1}' .github/workflows/backend-required.yml)
  $PY -m pytest -q -p no:cacheprovider --basetemp $TMPDIR/t26-<L>-2 ${=ENF}; rm -rf $TMPDIR/t26-<L>-2
  $PY -m pytest -q -p no:cacheprovider --basetemp $TMPDIR/t26-<L>-3 tldw_Server_API/tests/lint/test_auth_token_parsing_ratchet.py tldw_Server_API/tests/AuthNZ/test_websocket_route_auth_matrix.py; rm -rf $TMPDIR/t26-<L>-3
  # V3 hygiene
  $PY Helper_Scripts/ci/test_quality_triage.py --enforce
  $PY Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml
  git diff --check <base branch>...HEAD
  $PY -m ruff check --select F821,F841,F401,F811 <changed app files>   # no new findings vs the base (base: chat.py 6, persona.py 2)
  uvx --offline bandit -q <changed app files>
  # V4 every module-level name the task removes or moves (NAMES per task); fix each patch or string-target hit
  for n in ${=NAMES}; do git grep -nwE "$n" -- tldw_Server_API/tests tldw_Server_API/app/core/MCP_unified/tests | grep -E "setattr|delattr|patch|endpoints\.[a-z_]+\.$n"; done
  ```
  V2 holds every ratchet a move can fire:
  - function size, layering, core→api, direct adapter calls, the unmoderated-call guard and R10;
  - the endpoint monkeypatch ratchet, LLM_Calls isolation, the per-module counters and the endpoint-scoped guards;
  - `test_path_classifier.py` (the E2E trigger, C2), `test_rag_split.py` (new manifests verify against the PR base) and the structure pins.

  Each V4 hit must patch the module where the code now looks the name up.

## Stacks and PR map

Lines are estimated changed lines. "Move" marks PRs whose code change is verbatim and proven, by Appendix A or by `rag_split verify` (D8a).

| PR | Slice | Stack | Base | Lines | Move | ACs |
|---|---|---|---|---|---|---|
| A | R1 selector + resolver | S1 | dev | ~450 | no | AC1 |
| B | R2 chat and character callers; E2E globs | S1 | A | ~380 | no | AC1, AC5 |
| C | W1 watchlists rules | S3 | dev | ~300 | no | AC3, AC5 |
| D | C0 characterization + pins | S1 | B | ~650 | no | AC5, RF1-2 |
| E | C1 chat helpers to core | S1 | D | ~1,150 | yes | AC2 |
| F | C2 `ChatCompletionCall` + rewrite | S1 | E | ~1,700 | yes (tool) | AC2 |
| G | C3 HTTP ladder to api utils | S1 | F | ~850 | yes | AC2 |
| H | C4 admission spans; chat deps proxy | S1 | G | ~2,050 | yes | AC2 |
| I | C5 preparation spans | S1 | H | ~1,300 | yes | AC2 |
| J | C6 execution spans; handler < 300 | S1 | I | ~1,900 | yes | AC2, AC4 |
| K | C7 chat close-out | S1 | J | ~200 | no | AC2, AC5 |
| L | P0 persona characterization + pins | S2 | dev (after D merges) | ~400 | no | AC5, RF4 |
| M | P1 persona helpers to core | S2 | L | ~1,850 | yes | AC2 |
| N | P2 `PersonaLiveStream` + rewrite + groups A, B; persona deps proxy | S2 | M | ~1,350 | yes | AC2 |
| O | P3 groups D, C (minus commit) | S2 | N | ~1,300 | yes | AC2 |
| P | P4 group E | S2 | O | ~1,400 | yes | AC2 |
| Q | P5 group F, moved whole (D8a) | S2 | P | ~1,300 | yes | AC2, AC4 |
| R | P6 message loop; handler < 300 | S2 | Q | ~2,000 | yes | AC2, AC4, AC5 |
| S | X close-out | — | dev (after C, K, R merge) | ~160 | no | AC1-AC5, DoD |

---

### Task A: Router selector; the resolver uses it (PR A, R1)

**Files:**
- Create: `tldw_Server_API/app/core/LLM_Calls/routing/auto_select.py`; test `tldw_Server_API/tests/Chat/unit/test_auto_select.py`
- Create: `Helper_Scripts/checks/move_check.py` (Appendix A, verbatim) and its self-test `tldw_Server_API/tests/Helper_Scripts/test_move_check.py` (D12)
- Modify: `tldw_Server_API/app/core/Chat/chat_route_resolver.py:83-144` (the four extractors move to `auto_select.py`; the resolver imports them) and `:252-389` (`resolve_chat_route` calls the selector); `tldw_Server_API/tests/Chat/unit/test_chat_route_resolver.py`

**Interfaces:**
- `auto_select.py` imports only `core.LLM_Calls.routing` and stdlib, and is not re-exported from `routing/__init__.py`. Callers reach it as `from tldw_Server_API.app.core.LLM_Calls.routing import auto_select as _auto_select` and call `_auto_select.select_auto_route(...)`, so spy tests patch the module attribute.
- `RouterChoiceSelector = Callable[..., Awaitable[tuple[dict[str, str] | None, dict[str, Any]]]]`, awaited as `select_choice(router_request=, policy=, candidates=, provider_listing=)`.
- `async def select_auto_route(*, surface: str, request_model: str, explicit_provider: str | None, routing_override: RoutingOverride | None, provider_listing: Mapping[str, Any], server_default_provider: str, priority_resolver: Callable[..., list[str] | None], requested_capabilities: dict[str, Any], latest_user_turn: str, scope: str | None, routing_context: dict[str, Any], sticky_store: InMemoryRoutingDecisionStore | None, select_choice: RouterChoiceSelector, route_model_fn: Callable[..., RoutingDecision | None]) -> tuple[RoutingDecision | None, dict[str, Any]]`. In order: `resolve_routing_policy`; `build_candidate_pool(... catalog=flatten_provider_listing_for_routing(provider_listing))`; `RouterRequest(model="auto", surface=surface, ...)`; `await select_choice(...)`; `route_model_fn(..., provider_order=_routing.build_provider_order_for_routing(provider_listing, objective=policy.objective, priority_resolver=priority_resolver))`, where `_routing` is the package, read at call time (2 tests patch that package attribute). Returns `(decision, {"policy": {boundary_mode, pinned_provider, server_default_provider, objective, mode, strategy, failure_mode}, "candidate_count": len(candidates), "llm_router": <selector debug>})`. It catches nothing.
- `extract_routing_requested_capabilities(request_data: Any) -> dict[str, Any]` and `extract_latest_user_turn_text(messages: list[Any]) -> str`: the resolver's copies, verbatim, with their private helpers. The chat copies are equivalent but not AST-identical, so the parametrised tests are the proof.
- The resolver keeps `ChatRouteResolutionError`, `ResolvedChatRoute`, `_select_auto_llm_router_choice` (called from 2 test files), its `apply_provider_overrides_fn(configured_providers_getter())` listing (non-atomic, D4), its default-provider formula and its None-decision raise; it re-exports no extractor beyond what it calls.

- [ ] **Step 1: Write the failing tests** in `test_auto_select.py`, using plain async functions and `SimpleNamespace` only (listing shape: `_provider_listing`, `test_auto_routing_override_snapshot_atomicity.py:50`):
  - `test_select_auto_route_returns_decision_and_debug`: openai `m-a`, `m-b`; `RoutingOverride(strategy="rules_router")`; `select_choice` returns `(None, {"skipped": "test"})`; real `route_model`. Assert `decision.provider == "openai"`, `decision.model == "m-a"`, `debug["candidate_count"] == 2`, `debug["llm_router"] == {"skipped": "test"}`, and `set(debug["policy"])` is the 7 keys.
  - `test_select_auto_route_hands_the_choice_and_priority_to_route_model`: `select_choice` returns `({"provider": "openai", "model": "m-b"}, {})` and `priority_resolver` returns `["m-b", "m-a"]`; a spy `route_model_fn` sees that `llm_router_choice` and `provider_order == {"openai": ["m-b", "m-a"]}`.
  - `test_select_auto_route_builds_the_router_request_from_its_inputs`: the captured `router_request` has `model == "auto"`, `surface == "character_chat"`, `latest_user_turn == "hi"`, `scope == "chat-1"`, and the given capabilities and `routing_context`.
  - `test_select_auto_route_propagates_selector_errors`: `select_choice` raises `LLMPolicyRefusal("Input violates moderation policy")`; `pytest.raises(LLMPolicyRefusal)`; the `route_model_fn` spy is never called.
  - `test_select_auto_route_reads_no_provider_store` (RF5): with `llm_provider_overrides.get_llm_provider_overrides_snapshot` patched to raise `AssertionError`, the call still returns a decision.
  - `test_extract_routing_requested_capabilities[<case>-<impl>]` over auto_select's and `chat._extract_routing_requested_capabilities`: tools → `tools: True`; a dict `image_url` part, an object `image_url` part and dict content `{"type": "image_url"}` → `vision: True`; `response_format={"type": "json_schema"}` and an object with `type="json_object"` → `json_mode: True`; `type="text"` → `False`; `thinking_budget_tokens=512` → `reasoning: True`.
  - `test_extract_latest_user_turn_text[<case>-<impl>]` over auto_select's and `chat._extract_latest_user_turn_text`: `"  hi  "` → `"hi"`; text plus image parts → the text; a trailing assistant turn is skipped; an empty user turn falls back to the earlier one; `SimpleNamespace` messages; no user turn → `""`.
  - `test_prompt_improvement_route_calls_select_auto_route` (AC1), in `test_chat_route_resolver.py` with its `router_dependencies` fixture: patch `auto_select.select_auto_route` with a spy that records kwargs and raises a local `_Reached`; `resolve_chat_route(<fixture args>, auto request, surface="prompt_improvement")` raises `_Reached`, with `kwargs["surface"] == "prompt_improvement"` and `kwargs["route_model_fn"]` the fixture's.
  - `test_move_check.py` (D12): build a `tmp_path` git repo whose committed `src.py` holds an `async def` with a parameter, a closure with a `nonlocal`, and a module-level name it reads. Run the script by path with `subprocess` from that repo, against items whose `dst.py` is: an identical copy (exit 0, `OK`); `async def` → `def` (exit 1, `SIG type`); an added default (`SIG args`); an added decorator (`SIG decorators`); the module-level name rebound in `dst.py` while `src.py` still defines it (`BIND`); a renamed free variable (`BODY`); the `nonlocal` dropped (`BODY`). Each non-identity variant must fail.
- [ ] **Step 2: Run them.** Expected: FAIL (`auto_select` and `move_check.py` missing).
- [ ] **Step 3: Implement** `move_check.py` (Appendix A, verbatim), `auto_select.py`, and `resolve_chat_route`'s auto branch: `route_debug.update(debug)`; `if candidates:` becomes `if debug["candidate_count"]:`; `select_choice` is a `functools.partial(_select_auto_llm_router_choice, ...)` with today's keywords, built inside `resolve_chat_route`.
- [ ] **Step 4: Prove the extractor move.** `move_check.py` def items, `chat_route_resolver.py` → `auto_select.py`: `_request_uses_vision_input`, `extract_routing_requested_capabilities`, `_extract_text_from_message_content`, and `_extract_latest_user_turn_text` → `extract_latest_user_turn_text` (the resolver imports it back under its old alias, since it calls it).
- [ ] **Step 5: Verify (M5).** `FOCUS="$FOCUS_CHAT tldw_Server_API/tests/Helper_Scripts/test_move_check.py tldw_Server_API/tests/Prompt_Management_NEW tldw_Server_API/tests/Moderation/surfaces/test_chat_adjacent_surfaces.py"`; then V2-V3. `NAMES="_request_uses_vision_input _extract_text_from_message_content _extract_latest_user_turn_text extract_routing_requested_capabilities"`. `test_llm_calls_import_isolation.py` and the layering contract pass with no baseline edit. Counters: none fire.
- [ ] **Step 6: Commit** `feat(routing): add select_auto_route and route prompt improvement through it (TASK-13950.26 PR A)`.

### Task B: Chat and character auto-routing call the selector; E2E globs (PR B, R2; C2)

**Files:**
- Modify: `endpoints/chat.py:1919-1999` (`_resolve_auto_chat_routing_decision`); `:911-923` (`_extract_latest_user_turn_text` becomes `from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import extract_latest_user_turn_text as _extract_latest_user_turn_text`); `:1039-1072` (delete `_request_uses_vision_input` and `_extract_routing_requested_capabilities`; `_extract_text_from_message_content` stays for `:981` and `:2264`).
- Modify: `endpoints/character_chat_sessions.py:1221-1307`. In both endpoints drop the now-unused imports `resolve_routing_policy`, `build_candidate_pool` and `flatten_provider_listing_for_routing` (`RouterRequest` stays for the executors).
- Modify: `Helper_Scripts/ci/path_classifier.py` (`E2E_BACKEND_GLOBS`), `tests/Chat/unit/test_auto_routing_inventory_offload.py`, `tests/Chat/unit/test_auto_select.py` (drop the chat-copy params), `tests/lint/_moved_endpoint_code.py` (+ `auto_select.py`).

**Interfaces:**
- Consumes Task A. Signatures stay `_resolve_auto_chat_routing_decision(request_data, *, request, sticky_store, current_user, request_id, credential_runtime)` and `_resolve_auto_character_chat_routing_decision(*, chat_id, body, raw_provider, formatted_messages, sticky_store, current_user, credential_runtime)`, both returning `(decision, debug)`.
- Kept bound and read in each endpoint (D1): `get_configured_providers`, `get_llm_provider_overrides_snapshot`, `apply_llm_provider_overrides_to_listing`, `_get_default_provider`, `route_model` (passed as `route_model_fn`), the per-surface `_select_auto_*_llm_router_choice` (bound with `functools.partial(..., request=, current_user=, request_id=, credential_runtime=)` inside the function body) and `get_override_model_priority` (bound to the snapshot). Character keeps its own extractors (D4); each caller keeps its default-provider formula and passes the result as `server_default_provider`.
- `E2E_BACKEND_GLOBS` gains, sorted in: `tldw_Server_API/app/core/Chat/completion_admission.py`, `…/completion_execution.py`, `…/completion_preparation.py`, `tldw_Server_API/app/core/LLM_Calls/routing/auto_select.py`, `tldw_Server_API/app/core/Persona/live_stream_*.py`, `tldw_Server_API/app/core/Watchlists/output_policy.py` (already present if Task C merged first). Exact chat names keep `core/Chat/completion_pipeline.py` out of the E2E trigger. The PR body states the fast-lane cost (owner rule): cost-neutral, because the moving code already triggered the same E2E job from `endpoints/**` (precedent `86b518128f`). `path_classifier.py` is in `CHAT_EXECUTORS_GLOBS`, so B also runs `chat-executors`.

- [ ] **Step 1: Write the failing tests** in `test_auto_routing_inventory_offload.py`. Factor the three setattr lines into `_stub_discovery(monkeypatch, module, listing)`, with the `resolve_routing_policy` stop now patched on `tldw_Server_API.app.core.LLM_Calls.routing.auto_select`. Add `tools=None, stream=False, include_character_context=False, directed_character_id=None, append_user_message=None` to the character case's `SimpleNamespace` (I3). Add `test_chat_auto_routing_calls_select_auto_route` and `test_character_auto_routing_calls_select_auto_route`: `_stub_discovery` plus Task A's `_Reached` spy; assert `surface == "chat"` / `"character_chat"`, `route_model_fn is chat.route_model` / `character_chat_sessions.route_model`, and `set(routing_context) == {"stream", "response_format"}` / `{"stream", "include_character_context", "directed_character_id"}`. The PR body notes that `_stub_discovery`'s receiver is a parameter, so the monkeypatch counter cannot see those endpoint patches (M5).
- [ ] **Step 2: Run them.** Expected: FAIL (the endpoints do not call the selector).
- [ ] **Step 3: Implement** both callers (each loses about 50 lines) and the glob edit.
- [ ] **Step 4: Verify (M5).** `FOCUS="$FOCUS_CHAT tldw_Server_API/tests/Character_Chat_NEW tldw_Server_API/tests/Moderation/surfaces/test_character_moderation.py tldw_Server_API/tests/CI/test_path_classifier.py"`; then V2-V3. `NAMES="_request_uses_vision_input _extract_routing_requested_capabilities resolve_routing_policy build_candidate_pool flatten_provider_listing_for_routing"`. `--tighten` the monkeypatch ratchet if it reports a drop. Counters: none fire.
- [ ] **Step 5: Commit** `refactor(chat): chat and character auto-routing call select_auto_route (TASK-13950.26 PR B)`.

### Task C: Watchlists purge and TTS-brief rules in core (PR C, W1)

**Files:**
- Create: `tldw_Server_API/app/core/Watchlists/output_policy.py`; test `tldw_Server_API/tests/Watchlists/test_output_policy.py`
- Modify: `endpoints/watchlists.py:6792, 7708, 7751, 7767, 7792, 7808, 7893, 7897, 7919, 7923` (the 10 purge sites) and `:6890-6904` (the TTS-brief rule); the pins file (one pin, plus the watchlists `HANDLER_USE_CASE_MODULES` entry if Task D has merged); `_moved_endpoint_code.py` (+ `output_policy.py`); `path_classifier.py` (its glob line, only if Task B has not merged)

**Interfaces:**
- `@dataclass(frozen=True) class TtsBriefDecision: generate: bool; auto: bool; max_items: int`
- `def resolve_tts_brief(*, enabled: bool, max_items: int, generate_tts: bool, generate_tts_explicit: bool, item_count: int) -> TtsBriefDecision`: clamps `max_items` below 0 to 0; auto-enables when not explicit, enabled, `max_items > 0` and `item_count <= max_items`; otherwise `generate = generate_tts`, `auto = False`.
- `def purge_expired_outputs(collections_db: CollectionsDatabase) -> int`: purge before outputs are read or created; returns `collections_db.purge_expired_outputs()`. The four `if output.expired:` re-purge sites (`:7767`, `:7808`, `:7897`, `:7923`) call it too; their expired → purge → 404 rule stays inline (D6; follow-up 3).
- The endpoint keeps `_safe_int`, `DEFAULT_TTS_BRIEF_MAX_ITEMS` (an import-time env read: no re-key) and `"generate_tts" in payload.model_fields_set`. It calls `_output_policy.resolve_tts_brief(enabled=bool(tts_brief_defaults.get("enabled", False)), max_items=_safe_int(tts_brief_defaults.get("max_items"), DEFAULT_TTS_BRIEF_MAX_ITEMS), generate_tts=bool(payload.generate_tts), ...)` and reads `.generate`, `.auto`, `.max_items` where it read `effective_generate_tts`, `tts_brief_auto`, `tts_brief_max_items` (`:7243-7245`, `:7485`).
- `HANDLER_USE_CASE_MODULES["api/v1/endpoints/watchlists.py"] = ("core/Watchlists/output_policy.py",)` is added by whichever of Tasks C and D lands later (I4).

- [ ] **Step 0: Overlap.** `gh pr diff 2903 -- tldw_Server_API/app/api/v1/endpoints/watchlists.py`: #2903's hunks overlap the purge handlers, so rebase on it once it merges, or land first and let it rebase (D7). Record which in the PR body.
- [ ] **Step 1: Write the failing tests.**
  - `test_resolve_tts_brief_auto_enables_small_runs`: enabled, 10, 3 items, not explicit, `generate_tts=False` → `TtsBriefDecision(True, True, 10)`.
  - `test_resolve_tts_brief_respects_the_threshold`: 11 items → `(False, False, 10)`.
  - `test_resolve_tts_brief_explicit_choice_wins`: explicit False on 3 items → `(False, False, 10)`; explicit True → `(True, False, 10)`.
  - `test_resolve_tts_brief_negative_max_disables_auto`: `max_items=-1` → `max_items == 0`, `auto is False`.
  - `test_resolve_tts_brief_disabled_keeps_the_request_value`: enabled False, not explicit, `generate_tts=True` → `(True, False, 10)`.
  - `test_purge_expired_outputs_removes_only_expired_rows`: a SQLite `CollectionsDatabase` under `tmp_path`; `create_output_artifact(..., retention_until=)` twice, once past and once future; returns 1, and the future row is still readable through `get_output_artifact`.
  - Pin `test_watchlists_outputs_purge_through_core` (AST over `endpoints/watchlists.py`): every `purge_expired_outputs(` call has the receiver `_output_policy`, 10 of them, inside `create_output`, `list_outputs`, `get_output`, `download_output`, `get_output_evidence` and `get_output_readiness`; none has the receiver `collections_db`. Plus a seeded self-test.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** the module, the 10 call sites (`_output_policy.purge_expired_outputs(collections_db)`) and the TTS rule.
- [ ] **Step 4: Verify (M5).** `FOCUS="tldw_Server_API/tests/Watchlists tldw_Server_API/tests/Collections tldw_Server_API/tests/CI/test_path_classifier.py"`; then V2-V3. `NAMES=purge_expired_outputs`. `function_size --tighten` (`create_output` stays baselined). Counters: none fire (measured).
- [ ] **Step 5: Commit** `refactor(watchlists): output purge and TTS-brief rules move to core (TASK-13950.26 PR C)`.

### Task D: Characterization tests and the use-case pins (PR D, C0)

**Files:**
- Create: `tldw_Server_API/tests/Chat/integration/test_chat_completion_error_ladder.py`
- Modify: `tldw_Server_API/tests/lint/test_chat_executor_structure_pins.py` (a docstring line: it also holds the TASK-13950.26 use-case pins). It already runs in the Enforce step and is in `TEST_SEAM_GATE_SUITES` (`test_license_first_workflow_contracts.py:1828`), so AC5 needs no workflow edit.

**Interfaces (pins file):**
- `HANDLER_USE_CASE_MODULES: dict[str, tuple[str, ...]]`, keyed by endpoint app-relative path, each value the modules holding code moved from it. Seed `{"api/v1/endpoints/character_chat_sessions.py": ("core/LLM_Calls/routing/auto_select.py",), "api/v1/endpoints/chat.py": ("core/LLM_Calls/routing/auto_select.py",)}`, plus watchlists if Task C has merged (I4). Later tasks insert in sorted position.
- `NOT_INJECTED: dict[str, dict[str, str]]` (endpoint → {name: reason}). Seed for chat: `logger` ("patched only for `_schedule_audit_background_task`, which stays: `tests/Chat/unit/test_chat_endpoint_helpers.py:120,141`") and `sys` ("patched for the handler's `finally`, which stays: `test_chat_endpoint_simplified.py:3440`").
- `DEPS_PROXIES: dict[str, str] = {"api/v1/endpoints/chat.py": "_ChatCompletionDeps", "api/v1/endpoints/persona.py": "_PersonaStreamDeps"}`; a pin reads a proxy's `NAMES` literal by AST and skips an endpoint whose proxy does not exist yet.
- `def endpoint_patched_names(endpoint: str) -> frozenset[str]`: attributes patched with a receiver equal to that endpoint's dotted module, via `test_endpoint_monkeypatch_ratchet.patch_sites` over `iter_test_modules()`.
- `def handler_use_case_violations(app_root: Path, modules: Mapping[str, tuple[str, ...]], not_injected: Mapping[str, Mapping[str, str]]) -> list[str]`: one message per bare `Name` load, in any function of a listed module, of an endpoint-patched name that the module binds at top level and no enclosing scope binds (reuses `_bare_reads`).
- `def undeclared_attribute_reads(app_root: Path) -> list[str]` (I10). In every listed module and in `create_chat_completion` and `persona_stream`: `deps.<x>` and `st.deps.<x>` must name an entry of the endpoint proxy's `NAMES`; `state.<x>` a `ChatCompletionCall` slot (the `PARAMS + LOCALS` literal tuples in `call_state.py`); `st.<x>` a `PersonaLiveStream` slot, class-attribute binding, or `deps`. Each source of truth is read by AST, and the check is vacuous until its class exists.

- [ ] **Step 1: Write the pins.** `test_handler_use_case_code_reads_no_endpoint_patched_name_bare` (`handler_use_case_violations(...) == []`, and each listed module exists); `test_use_case_attribute_reads_name_declared_fields` (`undeclared_attribute_reads(APP_ROOT) == []`). Seeded self-tests on a `tmp_path` mini tree: a bare patched read is reported and `deps.X` is not; `deps.UNKNOWN`, `state.unknown_slot` and `st.unknown_slot` are reported. Only attribute reads are checked, not `getattr(state, "x")`.
- [ ] **Step 2: Write the characterization tests.** Each `expected` literal is what dev returns at this PR's base: record it once, then never change it.
  - `test_each_exception_maps_to_its_status[<case>]`: a non-stream `POST /api/v1/chat/completions` set up like `test_gateway_policy_hooks_chat_endpoint.py`'s `fake_anthropic` (provider `anthropic`, env key), so the request reaches the execution branch, with `monkeypatch.setattr(chat_service, "execute_non_stream_call", raiser)` (read at `:6008` as `_chat_service.execute_non_stream_call`). Assert `(status, detail)`, and that `raiser` ran exactly once. Cases:
    - `ProviderCredentialTerminalError` (code `provider_configuration_invalid`), `ByokResolutionError`, `ChatModelNotAvailableError` → 400, `ChatAuthenticationError`, `ChatConfigurationError`;
    - `HTTPException(418)` → 500 `"An unexpected internal server error occurred."`; `HTTPException(429, "slow")` → 429 `"slow"`;
    - `LLMPolicyRefusal("Input violates moderation policy")` → 400 with that text; `LLMQuotaExceededError` → 402;
    - `ChatModuleException` without `user_message`: `VAL_INVALID_REQUEST` → 400 `"Invalid request."`, `AUTH_INVALID_TOKEN` → 401 `"Unauthorized."`, `AUTH_INSUFFICIENT_PERMISSIONS` → 403 `"Forbidden."`, `DB_NOT_FOUND` → 404 `"Not found."`, `RATE_LIMIT_EXCEEDED` → 429, `VAL_MESSAGE_TOO_LONG` → 413, `EXT_PROVIDER_ERROR` → 502, `INT_CONFIGURATION_ERROR` → 503;
    - `MandatoryAuditWriteError` → 503; `ValueError("boom")` → 500.
  - `test_a_gateway_policy_refusal_is_a_400_and_never_reaches_a_provider[non_stream|stream]` (RF2): the pre-hook refusal of `test_a_policy_refusal_reaches_the_chat_client` with a counting adapter registry; both cases return 400 with its detail (that test's stream case already asserts 400), and the adapter is called 0 times.
  - `test_stream_and_non_stream_return_the_same_reply_and_persist_once` (RF1): the hooks test's registry stub (`"provider reply"`), `save_to_db=True`, a new conversation per call. The non-stream content equals the joined stream deltas, which equal `"provider reply"`; each conversation holds exactly one assistant message; each call writes one usage row.
- [ ] **Step 3: Run them** at the base. Expected: PASS (they characterize). Seed one wrong status to see a failure, then restore it.
- [ ] **Step 4: Verify (M5).** `FOCUS="tldw_Server_API/tests/Chat/integration/test_chat_completion_error_ladder.py tldw_Server_API/tests/lint/test_chat_executor_structure_pins.py"`; then V2-V3.
- [ ] **Step 5: Commit** `test(chat): characterize the completion error ladder and pin use-case injection (TASK-13950.26 PR D)`.

### Task E: Chat helpers the use cases call move to core (PR E, C1; pure move)

**Files:**
- Create: `tldw_Server_API/app/core/Chat/completion_admission.py`, `completion_preparation.py`, `completion_execution.py`, each opening with `from __future__ import annotations` and a one-line docstring naming TASK-13950.26.
- Modify: `endpoints/chat.py` (the defs go; one `from tldw_Server_API.app.core.Chat.<module> import …` re-export per module), the pins (`HANDLER_USE_CASE_MODULES["api/v1/endpoints/chat.py"]` += the 3 modules), `_moved_endpoint_code.py` (+3), and the counter baselines below.

**Interfaces:** these 38 names (M3's closed set at `05a349201e`, `logger` and `sys` allowed) move verbatim and are re-exported from `chat.py`, because other chat.py code uses them and 3 test files import `_derive_endpoint_provenance`. Anything else a later span needs stays and joins `NAMES`.
- To `completion_admission.py`: `_CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS` (`:354`), `_mandatory_audit_unavailable_detail` (`:519-524`), `_RECENT_CALLS_WINDOW_SEC`, `_RECENT_CALLS_MIN_CONCURRENT`, `_recent_calls_by_user`, `_active_request_counts`, `_active_request_locks`, `_active_request_guard` (`:746-751`), `_get_active_request_lock`, `_increment_active_request` (`:2634-2645`), `_decrement_active_request` (`:2648-2660`), `_maybe_rg_shadow_chat_decision` (`:2663-2782`), `_find_enabled_chat_macro` (`:2287-2298`), `_ChatMacroJobsUnavailableError` (`:2396-2397`).
- To `completion_preparation.py`: `_derive_endpoint_provenance` (`:381-389`), `_request_has_endpoint_override` (`:463-469`), `_PERSONA_EXEMPLAR_MAX_CHARS_PER_EXEMPLAR`, `_SystemMessageLockEntry`, `_system_message_locks`, `_system_message_guard` (`:774-783`), `_get_system_message_lock` (`:800`), `_release_system_message_lock`, `_persist_system_message_if_needed` (`:3508-3562`), `_normalize_string_list` (`:2002-2012`), `_format_persona_exemplar_guidance` (`:2015-2044`), `_assemble_persona_runtime_guidance` (`:2047-2101`), `_resolve_persona_strategy` (`:2104-2110`), `_any_cloud_provider_has_key` (`:2919-2942`).
- To `completion_execution.py`: `_PERSONA_ID_ALIAS_REMOVAL_DATE` (`:768`), `_extract_text_from_message_content` (`:889-908`), `_build_test_mode_mermaid_response`, `_build_test_mode_markdown_table_response`, `_get_message_role`, `_get_message_content`, `_build_test_mode_chat_response` (`:926-996`), `_build_persona_alias_deprecation_headers` (`:2118-2126`), `_extract_assistant_text_from_completion_payload` (`:2253-2264`), `_client_asked_for_stream_usage` (`:6582-6594`).
- **Preparatory edit for Task F (N1), this PR's last commit.** It is a hand edit, so the PR body says so. It lives here, not in F, because F's manifest is verified against F's merge base, and an edit inside F would break that. `rag_split` refuses (V5) a mapped name bound by an import or a def, so each of the three crossing names below gets assignment bindings only. It adds 5 handler lines (2906 → 2911), so E bumps the ceiling (Step 6):
  - `chat.py:4732-4733`: the two function-local imports become `from … import provider_auth_is_resolved as _imported_provider_auth_is_resolved` and `… provider_requires_api_key as _imported_provider_requires_api_key`, each followed by `provider_auth_is_resolved = _imported_provider_auth_is_resolved` (and the same for `provider_requires_api_key`).
  - `:4736` and `:4739`: the `except` fallback defs are renamed `_fallback_provider_requires_api_key` and `_fallback_provider_auth_is_resolved` (their `# type: ignore[misc]` goes), each followed by its assignment to the public name.
  - `:4887`: the `async def completion_save_message` is renamed `_completion_save_message_with_continuation`, followed by `completion_save_message = _completion_save_message_with_continuation`. The assignment at `:4876` stays.

- [ ] **Step 1: Move** each def or assignment verbatim; destinations import what F821 asks for, from the same modules `chat.py` uses (`_extract_latest_user_turn_text` from `auto_select`, under that alias).
- [ ] **Step 2: Prove it.** Appendix A, one def item per moved def. All OK.
- [ ] **Step 3: Re-key (M4),** exactly these (measured; nothing else fires):

  | Counter | `api/v1/endpoints/chat.py` | New destination entry |
  |---|---|---|
  | `charactersragdb_delegated_callers` | calls 47 → 45 | `core/Chat/completion_preparation.py`: calls 2 |
  | `env_read` | reads 19 → 18 (import_time stays 10) | `core/Chat/completion_admission.py`: reads 1, import_time 0 |
  | `test_mode_branch` | lines 22 → 17 | `core/Chat/completion_execution.py`: lines 5 |
  | endpoint getter calls | 23 → 22 (a ceiling: `--tighten`) | none |
- [ ] **Step 4: Verify (M5).** `FOCUS=$FOCUS_CHAT`; then V2-V3. `NAMES=` every moved name.
- [ ] **Step 5: Commit** `refactor(chat): move the helpers the completion use cases call into core (TASK-13950.26 PR E)`.
- [ ] **Step 6: Preparatory edit** (N1, above); run `$FOCUS_CHAT` again. The handler (2911) passes its 2,908 ceiling, so bump the entry to the ratchet's measurement with reason `"assignment-only bindings for Task F's rewrite (TASK-13950.26 PR E); the entry goes in PR J"` (D10). Commit: `refactor(chat): give three crossing helper names assignment-only bindings (TASK-13950.26 PR E)`.

### Task F: `ChatCompletionCall` and the in-place rewrite (PR F, C2; M1)

**Files:**
- Create: `Helper_Scripts/rag_split/manifests/c26f_handler_state.py`
- Modify: `tldw_Server_API/app/core/Chat/call_state.py` (new class), `endpoints/chat.py` (the handler), the pins file (2 pins), `function_size_baseline.json`

**Interfaces:**
- In `call_state.py`, beside `NonStreamCall` and built the same way: `CHAT_COMPLETION_PARAMS: tuple[str, ...]` (the handler's 14 parameters, in order), `CHAT_COMPLETION_LOCALS: tuple[str, ...]` (the rewrite set plus the published closures), and `class ChatCompletionCall` (`__slots__ = (*PARAMS, *LOCALS, "__weakref__")`; `from_call_locals(values, /)` sets only the parameters; `__getattr__` raises `UnboundLocalError` for an unset slot).
- The state variable is `state`, because `rag_split`'s `publish` emits `state.<name> = <name>` and the handler uses no bare `state`.
- Manifest: `{"base", "file": "tldw_Server_API/app/api/v1/endpoints/chat.py", "func": "create_chat_completion", "ctx": [["state", "ChatCompletionCall"]], "task": "TASK-13950.26", "prologue": "state = _call_state.ChatCompletionCall.from_call_locals(locals())", "imports": ["from tldw_Server_API.app.core.Chat import call_state as _call_state"], "cells": <Appendix B rows A1-E5, plus each of row L's 8 except-handler bodies>, "rewrite": <from shared>, "publish": [...]}`.
- `rewrite` includes `provider_requires_api_key`, `provider_auth_is_resolved` and `completion_save_message`. Task E's last commit made them assignment-only (N1); `rag_split` refuses (V5) a mapped name bound by an import or a def.
- `publish` holds the other 9 def-bound crossing names `shared` reports: `_mark_provider_used`, `rebuild_call_params_for_provider`, `_active_provider_uses_openai_oauth`, `_is_auth_401_error`, `_record_openai_oauth_retry`, `_get_moderation_with_guardian`, `_on_stream_full_reply_for_persona_telemetry`, `_execute_stream_response` and `_await_in_stream_preflight_budget`. `verify` checks the publish statements too.
- **Measured** (planner dry run on a scratch root at `05a349201e`, with Task E's preparatory edit in the base):
  - the edit takes the handler from 2906 to 2911 lines;
  - `shared` reports 108 names: 94 are rewritten, 9 published, and 5 are `except`-bound;
  - `apply` succeeds and `verify` prints `0 differences`; the handler ends at 2921.

  DR5's run without the three names gave 2916. Either way the result passes the 2,911 ceiling that Task E set, so Step 3's bump is unconditional.
- Unchanged: the 14-parameter signature and decorators; every patched name stays bound in `chat.py`.

- [ ] **Step 0: Record the open PRs** (M1).
- [ ] **Step 1: Write the pins.** `test_chat_completion_call_params_match_the_handler_signature` (AST: `CHAT_COMPLETION_PARAMS` equals the handler's parameter names). `test_unset_chat_completion_slot_reads_like_an_unbound_local` (an unset slot raises `UnboundLocalError`, which `_CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS` does not catch; a non-slot name raises `AttributeError`).
- [ ] **Step 2: M1.** Re-anchor the cells (M4); `shared`, manifest, `apply`, `verify` (`0 differences`); add the names to `CHAT_COMPLETION_LOCALS`. Commit, alone: `refactor(chat): move create_chat_completion locals onto ChatCompletionCall (TASK-13950.26 PR F)`.
- [ ] **Step 3: Bump (always needed)** `tldw_Server_API.app.api.v1.endpoints.chat:create_chat_completion` to the lines the ratchet reports (D10; 2,921 measured), reason `"call-state prologue and published closures for the use-case split (TASK-13950.26 PR F); the entry goes in PR J"`.
- [ ] **Step 4: Verify (M5).** `FOCUS="$FOCUS_CHAT tldw_Server_API/tests/Chat/unit/test_chat_executors_golden.py"`; then V2-V3; `test_rag_split.py::test_new_manifests_verify_against_the_pr_base` passes. Counters: none fire (nothing moves).

### Task G: The exception ladder moves to `api/v1/utils/chat_http_errors.py` (PR G, C3; D3)

**Files:**
- Create: `tldw_Server_API/app/api/v1/utils/chat_http_errors.py`
- Modify: `endpoints/chat.py`. The innermost try's 8 handlers (`:6182-6488` at `05a349201e`) become one `except Exception as exc:` clause, and the helpers below move.
- Modify: the pins (`HANDLER_USE_CASE_MODULES[chat]` += this module) and `_moved_endpoint_code.py`.

**Interfaces:**
- `async def chat_completion_error_response(exc: Exception, state: ChatCompletionCall) -> Response`, about 160 lines. Its body is `try: raise exc`, followed by the 8 except clauses verbatim (they already read `state.<name>` after Task F), except the last one.
  - A clause either returns the admitted-stream error response (having set `state.native_stream_failure`) or raises.
  - An exception that no clause matches propagates as the same object.
  - The HTTPException clause's bare `raise` comes before any await, so it is safe.
- `async def _noncritical_chat_error_response(e_chat: Exception, state: ChatCompletionCall) -> Response` (I1). It holds the body of the last clause, `except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e_chat` (`:6341-6488`, 148 lines), verbatim. Its bare `raise` at `:6347` also precedes every await. The clause becomes `return await _noncritical_chat_error_response(e_chat, state)`.
- The handler's clause: `except Exception as exc: return await _chat_http_errors.chat_completion_error_response(exc, state)`.
- These move verbatim, with re-exports in `chat.py`:
  - `_build_chat_error_audit_metadata` (`:874-886`), `_PROVIDER_CREDENTIAL_MESSAGES` (`:1075`);
  - `_provider_credential_error_code` (`:1078-1101`), `_admitted_native_provider_error_response` (`:1137-1159`);
  - `_provider_credential_http_exception` (`:1162-1165`), `_provider_credential_http_exception_for_code` (`:1168-1205`);
  - `_model_not_available_detail` (`:3001-3008`).

  P4, P5, `_attach_credential_runtime_cleanup` and `_validate_explicit_model_availability` keep reading the re-exports. `_schedule_audit_background_task` stays, because of its `logger` patches.

- [ ] **Step 1: Write the test** `test_an_unmatched_exception_propagates_unchanged` (ladder file). Pick an exception type that no clause and no member of `_CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS` catches. `chat_completion_error_response(err, ChatCompletionCall())` raises, and `excinfo.value is err`.
- [ ] **Step 2: Move** the clauses and helpers.
- [ ] **Step 3: Prove it.** Appendix A, with:
  - `{"handlers": 7, "at": [<innermost try line at base>, <its end>], "dst": ".../chat_http_errors.py", "fn": "chat_completion_error_response"}`;
  - a span item `[<first statement of the last clause's body>, <its end>]` → `_noncritical_chat_error_response`;
  - one def item per helper.
- [ ] **Step 4: Verify (M5).** `FOCUS=$FOCUS_CHAT`, then V2-V3. `NAMES=` the moved helpers. Counters: none fire (measured).
- [ ] **Step 5: Commit** `refactor(chat): move the completion error ladder to api/v1/utils/chat_http_errors (TASK-13950.26 PR G)`.

### Task H: Admission use cases; the chat deps proxy (PR H, C4; M2, M3)

**Files:** `core/Chat/completion_admission.py` (append) and `endpoints/chat.py` (spans A1-A4 go; `_ChatCompletionDeps`, `_THIS_MODULE` and `_CHAT_COMPLETION_DEPS` are added); also the pins.

**Interfaces:**
- `_ChatCompletionDeps.NAMES` (M3) starts with the admission names:
  - `MAX_TEXT_LENGTH`, `MAX_MESSAGES_PER_REQUEST`, `MAX_IMAGES_PER_REQUEST`, `_PERSONA_EXEMPLAR_DEFAULT_BUDGET`, `_get_default_provider`;
  - `validate_request_payload`, `validate_request_size`, `validate_character_id`, `validate_conversation_id`, `validate_max_tokens`, `validate_temperature`, `validate_tool_definitions`;
  - `resolve_user_id_for_request`, `_existing_input_validation_request`, `_resolve_conversation_scope`, `_scoped_conversation_fields`, `_verify_conversation_ownership`, `_resolve_character_id_from_persona_alias`;
  - `_build_chat_macro_service`, `_chat_macro_completion_response`, `_chat_macro_error_payload`, `_create_chat_macro_run_payload`.

  The D1 pin adds any it finds. The handler passes `_CHAT_COMPLETION_DEPS` as `deps`.
- In `completion_admission.py`, each body is the Appendix B span verbatim:
  - `async def validate_chat_completion_request(state, deps) -> None` (A1);
  - `async def resolve_chat_completion_target(state, deps) -> None` (A2);
  - `async def admit_chat_completion_request(state, deps) -> None` calls `_apply_chat_slash_command` (A3a), `_revalidate_injected_request` (A3b) and `_admit_chat_rate_limits` (A3c, 276 lines), each `(state, deps) -> None`;
  - `async def finish_chat_completion_admission(state, deps) -> Response | None` first calls `_run_chat_macro_if_requested(state, deps) -> Response | None` (A4a; its `return` stays) and returns its result if not None. It then calls `_moderate_chat_input` (A4b) and `_resolve_chat_persona_alias` (A4c).
- These stay in the handler: P1, P4, P5, P10-P11 (`:4473-4529`: `enforce_llm_quota`, the hosted-plan helpers and `_get_default_model_for_provider_name`, which are api-layer or patched) and P25. The handler runs `if (early := await _completion_admission.finish_chat_completion_admission(state, _CHAT_COMPLETION_DEPS)) is not None: return early`.
- The `"chat.completions"` literals at `:3875` (A2) and `:3978` (A3a, `surface=`) are not `llm_surface` values, so R10 ignores them; they move verbatim.

- [ ] **Step 1: Write the pin** `test_endpoint_deps_read_the_module_at_call_time`. AST, for each class in `DEPS_PROXIES` that exists:
  - `__slots__ == ()` and there is no `__init__`;
  - `__getattr__` checks `NAMES`, then returns `getattr(_THIS_MODULE, name)`;
  - `_THIS_MODULE = sys.modules[__name__]` sits at module level;
  - the module binds exactly one instance, at module level.

  Seeded self-test: a proxy that stores a value in `__init__` fails.
- [ ] **Step 2: Move** the spans; add the proxy.
- [ ] **Step 3: Prove it.** Appendix A, one span item per A-row, with `sub` mapping each `NAMES` entry `X` to `"deps.X"`.
- [ ] **Step 4: Re-key (M4):**
  - `test_mode_branch`: chat.py lines 17 → 10; `completion_admission.py` gains lines 7;
  - endpoint getter calls: chat.py 22 → 16 (`--tighten`);
  - nothing else fires (measured).
- [ ] **Step 5: Verify (M5).**
  - `FOCUS="$FOCUS_CHAT tldw_Server_API/tests/Chat/unit/test_chat_executors_golden.py"`, then V2-V3.
  - `NAMES=` the `NAMES` entries, each still bound in `chat.py`.
  - `function_size --tighten`.
- [ ] **Step 6: Commit** `refactor(chat): admission phases of create_chat_completion become core use cases (TASK-13950.26 PR H)`.

### Task I: Preparation use cases (PR I, C5; M2, M3)

**Files:** `core/Chat/completion_preparation.py` (append) and `endpoints/chat.py` (spans B1-B4 go; `NAMES` grows).

**Interfaces:**
- `NAMES` adds: `ALLOW_AUTOSWITCH_TO_OPENAI`, `DEFAULT_SAVE_TO_DB`, `_build_context_and_messages_compat`, `_validate_explicit_model_availability`, `resolve_provider_api_key`, `_process_content_for_db_sync`, `_save_message_turn_to_db`, `_resolve_effective_persona_budget_tokens`, `_provider_credential_http_exception_for_code`.
- `async def prepare_chat_completion_call(state, deps) -> None` calls these, each `(state, deps) -> None`:
  - `_resolve_chat_credentials` (B1);
  - `_build_chat_history_context` (B2);
  - `_apply_chat_persona_guidance` (B3);
  - `_build_chat_call_params` (B4).

  The closures defined in B1 and B4 move inside their function, with their publish statements.
- The handler's innermost `try:` body starts `await _completion_preparation.prepare_chat_completion_call(state, _CHAT_COMPLETION_DEPS)`.

- [ ] **Step 1: Move** the spans; extend `NAMES`.
- [ ] **Step 2: Prove it** (Appendix A, B-rows, with `sub` for the `NAMES` entries).
- [ ] **Step 3: Re-key (M4):**
  - `charactersragdb_delegated_callers`: chat.py 45 → 42; `completion_preparation.py` 2 → 5;
  - `env_read`: chat.py reads 18 → 17; `completion_preparation.py` gains reads 1, import_time 0 (`CHAT_FORCE_MOCK`);
  - `test_mode_branch`: chat.py 10 → 7; `completion_preparation.py` gains lines 3.
- [ ] **Step 4: Verify (M5)** as in Task H.
- [ ] **Step 5: Commit** `refactor(chat): preparation phases of create_chat_completion become core use cases (TASK-13950.26 PR I)`.

### Task J: Execution use cases; the handler drops under 300 lines (PR J, C6; M2, M3; D2)

**Files:** `core/Chat/completion_execution.py` (append), `endpoints/chat.py` (spans E1-E5 go; `NAMES` grows), `function_size_baseline.json` (entry deleted, D10), and the pins file.

**Interfaces:**
- `NAMES` adds:
  - `QUEUED_EXECUTION`, `PROVIDER_STREAM_PRIME_MAX_ELAPSED_SECONDS`, `execute_streaming_call`;
  - `_await_provider_stream_operation`, `_provider_stream_monotonic`, `_provider_stream_prime_remaining`, `_prime_provider_stream_response`, `_close_provider_stream_response`, `_sanitize_provider_stream_call`;
  - `_attach_credential_runtime_cleanup`, `_build_streaming_commit_cb`, `_record_persona_telemetry_hooks`, `_persist_persona_chat_reply_if_enabled`;
  - `_provider_credential_error_code`, `_provider_credential_http_exception`;
  - `_ORIGINAL_PERFORM_CHAT_API_CALL`. Per D2, the use-mock check becomes `_chat_service.perform_chat_api_call is deps._ORIGINAL_PERFORM_CHAT_API_CALL`, an `is` operand the unmoderated guard ignores.
- `async def execute_chat_completion(state, deps, *, llm_surface: str) -> Response`:
  1. calls `_select_chat_provider_and_queue(state, deps)` (E1);
  2. calls `_build_chat_llm_call(state, deps, llm_surface)` (E2);
  3. calls `_build_chat_stream_hooks(state, deps)` (E3);
  4. `if state.request_data.stream: return await _run_chat_stream_branch(state, deps, llm_surface)`;
  5. otherwise `return await _run_chat_non_stream_branch(state, deps, llm_surface)` (E5).
- `_run_chat_stream_branch` awaits `_prepare_chat_stream_branch(state, deps)` (E4a) and `_prime_chat_stream_with_failover(state, deps, llm_surface)` (E4b). The tail E4c is its own body, ending `return stream_response`.
- Every function that builds a gateway call takes `llm_surface: str` as a parameter, so the guard counts it as surfaced.
- The handler calls `return await _completion_execution.execute_chat_completion(state, _CHAT_COMPLETION_DEPS, llm_surface="chat.completions")`. That is the only `"chat.completions"` literal left (R10 unchanged).

- [ ] **Step 1: Write the characterization test** `test_mock_provider_detection_compares_the_endpoint_capture` (ladder file; D2). It passes at the base. Use a fixture, or at most 3 `monkeypatch` calls including `setenv` (mock-density rule). In TEST_MODE, with a mock-friendly key and `openai`:
  - unpatched, the reply is the test-mode mock reply;
  - with `chat_service.perform_chat_api_call` patched to a stub that returns a marker completion, the stub runs once and the marker is returned.
- [ ] **Step 2: Move** the spans; extend `NAMES`. Delete `tldw_Server_API.app.api.v1.endpoints.chat:create_chat_completion` from `function_size_baseline.json`, since it is stale under 300.
- [ ] **Step 3: Prove it.** Appendix A, E-rows, with `sub` for the `NAMES` entries and `lit: {"chat.completions": "llm_surface"}` on E2, E4b and E5.
- [ ] **Step 4: Re-key (M4):**
  - `env_read`: chat.py reads 17 → 15; `completion_execution.py` gains reads 2, import_time 0;
  - `test_mode_branch`: chat.py 7 → 2; `completion_execution.py` 5 → 10;
  - endpoint getter calls: chat.py 16 → 12 (`--tighten`).
- [ ] **Step 5: Verify (M5).**
  - `FOCUS="$FOCUS_CHAT tldw_Server_API/tests/Chat/unit/test_chat_executors_golden.py"`, plus RF3's five tests by node id; then V2-V3.
  - `test_unmoderated_llm_calls_guard.py` passes with no baseline or `EXEMPT_ID_MODULES` edit.
  - Measure the handler (AST, `end_lineno - lineno + 1`) and record it in the PR body. It must be under 300; the target is about 230.
- [ ] **Step 6: Commit** `refactor(chat): execution phases of create_chat_completion become core use cases (TASK-13950.26 PR J)`.

### Task K: Chat close-out (PR K, C7)

**Files:** the pins file, `endpoints/chat.py` (dead shims), and `tldw_Server_API/app/core/Chat/README.md` (module roles).

- [ ] **Step 1: Write the pin** `test_create_chat_completion_is_a_delegating_shell`.
  - The handler has at most 300 lines and no nested def.
  - It calls these as module attributes: `validate_chat_completion_request`, `resolve_chat_completion_target`, `admit_chat_completion_request`, `finish_chat_completion_admission`, `prepare_chat_completion_call`, `execute_chat_completion` and `chat_completion_error_response`.
  - Seeded self-test: a mini handler with a nested def fails.
- [ ] **Step 2: Delete re-exports** in `chat.py` that `git grep -nw <name> -- tldw_Server_API` shows no importer, caller or string patch target for (roadmap Shims rule). List the kept ones, and their users, in the PR body.
- [ ] **Step 3: README.** One line per new module: `completion_admission`, `completion_preparation`, `completion_execution`, `ChatCompletionCall` with the deps proxy, and `api/v1/utils/chat_http_errors.py`.
- [ ] **Step 4: Verify (M5)** as in Task J. Run the monkeypatch ratchet's `--tighten` if it reports a drop.
- [ ] **Step 5: Commit** `chore(chat): pin the delegating create_chat_completion shell and drop dead shims (TASK-13950.26 PR K)`.

### Task L: Persona characterization and pins (PR L, P0)

**Files:** `tldw_Server_API/tests/Persona/test_persona_ws.py` and the pins file. The new tests rely on the autouse `_mock_persona_auth` (`:130`) and on `_recv_until` (`:95`), so they add no endpoint patch site.

**Interfaces:** `HANDLER_USE_CASE_MODULES["api/v1/endpoints/persona.py"] = ()`, which Tasks M-R extend; `NOT_INJECTED["api/v1/endpoints/persona.py"] = {}`.

- [ ] **Step 1: Write the characterization tests.** Each `expected` literal is the base's frames, recorded once and then frozen.
  - `test_persona_ws_frame_sequence_per_inbound_type[<frame>]`, for `user_message`, `cancel`, an unknown type, `confirm_plan` with no pending plan, and `voice_config` with an invalid payload. Assert:
    - the received list of `(event, reason_code)` equals the literal;
    - every frame passes `_assert_event_meta_fields`;
    - `event_seq` strictly increases per `session_id`.
  - `test_persona_ws_teardown_cancels_owned_tasks_and_closes_the_db`:
    - Setup: patch `core.Persona.live_conversation.complete_persona_turn`, which the handler reads through the module at `:10269`, with a coroutine that awaits an event that is never set. Start a turn, then close the client.
    - Asserts: spies on the core DB class's `close_all_connections` and `close_connection`, the two methods the `finally` (`:11432-11469`) calls in that order, are each called once, in that order; the pending turn task ends cancelled.
- [ ] **Step 2: Write the D9 pin** `test_core_persona_stream_modules_import_no_websocket_or_api`: every `core/Persona/live_stream_*.py` module imports nothing from `fastapi`, `starlette` or `tldw_Server_API.app.api`. It is vacuous until Task M, and its docstring says so.
- [ ] **Step 3: Run** them at the base. Expected: PASS. Seed one wrong frame to see a failure, then restore it.
- [ ] **Step 4: Verify (M5).** `FOCUS="$FOCUS_PERSONA tldw_Server_API/tests/lint/test_chat_executor_structure_pins.py"`, then V2-V3.
- [ ] **Step 5: Commit** `test(persona): characterize stream frame order and teardown; pin persona core imports (TASK-13950.26 PR L)`.

### Task M: Persona helpers move to core (PR M, P1; pure move)

**Files:**
- Create: `tldw_Server_API/app/core/Persona/live_stream_helpers.py`
- Modify: `endpoints/persona.py` (the defs go; re-exports stay), the pins (`HANDLER_USE_CASE_MODULES[persona]` += `live_stream_helpers.py`), `_moved_endpoint_code.py`, `tests/lint/test_private_coercion_ratchet.py` (I2)

**Interfaces:** M3's closed set at `05a349201e` (74 names, about 907 lines, `logger` allowed) moves verbatim and is re-exported from `persona.py`; `core/MCP_unified/tests/test_persona_visuals_module.py:10` keeps importing through the re-exports.
- Constants: `_persona_turn_client_message_id`, `_DEFAULT_PERSONA_ID`, `_PERSONA_RUNTIME_MODES`, `_PERSONA_WS_REQUIRED_NOTICE_LEVELS`, `_PERSONA_WS_ALLOWED_STEP_TYPES`, `_PERSONA_WAKE_BEHAVIORS`, `_PERSONA_WAKE_DEACTIVATION_REASONS`, `_PERSONA_STATE_FIELD_TO_MEMORY_TYPE`, `_PERSONA_STATE_MEMORY_TYPES`, `_PERSONA_STATE_MEMORY_TYPE_TO_FIELD`, `_PERSONA_STATE_FIELD_LABELS`, `_PERSONA_RUNTIME_EXPLORER_SELECTED_KEY`, `_PERSONA_RUNTIME_EXPLORER_DIAGNOSTICS_KEY`, `_PERSONA_SETTING_READ_EXCEPTIONS`.
- Functions: `_bounded_label`, `_redacted_id_for_logs`, `_metric_reason_bucket`, `_runtime_explorer_notice_reason_code`, `_runtime_explorer_notice_message`, `_increment_persona_metric`, `_log_persona_setting_fallback`, `_persona_int_setting`, `_get_persona_memory_top_k`, `_get_persona_state_hint_max_chars`, `_get_persona_state_hint_per_doc_max_chars`, `_get_persona_tts_chunk_size_bytes`, `_get_persona_tts_max_chunks`, `_get_persona_tts_max_total_bytes`, `_get_persona_tts_max_in_flight_chunks`, `_runtime_safe_denial_plan`, `_get_persona_session_scopes`, `_normalize_persona_step_type`, `_default_session_policy_rules`, `_session_policy_rules_from_preferences`, `_normalize_persisted_persona_session_preferences`, `_resolve_step_action_name`, `_get_session_preferences_with_activity_surface`, `_skill_policy_rules_for_step`, `_evaluate_step_policy`, `_build_tool_result`, `_summarize_retention_value`, `_summarize_tool_result_for_retention`, `_max_base64_length_for_decoded_bytes`, `_project_base64_decoded_size`, `_decode_audio_chunk`, `_coerce_bool`, `_normalize_ws_identifier`, `_bounded_client_message_id`, `_persona_live_voice_commit_message`, `_memory_mode_allows_personalization_retrieval`, `_load_persona_scope_metadata_for_session`, `_translate_persona_tool_request`, `_persona_visual_override_payload_from_tool_result`, `_safe_persona_visual_override_state`, `_safe_persona_visual_override_reason`, `_get_persona_state_rows`, `_normalize_persona_state_hint_text`, `_load_persona_state_hints_for_runtime`, `_persona_identity_query_requested`, `_build_persona_state_identity_answer`, `_build_persona_state_hint_lines`, `_join_applied_context_labels`, `_persona_live_forward_delta`, `_clamp_persona_live_float`, `_clamp_persona_live_int`, `_apply_persona_live_trigger_phrases`, `_normalize_persona_wake_phrase`, `_match_persona_wake_phrase`, `_chunk_persona_audio_bytes`, `_send_persona_live_audio_pair`, `_persona_live_session_summary_snapshot`, `_normalize_voice_runtime_config`, `_build_stored_steps_with_policy`, `_send_voice_session_unavailable`.

- [ ] **Step 1: Move**; destinations import what F821 asks for (core modules only).
- [ ] **Step 2: Prove it** (Appendix A, one def item per function).
- [ ] **Step 3: Re-key** exactly these (measured): `charactersragdb_delegated_callers` persona.py 106 → 104 and `core/Persona/live_stream_helpers.py` gains calls 2 (M4). `private_coercion` has no CLI and exact counts, so hand-edit `PRIVATE_COERCER_BASELINE`: delete the `…/api/v1/endpoints/persona.py: 1` line and add `"tldw_Server_API/app/core/Persona/live_stream_helpers.py": 1,  # moved from api/v1/endpoints/persona.py (TASK-13950.26 PR M)` in sorted position; the PR body calls this out, since it contradicts the dict's "only lowered" comment. `env_read` and getter calls do not fire.
- [ ] **Step 4: Verify (M5).** `FOCUS=$FOCUS_PERSONA`; then V2-V3. `NAMES=` every moved name.
- [ ] **Step 5: Commit** `refactor(persona): move the stream helpers into core/Persona (TASK-13950.26 PR M)`.

### Task N: `PersonaLiveStream`, the rewrite, groups A and B; the persona deps proxy (PR N, P2; M1-M3; D9, D11)

**Files:**
- Create: `core/Persona/live_stream_state.py`, `core/Persona/live_stream_events.py`, `Helper_Scripts/rag_split/manifests/c26n_persona_state.py`
- Modify: `endpoints/persona.py` (rewrite; `_PersonaStreamDeps`, `_THIS_MODULE`, `_PERSONA_STREAM_DEPS`), the pins (`HANDLER_USE_CASE_MODULES[persona]` += both modules), `_moved_endpoint_code.py`

**Interfaces (`live_stream_state.py`):**
- `class PersonaSocket(Protocol)`: `state: Any`, `app: Any`, `client: Any`, `async def close(self, code: int = 1000) -> None` (what moved code reads off `ws`).
- `class PersonaLiveStream`, built like `ChatCompletionCall`: `PARAMS = ("ws", "runtime_explorer_provider")`, `LOCALS` (the rewrite set), slots `deps` and `__weakref__`, `from_call_locals`, the `UnboundLocalError` rule. Lifted closures are bound as class attributes (`_emit_notice = _events._emit_notice`), so `st._emit_notice(...)` passes `st` first. This module imports the closure modules; they import it only under `TYPE_CHECKING`.
- Manifest: `{"base", "file": ".../endpoints/persona.py", "func": "persona_stream", "ctx": [["st", "PersonaLiveStream"]], "task": "TASK-13950.26", "prologue": "st = _live_state.PersonaLiveStream.from_call_locals(locals())", "imports": ["from tldw_Server_API.app.core.Persona import live_stream_state as _live_state"], "cells": <Appendix C>, "rewrite": <from shared>}`; `shared` runs with `--hoist` over the 43 closure names (comma-separated), and every free local it reports goes into `rewrite`.
- `_PersonaStreamDeps.NAMES` (M3) starts with `_resolve_authenticated_user_id` and `_PERSONA_LIVE_PROCESSING_NOTICE_DELAY_S`. After the prologue the handler sets `st.deps = _PERSONA_STREAM_DEPS`, a reference to the proxy, never values (D11).
- **Lifts:** group A without `_mark_live_control_stream_connected` (`_is_stream_auth_valid`, `_close_for_auth_revocation`, `_auth_revalidation_watchdog` inside `if auth_revalidate_interval_s > 0:`, `_api_key_scope_allows`) and group B (`_next_ws_event_meta`, `_ensure_current_turn`, `_emit_notice`, `_emit_assistant_delta`, `_emit_tool_plan`, `_emit_tool_call`, `_emit_tool_result`, `_cancel_persona_live_processing_notice`, `_mark_persona_live_processing_progress`, `_schedule_persona_live_processing_notice`). Each becomes `def <name>(st, <original params>)` in `live_stream_events.py`, keeping its nested defs; its def site in the handler becomes `<name> = st.<name>`.
- **Bound-method identity (M14):** `st.<name>` makes a new bound method on each access. Where lifted code registers a callback and later compares (`is`) or removes it (`remove`/`discard`/`remove_done_callback`), read it once into a local and use that both times (the handler's def-site alias is already stable). List the checked sites in the PR body.

- [ ] **Step 0: Record the open PRs** (M1).
- [ ] **Step 1: Write the pin** `test_persona_live_stream_params_match_the_handler_signature`.
- [ ] **Step 2: M1** (cells re-anchored, M4). Commit, alone: `refactor(persona): move persona_stream locals onto PersonaLiveStream (TASK-13950.26 PR N)`.
- [ ] **Step 3: Lift A and B; add the proxy.** Appendix A def items with `prepend: ["st"]` and `sub` mapping each lifted name to `"st.<name>"` and each `NAMES` entry to `"st.deps.<name>"`; Task H's proxy pin now covers persona too. Commit: `refactor(persona): stream auth and event emitters become PersonaLiveStream methods (TASK-13950.26 PR N)`.
- [ ] **Step 4: Verify (M5).** `FOCUS=$FOCUS_PERSONA` plus Task L's tests and the pins; then V2-V3. Bump `…persona:persona_stream` (always needed: DR5 measured 3236 → 3238 against a ceiling of 3,237) to the lines the ratchet reports, with reason `"call-state prologue for the use-case split (TASK-13950.26 PR N); the entry goes in PR R"` (D10), and `--tighten` the rest. Counters: none fire (measured).

### Task O: Records and voice, groups D and C minus the commit (PR O, P3)

**Files:** create `core/Persona/live_stream_voice.py`; modify `live_stream_state.py` (bindings), `endpoints/persona.py` (aliases; `NAMES`), the pins and `_moved_endpoint_code.py`.

**Interfaces:**
- **Lifts:**
  - D: `_record_turn`, `_resolve_persona_live_event_persona_id`, `_upsert_persona_live_session_summary_safe`, `_record_persona_live_voice_event_safe`, `_ensure_persona_live_manual_mode_notice`;
  - C without `_commit_persona_live_turn`: `_emit_persona_live_tts_for_assistant_text`, `_cleanup_persona_live_stt_state`, `_clear_persona_live_commit_state`, `_reset_persona_live_active_turn`, `_clear_persona_live_wake_state`, `_get_active_persona_live_wake_state`, `_get_saved_wake_phrases_for_session`, `_prepare_persona_live_voice`, `_current_persona_live_transcript`;
  - `_mark_live_control_stream_connected`, which calls into C.
- `NAMES` adds: `_PERSONA_LIVE_STT_INITIALIZE_TIMEOUT_SECONDS`, `_create_persona_live_stt_transcriber`, `_create_persona_live_turn_detector`, `_generate_persona_live_tts_audio`, `_prepare_persona_live_tts`, `_load_persona_policy_rules_for_session`, plus any the pin reports.

- [ ] **Step 1: Lift; prove it** (Appendix A, as in Task N; apply the M14 check).
- [ ] **Step 2: Re-key (M4):** `charactersragdb_delegated_callers`: persona.py 104 → 102; `core/Persona/live_stream_voice.py` gains calls 2. Nothing else fires (measured).
- [ ] **Step 3: Verify (M5).** `FOCUS=$FOCUS_PERSONA`, then V2-V3. By node id, also run the C1 tests:
  - `test_persona_live_voice_runtime.py::{test_preparation_publishes_real_runtime_and_stop_revokes, test_stop_during_model_initialization_cannot_publish_readiness, test_socket_control_does_not_wait_for_decode, test_preparation_keeps_own_connection_configuration, test_preparation_failures_are_actionable_and_never_ready, test_preparation_is_singleflight_until_worker_finishes, test_voice_commit_policy_reads_run_off_socket_event_loop}`;
  - `test_persona_live_tts_providers.py::test_non_kokoro_voice_socket_prepares_delivers_or_fails_and_stops`.

  These patch on a live socket, so they fail if the proxy captures.
- [ ] **Step 4: Commit** `refactor(persona): stream records and voice runtime become PersonaLiveStream methods (TASK-13950.26 PR O)`.

### Task P: Tools and plans, group E (PR P, P4)

**Files:** create `core/Persona/live_stream_tools.py`; modify state bindings, `endpoints/persona.py` (aliases; `NAMES`), the pins and `_moved_endpoint_code.py`.

**Interfaces:**
- **Lifts:** `_admit_persona_tool_session`, `_pending_retry_key`, `_load_pending_retry_approvals`, `_store_pending_retry_approval`, `_consume_pending_retry_approval`, `_call_mcp_tool`, `_call_skill`, `_emit_and_persist_tool_step_result`, `_emit_denied_tool_step`, `_execute_persona_tool_step`, `_propose_plan`.
- `NAMES` adds: `handle_skill_tool_call` and `_forward_persona_mcp_request` (read by `_call_mcp_tool`), plus the pin's.
- `_call_mcp_tool` reads `st.runtime_persona_id`, which the message loop writes. That is today's late binding to the loop's last value (Planner note 3), kept as it is.

- [ ] **Step 1: Lift; prove it** (Appendix A, as in Task N; apply the M14 check).
- [ ] **Step 2: Re-key (M4):** endpoint getter calls: persona.py 15 → 14 (`--tighten`). Nothing else fires (measured).
- [ ] **Step 3: Verify (M5)** as in Task N.
- [ ] **Step 4: Commit** `refactor(persona): stream tools and plans become PersonaLiveStream methods (TASK-13950.26 PR P)`.

### Task Q: The turn, group F, moved whole (PR Q, P5; D8a)

**Files:** create `core/Persona/live_stream_turn.py`; modify state bindings, `endpoints/persona.py` (aliases; `NAMES`), `function_size_baseline.json`, the pins and `_moved_endpoint_code.py`.

**Interfaces:**
- **Lifts, whole and verbatim:**
  - `_start_persona_live_turn`, a sync def with `run_owned_turn` nested;
  - `_commit_persona_live_turn`;
  - `_handle_persona_live_turn`, 474 lines. Its nested `_rewrite_runtime_policy_denial_to_safe_plan` keeps its `nonlocal pending_plan`.
- **`function_size` re-key (D8a):**
  - delete `tldw_Server_API.app.api.v1.endpoints.persona:persona_stream._handle_persona_live_turn` (504/4);
  - add `tldw_Server_API.app.core.Persona.live_stream_turn:_handle_persona_live_turn` at its measurement (lines ≤ 504; params 5 with `st`), with reason `"moved from tldw_Server_API.app.api.v1.endpoints.persona:persona_stream._handle_persona_live_turn (TASK-13950.26 PR Q)"`.
- `NAMES` adds: `resolve_persona_exemplar_runtime_context`, `_apply_persona_runtime_explorer_to_plan`, `_get_persona_max_tool_steps`, `_get_persona_runtime_explorer_config`, `_persist_persona_session_preferences`, plus the pin's.

- [ ] **Step 1: Lift; prove it** (Appendix A def items, with `prepend: ["st"]` and `sub` as in Task N; apply the M14 check).
- [ ] **Step 2: Verify (M5)** as in Task N. Counters: none fire (measured).
- [ ] **Step 3: Commit** `refactor(persona): the live turn becomes PersonaLiveStream methods (TASK-13950.26 PR Q)`.

### Task R: The message loop; the handler drops under 300 lines (PR R, P6)

**Files:**
- Create: `core/Persona/live_stream_dispatch.py`
- Modify:
  - `live_stream_state.py` (bindings, `read_persona_stream_limits`);
  - `endpoints/persona.py`;
  - `function_size_baseline.json` (delete `…persona:persona_stream`; D10);
  - the pins and `_moved_endpoint_code.py`;
  - `tldw_Server_API/app/core/Persona/README.md` (one line per `live_stream_*` module).

**Interfaces:**
- **Loop branches.** In `live_stream_dispatch.py`, one `async def _on_<name>(st) -> bool` per loop branch (Appendix C, rows L1-L11): `_on_user_message`, `_on_voice_prepare_or_stop`, `_on_voice_config`, `_on_wake_activation`, `_on_wake_deactivation`, `_on_voice_commit`, `_on_audio_chunk`, `_on_confirm_plan`, `_on_retry_tool_call`, `_on_cancel` and `_on_other_frame`.
  - Each is the branch body verbatim with `continue` → `return False` and `break` → `return True` (Appendix A `loop`), plus a trailing `return False`.
  - Each is bound on `PersonaLiveStream`.
  - Branch reads of loop-prefix names (`msg`, `mtype`, …) are already `st.<name>` after Task N.
- The loop keeps its prefix (`:10479-10526`, which reads `_admit_persona_stream_session_id`, so that name stays out of `NAMES`) and its `if/elif` chain. Each branch body becomes `if await st._on_<name>(): break`.
- **Limits.** `def read_persona_stream_limits(st) -> None` takes base `:8607-8625` (RBAC flags, session scopes, audio and TTS limits, per-session dicts). `NAMES` adds: `_get_persona_rbac_flags`, `_get_persona_allowed_audio_formats`, `_get_persona_audio_chunk_max_bytes`, `_get_persona_audio_chunks_per_minute`, `_get_persona_wake_no_command_timeout_s`, plus the pin's.
- **What stays in the handler.**
  - Its own reads of `_resolve_authenticated_user_id`, `_open_persona_ws_db` and `_get_persona_ws_auth_revalidate_interval_s`.
  - The feature gate, auth and accept, the `WebSocketStream`, the watchdog setup, the loop, and the `except`/`finally` (the shielded teardown stays verbatim).
  - **Lifted closures in the branches (N2).** Each `_on_*` reads them as `st.<name>`. The MOVECHECK `sub` maps each name to `"st.<name>"`, per branch (AST count at `05a349201e`):
    - L1: `_start_persona_live_turn`.
    - L2: `_cancel_persona_live_processing_notice`, `_cleanup_persona_live_stt_state`, `_clear_persona_live_wake_state`, `_emit_notice`, `_mark_live_control_stream_connected`, `_prepare_persona_live_voice`.
    - L3: `_cleanup_persona_live_stt_state`, `_clear_persona_live_wake_state`, `_emit_notice`, `_mark_live_control_stream_connected`, `_upsert_persona_live_session_summary_safe`.
    - L4: `_emit_notice`, `_get_saved_wake_phrases_for_session`.
    - L5: `_clear_persona_live_wake_state`, `_emit_notice`.
    - L6: `_cancel_persona_live_processing_notice`, `_commit_persona_live_turn`, `_current_persona_live_transcript`, `_emit_notice`.
    - L7: `_cleanup_persona_live_stt_state`, `_clear_persona_live_commit_state`, `_commit_persona_live_turn`, `_current_persona_live_transcript`, `_emit_notice`, `_ensure_persona_live_manual_mode_notice`, `_mark_live_control_stream_connected`.
    - L8: `_admit_persona_tool_session`, `_close_for_auth_revocation`, `_emit_assistant_delta`, `_emit_denied_tool_step`, `_emit_notice`, `_emit_persona_live_tts_for_assistant_text`, `_execute_persona_tool_step`, `_is_stream_auth_valid`, `_record_turn`.
    - L9: `_admit_persona_tool_session`, `_close_for_auth_revocation`, `_consume_pending_retry_approval`, `_emit_denied_tool_step`, `_emit_notice`, `_execute_persona_tool_step`, `_is_stream_auth_valid`, `_load_pending_retry_approvals`, `_pending_retry_key`.
    - L10: `_cancel_persona_live_processing_notice`, `_cleanup_persona_live_stt_state`, `_emit_notice`.
    - L11: `_emit_assistant_delta`, `_emit_notice`, `_record_turn`.

    The limits run reads none of them. The loop prefix reads `_emit_notice` and stays in the handler.
  - The M14 check (bound-method identity): the loop registers no callback with an `_on_*` handler or with these names, so no local is needed. Confirm with `git grep` and say so in the PR body.
  - Unread `<name> = st.<name>` aliases are deleted after the move (the prefix keeps `_emit_notice`).

- [ ] **Step 1: Write the pin** `test_persona_stream_is_a_delegating_shell`: at most 300 lines, no nested def, and each `_on_*` reached through `st`. Seeded self-test.
- [ ] **Step 2: Move and prove it** (`move_check.py` span items with `loop: true`, `skip: [0, 1]` and the per-branch `sub` above; one span item for the limits run).
- [ ] **Step 3: Verify (M5).**
  - `FOCUS=$FOCUS_PERSONA`, plus Task O's C1 node ids and `test_persona_live_voice_runtime.py::test_prepare_requires_owned_persisted_session`; then V2-V3.
  - Measure the handler and record it in the PR body.
  - Counters: none fire (measured).
- [ ] **Step 4: Commit** `refactor(persona): the stream message loop dispatches to core handlers; persona_stream under 300 lines (TASK-13950.26 PR R)`.

### Task S: Close-out (PR S, X)

**Files:** `backlog/tasks/task-13950.26 - …md` and the new follow-up task files, all through backlog-py.

- [ ] **Step 1: Measure each AC at this tree,** and write the numbers into the notes:
  - AC1: the three callers of `_auto_select.select_auto_route`, and their spy tests.
  - AC2: AST line counts of `create_chat_completion` and `persona_stream`, and the delegation pins.
  - AC3: `output_policy` and its tests.
  - AC4: the deleted entries (`chat:create_chat_completion`, `persona:persona_stream`), the re-keyed `_handle_persona_live_turn`, and the baseline's entry count before and after.
  - AC5: the pins live in `test_chat_executor_structure_pins.py`, which `TEST_SEAM_GATE_SUITES` (`test_license_first_workflow_contracts.py:1811-1828`) pins to the Enforce step; Task B's glob is covered by `test_path_classifier.py`. Run both contract tests and cite the results.
- [ ] **Step 2: Choose the follow-up ids.** Find the highest task id with `ls backlog/tasks | grep -oE '^task-[0-9]+' | sort -t- -k2 -n | tail -1`, and use the next 7 free ids with `--id`. Run `$PY Helper_Scripts/ci/check_backlog_task_ids.py` if it is present. List the ids in the PR body.
- [ ] **Step 3: Edit the task.**
  ```
  PYTHONPATH=tools/backlog-py/src $PY -m backlog_py task edit TASK-13950.26 -s Done \
    --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 \
    --check-dod 1 --check-dod 2 --check-dod 3 --check-dod 4 --check-dod 5 --check-dod 6 \
    --append-notes "<Step 1 measurements; PRs A-R; the review dispositions>" \
    --final-summary "<what moved where>"
  ```
  DoD #4 (bandit) is done per PR; cite it.
- [ ] **Step 4: File the follow-ups.** Each is a `task create --id <id>` with `--dep TASK-13950.26` and labels `architecture-review,refactor,backend`:
  1. "Character chat settings rules raise typed errors". AC: `_validate_chat_settings_payload` raises no `HTTPException`, and one mapper maps size → 413, input → 400 and shape → 422, with one test per status; `test_chat_settings_merge.py` passes unmodified.
  2. "Extract character_chat_completion use cases". AC: it is under 300 lines and its `function_size` entry is deleted; `tests/Character_Chat_NEW` passes.
  3. "Watchlists output retention, audio defaults and the expired-output 404 rule move to core". AC: retention TTL, the audio default merge and a `purge_if_expired` rule live in `core/Watchlists/output_policy.py` with unit tests; `create_output` shrinks by those lines.
  4. "One None-decision mapping for chat and character auto-routing". AC: both endpoints call one `api/v1/utils` function, and a per-surface test pins 503/400/402.
  5. "Prompt-improvement routing takes one override snapshot and converts a refused router call to 402". This is a behaviour change, so it needs an owner ruling first. AC: an atomicity test like chat's passes for `resolve_chat_route`, and a refused router call gives 402.
  6. "Persona tool calls read the turn's persona id, not the loop's last". AC: with two sessions on one socket, a test shows each tool call's audit `persona_id` is its own session's.
  7. "Retarget endpoint patches and move the injected helpers into core" (D1's cost). AC: `NAMES` of both deps proxies shrinks to the names still patched on the endpoint, and the monkeypatch baseline is `--tighten`ed for each retarget.
- [ ] **Step 5: Offer the owner the D5 gate extension** in the PR body, as a follow-up to approve or decline. The proposal: a path-gated required job running `tests/Persona`, `tests/Watchlists`, `tests/Character_Chat_NEW` and `$FOCUS_CHAT` when the four endpoints or their use-case modules change, with its fast-lane cost stated first (owner rule).
- [ ] **Step 6: Commit** `docs(backlog): close TASK-13950.26 and file its follow-ups (TASK-13950.26 PR S)`, with `git add -A backlog/tasks`.

---

## Appendix A: MOVECHECK

**Running it.** Task A commits the code below verbatim as `Helper_Scripts/checks/move_check.py`, with its self-test `tldw_Server_API/tests/Helper_Scripts/test_move_check.py` (D12). Later tasks write the spec to `$TMPDIR/t26-<L>-spec.json`, run `$PY Helper_Scripts/checks/move_check.py <base ref> $TMPDIR/t26-<L>-spec.json` from the repo root, and `rm -f` the spec. Every item must print `OK`. It is not used on the in-place rewrites (F, N); `rag_split verify` gates those.

Planner pre-check at `05a349201e`: identity items pass; missing imports, a module-level rebinding in the destination, `async def` → `def`, an added parameter and an added decorator are each reported. The committed self-test makes these checks permanent.

**Spec items.**
- **Required keys:**
  - `src`: the path, read at the base ref;
  - `at`: `"qual.name"` for a def, or `[first line, last line]` for a span in one block;
  - `dst`, `fn`: the head path and qualname.
- **Optional keys:**
  - `prepend`: leading parameter names that the destination adds;
  - `sub`: `{name: expression}`, applied to loads and stores;
  - `lit`: `{string: name}`;
  - `skip`: `[head, tail]` statement counts to ignore in `fn`'s body;
  - `loop`: `true` to read `continue`/`break` as `return False`/`return True`;
  - `handlers`: `true` or `n`, comparing the except handlers (or the first `n`) of the try that starts at line `at[0]` with the first try in `fn`.

**What it reports.**
- `SIG`: the def's type, arguments, decorators or return annotation differ.
- `SCOPE`: a `sub` name is rebound in a nested scope.
- `BODY`: the bodies differ.
- `BIND`: a free name in `fn` resolves to a different object than at the base. It must be the same import; or a name defined in `dst` that the head source re-exports from `dst` or no longer binds; or an import the head source shares.

```python
import ast, builtins, json, subprocess, sys
rev, items = sys.argv[1], json.load(open(sys.argv[2]))
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
def parse(path, at_rev):
    text = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout if at_rev else open(path).read()
    return ast.parse(text)
def find(tree, qual):
    node = tree
    for part in qual.split("."):
        node = next(n for n in ast.walk(node) if isinstance(n, (*DEFS, ast.ClassDef)) and n.name == part)
    return node
def span(tree, a, b):
    for n in ast.walk(tree):
        for f in ("body", "orelse", "finalbody"):
            seq = getattr(n, f, None)
            if isinstance(seq, list) and any(getattr(s, "lineno", None) == a for s in seq):
                return [s for s in seq if s.lineno >= a and s.end_lineno <= b]
    sys.exit(f"no block holds a statement starting at line {a}")
def body(fn):
    b = fn.body
    doc = b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str)
    return b[1:] if doc else b
def bound_inside(nodes):
    out = set()
    for top in nodes:
        for n in ast.walk(top):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load): out.add(n.id)
            elif isinstance(n, (*DEFS, ast.Lambda)):
                a = n.args; out |= {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg] if x}
                if not isinstance(n, ast.Lambda): out.add(n.name)
            elif isinstance(n, ast.ClassDef): out.add(n.name)
            elif isinstance(n, ast.ExceptHandler) and n.name: out.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)): out |= {(x.asname or x.name).split(".")[0] for x in n.names}
    return out
def binding(tree, name):
    for top in tree.body:
        for n in ([top] if not isinstance(top, (ast.If, ast.Try)) else ast.walk(top)):
            if isinstance(n, ast.ImportFrom):
                for x in n.names:
                    if (x.asname or x.name) == name: return ("from", n.module, x.name)
            elif isinstance(n, ast.Import):
                for x in n.names:
                    if (x.asname or x.name.split(".")[0]) == name: return ("import", x.name if x.asname else name)
            elif isinstance(n, (*DEFS, ast.ClassDef)) and n.name == name: return ("local",)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                ts = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(y, ast.Name) and y.id == name for t in ts for y in ast.walk(t)): return ("local",)
    return None
class Norm(ast.NodeTransformer):
    def __init__(self, sub, lit, loop): self.sub, self.lit, self.loop, self.depth = sub, lit, loop, 0
    def visit_Name(self, n):
        if n.id not in self.sub: return n
        e = ast.parse(self.sub[n.id], mode="eval").body
        e.ctx = n.ctx
        return e
    def visit_Constant(self, n):
        return ast.Name(self.lit[n.value], ast.Load()) if isinstance(n.value, str) and n.value in self.lit else n
    def visit_AnnAssign(self, n):
        self.generic_visit(n)
        return ast.Assign([n.target], n.value) if n.value is not None and not isinstance(n.target, ast.Name) else n
    def _nest(self, n):
        self.depth += 1; self.generic_visit(n); self.depth -= 1; return n
    visit_For = visit_AsyncFor = visit_While = visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _nest
    def visit_Continue(self, n): return ast.Return(ast.Constant(False)) if self.loop and not self.depth else n
    def visit_Break(self, n): return ast.Return(ast.Constant(True)) if self.loop and not self.depth else n
bad = 0
for it in items:
    errs, sub, lit = [], it.get("sub", {}), it.get("lit", {})
    base, dst_tree = parse(it["src"], True), parse(it["dst"], False)
    head_src = parse(it["src"], False)
    head = find(dst_tree, it["fn"])
    if it.get("handlers"):
        k = None if it["handlers"] is True else it["handlers"]
        old = next(s for s in ast.walk(base) if isinstance(s, ast.Try) and s.lineno == it["at"][0]).handlers[:k]
        new = next(s for s in ast.walk(head) if isinstance(s, ast.Try)).handlers[:k]
    else:
        old_fn = None if isinstance(it["at"], list) else find(base, it["at"])
        old = span(base, *it["at"]) if old_fn is None else body(old_fn)
        h, t = it.get("skip", [0, 0])
        new = body(head)[h: len(body(head)) - t]
        if old_fn is not None:
            pre = it.get("prepend", [])
            got = [a.arg for a in head.args.args[: len(pre)]]
            if got != pre: errs.append(f"SIG prepend {got} != {pre}")
            na = ast.arguments(posonlyargs=head.args.posonlyargs, args=head.args.args[len(pre):], vararg=head.args.vararg, kwonlyargs=head.args.kwonlyargs, kw_defaults=head.args.kw_defaults, kwarg=head.args.kwarg, defaults=head.args.defaults)
            for what, a, b in (("type", type(old_fn).__name__, type(head).__name__), ("args", ast.dump(old_fn.args), ast.dump(na)),
                               ("decorators", [ast.dump(d) for d in old_fn.decorator_list], [ast.dump(d) for d in head.decorator_list]),
                               ("returns", ast.dump(old_fn.returns) if old_fn.returns else None, ast.dump(head.returns) if head.returns else None)):
                if a != b: errs.append(f"SIG {what}")
    clash = set(sub) & bound_inside(old)
    if clash: errs.append(f"SCOPE sub names bound in a nested scope: {sorted(clash)}")
    keep = lambda s, k: Norm(sub if k else {}, lit if k else {}, it.get("loop", False) and k).visit(s)
    if [ast.dump(keep(s, True)) for s in old] != [ast.dump(keep(s, False)) for s in new]: errs.append("BODY differs")
    dotted = it["dst"].removesuffix(".py").replace("/", ".")
    local = bound_inside([head]) | {a.arg for a in [*head.args.args, *head.args.kwonlyargs]} | set(lit.values()) | {"logger"}
    for name in sorted({n.id for s in new for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - local):
        if hasattr(builtins, name): continue
        b_src, b_dst, b_head = binding(base, name), binding(dst_tree, name), binding(head_src, name)
        ok = (b_src == b_dst and (b_src not in (("local",), None) or it["src"] == it["dst"])) \
            or (b_dst == ("local",) and b_head in (("from", dotted, name), None)) \
            or (b_src == ("local",) and b_dst is not None and b_dst[0] == "from" and b_head == b_dst)
        if not ok: errs.append(f"BIND {name}: base {b_src}, dst {b_dst}, head src {b_head}")
    bad += bool(errs)
    print(("OK   " if not errs else "DIFF ") + f'{it["src"]}:{it["at"]} -> {it["dst"]}:{it["fn"]}' + "".join(f"\n     {e}" for e in errs))
sys.exit(1 if bad else 0)
```

## Appendix B: the chat partition (`create_chat_completion`, `05a349201e`)

| Row | Lines | Block | First statement | Destination |
|---|---|---|---|---|
| A1 | 3683-3762 | handler body | `native_history_selection = …` | `completion_admission.validate_chat_completion_request` |
| — | 3764-3777 | handler body | `try:` (`_trusted_credential_runtime_scope`) | stays (P4: `ProviderCredentialRuntime`) |
| — | 3780-3821 | outer try | `if auto_model_requested:` | stays (P5 and its 503/400/402 block, D6) |
| A2 | 3823-3895 | outer try | `request_model_was_explicit = …` | `resolve_chat_completion_target` |
| A3a | 3901-4146 | middle try | `try:` (slash commands) | `_apply_chat_slash_command` |
| A3b | 4149-4182 | middle try | `validation_start = time.time()` | `_revalidate_injected_request` |
| A3c | 4194-4469 | middle try | `try:` (`estimate_tokens_from_json`) | `_admit_chat_rate_limits` (276 lines) |
| — | 4473-4529 | middle try | `try:` (billing) | stays (P10-P11, api layer) |
| A4a | 4531-4592 | middle try | `if chat_macro_intent is not None:` | `_run_chat_macro_if_requested` |
| A4b | 4595-4664 | middle try | `_supervised_engine = None` | `_moderate_chat_input` |
| A4c | 4666-4682 | middle try | `persona_alias_used = …` | `_resolve_chat_persona_alias` |
| B1 | 4689-4824 | innermost try | `_test_mode_flag = _testing.is_test_mode()` | `completion_preparation._resolve_chat_credentials` |
| B2 | 4827-4941 | innermost try | `continuation_runtime: dict[str, Any] = {}` | `_build_chat_history_context` |
| B3 | 4944-5156 | innermost try | `persona_strategy = …` | `_apply_chat_persona_guidance` |
| B4 | 5158-5289 | innermost try | `def _resolve_llamacpp_grammar_record` | `_build_chat_call_params` |
| E1 | 5292-5438 | innermost try | `provider_manager = …` | `completion_execution._select_chat_provider_and_queue` |
| E2 | 5467-5638 | innermost try | `mock_friendly_keys = …` | `_build_chat_llm_call` (literal at 5536, 5622) |
| E3 | 5641-5692 | innermost try | `def _get_moderation_with_guardian` | `_build_chat_stream_hooks` |
| E4a | 5696-5790 | `if request_data.stream:` | `async def _execute_stream_response` | `_prepare_chat_stream_branch` |
| E4b | 5792-5971 | same | `while True:` | `_prime_chat_stream_with_failover` (literal at 5925, 5964) |
| E4c | 5973-6003 | same | `if persona_debug_requested …` | tail of `_run_chat_stream_branch` |
| E5 | 6007-6176 | `else:` | first statement of the else body | `_run_chat_non_stream_branch` (literal at 6075) |
| L | 6182-6488 | innermost try (`:4684`) handlers | `except ProviderCredentialTerminalError` | `chat_http_errors.chat_completion_error_response`; last clause's body (`:6341-6488`) → `_noncritical_chat_error_response` |
| — | 6491-6519 | finallys | | stay (P25 reads `sys.exc_info()`; `sys` is patched) |

## Appendix C: the persona partition (`persona_stream`, `05a349201e`)

- **Cells for Task N's `shared`:**
  - every top-level def in the try body (`:8318-10476`, 42 defs);
  - `_auth_revalidation_watchdog`, inside `if auth_revalidate_interval_s > 0:` (`:8341-8363`), which makes 43 closures;
  - the limits run `:8607-8625`;
  - the loop prefix `:10479-10526`;
  - the branch bodies L1-L11.
- **Groups and their PRs:**

| Group | Closures | Lines | PR |
|---|---|---|---|
| A | `_is_stream_auth_valid`, `_close_for_auth_revocation`, `_auth_revalidation_watchdog`, `_api_key_scope_allows` | 44 | N |
| B | the 10 emitters (Task N) | 181 | N |
| D + C− | D (5), C minus `_commit_persona_live_turn` (9), `_mark_live_control_stream_connected` | ~555 | O |
| E | the 11 tool and plan closures | 665 | P |
| F + commit | `_handle_persona_live_turn`, `_start_persona_live_turn`, `_commit_persona_live_turn` | ~635 | Q |

  The groups are re-cut from the survey's for two reasons: `_mark_live_control_stream_connected` calls into C, and `_commit_persona_live_turn` calls `_start_persona_live_turn`. With this cut, every lifted function calls only already-lifted ones. All 43 closures are covered.
- **Loop branches** (`:10527-11414`): L1 `user_message` 10528; L2 `voice_prepare`/`voice_stop` 10530-10580; L3 `voice_config` 10582-10641; L4 `wake_activation` 10643-10710; L5 `wake_deactivation` 10712-10733; L6 `voice_commit` 10735-10804; L7 `audio_chunk` 10806-11016; L8 `confirm_plan` 11019-11231 (`break` at 11021); L9 `retry_tool_call` 11233-11358 (`break` at 11235); L10 `cancel` 11360-11375; L11 `else` 11377-11414.

## Self-review

- **Spec coverage:** AC1 Tasks A-B (a spy test per surface); AC2 chat E-K, persona M-R; AC3 C; AC4 J and R delete the two handler entries and Q re-keys the turn's (D8a); AC5 the pins (C, D, F, H, K, L, N, R) live in the Enforce-pinned file, B's glob is covered by `test_path_classifier.py`, and S cites both contracts.
- **Type consistency:** `state`/`ChatCompletionCall`, `deps`/`_ChatCompletionDeps.NAMES`, `st`/`PersonaLiveStream`, `st.deps`/`_PersonaStreamDeps.NAMES`, `llm_surface`, and `select_auto_route` with `route_model_fn` and `select_choice` mean the same in every task.
- **Size:** every new function is under 300 lines (A3c 276, E4b 180, B3 213, the ladder about 160, its noncritical helper 148), except `_handle_persona_live_turn`, moved whole (D8a).

## Review dispositions (plan review of v1: `plan-review.md`)

| Finding | Disposition | Tasks changed |
|---|---|---|
| C1 deps captured per connection miss live-socket patches | Accepted; D11 amended. The deps proxy reads `getattr(_THIS_MODULE, name)` at call time, over `NAMES`, and stores nothing. Pinned by `test_endpoint_deps_read_the_module_at_call_time`; the 9 C1 tests run by name. | M3, D, H, N, O, R |
| C2 new core modules fail `test_every_moved_endpoint_file_still_enables_e2e` | Accepted; B adds `E2E_BACKEND_GLOBS`. Exact chat filenames are used, so the claim stays cost-neutral (see Planner note 1). | B, C, D5 |
| I1 the ladder function exceeds 300 lines | Accepted; the last clause becomes `_noncritical_chat_error_response`. | G, App. A/B |
| I2 `_coerce_bool` trips private coercion | Accepted; Task M hand-edits the dict, with a PR-body note. | M, M4 |
| I3 the character offload namespace lacks fields | Accepted. | B |
| I4 D seeded C's module | Accepted; D seeds chat and character, and the later of C and D adds watchlists. | C, D |
| I5 merging dev breaks manifest verify | Accepted; regenerate, never merge; record the open PRs before F and N. | M1, F, N, Project rules |
| I6 #3680 could drop the Enforce step | Accepted; D5 contingency (run the step's list locally, paste the output). | D5, Project rules |
| I7 focused suites miss chat and persona tests | Accepted; `FOCUS_CHAT` and `FOCUS_PERSONA`. | M5, E-R |
| I8 MOVECHECK misses signature and binding | Accepted; `SIG`/`SCOPE`/`BIND` checks and `prepend`, self-tested. | App. A, M2 |
| I9 Q's `turn.` substitution | Accepted; D8a, with Q moved whole. `PersonaTurn`, the cuts and their pin are dropped. | Q, App. A/C |
| I10 undeclared `deps.`/`state.`/`st.` attributes | Accepted; pin `test_use_case_attribute_reads_name_declared_fields`. | D |
| M1 rulings D8a, D10, D11 missing | Accepted. | Global Constraints |
| M2 closure counts off by one | Accepted (42 defs, 43 closures). | N, App. C |
| M3 published closures; use `publish` | Accepted; `publish` key, with the reviewer's 11 defs. The ctx is renamed `state`, because the tool emits `state.`. `completion_save_message` is a data name and goes in `rewrite`. | F, G-J (`state`) |
| M4 Task A anchors | Accepted (2 test files; not AST-identical; no extractor re-export). | A |
| M5 B leftovers | Accepted (drop the unused imports; disclose `_stub_discovery`). | B |
| M6 ruff base findings | Accepted (gate on no new findings). | M5 |
| M7 Task C details | Accepted (receiver-keyed pin, `bool(payload.generate_tts)`, the 404 rule into follow-up 3). | C, S |
| M8 L teardown details | Accepted (two close methods; stub `live_conversation.complete_persona_turn`). | L |
| M9 persona deps in the wrong task | Accepted (`_forward_persona_mcp_request` → P; `_get_persona_rbac_flags` → R; `_admit_persona_stream_session_id` stays in the handler). | O, P, R |
| M10 shared-file conflicts | Accepted (sorted insertion). | Project rules, M4 |
| M11 re-anchoring | Accepted (by first statement, every PR). | M4 |
| M12 Task S ids and status | Accepted (`--id`, `-s Done`, follow-up 7). | S |
| M13 J's test is a characterization test | Accepted (passes at base; ≤ 3 patch calls). | J |
| M14 bound-method identity | Accepted (the check step in N-Q). | N, O, P, Q |
| M15 zsh `unset`; `--hoist` commas | Accepted. | M5, M1, N |
| M16 survey gaps | Noted; covered by I2 and C2. | — |
| DR3 counter predictions | Accepted. Each move was re-measured the reviewer's way; E and M match DR3, and every other task's table comes from the same run. | C, E, G-J, M-R |

**Round 2 (scoped re-review of v2: `plan-rereview.md`).**

| Finding | Disposition | Tasks changed |
|---|---|---|
| N1 F's manifest refused by `apply` (V5) | Accepted: the three names get assignment-only bindings, then go in `rewrite`; `publish` keeps 9 defs. The edit sits in Task E's last commit, not F's (see Planner note 6). Planner dry run: 2906 → 2911 → 2921, `0 differences`. | E, F |
| N2 R's branches read lifted closures bare | Accepted: a per-branch `sub` list (L1-L11). | R |
| N3 replacement flow for stacked descendants | Accepted: retarget, refresh by cherry-pick, close, delete only after MERGED or superseded; no force push. | M1 |
| I5 (partial) | Resolved by N3 and M-b. | M1 |
| M3 (partial) | Resolved by N1. | E, F |
| D12 committed move check | Accepted: `Helper_Scripts/checks/move_check.py` plus `tests/Helper_Scripts/test_move_check.py`, seeding the 6 failing variants, land in Task A; later tasks run it. | A, M2, M5, App. A |
| M-a F/N bumps always needed | Accepted (unconditional; values from the ratchet). | E, F, N |
| M-b BEHIND on a manifest PR | Accepted (regenerate, never `--admin`). | M1 |
| M-c A and B on narrow FOCUS | Accepted (`$FOCUS_CHAT`; its wall time is recorded, being unmeasured). | A, B, M5 |
| M-d D5 wording | Accepted (C adds its own glob line only if it lands first). | D5 |
| M-e R silent on M14 | Accepted (no callback is registered with the `_on_*` handlers; confirm and say so). | R |
| M-f move check on in-place rewrites | Accepted (`rag_split verify` is the only gate for F and N). | M1, D12, App. A |
| I10 gaps (re-review note) | `st.unknown_slot` seed added; `getattr(state, "x")` is noted as unchecked. | D |

## Planner notes for the controller

1. **C2 deviation.** The reviewer proposed `core/Chat/completion_*.py`. With `fnmatch`, that also matches the existing `completion_pipeline.py`, which would put .25's module under the E2E trigger and break "cost-neutral". I listed the three new chat files by name instead. `live_stream_*.py` matches no existing persona file.
2. **The chat ctx is renamed `call` → `state`.** `rag_split`'s `publish` (M3) hardcodes `state.<name>`, and `state` is unused as a bare name in the handler. Persona keeps `st`, because its loop already uses a local `state`.
3. **Latent cross-session coupling** (unchanged from v1; follow-up 6). `_call_mcp_tool` (`persona.py:9428`) reads the loop's last `runtime_persona_id`.
4. **Survey corrections** (unchanged):
   - the movable helper sets are 38 chat and 74 persona names, not 88 and 72;
   - `select_auto_route` returns the existing tuple, and the caller supplies the resolved default provider.
5. **Order:** 19 PRs, unchanged from v1.
6. **N1 placement (resolved differently).** The ruling put the preparatory commit in Task F. But `test_new_manifests_verify_against_the_pr_base` verifies F's manifest against F's merge base. A hand edit to `chat.py` inside F's PR would therefore count as a difference and fail CI. So the edit is Task E's last commit, and F's manifest is built on top of it. It forces a bump with reason in E (2911 > 2908). That is a third temporary raise beyond D10's F and N, also deleted in J.
7. **D12 placement.** The self-test lives in `tests/Helper_Scripts/`, which runs in the full-suite shards. Wiring it into the Enforce step would be a CI edit that D5 does not allow. Each task that uses the check runs it in its V1, and Task S's D5 gate offer can include it.
