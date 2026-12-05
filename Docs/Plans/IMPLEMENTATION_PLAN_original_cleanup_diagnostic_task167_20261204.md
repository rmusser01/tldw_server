# Original cleanup diagnostic implementation plan

**Task:** TASK-13260.278.18.83.167.
**Goal:** Observe the canonical containment comparison behind the retained Windows overlapping-cleaner failure without changing its behavior or verdict.
**Architecture:** Add test-local delegating spies after both originals are stored. Capture the real normalizer arguments/results in a context-local buffer, then render at most two closed enum/boolean records only in the existing warnings assertion failure. No additional filesystem calls or application hooks.
**Tech stack:** Existing Python/pytest test file; stdlib pathlib, contextvars and typing; approved temporary stdlib AST verification harness.
**Spec:** Root-approved diagnostic envelope in the current Native investigation; original run47175053907/job144555960635 at5ed9317ce0a8b82dd20a65cf2ecff777718ca963, Native source8d514d31507b574dd660caec65c5a59bac4dc219.
**ADR check:** ADR required: no. This observes the current security boundary without changing filesystem authority, persistence rules, public APIs or workflow policy. ADR-002/059 task tracking and ADR-006 touched-scope security validation continue to govern.

## Scope and constraints

- Own only `tldw_Server_API/tests/MediaIngestion_NEW/unit/test_original_file_replacement.py`, canonical Task167 and this plan. Historical Tasks77/13233.1 remain Done.
- Preserve original storage calls, synchronization, timeouts, cleanup, warnings verdict and every existing assertion; only the failed warnings assertion gains a diagnostic message.
- Delegate each original validator/normalizer call once, return the exact result object and rethrow the exact exception. Context-local capture must not mix unrelated thread calls.
- Emit at most two records of closed enum/boolean values; never emit raw paths, names, representations, hashes or exception text. Render after the cleanup gather, only on assertion failure. No extra resolve/stat/exists calls.
- No production, CI, admission, policy or budget edits. No application/native/SDK/model runtimes, services, listeners, browser, PostgreSQL, Docker, installs, signals, shared model-cache reads, network, logs/artifacts, Git/index/ref changes or further delegation.
- Activate APPENV before Python/backlog-py. Use the approved static environment only for Ruff/Black/Bandit. Do not collect/import the original module or shared conftest locally.
- Root approved a temporary stdlib AST harness selecting explicitly named pure helpers/spies/controls with only pytest decorators removed and a fixed stdlib namespace. It is not committed and cannot prove the Windows filesystem cause.

## Stage 1: Bind evidence and failing observer contracts
**Goal:** Associate the diagnostic with a canonical task and write meaningful pure controls before implementation.
**Success Criteria:** Official duplicate/ID checks complete; path pairs and forwarding controls fail because the observer is absent; no local application imports.
**Tests:** Explicit ordinary/extended drive and UNC pairs, contained/sibling paths, bounded content-free output, exact once return/exception forwarding.
**Status:** Complete

Official activated backlog-py searches found the two completed historical tasks and no Task167; explicit child-ID creation used no remote reservation/network path. Initial isolated observer RED was0PASS/11FAIL because the helpers were absent (NameError), not a reproduction of the Windows cause. A later meaningful namespace control exposed Win32 device spelling being mislabeled UNC:11PASS/1FAIL. The diagnostic classifier alone now labels that namespace `other`.

## Stage 2: Add the delegating observer
**Goal:** Capture actual validation inputs/outputs without changing their effects.
**Success Criteria:** Pure controls pass; observer returns identical objects, preserves exceptions and performs no filesystem calls; original concurrent-cleaner test gains only scoped spy installation and a lazy failure message.
**Tests:** Approved isolated harness runs the real helper/control definitions; inverse mutations demonstrate forwarding, privacy, bounds and containment checks can fail.
**Status:** Complete

Final isolated controls:12PASS/0FAIL. Seven literal PureWindowsPath cases cover ordinary/extended drive and UNC containment, drive/UNC siblings and Win32 device spelling. Other controls cover bounded content-free output, exact argument/call/result identity, validator/normalizer exception identity, and unrelated-context/reset isolation. Ten RAM-only inverse variants are rejected: namespace6/12, escape3/12, privacy1/12, validator identity1/12, normalizer identity1/12, validator argument2/12, normalizer retry2/12, exception identity2/12, context reset1/12, record bound1/12. These are observer contracts, not additional native cases.

The owned validator runs synchronously in the existing event-loop thread and has no await. ContextVar capture belongs to that validation context; unrelated worker contexts still call the original normalizer once and contribute no samples. The finally block resets capture on both success and failure. The existing aiofiles removal worker can still race validation. The observer adds Python calls/list appends and retains immutable Path objects in RAM, so some scheduling perturbation is unavoidable; it adds no waits, locks, threads, filesystem calls, security fallback or deletion behavior.

## Stage 3: Verify and hand off the candidate
**Goal:** Deliver an exact reviewable diagnostic candidate for root-owned hosted qualification.
**Success Criteria:** Scoped syntax/lint/format/Bandit and canonical task checks recorded; original-function inverse and unrelated-file preservation verified; source hashes frozen; actual Windows cause/native qualification remain open.
**Tests:** Scoped static tools, AST inverse against8d, original production-source hashes against5ed/8d, task normalize check and exact SHA256s.
**Status:** In Progress

Whole-module AST inverse against8d is exact after removing only the three diagnostic helpers, five new pure control functions, their stdlib import additions, four probe setup statements and one assertion message. Thus all original tests, storage calls, synchronization, timeouts, cleanup and verdicts are preserved. Full source compiles without execution; helper AST has no imports or additional filesystem methods. Existing storage/persistence and the original test are byte-identical between5ed/8d; current production storage/persistence remain unchanged against8d.

Ruff reports no diagnostics. Black with the repository config leaves both baseline and candidate unchanged. An initial Black check on the temporary baseline without the repository config reported formatting differences; rerunning with explicit pyproject.toml established the correct comparison. Scoped Bandit reports0 errors and only LOW/HIGH-confidence B101 assertions: baseline53/candidate75 (+22 test assertions), with no new issue type or MEDIUM/HIGH repository finding. The uncommitted trusted AST harness reports13 LOW B101 and1 MEDIUM/HIGH-confidence B102 for its explicitly approved exec; no suppression was added. JSON reports are under /private/tmp/bandit_task167_observer_{baseline,candidate}.json and /private/tmp/bandit_task167_temporary_ast_harness.json.

Frozen test SHA256 `f305070fe6c40c3f3f7f423b9d8673efc6c467b65a03f20e907c88027e2f5ac8`; unchanged baseline SHA256 `806dfcb3142244ea3737e2f0ff92005b6a8401998ee35b212aa2aae15706d900`. Root-owned independent review, publication and genuine hosted original/preceding-context qualification remain open. No local original-module collection or native cause claim.

No production fix is planned until a genuine hosted failure reveals the canonical mismatch. Local observer checks are distinct from the original Windows failure.
