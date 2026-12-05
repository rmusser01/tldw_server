# Task79 DNS worker early-wakeup boundary

Existing task: TASK-13260.278.18.83.79, associated before edits. Only `_getaddrinfo_with_timeout`'s join boundary in `Utils/egress.py`, the existing Security egress test module, this plan and the official task may change. Task111 HTTP helper and all other source/record owners stay frozen.

Root's once-consumed Nativefcab Windows3.12 core-utils failure reaches `fetch` → adapter → `_fetch_httpx_response` → `_validate_egress_or_raise`, raising sensitive `EgressPolicyError`. No reason code, DNS event, elapsed or deepest worker fact was exposed. **The exact Windows mechanism remains UNKNOWN.** Source permits an early-join failure: one timed join followed by a live worker returns unresolved DNS while the same DNS budget can remain. HTTP's unchanged monotonic check can then still precede the caller deadline.

ADR check: **No new ADR required.** [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md) and [ADR-030](../ADR/030-configured-local-llm-egress-policy.md) remain unchanged. The candidate must retain fail-closed egress, exact configured authority, DNS/pinning/privacy and absolute caller budgets.

## Stage 1: Associate and inspect
**Goal**: Establish the concrete source boundary and existing fixture expectations.
**Success Criteria**: Existing task associated; baselines retained; no stale origin or `.invalid` exception inferred; existing artificial one-join clock identified as not accounting for a spent join.
**Tests**: Source inspection only; original HTTP/deadline test source untouched.
**Status**: Complete

## Stage 2: Finite actual-body RED
**Goal**: Reproduce premature unresolved DNS using literal fake-clock/worker outcomes.
**Success Criteria**: A first join wakes at0.07 and a second would finish at0.09 under total0.1; unchanged body fails before production changes. Independent literal answers, timing and slot counts; terminal worker, invalid/expired budgets, genuine errors, failed start and saturation retain ownership/privacy.
**Tests**: Fixed exact source-body extraction under fatal app/SDK/thread-worker/socket/loop/native refusal. Fake joins must advance their finite timeline; a constant-clock no-progress model refuses instead of hiding an unbounded loop with fake sleep.
**Status**: Complete

## Stage 3: Same-worker shrinking joins
**Goal**: Wait only the remaining original DNS budget after an early wake.
**Success Criteria**: No new DNS, thread, slot acquisition, floor, full-budget reset, premature release or generic denial remapping. Existing one-join/0.06 assertions remain exact with a truthful terminal fake-clock point. Worker `finally` alone releases a timed-out running worker's slot.
**Tests**: Same finite controls; removing the budget check must fail. No real threads, resolver, socket, event loop, server or application startup.
**Status**: Complete

## Stage 4: Verify and freeze
**Goal**: Provide root a minimal source-bound candidate for independent review.
**Success Criteria**: Original assertions and unrelated definitions/bytes preserved; scoped syntax/Ruff/Black/raw Bandit and canonical task; frozen source/plan/task hashes and actual diff. Original0.1/0.06 and300/thread caps retained.
**Tests**: Pure actual-body cohort only. Whole Security/HTTP modules, actual Windows3.12/3.13 and historical failure attribution remain OPEN.
**Status**: Complete for the bounded local candidate; independent review and hosted qualification remain open

## Verification and handoff

Before the join-boundary change, the guarded actual-body controls returned **2 FAIL / 11 PASS, 0.03s, exit1**. The failures were the early success and shrinking-timeout cases. The final unchanged candidate returned **13 PASS, 0.02s, exit0** after formatting only the approved boundary and added tests. No skips, warnings or deselections occurred in that final selection. These results are finite worker-protocol evidence, not full-module or Windows acceptance. The selection includes the existing artificial one-join test, the six added test functions and their parameters; it imports no application module and starts no DNS thread, resolver, socket or event loop. Original pytest300/thread limits remain. The exact extractor, receipts and outputs are retained privately in `/private/tmp/task79-dns-join.QqojdX`.

An in-memory inverse removing only the new remaining-budget refusal returned **1 FAIL / 2 PASS / 10 DESELECTED, 0.02s, exit1**: a third, nonpositive join was rejected by the finite model. The two passing selected cases are the completed-worker error parameters; they do not represent additional coverage of the failing timeout. A permanently fixed clock with a returning, still-live worker is explicitly rejected as an inadmissible model. No fake sleep or unrelated retry hides nonprogress.

The production body now rejoins the same live worker using only the shrinking original budget. Success at0.09 after an early wake at0.07 remains within0.1. Timeout at0.1 retains the slot until the actual worker closure runs its unchanged `finally`. Genuine resolver errors, saturation, start failure, invalid budgets and expiration preserve their existing closed results and privacy fields. No worker or DNS request is added. The original artificial control still asserts one join of0.06 and the same privacy verdict; its clock now reaches100.11 after a spent join instead of claiming100.05 while still alive.

Whole-byte inverses reconstruct both baselines exactly: replace only the production join region; remove the added helper/tests and `SimpleNamespace` import and restore the old artificial clock literal. All76 original assertion ASTs remain exact; current total103. Production worker closure, slot ownership, resolver arguments, error bodies and privacy fields are exact outside the join boundary. No suppression was added. Task111 remains separately frozen at production SHA256 `83c206311bdfb2a456fcbe60a762c3f531e4371c4ae8a98011dc0a2069b76bba`.

Python3.12 syntax compilation without execution passes for baseline/current sources. Configured Ruff passes for both snapshots. Black120 passes for the approved join boundary and added test region; inherited whole-file formatting is not claimed clean. Raw Bandit baseline/current naturally return1: **76 LOW B101 + 1 MEDIUM B104** becomes **103 LOW B101 + the same 1 MEDIUM B104**. The existing B104 is the unchanged `0.0.0.0` rejection-test constant. Production findings remain0, HIGH0, scan errors0 and skipped tests0. The27 additions are test assertions; no new MEDIUM/HIGH or suppression exists. Scoped quality analysis reports empty baseline/current findings. Root separately reported the combined5725-file quality scan PASS with no baseline change; that is not an author-run full test result.

Final production SHA256: `947c55868c4892320326ac625e1356b0ed5f61dda985aafef3812b36aff6191b` (36398 bytes). Final test SHA256: `eb35632d5193a866d67aeac64f455264f34f80694e5b42137a967a7d5c27c9e6` (36677 bytes). Full Security/HTTP modules, real worker timing and fresh hosted Windows qualification remain open. The original Windows failure mechanism remains UNKNOWN. No production HTTP source, sync deadline test, CI policy, budgets, security authority, dependency floor or unrelated owned file was edited. Root owns independent review and publication; no Git/index/ref/network/evidence-fetch action was taken.
