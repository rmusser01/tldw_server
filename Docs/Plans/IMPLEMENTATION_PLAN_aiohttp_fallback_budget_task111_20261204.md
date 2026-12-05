# Task111 finite-total aiohttp fallback allocation

Existing task: TASK-13260.278.18.83.111. Root approved this fallback-only follow-up after source diagnosis. Scope: `http_client.py` only `_aiohttp_fallback_timeout`, append-only pure controls in the existing pinned-address test module, this plan and official Task111 notes. Task79 DNS/strict deadline and Task159 raw disconnect are separate; no change to their behavior, tests or records.

Root retained the once-consumed Nativefcab run47438334852 Windows3.13 core-utils job145413515697/runner1000990064 failure. The failed statement is the aiohttp leg at test line505, followed by `_afetch_aiohttp`'s sanitized `NetworkError:TimeoutError`; the preceding HTTPX leg did not fail. Installed aiohttp is3.14.5. No deepest connector/read phase or elapsed fact was exposed. **The exact hosted subphase remains UNKNOWN.** Earlier Task111 TCP observations remain historical; nothing is refetched or requalified.

Source invariant: scalar timeout2 creates `ClientTimeout(total=2, connect=None, sock_connect=None)`. The nonfinal fallback helper preserves total2 but changes both connect fields to default5. A stalled connection can therefore lose to the cumulative total timer before a safe connector timeout is available. aiohttp3.14.5's source wraps connector timeouts in `ConnectionTimeoutError`, while its cumulative timer can raise bare `TimeoutError`. Catching generic timeouts could repeat a POST after bytes were sent and is prohibited.

Proposed minimum: retain the same total and last-target object; on nonfinal addresses cap only positive finite-total connect allocation to a share strictly inside the caller's total, never above the existing connect cap. Default300/no-total and already-smaller caller connect budgets retain their behavior. No egress, DNS/TLS pinning, vetted-address order, Host/SNI, response/read/body, retry or socket policy changes.

ADR check: **ADR required: no new decision.** This corrects private pre-send timeout allocation under existing vetted-address fallback, one-send and caller-budget contracts. [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md), [ADR-030](../ADR/030-configured-local-llm-egress-policy.md) and [ADR-051](../ADR/051-retry-backoff-schedules.md) remain governing and unchanged. No public security/platform policy changes. Root retains independent actual/index review and all hosted qualification.

## Stage 1: Associate and preflight
**Goal**: Bind actual failure and source invariant without attributing an unobserved Windows phase.
**Success Criteria**: Existing task updated before edits; private baselines captured; installed real aiohttp/httpx imports admitted only after source inspection and fatal app/SDK/socket/child/native guard.
**Tests**: Source-only preflight; no client/session, event loop, resolver, socket, server or application startup.
**Status**: Complete

## Stage 2: Actual helper/transport RED
**Goal**: Expose the finite-total allocation and safe exception-order boundary.
**Success Criteria**: Fixed exact AST production definitions run with real installed timeout/error classes and immediate fake-session coroutines; baseline finite2/connect5 fails before production changes. Fake phase ordering is a protocol control, not Windows or live-timer proof.
**Tests**: Finite2 allocation, one IPv4 body after pre-send IPv6 timeout, unchanged300/default/last target, smaller caller limits, and refusal to fall back after post-send total/read timeouts. Exact vetted order/Host/SNI and no DNS/network dispatch.
**Status**: Complete

## Stage 3: Minimal nonfinal allocation
**Goal**: Make safe connector timeout reachable inside the unchanged finite total.
**Success Criteria**: Only the approved helper changes. Original functions/assertions and real loopback case stay exact. No broad timeout catch, added retries, skipped cases or budget growth.
**Tests**: Same guarded immediate-coroutine controls; failure/setup refusal stops implementation rather than relaxing the guard.
**Status**: Complete

## Stage 4: Verify and freeze
**Goal**: Supply root a bounded candidate with reproducible pure evidence.
**Success Criteria**: Source/assertion inverses, syntax/Ruff/Black and raw baseline/current Bandit; canonical task/plan and source hashes frozen before independent review. No SDK/app/DB/model/browser/network/Git mutation or old evidence replay.
**Tests**: Permitted pure scope only. Original real-socket module/Windows3.12/3.13 and whole-owner/native/runtime qualification remain OPEN until new-head hosted execution.
**Status**: In Progress

### Candidate evidence and limits

- Dependency-only source preflight and fatal-boundary execution admitted actual installed aiohttp3.14.5/httpx0.28.1. No `ClientSession`, socket, resolver, event loop, application or SDK was started. Source inspection includes aiohttp's cumulative `TimeoutHandle`, connector-specific timeout conversion and actual public timeout/error classes. Library import includes its normal TLS-context initialization; this is not a TLS handshake or native-platform proof.
- Before production edits, the exact actual helper/transport definitions plus ten source-extracted controls give **3 FAIL / 7 PASS / 0.03s / natural exit1**. Scalar/class total2 allocation assertions fail against connect5; the actual transport body then propagates the fake session's modeled cumulative timeout instead of reaching IPv4. Default300, already-smaller explicit fields and post-send refusal controls already pass. This is a source/protocol RED, not reproduction of the unobserved Windows subphase.
- The helper now caps nonfinal connect/sock-connect by `min(DEFAULT_CONNECT_TIMEOUT, positive_total / 2)` as well as each existing caller connect limit. It does not change total/read fields or the last-target path. Absent/nonpositive totals retain prior allocation; smaller explicit connect limits are not increased. No exception catch or retry policy changes.
- The first same-ten GREEN is **10 PASS / 0.01s / natural exit0**. A later meaningful HTTP/HTTPS identity extension adds two cases: final **12 PASS / 0.01s / natural exit0**, no skips, deselections or warnings. These overlapping checkpoints are not additive. All final source definitions are AST-equal to those extracted into the private test module.
- Real `_aiohttp_request_io`/`_afirst_connected` bodies run against the fixed fake session. The IPv6 attempt raises the actual public pre-send connector-timeout class only when its allocated timer precedes the total; the IPv4 request records exactly one modeled POST body. Both attempts retain `localhost:8080` Host and the expected HTTP `None`/HTTPS `localhost` server name. Inputs are the same fixed vetted addresses in order; the guard forbids any DNS/socket/network dispatch. This does not exercise live DNS, TCP, TLS, certificate pinning or peer identity.
- An in-memory negative adds generic `TimeoutError` to the existing fallback tuple without editing production source. Both post-send total/read controls fail (**2 FAIL / 8 DESELECTED / 0.03s / exit1**, before the two HTTPS cases were added): they detect retrying after a modeled POST send. The real tuple and all production catches remain unchanged.
- Local profile: APPENV3.12.13 with `-S`; fatal import guard precedes real dependency and pytest imports and refuses app/SDK/provider/model/DB/instrumentation/ctypes. Fatal audit guard refuses child process, socket and native-library starts. Fixed AST extraction includes only the approved helper/transport definitions, existing fake session, new controls and two framework-neutral error classes plus their existing supporting exception classes; no whole application/test module is imported. Coroutines must finish on their first `.send(None)` or fail and close. `--noconftest`, disabled plugin autoload/cache, private basetemps and original300/thread apply. The fixed AST `compile`/`exec` harness remains private; no committed execution framework or security suppression is added.
- Baseline/current syntax and configured Ruff pass. Black120 passes on the changed helper and all appended controls; the whole test file retains exactly the inherited parameter-decorator formatting hunk in both baseline/current. No whole-file formatting rewrite or whole-file-clean claim. Raw scoped Bandit is **25 LOW B101 → 36 LOW B101**, natural exit1 both times, zero medium/high findings or scan errors; all11 additions are test assertions, with no suppression. Production scan findings remain zero.
- Production whole-byte inverse replaces only `_aiohttp_fallback_timeout` and restores baseline SHA256 `dfe9fb652443d70ae0703ecba886be22f36480983d5a62b3a3086f83c683a2a3`. Removing only appended controls restores the test baseline `3a7aba58513154f64272149529f04fd8e4653edc93cbc6242ff9825a7f5697c9`. All29 original test/helper/class definitions, decorators/assertions, real loopback fixture and original real-socket case are exact. All other production bytes, including Task79 DNS/deadline, egress, pinning, retries, Host/SNI and error handling, are exact.

Private evidence, raw reports, actual source diff and frozen manifest are under `/private/tmp/task111-aiohttp-budget.yDKfy8/`. Stage4 remains open for root independent actual/index review and normal publication. The original full module and actual Windows3.12/3.13 loopback owner are **not executed locally and remain OPEN**. Historical exact Windows subphase remains UNKNOWN. Task79/159 and the existing frozen5ed diagnostic workflow are untouched; no log/artifact refetch, CI retry, network or Git mutation occurred.

### Independent-review correction: subnormal totals

The first frozen candidate (`5535f2e16c2fa756d393e21d7e3fa43c9ab6a7c5d7f5671ce45b13ec685aec13`, source `e9ee0898...`) is retained as reviewed history and is superseded. Independent review found that the smallest positive float, `float.fromhex("0x0.0000000000001p-1022")`, halves to0. Actual aiohttp3.14.5 `ceil_timeout` treats delay<=0 as disabled; this must not replace a positive prior connector limit.

Before correction, two actual-helper controls with independently literal default5 and smaller0.25/0.125 expectations give **2 FAIL / 12 DESELECTED / 0.03s / exit1**. The local default is set lexically and restored; the private extraction now uses a `ModuleType` namespace so patching its globals has the same semantics as patching the real module. No application package is imported.

The helper now applies the half-total share **only when that share remains representably positive**. If it underflows to zero, prior default or smaller positive connect/sock-connect allocation remains; there is no invented floor. The caller's subnormal total is unchanged and no ability to complete a request under that total is claimed. Total2 still allocates positive1 to the nonfinal connector; default300, absent/nonpositive totals, explicit smaller fields and the last target remain unchanged.

The expanded complete permitted cohort is **14 PASS / 0.02s / natural exit0**, no warnings/skips/deselections. The generic-timeout in-memory inverse still fails both post-send controls (**2 FAIL / 12 DESELECTED / 0.03s / exit1**). Current Ruff/syntax/changed-definition Black120 pass. Raw unsuppressed Bandit is baseline25 to current**38 LOW B101**, zero medium/high findings or scan errors, production0; the two additional findings are the subnormal test's assertions. Original assertions/suppressions and full baseline inverses remain exact.

Current source SHA256 is `83c206311bdfb2a456fcbe60a762c3f531e4371c4ae8a98011dc0a2069b76bba`; tests `40e2a1d574f3f1d10ded00c9321a8bf0202b08abd78ec11541711386208ed926`. The successor manifest/diff in the private evidence directory bind this correction; earlier12-case/current36-assert claims above describe the original freeze. Task79 is paused at tracking-only association, with no DNS implementation or proof run. All hosted/native/cause and independent review gates remain open.
