# Raw-disconnect task census lifetime implementation plan

**Task:** TASK-13260.278.18.83.159.
**Goal:** Check product retirement before fixture cleanup and all new tasks after the owned listener retires.
**Architecture:** Move only the original task baseline and unfiltered census around the existing upstream context. Keep request awaiting, cancellation, socket/runtime checks and fixture teardown unchanged. Exercise the actual selected lifetime AST through immediate fake awaitables, with the existing exact stdlib IOCP accept-rearming proof; start no event loop or listener.
**Tech stack:** Python 3.12, pytest, standard-library AST and immediate controlled awaitables.
**ADR check:** ADR required: no. This is a test-only observation-boundary correction, not a new ownership, transport, security or admission rule. Existing ADR-025/026/030 provider/egress boundaries and ADR-059/084 task tracking remain unchanged; proposed ADR-088 is context, not an accepted new rule.

## Constraints

- Original source SHA256: `9a5859118e6ccbeef5c5baee8bca6403b47d08b082eacd659bd89b30654b5e4a`.
- Own only the existing transport test, a dedicated pure control module, this plan and canonical Task159 through backlog-py.
- The final dedicated path is `tldw_Server_API/tests/unit/test_llamacpp_disconnect_task_census.py`, assigned by the existing core-utils-tooling directory rows; no workflow/matrix/baseline edit is part of this unit.
- Preserve response499, no stored items, exact payload count, closed runtime and real socket checks before fixture-owned cancellation. Preserve primary request await/finally behavior.
- Preserve original2s/0.15s/300-thread budgets, other test bodies and upstream teardown. No exemptions by task name/class, sleeps, priming, retries, broad cancellations, production or admission edits.
- No local transport/application tests, event loops, listeners, network, browser/model/SDK starts, services, dependency installs or consumed evidence reads. Root owns Git and hosted qualification.

## Stage 1: Bind source and historical facts
**Goal:** Identify the lifetime mismatch without rerunning native tests.
**Success Criteria:** Original SHA matches; Task111953 records bind received/closed/payload1/handler1/handlerdone1/EOF/closing facts before fixture cleanup on both Windows versions; exact stdlib fake rearm proof identified.
**Tests:** Read current source and Task111; inspect existing pure stdlib proof.
**Status:** Complete

## Stage 2: Pure regression then minimal relocation
**Goal:** Demonstrate the original in-context census fails, then correct only observation placement.
**Success Criteria:** Actual selected lifetime AST fails with a pending listener; passes only after listener retirement. Pending product tasks, incomplete request and body/cleanup failures remain visible; baseline precedes initial listener task creation. All original assertions and non-target bodies remain exact.
**Tests:** Dedicated immediate fake-boundary controls and the existing real stdlib accept-rearming fake proof. No application imports or actual loop/socket creation.
**Status:** Complete

Original source plus the new controls produced3FAIL/6PASS/5warnings/1.22s/natural exit1: both disconnect branches failed the premature census; a retained initial listener task was falsely omitted by the old baseline. The unchanged arbitrary product leak, unfinished request and body/cleanup error controls passed. Minimal relocation then produced10PASS/5warnings/1.49s/natural exit0, including the existing exact stdlib IOCP fake proof. Final formatting-only controls rebind is recorded in the canonical task. These are pure mechanism controls, not native transport cases.

## Stage 3: Preservation, static/security and actual review
**Goal:** Freeze a reviewable minimal change.
**Success Criteria:** Exact source inverse; baseline/current Ruff/Black/Bandit and raw findings recorded; source/controls hashes frozen; independent root actual review obtained.
**Tests:** APPENV syntax/AST preservation, static-primary Ruff/Black/Bandit, full dedicated pure module plus one exact stdlib proof.
**Status:** Complete

Transport source19561B/SHA256 `adfc82bba46620f3f8481d7bc93ccbf7eb7305b5860fb762b0ef8fe68b0cdb2d`; final pure controls8160B/SHA256 `d878615141db30e3c3bfe5cc039cc658cfca60eb9cb00e94ca000370eea626b0`. Reversing exactly the two statement moves restores the original source byte-for-byte. All16 original assertion ASTs and every other function/fixture remain exact. An initial verification compared AST breadth-first assertion order, which relocation changes; the corrected assertion multiset and exact BYTE inverse both pass. No test implementation was changed for that verification-script correction.

APPENV3.12 syntax passes. Transport Ruff0 baseline/current; Black inherited exit1 in both with identical diagnostic fingerprint, no broad formatting; Bandit0 baseline/current, errors0, existing17 skipped checks unchanged. New controls Ruff0/Black0; raw Bandit exit1 with19LOW B101 assertions and1MEDIUM B102 at the fixed checked-in AST execution site, errors0/HIGH0/nosec0. Root independent ACTUAL SOURCE/SECURITY review CLEAR on both exact source hashes: entire self-contained pure module, minimal relocation, all16 original assertions and exact byte inverse read and confirmed. The fixed checked-in reviewed lifetime AST uses fixed fake globals, excludes original imports/setup and takes no user/env code or application/native calls. B102 line176 is reviewed test-only trusted execution/false positive, retained unsuppressed; no Bandit-green claim. Final formatted same10 pure cases passed with5warnings/2.19s/natural exit0; no application/native run.

Real Windows scheduler retirement remains unverified: fake IOCP callbacks complete immediately. No sleeps/priming/budget changes were added to manufacture scheduler progress; the strict after-context census must be qualified on Windows separately.

Root requested the routine CI admission correction before staging: move the new controls from Helper_Scripts/ci into the existing assigned tests/unit directory and adjust only the fixed repository-root lookup from parents[2] to parents[3]. Exact whole BYTE/AST inverse restores the reviewed8160B/bd9b7a4033be8117b344bcbe732cdf85c3c360566bfef73ec0db22b8d629dc7b helper; no test body or restriction changed. The old helper path is absent and the transport source hash remains unchanged. Final relocated nine pure cases passed once with5warnings/0.33s/natural exit0 using --confcutdir=tldw_Server_API/tests/unit and disabled plugin autoload, preventing parent application conftest imports. The earlier separate Task111 stdlib proof remains evidence, not a runtime import or dependency. No transport/application case or stdlib proof replay for relocation.

All six canonical core-utils-tooling matrix rows cover the exact relocated path through the existing tests/unit directory. No workflow, shard path, ignore or baseline entry changed. Moved-file Ruff0/Black0; raw Bandit unchanged19LOW B101 plus1reviewedMEDIUM B102/errors0/nosec0/actual exit1. Full existing check_shard_coverage command ran honestly: exit1,923 patterns/5725 test files/4 ignored/35 baseline/3 new uncovered OTHER paths (Claims/property/test_claim_property_media_lifetime.py, Claims/test_chroma_existing_uri.py, RAG_NEW/unit/test_security_audit_identity.py). Root was notified; these are not covered by a Task159 whole-guard-green claim and no unowned admission edit was made.

## Final external-oracle quality correction

The whole-repository quality guard genuinely rejected three assertions inside the fake Boundary. The final control revision records the selected real envelope's actual create_task argument, wait_for timeouts and gather options, then checks them in real test bodies. Exact request identity, every original2s wait and return_exceptions is True remain required. Four deliberate argument mutations, including integer1 for the boolean flag, must fail those external oracles. No quality detector, baseline or suppression changed.

New-oracle RED:3FAIL/6PASS/.08s/natural1. Final revised module:13PASS/3warnings/.12s/natural0, including the nine existing pure cases. Source10167B/SHA625e6f4ef2457342f2084910b6e5d8f498631bd28b2045b7ab839e7d8306a913; original transport remains adfc82. Ruff/Black/compile pass; raw Bandit20LOW B101 plus the same reviewed1MEDIUM B102 at179, no errors or suppressions. Fresh independent actual source/security review CLEAR. Full quality scan5725files/991historical flagged/zero new exits0, committed baseline110ba359d5b0462418d509a0cda7592dfee8b00dd9def3dff38f29a2b4e3a5b3 unchanged; task-ID guard0. Earlier9/10cases overlap the final13 and are not extra native cases. Final index/hooks/publication and real Windows scheduler qualification remain open.

## Stage 4: Normal publication and separate native acceptance
**Goal:** Root publishes the reviewed source and obtains genuine Windows qualification.
**Success Criteria:** Actual normal publication and Windows evidence recorded. IPv6 timeout and312 cold-deadline mechanisms remain separate UNKNOWN until separately established.
**Tests:** Root-owned hosted qualification; no native success inferred from pure controls.
**Status:** In Progress

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.

## Queued-callback follow-up — 2026-12-04

Root bound Native `fcab5ada443c03e904d366677ff4676461fe6624`, run47438334852/attempt1. Windows312 job145413515371/runner1000990079 reports5FAIL/3515PASS/83SKIP; Windows313 job145413515697/runner1000990064 reports3FAIL/3517PASS/83SKIP. Both disconnect branches on both versions reach the unchanged after-context census with a pending `IocpProactor.accept_coro` waiting on a cancelled overlapped Future. No retained product-task leak is established. Root consumed each log once; this follow-up never fetches logs or artifacts.

The earlier relocation remains necessary. Its pure IOCP proof completes callbacks immediately, however, so it does not model the scheduled accept-coroutine wakeup. Installed CPython3.12.13 source shows that `_stop_serving` cancels the accept Future, while `accept_coro` closes its owned connection when that queued wakeup runs. `Server.wait_closed()` may already be complete, and an empty handler gather need not suspend the fixture. The strict census can therefore run before the cancellation callback completes.

Approved sequence within the same transport/control/plan/task scope:

1. Add a finite fake callback queue to the existing assigned pure module. Execute only the installed stdlib accept/stop methods and the actual upstream teardown plus unchanged final census AST under fixed fake globals. Require genuine RED for a queued accept coroutine, both already waiting and not yet started. No actual loop, listener, socket, app, SDK, provider or native execution.
2. Only after that RED, wrap the same once-only `server.wait_closed()` awaitable in one fixture-owned `asyncio.create_task` and await it. This supplies a FIFO scheduling boundary after listener cancellation. Do not inspect, await or cancel arbitrary global tasks; retain the exact unfiltered final census.
3. Run the full existing13 pure controls plus new queued-callback/error controls. Preserve arbitrary product and initial-listener leaks, incomplete primary requests, exact error/cancellation identity, once-only owned cleanup arguments and original pre-cleanup status/runtime/socket/payload verdicts.
4. Compare scoped syntax/Ruff/Black/Bandit and exact inverse against the captured `adfc82` source. Freeze the actual four-file candidate for independent root source/index review. All Windows scheduler/native acceptance remains open until root's separate hosted qualification.

Keep all original2s/0.15s/300-thread limits, no sleeps/priming/retries/filtering or production change. The Windows312 deadline arrow is `closed.wait()` line148 after the adapter failure, rather than the outer adapter wait; its mechanism remains UNKNOWN and belongs to Task111. Task67/113/155/127 stay frozen. Baselines and local-only evidence are under `/private/tmp/task159-queued-retirement-liw157tr/`. ADR assessment remains no new durable decision; all original task criteria/history remain intact.

**Follow-up status:** Local candidate complete and frozen for independent actual/index review; task/native acceptance remains In Progress.

The queue-aware controls produced genuine RED against the unchanged `adfc82` fixture: **2FAIL/20PASS/0.18s/natural1**. Both started and not-yet-started accept coroutines remained pending at the exact original census. The single owned wait-task change then produced **22PASS/0.16s/natural0**. Two additional primary-body error/cancellation controls and the final narrow fake-error catch/AST-preserving formatting produced **24PASS/0.31s/natural0**, all72 setup/call/teardown reports successful. The original13 controls are exact and overlap these24; the final11 additions are not all attributed to the first22-case RED. No real Windows task, socket, listener, application or provider was exercised.

An initial direct-path local run had2FAIL/18PASS/2setupERROR/.29s: the strict import guard refused enclosing application-package setup imports before load. That profile failure is retained, not treated as a clean RED. The subsequent private copy changes only the pure module's `SOURCE` metadata to the identical real repository target; exact byte/AST inverse preserves every test/helper body. Python `-S`, disabled plugin autoload, no conftest/cache, explicit timeout plugin/private basetemp and original300/thread apply. Four intentional precollection app/SDK/DB/instrumentation refusals pass; every isolated RED/GREEN records zero unexpected forbidden attempts or loaded modules. The audit boundary denies child/socket/native starts. No guard relaxation, fake SDK or import of the original heavy transport module occurs.

Exact whole-byte/AST inverse restores `adfc82` by removing only the one wait-task wrapper. All16 original transport assertions, every other function, all2s/0.15s limits and the unfiltered census remain exact. Removing only appended controls plus the deque import restores the original pure module byte-for-byte; all11 original definitions (including13 parametrized cases) remain AST exact. Seven protected source fingerprints remain exact. Connected `http_client.py` separately changes baseline `dfe9fb652443d70ae0703ecba886be22f36480983d5a62b3a3086f83c683a2a3` to `e9ee0898042739fa1f53f5f866ead10626dd271afa875ec57d2db3ff6ef5a524` under the root- and author-confirmed Task111 `_aiohttp_fallback_timeout` repair. No equality, rollback, review or qualification of that separately owned candidate is claimed here; the pure controls never import it.

Ruff baseline/current pass. Pure controls Black120 passes; the transport module has the same inherited whole-file formatting difference, with an exact inverse even after formatting both snapshots. Syntax passes. The unchanged test-quality analyzer scanned all51 unit modules with3 historical flagged files and **zero new offenses/natural0**, under the strict import/audit boundary; no baseline write was requested. This is a scoped static scan, not whole-repository runtime qualification.

Raw Bandit baseline20LOW/1MEDIUM becomes39LOW/2MEDIUM, HIGH0/errors0, both natural1. All findings are B101 assertions or B102 fixed AST execution; original17 skipped checks remain unchanged and no suppression is added. The new **B102 at control line398** compiles only the fixed checked-in upstream finalbody/exact census and installed stdlib `IocpProactor.accept`/`BaseProactorEventLoop._stop_serving`, with explicit fake globals and no user/environment code or native imports. It remains unsuppressed for root's exact-site security review, alongside the previously reviewed original B102. No Bandit-clean claim.

Current source SHA256: transport `45f133931eda47bccd830539b16d5fb583e79474d372666fd3681393223228fa`; pure controls `8e55d25c7dd273997a0aeab13790955d4a68e2164ec38a532ca4596869420ada`. The fixed fake queue has a100-callback refusal cap and never creates an actual loop. Native scheduling/primary cancellation under the real loop, full Windows owners, the strict-deadline and IPv6 mechanisms, real providers and whole-CI/release acceptance remain open. Root owns independent actual/index review, publication and fresh hosted qualification. No Task67/113/155/127 source or accepted ADR changed.

### Review disposition and provenance correction — 2026-12-05

The independent peer's actual source/security review is **CLEAR** on the exact two source hashes above. The new B102 at control line398 is resolved as a demonstrated fixed trusted-test-only non-vulnerability, rather than deferred: only literal installed stdlib methods and the reviewed teardown/census AST execute under fake endpoints, without imported decorators/defaults or user/environment code. Both B102 findings remain unsuppressed; there is no zero-finding Bandit claim. Final metadata/index review and normal publication remain root-owned/open.

The first private preservation report mistakenly filled `installedStdlib` from the primary Python3.11 static interpreter. The actual pure run used activated APPENV3.12.13, and `queued_lifetime` selects `Path(ast.__file__)/asyncio` in that interpreter. This is a reporting error, not a source or test-profile change. Retain the original3.11 paths/hashes explicitly as **static comparison only**. The corrected APPENV paths/hashes below were read **after** the run, with no Windows module import or test replay; they were not printed/captured during that prior runtime.

APPENV source base: `/Users/macbook-dev/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib/python3.12/asyncio/`.

| Source file | Post-run SHA256 |
| --- | --- |
| windows_events.py | `163927e5834c10c6c106d81cf3cfd568fd1ced7fa34d857836447d3c4cc7a9d3` |
| proactor_events.py | `62d15e99315cae52e8548f487391ae6c46827bf8e5b4bcf3382c777a494a759b` |
| base_events.py | `53b71bbbd79e7fb2251460119afc379ebd71bbc599d9018313cc62ef218ae795` |
| futures.py | `f6daaf2a051fc61ea146811d7d4b4db1cac31d7f4777aa4d10617812d78bd943` |

The old canonical Final Summary is copied verbatim into task history before the current Summary is updated to this24-control owned-wait-task candidate. Status/AC/DoD and all earlier history remain unchanged. The original freeze/provenance reports remain in the private evidence directory, with the corrected report explicitly separating runtime-profile source binding from3.11 static comparison.

Task111's author separately reports the same fallback-helper successor `83c206311bdfb2a456fcbe60a762c3f531e4371c4ae8a98011dc0a2069b76bba`, correcting its tiny-total half-share underflow. It supersedes the earlier external `e9ee` observation; Task159 does not edit, roll back, review or qualify that candidate. This metadata correction changes no transport/control source and replays no tests. Real Windows/instrumentation/full-owner/provider/full-CI/release gates remain open.
