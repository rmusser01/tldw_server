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
