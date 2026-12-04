# Native repair test ownership implementation plan

**Task:** TASK-13260.278.18.83.163.
**Goal:** Collect the three uncovered repair regression files in their existing semantic native owners.
**Architecture:** Add literal file paths only to product-claims-core and rag-new-unit-guardrails-source across five physical definitions covering six native profiles through the existing release-OS alias. Reuse existing dynamic whole-directory, exactly-once workflow contracts and the unchanged coverage guard; no new job, matrix, exclusion or baseline.
**Tech stack:** Existing GitHub Actions YAML, Python3.12/PyYAML, pytest and cached actionlint.
**ADR check:** ADR required: no. This restores test assignment under existing CI ownership rules without changing durable CI tiers, admission, platforms or workflow policy. Existing ADR-059/084 tracking applies; proposed ADR-096/106 remain unchanged, not newly accepted by this repair.

## Scope and constraints

- Own only .github/workflows/ci.yml, this unique plan and canonical Task163. Existing contract tests need no edit if their dynamic exactly-once checks already protect every Claims/RAG file on all profiles.
- Baseline workflow490848B/SHA256 `0ac8d6a55444e6377b3243db66c77120a4f56d9de4a590f854cd75bec04d5d6a`.
- Add Claims/property/test_claim_property_media_lifetime.py and Claims/test_chroma_existing_uri.py to Claims core; RAG_NEW/unit/test_security_audit_identity.py to RAG guardrails/source.
- Current source has SIX expanded profiles: Linux312220, Linux313218, macOS312193, Windows312193, macOS313193, Windows313193 =1210 native jobs. There are FIVE physical owner definitions: Windows313 aliases the macOS313 release shard list. Linux312/313 remain separate. Expect15 literal additions.
- Preserve all other workflow bytes and parsed semantics, every matrix name/cardinality/axis, commands, services, flags, max parallelism, job/test deadlines and admission. No ignore/baseline growth or policy edits.
- No application/provider/native tests, services, listeners, SDK/models, installs, network, logs/artifacts or Git/index/ref actions. Root owns independent review, hooks and normal publication.

## Stage 1: Bind retained RED and exact ownership
**Goal:** Identify all missing files and admitted profiles before edits.
**Success Criteria:** Retain actual unmodified coverage RED (5725 files/923 patterns/3 uncovered). Confirm semantic owners and five physical definitions/six expanded profiles; associate Task163 and ADR assessment.
**Tests:** Read existing guard/contracts and YAML; exact workflow fingerprint; original meaningful whole-directory contract before editing.
**Status:** Complete

Original dynamic contract test_full_suite_splits_slow_chat_and_retrieval_shards genuinely failed on the missing RAG security audit file:1FAIL/5warnings/1.55s/natural exit1. The prior unchanged global guard RED remains5725files/923patterns/3uncovered, not replayed merely to recover it. An initial parsed-profile count was wrongly described as six physical definitions; direct text counts and YAML alias identity prove five definitions/six expanded profiles. Two apply_patch preparations failed atomically (first extra sixth occurrence, then out-of-order hunk cursor); baseline workflow SHA stayed exact. Reordered five-definition patch then applied only the15 intended literal lines.

## Stage 2: Literal assignment and omission controls
**Goal:** Restore exactly-once ownership without altering execution policy.
**Success Criteria:** Only15 literal path lines added; exact byte and parsed inverse to baseline; each expanded native profile owns every file once. Removing each newly admitted literal from its owner makes that file uncovered on that profile; removing all five physical occurrences makes the global unchanged guard's predicate reject it.
**Tests:** Existing coverage guard, dynamic native ownership contract, pure per-profile/omission controls and matrix expansion count1210.
**Status:** Complete

Workflow492058B/SHA256 `3627985e0ac4db5c05b26fe3d249cfe27b11ca5263c4df13d43d38a8a5b155c5`. Removing exactly the15 new literal lines restores baseline BYTE hash; whole parsed inverse also exact, preserving every other field. All18 file/profile pairs are owned exactly once by the intended owner. Removing each literal from a profile makes its file uncovered there (18 checks); deleting all five physical occurrences of each file revokes global coverage while preserving the other two (3 checks). Expanded matrices remain220+218+193+193+193+193=1210; existing Windows313 alias retained.

Unchanged global coverage guard now exits0:926 patterns/5725 test files/4 ignored/35 baseline/0new uncovered. The original dynamic contract becomes1PASS/5warnings/2.84s/natural exit0. This is the same case later contained in the full run, not an extra distinct runtime case.

## Stage 3: Workflow verification and source freeze
**Goal:** Provide exact reviewable CI-only evidence.
**Success Criteria:** Applicable complete workflow contracts and actionlint pass; static/security applicability recorded honestly; original Task163 texts/history preserved; independent root actual/index review requested.
**Tests:** Required workflow contracts and server CI tiers using confcutdir CI/no application fixtures, cached actionlint, exact source inverse/cardinality, official canonical check. No Python changes means Bandit is N/A for this YAML/Markdown-only unit; do not claim an unrelated Python scan.
**Status:** Complete

Cached actionlint1.7.12 exits0. No authored Python edits: Ruff/Black/Bandit are N/A for this YAML/Markdown-only unit; no baseline/ignore/suppression change. Full two existing contract modules:160collected/159PASS/1FAIL/5warnings/31.38s/natural exit1, using APPENV3.12.13, plugin autoload disabled, confcutdir=tldw_Server_API/tests/CI and no application fixtures. Sole failure test_playwright_browser_job_inventory_is_complete reports untracked TEMP jobs (uat390-391-controlled-qualification.yml,journeys) and (uat-native-sidepanel-feasibility.yml,native-surface), outside this assignment-only patch. All other required workflow and server CI tier contracts passed. Root notified; no unowned inventory/TEMP edit, test replay or whole-contract-green claim. Independent root actual/index review and normal publication remain pending.

Final staged-candidate inventory verification passed the previously affected original test:1PASS/3warnings/0.65s/natural exit0. Only the two owned untracked TEMP workflows were held in RAM during that check; both were restored with exact original bytes and0644 modes, ci.yml and the staged source patch unchanged. This new candidate includes the final Task159 external-oracle correction; the interrupted earlier inventory run remains UNKNOWN. The159 passes from the earlier full two-module run and this later target pass are separate runs, not a claimed single160-case green run. Root independently verified the exact15-line BYTE and parsed inverses; cached normal hooks pass. Actual/index review and publication are recorded separately below and in the canonical tasks.

## Stage 4: Normal publication and separate native execution
**Goal:** Root publishes through normal configured hooks and keeps actual native evidence separate.
**Success Criteria:** Actual push identity and independent index review recorded; future genuine native cases remain unqualified until observed.
**Tests:** Root-owned hooks/publication; no local/hosted case pass inferred from static coverage.
**Status:** In Progress

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.
