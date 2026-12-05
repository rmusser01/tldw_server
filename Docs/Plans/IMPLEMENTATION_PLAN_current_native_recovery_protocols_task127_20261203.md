# Current-fixture native recovery protocols implementation plan

> For agentic workers: use the executing-plans workflow after root approves this design. Do not implement or start runtime qualification before that review. Root owns publication and hosted admission; do not spawn another agent for this unit.

**Task:** TASK-13260.278.18.83.127, created as126 and officially renumbered before this plan.
**Goal:** Qualify four current, deterministic recovery protocols through a real backend, owned databases and an actual Chrome docked sidepanel, without relabelling unavailable original-model outcomes.
**Architecture:** Reuse the existing Playwright extension launch/page objects, official PostgreSQL fixtures, controlled external-provider framework, canonical API assertions, owned-process lifecycle and artifact-integrity APIs. Add only the missing focused scenes and native admission checks; no replacement runner, browser framework, application API mock or production behavior change.
**Tech stack:** Existing Python3.12/pytest, Bun/Playwright locked dependencies, bundled Chromium, Xvfb, real SQLite and official restricted PostgreSQL, production extension and required production WebUI assets.
**Spec:** Root's four-scene scope is recorded in the canonical task; the reviewable design below is pending root acceptance.

**Current authorization:** Root approved only the first hosted native-surface feasibility unit. Implement one diagnostic-only Linux/Chromium case, pure controls and static checks, then freeze for independent review before root publication. Do not implement /props, application/protocol scenes or their provider fixtures. The first attempt uses the actual unconfigured Options Settings UI without a backend; if unavailable, fail and report the smallest supported setup rather than inject state or start a substitute service.

**First-gate source checkpoint:** The bounded unit now exists in four disjoint files: .github/workflows/uat-native-sidepanel-feasibility.yml; Helper_Scripts/ci/uat_native_sidepanel_feasibility.py; Helper_Scripts/ci/uat_native_sidepanel_feasibility.spec.cjs; Helper_Scripts/ci/test_uat_native_sidepanel_feasibility.py. It uses the existing Playwright framework and artifact-integrity API with a stdlib-only ownership/receipt wrapper patterned on the existing hosted diagnostic. It does not import/start the application, provider or official database fixtures. The source checkout is exact5ed; the diagnostic is separately pinned to its push SHA and the existing temporary branch, with disjoint paths/concurrency. One case, workers1/retries0,180000ms, headed Chromium/Xvfb; no private Playwright API or tab/storage/config fallback.

**Current addendum:** Both retained hosted feasibility attempts failed. The closed launch observation now identifies the new419 failure at manifest-match, before Settings. Root approved the narrow runtime-added current_locale correction below plus strict closed manifest evidence; the earlier source review/hashes remain historical. Independent review and genuinely new semantic hosted qualification remain required. Later provider/protocol implementation stays held.

## ADR check

ADR required: no. This adds bounded test evidence without a new durable architecture or admission rule. Preserve ADR-025/030 provider/egress boundaries, ADR-049 history ownership and ADR-059/084 official task editing/unique IDs. Original UAT261/352/375/413/415 findings and full release requirements keep their existing acceptance criteria.

## Global constraints

- The requester confirms original Gemma/card/private-prompt inputs are unavailable. Do not search old packets again, substitute a real model, waive its outcomes, tune a model, or call this an exact original-provider replay.
- No local app/browser/server/model/service/dependency start or installation. Hosted implementation/publication remains root-controlled after design review. No Git/index/ref mutation, CI/log/artifact reread or credential export.
- No application HTTP response fulfillment, seeded completed reply/history/queue, chrome-storage/application-store writes from the harness, capability override, or sidepanel.html tab fallback. UI-created data and read-only observation are required.
- Preserve original operation budgets and all existing runner/readiness/cleanup limits. New scenes use the existing Character journey's180000ms case cap; retain playbook UI acknowledgement2s, navigation/save15s, startup120s and short-generation180s limits. No post-failure budget increase, test retry, flaky acceptance or admission skip.
- Each first-attempt failure and unmet prerequisite is retained. Wrong/missing case inventory, global errors, unknown provider operations, incomplete cleanup or wrong backend/user identity prevent qualification.

## Stage 1: Review genuine native feasibility and current fixture contract
**Goal:** Review the smallest concrete hosted design and its source/documentation limits before implementation.
**Success Criteria:** Root accepts the three-cell/four-scene design, native user-gesture path, fail-closed target observation, explicit controlled-provider boundary and immutable input/artifact requirements. All original-model limitations remain explicit.
**Tests:** Source inspection and official documentation only; no local runtime. A future hosted native-target admission gate must fail before application scenes if the installed Playwright cannot expose the actual sidepanel as an actionable Page.
**Status:** In Progress

### Genuine docked-sidepanel admission

1. Launch the existing bundled Chromium in a fresh persistent profile with the production extension, headed under `xvfb-run`; never launch the sidepanel URL as a tab. Keep the actual extension ID from its service worker and bind the frozen manifest/script inventory.
2. Open the real extension Options UI, complete its real connection/onboarding/settings flow, then click its existing `Switch to Sidebar` button or direct onboarding Chat CTA. These call the production `openSidepanel` helper. Do not invoke sidePanel.open from a harness evaluate call or synthesize an action event.
3. Observe only: Chrome runtime.getContexts must return exactly the owned SIDE_PANEL context at the expected extension origin/path/window, with no TAB context at that URL. Correlate the document/window identity with the discovered browser target and its visible UI; record layout/open event metadata when supported by the locked Chrome version.
4. Require an ordinary supported Playwright Page for that same native context so existing locators/page objects remain usable. Official docs establish persistent extension contexts, user-gesture opening, SIDE_PANEL identity and Xvfb; they do not guarantee this Page exposure. If absent, fail the feasibility gate and stop. Do not adopt private Playwright internals, a custom CDP DOM driver, a helper extension or tab fallback.
5. The first hosted gate also proves ordinary configuration/host permission UI succeeds. If the production package requires an unautomatable browser permission gesture, record that as a prerequisite failure; do not silently grant permissions through storage or mutate the package.

Source anchors: apps/packages/ui/src/components/Layouts/SettingsOptionLayout.tsx; components/Option/Onboarding/OnboardingConnectForm.tsx; utils/sidepanel.ts; entries/background.ts. Existing apps/tldw-frontend/e2e/utils/extension-sidepanel.ts is reusable launch/build code, but its injected config and tab-based panel path cannot be used for this task's native acceptance.

Official documentation:
- https://developer.chrome.com/docs/extensions/reference/api/sidePanel
- https://developer.chrome.com/docs/extensions/reference/api/runtime#method-getContexts
- https://playwright.dev/docs/chrome-extensions
- https://playwright.dev/docs/ci#running-headed

The final source audit confirms build-with-profile.mjs selects .output/chrome-mv3 as its canonical Chrome artifact and exports it to build/chrome-mv3. The actual Settings button awaits three setSetting writes, then openSidepanel uses tabs.query before sidePanel.open. User-gesture survival is therefore a real unexecuted feasibility risk; no production patch, direct evaluate opening or gesture workaround is included. Missing Settings or actionable SIDE_PANEL fails honestly. Read-only manifest/resource byte matching and before/after seals are artifact integrity evidence, not proof of every executed module or any application/model workflow.

### Original first-unit local evidence and independent review (historical)

- APPENV Python3.12.13 stdlib unittest:8tests PASS in0.001s, natural0; no app imports, browser, server, service, model, database or listener. The initial preimplementation command failed because the new module did not yet exist; this is new-module readiness RED, not an application/native causal failure.
- Actual in-memory guard removals independently fail the retained controls: native SIDE_PANEL-kind removal1failure; source-clean completion guard removal1failure; skipped/failed result-status removal2failures. Each mutation naturally exits1. These overlap the same tests and are not additional native cases.
- Ruff, Black check, node --check and the existing cached actionlint binary all naturally exit0. Initial import/format and unsupported job-level runner-context findings were corrected before this freeze. Actionlint's ShellCheck integration was disabled; no ShellCheck pass is claimed.
- All Python paths are new, so a preexisting touched-code Bandit baseline is inapplicable. Full current scope:5LOW (1B404 subprocess import and4B603 shell-free subprocess calls),0MEDIUM/HIGH/errors/nosec/skips, actualexit1. Test module has0findings. Git/node executables come from the hosted tool setup; fixed argv address owned source/config paths, shell is never enabled, child HOME is private and inherited provider/auth credentials are excluded. Independent review of these bounded findings remains required; this is not a zero-finding scan.
- No local runtime or hosted native result exists. Root source/build/Settings reads confirm the output path and gesture risk, but final independent freeze review and publication remain pending. Preserve all original unavailable-model and full-release limits. All task ACs remain open; later protocol/provider implementation remains held.

Frozen runtime scope before final review (SHA256): workflow2733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1; Python helper6da50966963bfeb7678826548ed2542f3acd31a7bf4756ca432c1bdec7fe5f24; browser spec6d87d8b5ee143c727e70814fc740db92c81122db68d1044f64f87e67de85bec2; pure tests e6bb3db4f901714dd5465a2cb6f20afb2256b985406f8f6d5be1b79af83d83fc. Root's Native return verified the checkpoint byte-exact; no runtime source edit or test replay followed that return.

Root independent actual source/security review of this first unit is now **CLEAR** on those four hashes. Root read the complete helper/spec/tests/workflow and connected production Settings/sidebar/build/artifact sources, and verified the official Chrome SIDE_PANEL context/document/window schema and supported Playwright bundled-Chromium/persistent/headed APIs. Actual Page exposure and user-gesture survival remain unobserved and fail closed. The five raw LOW Bandit subprocess findings are reviewed expected bounded findings, with no MEDIUM/HIGH/errors/suppressions; no zero-finding claim. Root started no backend/provider/runtime/OS setting/local browser. Readback/seal limits remain explicit and do not establish original-model or whole-application acceptance.

This review authorizes handoff of the first feasibility unit for root staging/publication only. All actual hosted/protocol ACs remain open; later /props and four-scene implementation remain held until an actual native feasibility result and further root authorization. The plan remains retained and no stage depending on those outcomes is marked complete. No additional runtime source edit or test run is requested after this review.

### Retained hosted failure and approved closed launch-observation repair

The official Task127 record retains the first genuine failure without rereading
its logs or artifact: run47279842275/head953660261d0694298811387723dcbd499f3801cb,
push/attempt1, application5ed, job144862477447/runner1000986117. The actual native
case failed07:23:05–07:23:10UTC. Complete2annotations/1page SHA256
`7cc32c8c5fc7ce1ba8363e382ab98b052c244aa9a49104b06042f1b198cab84b`;
once-consumed436807B/2493-line log SHA256
`d31f28bff56b25c96c3ea9fd2c001a06121f6828feb05990ff3aff18330b7d9e`;
artifact15819800864 ZIP513B SHA256
`e1abfe9fe0035052538fe656cd8bc14bfe3e9936bad469595cc3018de96555ca`;
601B capsule SHA256 `e048c1a8e9ebe79a17bdae9f5a23c14746f30ef5d294d0662261dda07f840767`.
These identities are reused from the canonical record, not newly fetched evidence.

That capsule reports browserExit1, browser/ValueError failure, extension-launch,
zero SIDE_PANEL contexts/pages, contextClosed/artifactVerifiedAfter/groupGone and
both source-clean flags true; feasibility/native-UAT/release flags remain false.
The old phase covered persistent launch, page observers, worker discovery,
extension identity, local manifest parsing, runtime manifest readback/comparison
and Options-page creation. `contextClosed=true` was also set when no context had
returned. Neither a successful browser-context return nor the underlying failure
mechanism can be inferred. The private launch cause remains **UNKNOWN**. No old
private output is recovered, and no browser-policy, tab or production workaround
is introduced.

Root approved this observability-only source scope: the existing browser spec,
Python helper and pure tests, this own plan and the official task. The surface
workflow remains byte exact. No later scenes, provider fixture, dependency,
application or durable architecture rule changes; the ADR assessment above holds.

The existing receipt now adds exactly four closed `launchObservation` fields:

- `checkpoint`: `not-started`, `persistent-context`, `page-observers`,
  `extension-worker`, `extension-identity`, `manifest-file`, `manifest-readback`,
  `manifest-match`, `options-page` or `ready`.
- `outcome`: `pending`, `passed` or `failed`.
- `exceptionClass`: `none`, `Error`, `TimeoutError`, `TypeError`, `SyntaxError`
  or `unclassified`.
- `contextReturned`: an actual boolean, initialized false and set true only
  immediately after the unchanged `launchPersistentContext` call resolves.

Source checkpoints surround only the existing setup operations. Manifest readback
is assigned to one local value before the same equality assertion so evaluation
and comparison failures have separate labels. A catch records a closed exception
name only while setup is incomplete and rethrows the exact error. Its classifier
reads only the error name, catches an unsafe name getter as unclassified, and
never inspects message, stack, private output, paths or arguments. Errors after
setup retain the passed launch observation and the existing later-phase label.
The original context-close/seal/final-receipt logic remains unchanged.

Python projects only exact field sets, finite string labels and a real boolean.
The public form adds `availability=present`; absent fields instead produce only
`availability=missing`, and malformed/unknown/private/extra fields produce only
`availability=invalid`. The capsule begins missing and becomes invalid before
JSON parsing, so a missing or malformed final receipt cannot imply a returned
context. A non-object JSON receipt raises a constant failure without copying it.
Projection occurs before the original nonzero-exit refusal. Native validation
additionally requires ready/passed/true/none, plus every existing native, Page,
no-TAB, report, identity, artifact, source and owned-cleanup requirement.

No launch option, profile, environment allowlist, user gesture, browser API,
artifact or loaded-source assertion is replaced. Keep one case/workers1/retries0,
the180000ms case/240s wrapper, existing30s worker and15s UI waits,6-minute step,
35-minute job and original10s cleanup/group checks. There is no new wait,
deadline, retry, backend, sidepanel-tab, storage/config injection, fallback or
private Playwright driver. Context return alone never proves a native panel.

Bounded local evidence under `/private/tmp/task127-launch-observation.XWT0iW/`:

- Original stdlib unittest scope:8PASS/0.003s/natural0. Two new actual-validator
  receipt-contract controls then give genuine RED:2tests,1FAIL+1ERROR/0.001s/
  natural1. The old helper accepted absent launch proof and rejected the new
  completed-observation format. The latter is a real validator error, not a
  missing-module readiness failure or reproduction of the old browser cause.
- Final entire pure module:16PASS/0.007s/natural0, no skips. These are the original
  eight test methods plus eight launch-contract/privacy/source controls, not
  sixteen native cases. They cover every success field, failed checkpoints,
  closed exception classes, absent/null/false/malformed receipts, unhashable or
  oversized private labels, extra fields and no context-return implication.
- Two controls statically inspect the actual spec/wrapper for operation order,
  exact rethrow, name-only privacy and retained runtime constraints. They do not
  execute JavaScript or establish Playwright/native behavior. Node `--check`
  parses the CJS only; no SDK, application, browser, backend, service, listener,
  dependency installation, download or model runtime was started.
- APPENV Python3.12 compilation without source imports, scoped Ruff, single-file
  Black120 checks and Node syntax all exit0. One new long test assertion was
  formatted before the final16-case verification. Workflow unchanged, so no new
  workflow/actionlint claim is made.
- Raw Bandit baseline/current both exit1 with the same5LOW findings:1B404 import
  and4B603 existing shell-free owned Git/node calls. Fingerprints match after
  line-offset normalization; new findings, MEDIUM/HIGH, errors, nosec and skipped
  checks all zero. Pure tests have zero findings. No suppression was introduced.
- Exact whole-byte inverses restore all three original runtime sources. The
  original eight-method admission class and unchanged admission/report/completion
  helper ASTs are exact. The same14 CJS `expect` calls remain; reversing only the
  temporary manifest-value factoring restores its original inline comparison.
  Original launch arguments, source5ed, budgets, verdicts and workflow are exact.

Final candidate source hashes (SHA256): helper
`6ea5854f61a381a6d42ca0e8d940f8f6e8fcaf224fe645b7aa019f28e85652bd`;
spec `9984e116a3876cf197f94671750e8f17639eac009a5dafce44159e86eeea2974`;
pure tests `bd255e30e90556016d471281a2f9ef3e0d696732830d2ef027cf3208bfe9fd46`.
Unchanged workflow remains `2733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1`.
Independent actual/index review, normal new-head diagnostic publication and the
actual new hosted native feasibility case remain root-owned and pending. This
candidate does not convert the retained failure into a pass or qualify any later
scene, original unavailable provider/input or full release outcome.

Task177 integration is held for future backend-bearing Task127 publication:
initial normal frozen-source resolution must consume its reviewed
`opentelemetry-api>=1.44.0,<1.46.0` constraint and reject incompatible/mismatched
actual API/SDK metadata before official provisioning. Do not post-install
downgrade or edit application5ed. The current surface-only workflow installs no
backend and needs no such change; no Task177 file was edited for this repair.

### Approved runtime-manifest comparison correction —2026-12-04

Root approved this bounded repair within the same three source files, this plan
and canonical Task127; the workflow remains byte exact. Before edits, current
Native plan/task/source/workflow bytes and modes were snapshotted under
`/private/tmp/task127-manifest-comparison.qqai9phu/baseline`. The task baseline
SHA256 was `c2d846e4f77b7f9f25e3e0e1e50af851fa59e31fa3643f9de5736f7ad933194a`,
including root's recent notes. No earlier task snapshot was restored, and status,
ACs, DoD and historical implementation notes remain unchanged. ADR assessment
remains no new durable rule under the existing contracts above.

The specifically approved one capsule reread is now **resolved**. Both original
identities match: artifact15894668584 ZIP595B SHA256
`3c0e6972669263fb3d52eacc7237b9ce3feb162336187bade743b4abf32d53b9` and
JSON782B SHA256 `811da4004ac2c493fe1db15aede3ebbbf8fa877a423940119011d975437283c0`.
For run47436557189/job145403090911/observer419/application5ed, the closed
projection reports present launch observation, manifest-match/failed/Error and
contextReturned=true. BrowserExit1/browser/ValueError, sourceCleanBefore/After,
artifactVerifiedAfter and ownedGroupGone are retained. Settings and native UI
were not reached; initial zero contexts/pages do not establish observed absence.
This agent performed no log/artifact GET or reread. The first953 failure's
underlying cause remains UNKNOWN.

The source defect is an overstrict disk/runtime assumption. Frozen5ed
`apps/extension/wxt.config.ts:34` declares default_locale=en. Chromium's
[unpacked loader](https://chromium.googlesource.com/chromium/src/+/main/extensions/common/file_util.cc#309)
localizes the manifest before constructing the extension;
[LocalizeManifest](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/extensions/common/extension_l10n_util.cc#368)
adds the desired locale under
[current_locale](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/extensions/common/manifest_constants.h#63).
The [runtime binding](https://raw.githubusercontent.com/chromium/chromium/main/extensions/renderer/api/runtime_hooks_delegate.cc#L445)
returns that loaded object, rather than freshly parsing disk bytes. These public
sources establish an expected extra-field failure shape; the consumed hosted
receipt does not identify the actual differing field or prove a sole cause.
Existing packaged-extension tests separately compare script hashes and selected
runtime permissions, not whole raw runtime/disk manifest equality.

The actual spec now adapts only runtime-added current_locale on the in-memory
readback, only when the disk artifact declares a valid locale and does not itself
declare current_locale. Locale strings must be ASCII language forms with two or
three letters followed by up to three underscore/hyphen subtags of two through
eight alphanumerics, at most32 characters. No locale value is rewritten or
published. Every other property/value/array order remains subject to exact
equality; no unknown-key removal, permission normalization, manifest rewrite or
artifact mutation occurs. The original manifest assertion remains byte exact.

The private receipt adds only five boolean manifestObservation facts:
artifactLocalized, artifactDeclaresLocale, runtimeLocalePresent,
runtimeLocaleValid and remainderEqual. The remainder is checked using Node's
stdlib isDeepStrictEqual; the original Playwright full comparison still follows.
An additional assertion requires true/false/true/true/true respectively, so a
missing or malformed locale cannot pass through an otherwise equal object.
Python independently requires that exact completed observation and every older
native/report/identity/no-TAB/artifact/source/cleanup verdict. Its public
projection admits only the exact field set and actual booleans, otherwise closed
missing/invalid availability. The capsule defaults missing, becomes invalid
before JSON parsing, and projects before the original nonzero-exit refusal. No
raw manifest, arbitrary key, locale value or exception text is added to output.

Local verification, with the actual hosted comparator still unexecuted:

- Original16 pure unittest cases passed in0.002s before edits. Genuine unchanged
  comparator/schema RED:2 assertion failures in0.048s, natural1. The correct
  localized runtime object was rejected, and missing manifest evidence was
  wrongly admitted. The same2 controls then passed in0.063s; the entire final
  module24PASS in1.212s, natural0/no skips. Those2 overlap the24, not extra cases.
- Eight new tests execute the actual checked-in pure helper and manifest-match
  block through a fixed Node stdlib assert/util/vm harness, with1s VM/5s owned
  subprocess bounds. They never import the full CJS spec, Playwright or any app.
  Negative controls retain exact rejection for changed version/permissions/
  background/sidepanel, unknown/missing fields and array order, malformed/missing
  locale, unlocalized or disk-declared locale, and missing/false/nonboolean/extra
  receipt facts. Only fixed source and synthetic JSON enter the helper; no SDK or
  application behavior is faked. The child environment allows only PATH and
  Windows system-root keys, excluding NODE_OPTIONS and credentials.
- The precollection BaseException import guard blocks application, OTel/SDK,
  model/runtime and Playwright modules. Every run reports zero forbidden modules
  loaded; no browser/build/app/server/SDK/service/DB/model/install/download starts.
- Ruff and Black120 baseline/current checks, Node syntax and Python compilation
  without execution pass. Acorn is unavailable locally and was not installed;
  exact whole-byte inverse checks instead restore all three prior source files.
  All16 original test method ASTs are exact; only the synthetic native receipt
  gains the required literal boolean metadata. All14 original direct expect
  calls and both polls remain, with one extra metadata assertion. Every old
  launch/UI/worker/case/cleanup budget, resource hash and workflow is unchanged.
- Raw Bandit baseline5LOW/current7LOW: all five inherited finding AST fingerprints
  remain. New test-only B404 and B603 cover the fixed shell-free Node subprocess;
  no MEDIUM/HIGH/errors/nosec/skipped checks. Both raw scans naturally exit1, not a
  security-clean claim. Independent review of the two new LOW findings remains
  required. The four Task155 source fingerprints remain unchanged.

Root independent source/index review, normal publication and a new hosted native
case remain pending. Any remaining manifest mismatch still fails closed and is
not labelled localization without evidence. No browser user gesture, actionable
SIDE_PANEL, later protocol/provider scene, original unavailable Gemma/input or
full native/release result is qualified by these pure controls. Application5ed
and the surface-only workflow remain immutable; no Task177 or155 source changed.

## Stage 2: Add focused fixture/admission controls after approval
**Goal:** Establish independently named current fixtures and meaningful failure controls without weakening application boundaries.
**Success Criteria:** Current fixture version `native-recovery-protocol-v1`, a distinct raw model ID and observed provider-qualified selection, Character/prompt inputs, ordered provider operations and image identity are frozen. Native TAB rejection, missing cursor/gap rejection, wrong engine/owner and malformed/unknown/duplicate provider-operation controls fail meaningfully before their helpers pass.
**Tests:** Pure fixture/admission controls and touched static/security checks only on the host until root authorizes runtime. No application model/provider fallback.
**Status:** In Progress (native feasibility unit only; provider/protocol implementation held)

Reuse mock_openai_server/mock_openai server/config/streaming behavior. Its current ModelInfo drops undeclared vision fields and the server has no /props route. A minimal test-fixture-only llama.cpp /props declaration may therefore be required; do not claim unchanged mock configuration already proves vision. Scope any addition to the named external fixture, preserve framework behavior elsewhere, and test real metadata/capability derivation. Do not patch the application's catalog or capability result.

Provider responses are controlled, explicitly labelled and selected only after validating actual model, prompt/history, image bytes/detail and stream mode. Record closed operation labels/counts and request fingerprints, never credentials or raw private history. Deterministic partial/final stream phases must be observed; missing timing/state prerequisites fail instead of injecting application state. Actual provider connection refusal/restoration may use owned process lifecycle while preserving identical provider config. Application APIs always remain real.

The image is apps/tldw-frontend/public/icon/128.png:2970bytes,128x128,image/png, rawSHA256 dbdcfaab8f17290258a6ad0271e1c9bdf4adf93601b5bed467080f3ec5e0c2ff. Its3982-character data URL SHA256 bb4717c251435cdab13f0ee126fef570e8c8279cea53a5c6d2218c14257b89c2 matches both original d72b1d2850ea947b6d12cac19f6b95867b68a580 and5ed9317ce0a8b82dd20a65cf2ecff777718ca963 source bytes. This identifies the input, not real vision inference.

## Stage 3: Execute four first-attempt current protocol scenes
**Goal:** Exercise the actual fixed transport/persistence/owner boundaries in three isolated hosted cells.
**Success Criteria:** All four exact scenes and their real prerequisites pass within unchanged budgets, with canonical readback and normal UI actions; no original-model or whole-release claim.
**Tests:** One focused existing-Playwright spec, workers1/retries0, exact registration inventory: sqlite-multi2,pg-multi1,pg-single1. Fresh profile/namespaced data per scene; UI creation and public owner-scoped API readback only.
**Status:** Not Started

### SQLite multi: queued gap resume

Create the versioned current Character/private Prompt through normal UI. Complete one real controlled first turn; record canonical prefix IDs/parents. Start a long Character request, visibly observe partial output and queue a unique request through the composer. Use normal tab/Settings/account actions to cause and prove the actual interruption; require the canonical interrupted user/gap and real provider disconnect/terminal disposition. Perform normal Alice/Bob/Alice, prove Bob sees no Alice transcript/queue and foreign reads deny access, then resume the retained queue. Assert one dispatch/answer and exact ordered prefix+interrupted user+queued user+assistant; original IDs/parents and queued client identity survive, with no copied partial assistant or duplicate prefix. Missing actual gap means failure, not a substitute reasoning-only pass.

### SQLite multi and official PostgreSQL multi: unacknowledged completed cursor

Start the current Character's deterministic1-through400 stream. Observe a genuine partial bot row ending in U+258B `▋`, carrying its actual local ID/parent and no serverMessageId. Open real sidepanel Settings while the stream is active. Allow the real provider/backend request to complete there; independently read all400 canonical lines under the same assistant/parent and the corresponding completed owned local row. Read the physical saved snapshot without changing it and require the older unacknowledged cursor-ended prefix. Then normal Alice/Bob/Alice and normal reload must recover all400lines under the same identities. Preserve the owned draft/queue, and deny foreign data. If the newer application never produces this actual stale precondition, record the scene as unmet instead of seeding it or counting a generic reload.

### PostgreSQL single: image outage/restoration Retry

Complete normal connection/model setup using the named controlled llama.cpp-compatible fixture. Induce real owned provider unavailability and restart only the owned API as necessary. Establish the actual UI negative-capability refusal and retained failed image/user identity through normal discovery/actions, with no successful inference. Restore the identical provider fixture and owned API; an independent authenticated catalog read must show current vision support. Without UI reload, cache clearing or storage changes, click native Retry on that same failed turn. Validate exact image bytes/user client identity at the real provider boundary, exactly one recovered completion, and exactly one canonical user/assistant pair plus intended system row. Normal final reload and actual image retrieval then verify persistence. A controlled caption is protocol evidence, not real image understanding.

## Stage 4: Bind production closure, review and publish bounded evidence
**Goal:** Make successful hosted results independently attributable to actual loaded production code, owned storage and the exact four scenes.
**Success Criteria:** Root review, exact inventory/results, immutable revision/build/runtime bindings, content-free receipts and successful owned cleanup are recorded before any bounded task closeout. Original missing-model/historical and full release gates remain open.
**Tests:** Full affected pure/static/Bandit scopes, reviewed source freeze, three hosted cells and final strict report validation. No unrelated accepted scope replay.
**Status:** Not Started

Use the existing hosted workflow setup and official fixture-owner pattern from uat390_391_hosted.py, without repurposing its hardcoded two original journeys or broadening their validator. Keep their current run untouched. Root will select the smallest integration into existing provisioning/process helpers; do not introduce another generic runner. Production backend/WebUI/Chrome extension builds use locked dependencies and one explicit immutable app revision. Share verified build artifacts where supported; each cell has separate normal configuration, DB roots, browser profile and process ownership.

SQLite selects official SQLite backends/paths explicitly. PostgreSQL uses official isolated fixture databases and restricted runtime credentials with explicit AuthNZ/content/Jobs selectors; children never receive fixture-admin credentials. Bootstrap through supported initialization, create ordinary users through normal admin UI, and use real password login/settings. The PGsingle image scene uses its actual single-user key entry, not artificial Alice/Bob semantics.

Reuse createArtifactSeal/verifyArtifactSeal and exact release-report case validation. Bind the actual loaded extension manifest/scripts and SIDE_PANEL document to sealed artifact bytes; retain app-owned loaded module origins/digests from the actual served process, not merely a separate import probe. Require authenticated effective engine/config identity plus canonical writes/owner readback. Before/after seals alone do not establish loaded code or DB ownership. Reuse the existing closed-phase/process-reaping/official-PG teardown receipts; all failures remain fatal. If an actual-process origin receipt is missing from existing helpers, present that smallest missing binding for review rather than claim it exists.

Publish only content-free identities/digests, operation labels/counts, case/phase outcomes and cleanup disposition. No raw credentials/provider bodies/browser storage/database exports. Preserve exact first-attempt failures. These four current protocols do not qualify original Gemma compliance, UAT261's exact period, UAT413's uncaptured512-token cause, UAT351/361, clean installation/upgrades, all426variants, all cells/surfaces/phases, or full release/human acceptance.


### Reviewed comparator publication and first census

Task127 comparator correction normally committed and exact38d9lease fast-forward published once to existing TEMPbranch at4721e291f7b161cfe7ebdf87bcbc90a06911a9f2,parent38d9b17940a50c07b0f93b93ac12fc091c1fd428,tree996401b806edba5fe44afbc4ba6ad9f55e06b099. Reviewed five-file committed patch35606B SHA931fa01e585865e9369fcae483929e966e4ce8fa0151763191b1d4f2e0e5963e exact; root+independentACTUAL and independentFINALINDEX CLEAR, normalcachedconfiguredchecksPASS, no bypass flags/installs. Remoteheadindependentlyverified. ProtectedwindowreturnedNativefcab with12tracked+37owneduntracked bytes/modesexact, emptyindex, no-refbackupbeea4fc3c745472a962a205f0d6b874bd474de7b, no globalstashrefmutation, protectedlockuntouched. Firstnewheadcensus complete00:02:27UTC: sidepanelrun47451166402/push/attempt1/job145453007180/runner1000990456 in_progress, three successfulmetadataendpoints once/0retry. WorkflowSHA2733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1 immutable; application5ed unchanged. No newMCP/journey rerun/dispatch, no pendinglog/artifactGET. Actualsurface/nativeprotocol/release qualification remainsOPEN; originalunknowncauses and unavailableproviderinputs remainunverified. Publication is a genuine semantic comparator repair, not unchanged retry.

### 2026-12-04 verified follow-up evidence

2026-12-04 (LA), explicitly approved ONE same-hash reread completed for new artifact15902302919 after the first reader used the wrong member filename. Original ZIP643B SHA0aab10973505db0af297d442b6fca068ee0ae0a4e9e007e9a6566c18a872a83c matched exactly; actual native-sidepanel-feasibility.json991B SHA0eff1be141eaa8d588f4d35c5401f004c6336f7d17286a1df881a1910558f854 was parsed and retained in RAM82637. No tests/CI reran and no further GET is allowed. Exact app5ed/observer4721 bound. All five manifest checks now pass, launch checkpoint ready/outcome passed/exceptionClass none/contextReturned true. Chrome reported SIDE_PANEL contexts1 while Playwright exposed nativePageCount0 at phase native-page; contextClosed and artifactVerifiedAfter true, source clean before/after and ownedGroupGone true. BrowserExit1/failurePhase browser/failureTypeValueError; feasibilityPassed/nativeUatQualified/certifiesRelease remain FALSE, diagnosticOnly true. Manifest correction is observed passing; actionable native page/focus/visibility, later protocols and release acceptance remain OPEN. Three distinct old feasibility outcomes remain historical, with no sole product-cause inference or tab fallback. Reassess public automation alternatives before another semantic diagnostic; preserve original Page/native-surface verdicts rather than relax them. Original unavailable provider/card inputs stay unverified.


### 2026-12-04 approved observation after the original Page failure

Root approved only a new semantic capability observation in the existing spec, Python projector, pure controls, this plan and official127. The latest consumed app5ed/observer4721 receipt establishes SIDE_PANEL1 and supported nativePageCount0, with completed launch/manifest/source/cleanup observations. It does not establish document visibility, focus or target type. No consumed evidence is retrieved again. Every previous native/Page/focus/identity/artifact/source/cleanup gate, original14asserts, both polls, one case/workers1/retries0,180000ms case and240s process envelope remain exact. The surface workflow and production artifacts remain unchanged.

Public source study selects only Browser.newBrowserCDPSession/Target.getTargets and foreground chrome.extension.getViews. No target attachment/activation/Runtime DOM driver, private attach-other switch, reconnect/recreated browser, new surface or tab fallback is introduced. The optional read-only observation runs only AFTER the original native Page poll throws and always rethrows that exact original error. Values are filtered in RAM to the exact owned extension ID and /sidepanel.html; no URL/ID/title/content/exception text is published.

#### Follow-up Stage 1: Actual-boundary RED
**Goal**: Prove that the original failed Page boundary does not yet record the new optional observations.
**Success Criteria**: Exact extracted poll/catch and JS helpers run with fixed inert public-CDP/options seams; original error identity, no Page recovery and closed privacy are explicit.
**Tests**: Existing Node executable only, fixed VM/source fragments, owned5s child/1s synchronous VM caps; fatal app/SDK/Playwright/browser/native-start guard. No browser/application runtime.
**Status**: Complete

#### Follow-up Stage 2: Bounded optional observation
**Goal**: Record target-type counts and extension-window capability/visibility/focus labels after original failure.
**Success Criteria**: One shared at-most1000ms observation slice within the remaining original180000ms monotonic window;128 total input rows/8 owned matches. Own/detach the browser CDPSession, including late creation without late query; unknown APIs/shapes/types/capacity/faults remain closed. No input/global mutation. Python exact-schema missing/invalid/present projection never replaces old qualification criteria.
**Tests**: Actual JS delegation/error-rethrow/retirement controls and strict optional Python schema/privacy controls; no real CDP/browser/SDK/server/socket execution.
**Status**: Complete

#### Follow-up Stage 3: Preservation and independent freeze
**Goal**: Freeze a minimal five-file candidate with exact historical criteria and original source boundaries.
**Success Criteria**: Whole-byte inverses preserve original gates/asserts/polls/cleanup and all24 old test methods; original workflow/production/protected units exact; scoped syntax/Ruff/Black/rawBandit and official task checks honest.
**Tests**: Complete standalone pure module and meaningful error/ownership/qualification inverses only; actual hosted native Page/document/focus and all later protocols/release remain OPEN.
**Status**: Complete for the bounded local candidate; independent review and hosted qualification remain open

ADR assessment unchanged: bounded diagnostic evidence, no durable architecture/public API/platform/admission decision. P1/Task155 and all Task111/83/79 frozen sources stay untouched. Root owns independent actual/index review and normal semantic publication.

#### Follow-up verification and limitations

The genuine pre-implementation boundary controls returned **1 FAIL / 1 ERROR,2 tests,0.193s,natural exit1**: the exact original failed Page poll rethrew its original error without recording capability facts, while the old native validator rejected otherwise-valid metadata solely because the new optional field was unknown. This is a diagnostic/schema RED, not a native product failure. The original output and pre-edit source snapshots are retained privately. A later scoped RED reused the generic receipt filename; the original output remains authoritative rather than labelling that later receipt as the initial run.

The final complete standalone module returned **39 PASS,3.420s,natural exit0**, with no warnings/skips/deselections. These are24 unchanged original test methods plus15 new methods, including their finite subtests. The guarded process admitted43 owned pure Node VM children; it loaded no app/SDK/Playwright/model module and started no browser/server/database/native worker/thread/socket/event loop. Node's ordinary process/microtask execution is the explicitly approved pure executable seam. No real Chrome API, document, CDP connection, focus, visibility or native timing was exercised.

The actual checked-in observer and failed-poll fragment run in a fixed Node stdlib VM with inert browser-CDP/options seams. Controls cover exact original-error identity, owned/foreign documents, unknown target types, malformed and overcapacity data, missing APIs, query/view/detach faults, absent context, non-string scope without coercion, original passed-Page bypass, expiration, one shared25ms remaining window, and timer arming before either query starts. Returned Window objects are read only for location/visibility/focus; a document-content getter tripwire remains untouched. Input/global methods remain identical. Late CDPSession creation is detached without issuing a late query, and late resolutions cannot mutate the returned receipt. Timeout facts retain unknown detach state until observed; original browser/context/group cleanup remains the final owner.

Source review/control expansion exposed and corrected two local observer hazards before freeze: window-ID argument evaluation could replace the original Page error, so the read now sits inside the helper's original-error `finally`; and the shared timer must be armed before either public query starts. The missing-context control first gave1FAIL/1PASS/0.100s, and timer-order control1FAIL/0.052s. A non-string scope control first errored before returning closed facts, then strict type admission closed it. The first full expansion's4FAIL/13ERROR also included an incomplete inert receipt fixture; its valid seam now includes the actual prior native-context field, with a separate missing-context negative preserving the edge case. Intermediate35/37/38 passes overlap the final39 and are not additive.

Independent one-change inverses on final source both fail the actual boundary control: replacing the original rethrow gives **1 FAIL,0.063s,natural1**; omitting `session.detach()` gives **1 FAIL,0.061s,natural1** even though a false detach-success flag would otherwise match. Initial inverse copy-path errors were setup mistakes and are excluded from meaningful negative evidence. No-op cleanup or new errors cannot silently satisfy the controls.

Whole-byte inverses reconstruct all three source baselines. All24 old test-method ASTs, all15 baseline direct `expect` calls (the14 historical originals plus the earlier manifest guard), both original polls and the complete original cleanup suffix remain exact. Python validation only strips a correctly typed optional observation before applying the unchanged original native criteria; missing optional metadata remains accepted, malformed metadata is closed, and a visible/readable Window can never substitute for nativePageCount1 or the original Page/focus/window/document/target guards. The workflow remains SHA256 `2733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1`.

Configured baseline/current Ruff and Black120 pass; Python syntax compilation without execution and Node syntax pass. The unchanged scoped quality analyzer reports no baseline/current offenses; an initial private import/reporting adapter setup error is not a scanner pass. Raw Bandit goes from7LOW (2B404+5B603) to8LOW (2B404+6B603), naturalexit1 both, with0MEDIUM/HIGH/errors/skipped tests/suppressions. The one new unsuppressed B603 is the fixed shell-free existing-Node VM control call with an allowlisted child environment and5s child/1s synchronous VM caps. No broad quality or security-clean claim is made.

Final source SHA256: spec `634dfbaec51e8a9c6966ad1ced8e0f3844f173e834f704bb2d90af76a0cab8d8`; Python projector `5cb719600ea7328a8bc00424461acedb41441cd457f87b23afed8ec86d63c11c`; pure controls `9a01d766f9a1ed73e57e0ef7866d71bbf7145df8ebe8b08a42f2d76b79eeee99`. Scripts, outputs, exact source snapshots, inverses and static receipts are under `/private/tmp/task127-native-capability.8p951_c8`. Primary seams: [Playwright browser CDPSession](https://playwright.dev/docs/api/class-browser#browser-new-browser-cdp-session), [official Target schema](https://raw.githubusercontent.com/ChromeDevTools/devtools-protocol/master/pdl/domains/Target.pdl), [Chrome foreground extension views](https://developer.chrome.com/docs/extensions/reference/api/extension#method-getViews).

The new observation is optional and records only fixed labels, bounded counts and nullable focus/visibility facts after a failure. It does not create a Page, attach/activate a target, recreate a browser, alter the extension, query backend state or qualify any native scene. Actual getViews sidepanel access and CDP type, supported Page/focus/visibility, all later protocols, unavailable original inputs and full-native/release acceptance remain OPEN. The1000ms internal shared slice is bounded by the remaining monotonic180000ms case-body window; original Playwright180000ms and process240s limits remain unchanged. No cold/native wall-clock compliance is inferred from finite clocks. Root actual/index review and a genuinely new semantic hosted run remain required; no Git/index/ref/network/evidence-fetch/install or unrelated-source action was taken.


## Verified TEMP publication 3c1901fb7b — 2026-12-05 UTC
2026-12-05 UTC: Normal reviewed TEMP publication 3c1901fb7b4ef18d5ad987c7c808f350b29662b4, exact parent/lease3191f8b96c22875be33f9bac32b9bd7954a22a39, treeb988d621f2425e32f9e3d6523ceee5b22d17fe08,10files/219194byte reviewed staged=committed patch SHAcbdbc6000a27df802745ea61df679b50cc646ceadb9f0a2bd86977f016196d7d. Root and independent source/security/final-index reviews CLEAR after the metadata-only scope clarification; normal configured cached checks PASS with zero initializations/installs and no bypass flags. Exact remote fast-forward independently verified; Nativefcab remained unchanged and all36tracked+53owneduntracked WIP bytes/modes restored with index empty using no-refbackup63a893a05c7e667b1b5a8cf66bbf9cf022466b25. Shared stash ref was not mutated; protected objects individually present; no aggregate-ref equality claim.

Public capability observation published; current actual surface/Page/protocol acceptance remains OPEN.

## Foreground-window diagnostic correction — 2026-12-05

Root approved this five-file follow-up after verified Native571 publication. Existing Task127 association through backlog-py precedes source edits. Preserve every previous source/history/criterion and the original browser case, Page/focus/window/document/target/error/artifact/cleanup/admission gate. No workflow or production change, new driver, target attachment/activation, private Playwright API, browser recreation or tab fallback is authorized.

Actual observer3c1901fb7b4ef18d5ad987c7c808f350b29662b4/app5ed run47470924125/job145519006805/push1/runner1000991343 failed the original browser case03:05:55–03:06:24; build/deps/upload succeeded. Root first bound two complete annotations SHA bd5f315e1faf5f5a744a4fe33cac00c92fe356a23191c328549d6ee1742642e5 and binding3bf7d5a442c8eb38ff96e6c79856285cbf94ae9b25a1ac214d03949eda51c867. One approved GET retained artifact15912151934 in RAM25484 before validation: ZIP732B SHA2b1f3791dce64d9433b7f2749ae6cea57b09cccedd5839032b404ba39f04d7af; exact sole member native-sidepanel-feasibility.json1298B SHA22a458398baf761678b3992eefd87ff7c14c395e86624244414d8dacd86df193. Never refetch/export this artifact.

Launch and all five manifest values pass. Chrome SIDE_PANEL1 still has supported Page0 at native-page. Context/artifact/source/group cleanup observations pass; browserExit1/ValueError and feasibility/native/release remain false. Both optional capability branches are invalid with null counts, unobserved visibility/focus and no detach fact. This does not prove which branch rejected input or that either API is unsupported. The source's shared window-ID guard can return that pair before either query, although extension-scoped Target.getTargets does not use a window ID. The historical runtime window value and exact rejection branch remain unknown.

The correction separates extension-ID and native-window validity. CDP stays extension-scoped. The existing foreground options Page first reads public chrome.windows.getCurrent; after validating that private RAM-only reply and rechecking the same shared deadline, a second read-only evaluation calls getViews with that foreground window. No late foreground reply can start the second query. Raw IDs/URLs/title/content/error text never enter the public receipt. Only fixed validity/rejection/query-entered/nullable equality labels join the existing bounded counts/status. Unknown RPC progress remains nullable. The shared at-most1000ms slice, remaining monotonic180000ms case-body deadline, Playwright180000ms and process240s limits remain exact.

### Scope correction Stage 1: Independent input controls
**Goal**: Prove the unnecessary CDP/window coupling and stale-window filtering before implementation.
**Success Criteria**: Actual JS failed-Page boundary under invalid native metadata still ought to census the owned extension; getViews must use independently derived foreground metadata. Original error identity and Page0 remain explicit.
**Tests**: Fixed actual JS VM seams and exact Python schema/privacy controls; no browser/app/SDK/server/loop/socket execution, artifact fetch or clock-based native claim.
**Status**: Complete for the permitted source controls

### Scope correction Stage 2: Bounded public observations
**Goal**: Separate input admission and derive the foreground view scope through the existing options Page.
**Success Criteria**: Strict noncoercing labels, one owned CDP session/query/detach, no getViews after a late foreground reply, no late receipt mutation, same optional/overall budgets, all original native gates/error unchanged.
**Tests**: Valid/invalid/missing/negative/type/foreign scope; missing/failed APIs and malformed replies; entered/unknown query facts; equality false/null; privacy/expiry/ownership/error controls.
**Status**: Complete for the source candidate; actual public-API capability remains unknown

### Scope correction Stage 3: Preserve and freeze
**Goal**: Freeze exact spec/projector/controls/plan/task bytes for independent review before publication.
**Success Criteria**: Original complete case/15 direct expects/polls/cleanup and24 original test methods exact; only diagnostic-specific former guard expectation changes. Scope syntax/Ruff/Black/rawBandit, meaningful inverse negatives, canonical record/history preservation and frozen hashes recorded honestly.
**Tests**: Complete standalone pure module with existing owned Node VM only; fixed source/inverse/static checks. No hosted rerun or publication in this task.
**Status**: Complete for candidate handoff; independent ACTUAL/index review and later hosted qualification remain open

ADR assessment remains **no new ADR required**: optional closed diagnostics only. Existing original-input/provider/native/protocol/release gates remain OPEN; only root independent ACTUAL/index review can admit later semantic TEMP publication.

### Scope correction verification and limitations

Private evidence directory: `/private/tmp/task127-foreground-scope-uth5t_1z`. Only the existing spec, Python projector, pure control module, this plan and official127 change. Workflow and application source stay exact.

- Before implementation, three new actual-boundary/schema controls gave **3 FAIL,3 tests,.044s,natural1**: invalid native-window metadata suppressed CDP; a different foreground window caused stale native-window view filtering; the old projector rejected the new closed schema. These are controlled source defects, not proof that the consumed3c19 run took the same branch.
- First postimplementation complete expansion:42 tests,1 former diagnostic expectation failed,.861s,natural1. That old missing-native-context test required CDP suppression; its corrected expectation requires observed extension census plus invalid-native-window/unknown-equality labels, while retaining original-error identity. This intentionally corrects that diagnostic assertion; every original native gate stays exact.
- New malformed-label controls exposed three unhashable-type errors in one test/.001s. Type checks now precede closed-set membership; the same control passes. The first private selection used the wrong test class and is retained as a setup error, not meaningful RED. One patch-context miss made no write or execution.
- Intermediate49PASS/1.228s is superseded, not added. An independent contradictory-receipt control then gave **1 FAIL,1 test,.000s,natural1** when a valid foreground window claimed its query never entered. The projector now requires entered-query proof for valid/failed foreground replies and refuses that receipt.
- **Final complete module:50 PASS,1.219s,natural0**, no warnings/skips/deselections;63 owned fixed Node VM children. All receipts show zero forbidden imports or app/browser/SDK/native-worker/thread/socket starts. Node's ordinary process/microtask execution is the explicitly approved inert seam, not application or native timing qualification. No actual Chrome API, Page, SDK, backend, server, listener, asyncio loop or provider is run locally.
- Five separate one-change copied-source inverses each fail their one real control, natural1: restored native-window/CDP coupling `.020s`; stale native-window view filter `.020s`; removed post-window-expiry guard `.020s`; changed original-error rethrow `.040s`; no-op detach `.022s`. These fail by assertion rather than setup error and are not successful tests added to the50.

The closed observation adds strict boolean extension/native-window input validity. CDP records only entered-query/rejection labels plus its former bounded counts/detach facts. Views record foreground validity, nullable entered-query/window-equality labels and input rejection, alongside former bounded view/visibility/focus facts. Missing APIs and failures remain separate from malformed inputs; lost RPC progress stays null. Foreground IDs are returned privately into Node RAM, validated, used once for the second read-only evaluation and never copied into a receipt. The source does not attach, activate or drive any target/window/document. An invalid native window no longer blocks extension census; a mismatched foreground window is recorded false without changing the original native window identity assertion.

Source preservation is mechanically checked in `preservation.json`: replacing only the helper block restores the entire CJS baseline, and the **whole original browser case is byte-exact**, including15 direct expects,2 polls, focus/window/document/target checks, exact original error and complete cleanup. Replacing only the Python optional projector restores its entire baseline. Tests have a whole-byte inverse after restoring the two data/VM helpers, the one explicitly corrected diagnostic method and removing the11 new methods. All24 original admission/launch/manifest test methods remain exact;38 of39 baseline test methods are AST-exact. Workflow remains SHA2562733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1.

Configured baseline/current Ruff0, Black1200 for both Python files, syntax-only compilation0 and Node syntax0. Actual unchanged scoped quality analyzer reports no baseline/current offenses; no detector/baseline write or whole-repository claim. Raw Bandit stays **8 LOW** (2B404+6B603), natural1 both,0 MEDIUM/HIGH/errors/skipped checks/new findings/new suppressions. The existing fixed shell-free Node subprocess findings remain unsuppressed; no new executable seam is added.

Final source hashes: CJS913ca16796b4335bea81248aede4fa181bb0a93727f918fdadacbd6546c2d81e; Python605b4569f9a6e52517a8e3bfb156f189b60878c228eb7365a9b93cf4f625e98a; controls6755699518b9a1a251fa1a671de531af63fbdef5b0fc91c0bd6803180754191d. The private guard was extended with fixed copied-source inverse branches after the complete run; its complete-mode path/startup fences are unchanged, and receipts bind all three executed source hashes. Raw artifact15912151934 remains in reader25484, unchanged, with no export or refetch. Its old schema/facts are interpreted at3c19, not retroactively relabelled by this correction.

No hosted rerun, native/cold/product/protocol/provider/release qualification, new driver or publication is claimed. Root independent actual/index review precedes any later semantic TEMP publication. Original unavailable inputs, actual rejection branch, public target/window/focus access and every original native Page gate remain OPEN.


## Target context and public Page counts — bounded follow-up, 2026-12-05

Root approved this existing Task127 unit and recorded the association before edits. Latest dda capsule15921685371 is already consumed once: one matching sidepanel context, zero public Pages MATCHING the sidepanel URL, one CDP page target and one visible/focused extension view. Total public Pages, attachment-event handling and exact cause remain unknown. Observer CDP-session retirement is not native-target detachment. No consumed evidence will be fetched again.

Design: reuse the same existing `Target.getTargets` response for closed owned-target context-ID, attachment, subtype and same/different/unknown context counts against a uniquely identified owned options target. Add a separate optional `publicPageObservation`: synchronous URL-category and bounded lifecycle counts with lexical owned-listener cleanup. Raw IDs/URLs remain in RAM. The listener scope starts after validated extension identity and ends before original context cleanup. Every original scenario assertion, poll, error, source/artifact/cleanup check and budget stays intact. Positive optional observations cannot replace the original Page/document/window/target requirements.

ADR required: no. This adds content-free observations to the existing diagnostic and changes no durable browser, ownership, admission or product rule. ADR042 browser admission and ADR059/084 tracking remain governing; accepted rationale is unchanged.

### Stage 1: Genuine observation/schema RED
**Goal**: demonstrate absent target facts, public Page observation and closed schema using actual helpers.
**Success Criteria**: assertion RED on the unchanged helpers, with no app/browser/SDK/FFI/server/loop starts; original50 control-method ASTs snapshotted.
**Tests**: fixed Node VM and stdlib controls only; invalid/malformed/ambiguous metadata stays distinguishable.
**Status**: Complete

### Stage 2: Minimal synchronous observations
**Goal**: add bounded target aggregates and an owned public Page listener/snapshot scope.
**Success Criteria**: same existing CDP response; no new CDP call, attach, activate, tab, private hook, wait, permission, profile or budget change. Cleanup removes only owned listeners, preserving the original failure object.
**Tests**: RED controls GREEN; context, URL, lifecycle, cleanup and privacy negatives; optional positives never qualify matchingPage0.
**Status**: Complete

### Stage 3: Preservation, security and independent handoff
**Goal**: freeze only spec/projector/control/this plan/canonical Task127 after scoped verification.
**Success Criteria**: all50 old test-method ASTs and15scenario expects/2polls retained; whole-source inverses, static/security/quality results, honest local/hosted limits and five-file manifest. Root independently reviews actual and index before publication.
**Tests**: full pure control module under the previously approved guarded Node/stdlib profile; no real browser/app/SDK/model/native/FFI/server or Actions GET. Hosted Page/actionability qualification remains OPEN.
**Status**: Complete

### Target/Page-count verification and handoff limits

Private evidence directory: `/private/tmp/task127-target-page-counts-r6gpzvlp`. The five-file baseline was snapshotted after Root's official association note, including all50 prior control-method ASTs. Only the existing spec, projector, control module, this plan and official Task127 change. Workflow and immutable application5ed are unchanged.

The same existing `Target.getTargets` response now supplies14 closed aggregate fields. For each owned sidepanel target, context-ID presence/validity, strict attachment booleans and subtype presence/shape are counted. Context equality is compared only with exactly one owned options **page** target having a valid bounded context ID. Absent, ambiguous, malformed or non-page options references leave every comparison unknown. No target ID, context ID, subtype string, URL, title, document or error text is exported. There is no added CDP query, attach, activation or browser-private hook.

`publicPageObservation` is independent of CDP and extension-view observations. It snapshots only synchronous public `Page.url()` categories: matching sidepanel, owned options, empty/pending and other, plus total current Pages. Unique previously seen sidepanel Pages, unique observed close notifications and bounded Page-event notifications describe the owned observation interval. A mainframe-only navigation listener updates the seen count; it neither reads subframe URLs nor waits. Current and lifetime tracking are capped at16. Failure, malformed data or a bound breach projects `status=invalid` with null counts. Those counts are observations, not actionability, complete event-delivery or browser-resource retirement proof. Listener cleanup records only removal attempts for these exact owned callbacks, before the unchanged original context close. It does not remove the original error listeners or change context cleanup.

- Genuine initial RED: **3 assertion FAIL /3 tests /.045s /natural1**, zero errors/skips/forbidden-import attempts,2 fixed owned Node VM children. The old source lacked target facts, the synchronous public-Page helper and its closed schema. An additional non-page options-reference control subsequently gave **1 assertion FAIL /1 test /.088s /natural1**; the minimal type guard now leaves that reference invalid/unknown. Its genuine stdout/stderr are retained. The per-selection input-hash file was overwritten by its later GREEN; the pre-guard CJS hash and unchanged control/projector hashes are recoverable from retained adjacent snapshots and explicitly labelled as reconstructed in the private receipt. This is not a native/browser causal proof.
- First full expansion:53PASS/1.284s, superseded by62PASS/1.917s after negatives. The postformat run62PASS/1.935s is also superseded. **Final source:62 PASS /1.882s /natural0**, zero errors, warnings, skips, deselections or guard attempts;90 fixed owned Node VM children. All50 prior test methods are included and AST-exact. These are62 unittest methods, with finite subtests; they are not62 real browser cases.
- Negatives cover missing/ambiguous/invalid/non-page options references; absent/malformed/different native contexts; strict attachment/subtype values; foreign getters; bounded target capacity; duplicate Page notifications; subframe exclusion; late URL snapshots; URL getter, partial registration and listener-removal faults; duplicate current Pages; and current/lifetime limits. Schema controls reject missing/open/raw fields, booleans masquerading as counts, nonintegers, overflows, inconsistent partitions and invalid cleanup. The owned fake event emitter preserves an unrelated listener and checks every created Page for owned listener removal. No installed module or public API implementation is fabricated.
- The extended optional-positive receipt first passes the original native validator with matchingPage1; changing only the original matchingPage count to0 still raises. A positive CDP observation, focused extension view or public Page observation cannot substitute for any original native identity/actionability assertion.

The local guard permits stdlib and the existing fixed Node VM child envelope only; it refuses app/SDK imports, socket/FFI/DB/asyncio starts, other processes and thread starts. The Node VM is a trusted checked-in source seam, not an untrusted-code sandbox. No real browser, Playwright runtime, application, SDK, model, backend, server, native call or hosted workload was started. No Actions/log/artifact GET, install, retry or Git mutation occurred.

`preservation.json` proves whole-byte inverses for all three source files to CJS913ca167..., projector605b4569... and controls67556995.... The browser scenario has an exact byte inverse after removing only observer declaration/start/finalization insertions; all15 original expects,2 polls, user gesture, Page/document/window/target checks, original failed-poll error, resource hashes, cleanup, optional<=1s remaining budget,180s case and240s wrapper limits remain exact. All50 original method ASTs and task criteria are unchanged. Workflow remains SHA2562733746a05eca171013958468a92d09cac4845f396b8ea5e7fbe240927070bc1.

Baseline/current configured Ruff0 and stdin-only Black1200; Python3.12.13 compile-only checks2files0; Node syntax0. The actual unchanged scoped quality analyzer reports no baseline/current offenses; its fixed static projection omits only the logger import and CLI entrypoint, with no detector/baseline change or whole-repository claim. Raw Bandit8LOW→9LOW: unchanged2B404,6→7B603;0 MEDIUM/HIGH/errors/skips/nosec. The new generic LOW subprocess finding is the explicitly owned, shell-free fixed Node VM envelope with a5s subprocess bound and controlled input/argv; it is retained unsuppressed for independent review. No security threshold, baseline or suppression changes.

Source SHA256: speca098dde78445c9f9259c290834eb1339d213d27a6ceb7008ca89d20ac87727c4; projector8dea6d1fea1a26c5923dbfc35ea0f8d6a21507601f0b3f8f004bd9d8ea02c985; controls3f5d815e77d6d00322f12faba3e5832d1d4ab1835a6ddf8482c1067dce90fc66. Final five-file manifest is frozen privately for Root's independent actual/index review. No publication or new hosted result is claimed. Original native Page/actionability, protocol/provider/cold/product/release qualification and the cause of the consumed dda observation remain OPEN.

### Root review correction: reject the unsupported colon URL category

Root identified that the candidate classified literal `:` as empty without a source-bound reason. Pinned [Playwright1.65.1 frames.ts](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/frames.ts#L486) initializes a Frame URL to the empty string; its dummy frame ID is `<dummy>` at line109. The exact source provides no basis for the special colon exemption. The reviewer explicitly approved removing only that exemption and adding one meaningful actual-helper negative. Empty observations now mean the empty string or an `about:blank` URL; literal `:` follows the malformed-URL refusal path, giving invalid status and null counts.

Against the unchanged frozen speca098dde..., the new actual-helper colon control gave **1 assertion FAIL /0.021s/natural1**, zero errors/skips/guard attempts and one fixed owned Node VM child. After the one-line removal, the same control gave **1PASS/0.021s/natural0**. It checks invalid/null counts, no waits, exact owned listener removal while preserving the unrelated listener, stable finished observation, privacy and refusal by the unchanged native validator. **Final complete module:63PASS/1.882s/natural0**, zero errors/skips/deselections/guard attempts,91 fixed owned Node VM children and restored import hook. All50 original methods and all62 methods from the first frozen candidate are AST-exact. The original15 scenario expects,2polls, primary failed-poll rethrow, all native verdicts/source/resource/cleanup guards and every budget remain unchanged.

Only the CJS colon predicate, its fixed control input and one new test method change relative to manifest65030b29bc80f752f5834e87cb531f626b260b9a2b4369ac0a753fb14ee33efc; the Python projector remains byte-identical. Exact byte inverses recover both that frozen candidate and all three original pre-unit source baselines. All original65030 manifest/proof bytes and hashes are preserved. New red-colon, green-colon and full-colon input-hash receipts have distinct names under `/private/tmp/task127-target-page-counts-r6gpzvlp/colon-correction`, with no overwritten selector receipt.

Affected controls retain Ruff0, stdin Black1200, Python3.12 compile-only0, Node syntax0 and scoped quality0 new offenses. Raw Bandit stays9LOW/0MEDIUM/HIGH/errors/skips/nosec, with the same existing finding fingerprints and no new process boundary or suppression. Task history/status/criteria/description/final-summary ownership stay intact; only this correction note is appended officially. The successor manifest is separately named `frozen-candidate-manifest-colon-correction.json`; the first candidate remains historical and unmodified. New source SHA256: spec0cad4e70c50e637e42dd756a9ea794f39e9ab21ad97c285f83ca10cfbe16b8c2; unchanged projector8dea6d1fea1a26c5923dbfc35ea0f8d6a21507601f0b3f8f004bd9d8ea02c985; controls329f2135d9bed0e4de6fe3c71a72cbf06ea6336ea1b1c83c982fa25fb4cd449b. Root independently reviews the successor before publication. No actual browser, app, SDK, native, DB, server, model, network evidence GET, install or Git mutation occurred; no historical hosted cause or new native qualification is inferred.
