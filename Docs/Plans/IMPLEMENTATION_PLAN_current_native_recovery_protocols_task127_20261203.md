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
