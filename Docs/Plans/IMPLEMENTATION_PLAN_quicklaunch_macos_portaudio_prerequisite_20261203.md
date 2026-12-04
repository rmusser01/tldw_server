# Task95 macOS diagnostic prerequisite repair

Associated task: TASK-13260.278.18.83.95 (existing association; tracked record is
unchanged during this Native preparation). This follow-up fixes only hosted native
build prerequisites, not the original quick-launch health failure.

## Stage 1: Confirm the existing prerequisite contract
**Goal:** Match the frozen native CI macOS dependency recipe.
**Success Criteria:** Both existing Mac owners install PortAudio before Python deps;
inspect SDK/compiler and architecture-selected Homebrew include/link/pkg-config flags.
**Tests:** New pure workflow ordering/prerequisite control against the original
`faaee7b625e5a1d56abcf8bbcf68e9a4ef35f130` workflow.
**Status:** Complete

Root's once-consumed run47243951825 evidence attributes both failed dependency steps
to missing `portaudio.h` while building PyAudio0.2.14. Neither target test nor a phase
capsule ran. This does not explain either historical five-second health failure.
The frozen local setup-ffmpeg action selects clang/SDK and deployment target13.0,
validates the installed header, and exports CFLAGS/LDFLAGS/PKG_CONFIG_PATH from
`brew --prefix portaudio`; there is no hard-coded Intel/ARM prefix.

## Stage 2: Reuse the existing native action
**Goal:** Add only the missing prerequisite before Ordinary Python dependencies.
**Success Criteria:** `install-ffmpeg:false`, `install-portaudio:true`; unchanged
action implementation, observer, source5ed, original case, five-second health wait,
two-second probes,90-second launcher limit and300/signal watchdog.
**Tests:** Genuine new-control RED1FAIL/48deselected/0.09pytest seconds, followed by
full49PASS/3inherited warnings/no skips/errors/1.04pytest seconds/natural0.
**Status:** Complete

Only the workflow and pure test differ from faaee. Removing the five-line action
invocation restores the whole prior workflow byte-for-byte; removing the one new
test restores the entire original test AST. The materialized plugin remains
byte-exact SHA8235b134c2f13204a67b3e61355763970442b531bd8614169adc66d937d476bd.
Configured Ruff/Black and cached actionlint pass. Raw Bandit exits1 with68LOW
(63B101,2B404,3B603),4MEDIUM B102,0HIGH/errors. The five added LOW findings are test
assertions; the existing four trusted test-execution MEDIUM findings retain root's
disposition and remain unsuppressed.
No new suppression, threshold, detector or baseline change.

## Stage 3: Root review, publication and hosted qualification
**Goal:** Freeze for root's existing temporary-branch window and new hosted evidence.
**Success Criteria:** Root checks the exact source hashes and publishes normally;
actual dependencies and target outcomes remain unqualified until that execution.
**Tests:** Root-owned hosted Mac312/313 cells, not a local install or native replay.
**Status:** In Progress

Root completed actual-source and final-index review, then published the combined
13-file diagnostic unit as fd92dfafab77b4276946c62f03106b8814a07f1e (parentfaaee),
patch132242B/SHA4f0e71e7a09ac0d47a9490f7651000612d844ebdfcc4f6af67e2b452680f8be4.
Remote identity was verified and all17 Native checkpoint paths restored byte-exact.
New Mac run47257923337 was created once, push/attempt1, last observed QUEUED.
No target-case, dependency or capsule result is claimed; original actual-outcome
criteria and historical health causes remain open.

No local brew/pip install, service/listener, browser, application import, model,
network request, CI retry or Git/index/ref mutation was performed. Original observer
overhead and historical causes remain explicit unknowns. A passing observed run is
not an unmodified native/full-owner/full-CI qualification.

ADR assessment: no new durable rule; reuse the existing temporary diagnostic and
native CI prerequisite contract. ADR-059/084 continue to govern task tracking.

## Repaired-candidate qualification pin after Native publication

Temporary-branch integration correction: the new pin control initially read the
diagnostic branch's application working file, which intentionally remains frozen
at 5ed. Its genuine temporary-branch RED failed at the fixture hash (1 failed,
0.16 pytest seconds). The control now reads the exact immutable repaired commit
through the existing read-only Git-show pattern. It changes no application file,
observer runtime, expected hash, assertion, timeout or hosted checkout.

Root normally published the independently reviewed Task131 fixture correction in
Native commit 3331d33256e26caf115e64661ddcbb6c5ac55af8, parent fe2854,
tree cf20ae713b86fb7cb466c5a19a199e78dd35d0b4. The earlier original-5ed
Mac312/313 diagnostic cells both failed at the observed FQDN/setup boundary;
the external resolver cause and observer effects remain unresolved. Those
failures stay failed. Their supplied receipts are retained in canonical95/131;
this preparation reads or refetches no hosted log/artifact.

The proposed new Mac diagnostic application checkout and final source guard
both pin that actual repaired Native commit. The helper's SOURCE_SHA pins it,
SOURCE_HASHES pins the exact fixture module c1b25be680c36d10b9c32fb4462e07e32b9db6cf8e5fd5cac97ca6433cdcda84,
and FAKE_HASH pins its actual generated literal
988833084035e366e84c5592270b74ffeebc997dffd2403efbaff7acbdbf8b57.
Immutable 5ed remains unchanged. Any future observed result qualifies the
repaired candidate only; it is never an original-5ed pass.

Only three helper constant assignments change. Inverting those assignments
restores the whole previous helper AST; replacing only the workflow's two
commit refs restores its previous bytes. The observer runtime, original case,
5-second health wait, 2-second probe, 90-second launcher, 300/signal hosted
watchdog, two Mac cells, PortAudio/dependency ordering, admission, source and
observer checkout guards, metadata and failure/cleanup behavior are preserved.
The pure tests still read the original 5ed CI-owner commands explicitly to
prove that historical signal-watchdog and prerequisite contract.

The actual serialized-fixture pure test now supplies the TCPServer fake's
bound server_address, matching the published subclass. Its calls/phases expect
direct TCP bind/listen and actual 200, with no removed HTTPServer bind/FQDN
method. All other original test assertion ASTs are exact; separate legacy
HTTPServer DNS-observer, delegation, error identity and cleanup controls remain.
Only this test's calls/phase expected values change, and it retains its three
assertions including private-data nondisclosure.

A new exact candidate/hash/two-ref guard first failed on the old 5ed pin:
1 failed/49 deselected/3 inherited warnings/0.09 pytest seconds/natural exit 1.
The first repinned whole module passed 50 cases/3 warnings in 0.82 seconds.
Two new Ruff SIM300 operand-order findings were corrected without changing
the verdicts. Final stable whole module: 50 passed, no skips/errors,
3 inherited warnings, 0.88 pytest seconds, natural exit 0. This executes no
native server/socket/DNS/process, application/provider/model or install.
The pure tests use the project's unchanged 300/thread local watchdog; the
actual proposed hosted case still explicitly uses its original 300/signal.

Configured Ruff, Black and cached actionlint are clear. Raw Bandit baseline
is 68 LOW (63 B101, 2 B404, 3 B603), 4 MEDIUM B102; current is 74 LOW
(69 B101, 2 B404, 3 B603), the same 4 MEDIUM B102, no HIGH/errors, exit 1.
The six additional LOW findings are the new pin assertions. The four fixed
checked-in test-execution sites retain root's reviewed trusted-code disposition
and remain UNSUPPRESSED; this is not a zero-findings/security-green claim.

Only these four UNTRACKED paths are prepared: Mac workflow/helper/pure tests
and this own plan. No tracked Native record/plan/source changes, Git/index/ref
mutations, staging, publication, local install or hosted execution occurred.
Stage 3 remains In Progress for root delta/index review, normal temporary-branch
publication and actual repaired-commit Mac312/313 qualification. Actual hosted
GREEN remains OPEN; a passing observed case is not a full native-owner/CI pass.

Temporary integration verified all source reads against the pinned application commit. The first combined run exposed two further old working-file assumptions (2FAIL220PASS); no fixture verdict was changed. One read-only pure helper now supplies all three commit-specific reads, and the final Mac module passes50/1warning/1.24s. Other unchanged diagnostic controls106+58+8 passed in the combined run. Existing4MEDIUM B102 findings persist unchanged; the single extraLOW B603 is the fixed shell-free Git-show read, reviewed without suppression. Actual hosted repaired-candidate evidence remains OPEN.
