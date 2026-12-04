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
**Status:** Not Started

No local brew/pip install, service/listener, browser, application import, model,
network request, CI retry or Git/index/ref mutation was performed. Original observer
overhead and historical causes remain explicit unknowns. A passing observed run is
not an unmodified native/full-owner/full-CI qualification.

ADR assessment: no new durable rule; reuse the existing temporary diagnostic and
native CI prerequisite contract. ADR-059/084 continue to govern task tracking.
