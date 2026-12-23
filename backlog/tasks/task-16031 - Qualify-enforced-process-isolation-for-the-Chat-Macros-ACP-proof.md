---
id: TASK-16031
title: Qualify enforced process isolation for the Chat Macros ACP proof
status: Done
labels:
- acp
- chat-macros
- isolation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 1 prerequisite for TASK-13379 under ADR-136. Native OpenCode 1.19.6 runs in the restricted stdio preflight, but failed to initialize in three attempts to enforce per-agent Landlock process I/O. Find one exact agent/runner/backend configuration that both starts the candidate and independently enforces the approved prompt-only restrictions. Do not enable a linked runtime or start Stage 2 from this task alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reviewed and pinned launch configuration initializes and completes a real ACP turn with a synthetic provider.
- [x] #2 Negative tests exercise blocked agent-local unrelated reads, writes and exec plus arbitrary egress; provider channel and necessary runtime assets remain narrowly available.
- [x] #3 Record exact executable/image/policy identities and both successful and denied outcomes; preserve exact-resource teardown and isolation of the host and unrelated sessions.
- [x] #4 Hand the reviewed configuration and reproducible command back to TASK-13379 for the full nine-check Jobs/API runtime proof, or record the bounded stop reason.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR for qualification against the existing ADR-136 isolation rules. Reassess if a candidate requires a durable new boundary.
2026-12-04: requester authorized the next Stage 1 qualification attempt with subagent-driven development. Reuse the approved ADR-136 proof boundary, validate one pinned configuration, and keep Stage 2 unstarted until the full TASK-13379 runtime gate passes.
Stopped at requester direction; draft handoff in Docs/Development/CHAT_MACROS_ACP_STAGE1_HANDOFF.md. Linux scratch turn succeeded with narrowly allowed process/cgroup metadata and trusted inline provider config. Authenticated composition failed with owner_api_probe_failed. Landlock integration is unfinished and review found proof-only AuthNZ configuration and lifecycle issues; no check certification or Stage 2.
2026-12-04 Stage 1 qualification complete (commit 70acc1830f): qualified pinned Linux arm64 Landlock backend (docker_linux_arm64_landlock, Landlock ABI 8 + Docker --network none, read-only root, unprivileged UID, --cap-drop ALL, no-new-privileges, no-exec tmpfs) on image sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9 with baked opencode 1.19.6 (sha256 0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567) and tldw-agent-acp 0.1.0 (sha256 e1b0cf5c02eb6464a8b97984903a60d541de6f699a58e269ac3609d52f1a8a00). Traced ServeError to OpenCode internal ACP loopback server; pinned --pure --hostname 127.0.0.1 --port 17380 --cwd /tmp/workspace with Landlock TCP_CONNECT only for 127.0.0.1:17379 (synthetic provider) and TCP_BIND|TCP_CONNECT only for 127.0.0.1:17380. Verified 16/16 negative and positive canaries (12 EACCES Landlock controls including /tmp/workspace write denial and /bin/sh + /bin/true exec denial, ENETUNREACH for 192.0.2.1:17379, 3 positive controls) and authenticated canary token stripping before os.execve. Integrated into the full 9-check Jobs + AuthNZ API proof (launch_fingerprint a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27, exit 0, stage1_verified, 9/9 checks true, 42/42 observations true, 0 leaked containers/sockets, checkout session_encryption.key unchanged). macOS Seatbelt remains rejected and uncombined. Verification: 141 isolation tests + 417 Stage 1/Chat Macros/ACP/smoke regressions (558 total passed), Go tests/vet/local build passed, Ruff clean, Bandit 0 findings. ADR assessment: no new ADR required; governed by Docs/ADR/136-chat-macros-acp-history-only-restore.md. Hard stop respected: no production profile enabled and Stage 2 not started.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Qualified Linux arm64 Landlock ABI 8 + Docker --network none isolation for pinned opencode 1.19.6 + tldw-agent-acp 0.1.0 (launch_fingerprint a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27), verified 16/16 negative/positive canaries and full 9-check Stage 1 proof pass (commit 70acc1830f). Handed verified config to TASK-13379; Stage 2 unstarted.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
