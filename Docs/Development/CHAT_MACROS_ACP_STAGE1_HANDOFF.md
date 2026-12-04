# Chat Macros ACP Stage 1 Draft Handoff

Work was stopped at the requester's direction. This draft preserves the
in-progress changes for another session. Do not merge or start Stage 2: no
configuration has passed all nine checks. Tasks: TASK-16031 (isolation
qualification) and TASK-13379 (Stage 1 proof). Governing decision: ADR-136;
no new architecture decision was taken.

## Measured State

- The previously reviewed isolated Jobs smoke ran OpenCode 1.19.6, received the
  synthetic stream, acknowledged close, and verified exact Docker container
  absence. It did not exercise the authenticated API.
- Linux diagnostic: traced the earlier Bun abort in the disconnected container.
  Narrow read access to the process's own `maps` and `cgroup` files and the
  container's `cpu.max`, `memory.max`, and `memory.high` allowed ACP session
  creation. The bind-mounted provider config was denied; supplying the same
  pinned settings via `OPENCODE_CONFIG_CONTENT` allowed a real streamed turn and
  close. The shell-exec and unrelated-read controls still failed with EACCES.
  This scratch launch did not establish the full write/egress or lifecycle gates.
- macOS Seatbelt denied the synthetic unrelated reads, writes, exec, fork, and
  network connections, but both OpenCode 1.19.6 and 1.15.7 returned downstream EOF
  before a prompt. Do not combine these results with the Linux candidate.
- The new separate AuthNZ API fixture passed local synthetic tests. The first
  composed authenticated run with a real Jobs-owned agent stopped with
  `owner_api_probe_failed` after runner creation. Close and exact container
  absence were verified. Do not count API attachment or prompt as demonstrated.
- Before the stop: 77 harness/smoke tests and 75 AuthNZ/owner/stdio tests passed.
  Ruff, scoped Bandit and whitespace checks passed on those slices. The new
  `acp_proof_isolation.py` and its tests are the interrupted subagent draft:
  they are not wired into the live harness, reviewed, or controller-verified.

## Open Review Findings

1. **P1, worker configuration:** `UsersDB(pool)` uses global AuthNZ settings
   even with a scratch pool. Confine the worker's AuthNZ configuration and data
   paths before imports; reproduce starting outside pytest. This is a candidate
   cause of the live failure, not a confirmed diagnosis.
2. **P1, API key file:** supply an independent ephemeral session-encryption key
   through the proof bootstrap pipe. The default key fallback can access or
   mutate the checkout's session key. Do not rerun the composed probe until
   both P1 findings are addressed.
3. **P2, lifecycle:** fence owner admission on the shared deadline and close the
   owner before waiting for the API child. Track the private socket directory
   for scoped recovery. Bind the session receipt to the live Jobs UUID, owner
   and lease or epoch; recheck current lease before dispatch.
4. **P2, negative cases:** require the live wrong-user request to yield
   `403 inaccessible_owner`, not merely `401`. Add true account-state changes,
   owner loss and recovery, and preserve stable failure phases in evidence.

After review fixes, qualify one exact configuration with independent negative
controls, integrate the Linux policy into the isolated Jobs/API harness, and
prove actual bootstrapping, the producer turn barrier, scoped teardown, owner
loss and a usable unaffected parent. Keep the smoke exit nonzero until all
nine checks are measured on that configuration. No production linked endpoint
or Stage 2 work was enabled. A human-written Change Summary is still required
before any eventual merge.

## Local Replay Artifacts

Artifacts remain on the original machine. Keep raw traces, temporary AuthNZ
files, and executables out of Git.

- Linux scratch recipe and successful trace:
  `/tmp/chat-macros-acp-13379.D8R0GXuK/linux-syscall-diagnostic.qJctRJfw/`
  (`runtime/` and `inline-config-stdout.txt`). Baked Linux arm64 image:
  `sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9`.
- Failed composed run: `/tmp/chat-macros-acp-13379.D8R0GXuK/auth-preflight-16031.json`.
- Seatbelt replay and exact policy record:
  `/private/tmp/task16031-seatbelt.RHL4K72y/RESULT.md`.
