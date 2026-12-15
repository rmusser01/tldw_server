# Chat Macros ACP Stage 1 Handoff & Completion Record

Status: **Stage 1 Complete** (Draft PR #4388 remains in draft; do not merge or
start Stage 2 in this session). Tasks: `TASK-16031` (Done — isolation
qualification) and `TASK-13379` (In Progress — Stage 1 real-runtime proof
passed; Stages 2–5 unstarted). Governing decision:
[ADR-136](../ADR/136-chat-macros-acp-history-only-restore.md); no new
architecture decision was taken.

## Measured State (Superseding Interrupted Handoff `5c92f4ee91`)

- **Linux ARM64 Landlock isolation qualified (`TASK-16031`):** Traced the
  remaining `ServeError` inside the pinned image
  `sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9`:
  `opencode 1.19.6 acp` binds an internal loopback HTTP server and connects to
  it for `session/new`. Pinning `--pure --hostname 127.0.0.1 --port 17380 --cwd /tmp/workspace`
  under Linux Landlock ABI 8 + Docker `--network none` with `TCP_CONNECT` only
  on `127.0.0.1:17379` (synthetic provider) and `TCP_BIND|TCP_CONNECT` only on
  `127.0.0.1:17380` (OpenCode internal ACP server) passed all 16 negative and
  positive in-process canaries (`EACCES` on unrelated reads, writes including
  read-only `/tmp/workspace`, and `/bin/sh` + `/bin/true` exec; `ENETUNREACH`
  on `192.0.2.1:17379`) and ran real multi-turn OpenCode ACP sessions. macOS
  Seatbelt remains rejected and is not combined with the Linux candidate.
- **Full nine-check Stage 1 proof passed (`TASK-13379`, commit `70acc1830f`):**
  `acp_certification_smoke.py --agent-profile opencode --macro-runtime-proof --run`
  exited `0` with `status: "passed"`, `reason: "stage1_verified"`,
  `isolation_abi: 8`, `launch_fingerprint`:
  `a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27`, all 9
  required checks `true`, and all 42 direct observations `true`. Full candidate
  digests, observations, and independent teardown checks are recorded in
  [CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md](CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md).
- **Verification:** 558 Python tests passed (122 socket-binding + 436
  non-socket/Chat Macros/ACP/smoke, including `test_macro_executor.py` verified
  `42 passed` standalone), Go ACP/config tests + `go vet` +
  `./scripts/verify-local-build.sh` passed, Ruff check/format clean on all 15
  touched `tldw_Server_API/` files, Bandit 0 findings on all changed production
  and test files (`-s B101`), and `git diff --check origin/dev...HEAD` clean.

## Resolved Review Findings

1. **P1, worker AuthNZ isolation (fixed):** Worker process pins
   `TLDW_ENV_FILE`, `TLDW_ENV_FILE_EXCLUSIVE=1`, `AUTH_MODE=multi_user`,
   `DATABASE_URL`, `USER_DB_BASE_DIR`, `JWT_SECRET_KEY`, and
   `SESSION_ENCRYPTION_KEY` to proof-only paths before importing
   `tldw_Server_API.app.*`. Verified running outside pytest.
2. **P1, API session encryption key (fixed):** Ephemeral Fernet
   `SESSION_ENCRYPTION_KEY` and `auth_key` are passed over the stdin bootstrap
   pipe only. Verified checkout `tldw_Server_API/Config_Files/session_encryption.key`
   SHA-256 and mtime remained unchanged after live runs.
3. **P2, lifecycle fencing & socket recovery (fixed):** Owner admission is
   fenced at the shared deadline, `OwnerServer` is fenced and closed before
   terminating/waiting on the API subprocess, private `0o700` socket dirs are
   persisted in `sockets.json` for fail-closed cleanup and `--recover`
   reconciliation, and `session.json` binds the acquired Jobs UUID, owner, and
   lease/epoch with current-ownership recheck before dispatch.
4. **P2, negative cases & failure phases (fixed):** Authenticated wrong-user
   probes require `403 inaccessible_owner` (`401` rejected); real AuthNZ
   account-state changes (`is_active=False`, `security_locked_at`,
   `credentials_valid_after`), owner loss, duplicate reserve rejection,
   exact-resource recovery without replaying create, and sanitized failure
   phases are verified in both automated tests and the live proof.

## Next Stage Boundary

Stage 1 is complete and verified. No production linked ACP profile, endpoint,
migration, or Stage 2 work is enabled in this draft PR. A human-written Change
Summary is still required before any eventual merge.

## Local Replay Artifacts

Artifacts remain on the test host and out of Git (keep raw traces, temporary
AuthNZ files, and executables out of Git):

- Passing Stage 1 proof evidence (commit `70acc1830f`):
  `/tmp/chat-macros-acp-13379.D8R0GXuK/stage1-proof-verified-04.json`
- Reviewed binaries directory:
  `/tmp/chat-macros-acp-13379.D8R0GXuK/jobs-reviewed-assets.B9cbNXEe`
- Baked Linux arm64 image:
  `sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9`
- Historical pre-fix traces:
  `/tmp/chat-macros-acp-13379.D8R0GXuK/linux-syscall-diagnostic.qJctRJfw/`,
  `/tmp/chat-macros-acp-13379.D8R0GXuK/auth-preflight-16031.json`, and
  `/private/tmp/task16031-seatbelt.RHL4K72y/RESULT.md`.
