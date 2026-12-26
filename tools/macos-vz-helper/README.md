# macOS VZ Helper

This directory contains the first-party native macOS helper used by the
`vz_linux` sandbox runtime.

## Scope

The helper is intentionally narrow:

- `vz_linux` only
- local Unix-socket daemon
- owns `Virtualization.framework` lifecycle
- owns host readiness and runnable-template truth
- owns VM create, exec, status, list, and terminate operations
- stores per-VM ownership metadata supplied by the Python sandbox control plane

For each new VSock connection the helper acknowledges a `handshake` or
`reconnect` before accepting `ready`. A replacement connection starts with
no guest metadata. Replacement fails any outstanding request on the old
connection. The caller receives the result already delivered if a response
arrived first. The helper never retries a command automatically.

## Non-Goals

The first helper slice is not a generic macOS sandbox backend:

- no `vz_macos` support yet
- no `seatbelt` support here
- no second persistence layer for sandbox sessions
- no APFS clone execution path yet
- no automatic launchd installation or helper auto-upgrade yet
- no automatic orphan VM termination during admin repair; Python can request it only through explicit dry-run-first reconciliation repair, and only for helper VMs whose metadata proves `owner=tldw` and `runtime=vz_linux`

Python remains authoritative for sandbox admission, session identity, artifacts, and ACP
integration. The helper only owns runtime VM facts and control-plane operations.
Helper VM metadata is local control-plane metadata, not cryptographic attestation.
Legacy or manually created helper VMs without metadata are reported as unknown and skipped
by automated repair.

## Managed Helper Lifecycle

Use `tools/macos-vz-helper/scripts/vz-helperctl.py` for local operator workflows:

```bash
tools/macos-vz-helper/scripts/vz-helperctl.py check
tools/macos-vz-helper/scripts/vz-helperctl.py build
tools/macos-vz-helper/scripts/vz-helperctl.py start
tools/macos-vz-helper/scripts/vz-helperctl.py status
tools/macos-vz-helper/scripts/vz-helperctl.py restart-drill
tools/macos-vz-helper/scripts/vz-helperctl.py stale-socket-drill
tools/macos-vz-helper/scripts/vz-helperctl.py stop
tools/macos-vz-helper/scripts/vz-helperctl.py plist
tools/macos-vz-helper/scripts/vz-helperctl.py launchd status --dry-run
```

The command uses stable user-owned defaults under
`~/Library/Application Support/tldw/sandbox/macos-vz-helper/` and
`~/Library/Logs/tldw/macos-vz-helper/`.

`plist` prints LaunchAgent scaffolding by default and does not create runtime
directories unless `--create-dirs` is provided. It does not call `launchctl`,
install services, or auto-upgrade helpers.

`launchd` provides explicit operator actions for a LaunchAgent-managed helper.
Use dry-run first to inspect the `launchctl` command, then opt into plist
creation/loading only when intended:

```bash
tools/macos-vz-helper/scripts/vz-helperctl.py launchd status --dry-run
tools/macos-vz-helper/scripts/vz-helperctl.py launchd bootstrap \
  --write-plist \
  --create-dirs \
  --dry-run
tools/macos-vz-helper/scripts/vz-helperctl.py launchd bootstrap \
  --write-plist \
  --create-dirs
tools/macos-vz-helper/scripts/vz-helperctl.py launchd kickstart
tools/macos-vz-helper/scripts/vz-helperctl.py launchd bootout
```

### Launchd Validation Drill

`launchd-drill` validates the launchd-managed helper path without making
launchd the default smoke lifecycle. Use it when an operator wants proof of
LaunchAgent bootstrap, kickstart, helper readiness, and bootout on isolated
runtime paths.

```bash
runtime_dir="$(mktemp -d "${TMPDIR:-/tmp}/tldw-vz-launchd-drill.XXXXXX")"
chmod 700 "$runtime_dir"
label="org.tldw.macos-vz-helper.drill.$$"
trap 'tools/macos-vz-helper/scripts/vz-helperctl.py launchd bootout --label "$label" --plist-output "$runtime_dir/${label}.plist" >/dev/null 2>&1 || true; rm -rf "$runtime_dir"' EXIT

tools/macos-vz-helper/scripts/vz-helperctl.py launchd-drill \
  --socket "$runtime_dir/helper.sock" \
  --log-dir "$runtime_dir/logs" \
  --plist-output "$runtime_dir/${label}.plist" \
  --label "$label" \
  --entitlements tools/macos-vz-helper/macos-vz-helper.entitlements \
  --write-plist \
  --create-dirs \
  --skip-smoke
```

Omit `--skip-smoke` and add `--bundle /path/to/canonical/bundle` to run the
real `vz_linux` host smoke through the launchd-managed helper. When
`--entitlements` is provided, the drill signs the helper after the
already-loaded preflight and before bootstrap so a failed signing step does not
leave a launchd service running. The checked-in entitlements template is the
least-privilege operator template and intentionally omits debugger attachment
entitlements such as `com.apple.security.get-task-allow`. Keep drill labels
isolated and plist paths private; the drill refuses to take over a service that
is already loaded before bootstrap because cleanup ownership would be
ambiguous.

These commands never run automatically from `plist`, `status`, `smoke`, or
server startup. They are operator-owned scaffolding and do not validate host
reboot behavior.

### Live-Session Launchd Restart

The manual host test below restarts its own LaunchAgent **after** a real guest
command. It requires a changed helper generation, replaces the stale session
VM, verifies guest stdout and exit status, then reuses the replacement VM for a
third command. This is separate from `launchd-drill`, whose initial kickstart
occurs before smoke execution. It does not reboot the host or restart an
operator's existing helper.

Run from the repository root on a prepared Apple Silicon macOS host with a
logged-in GUI user. Set `SOURCE_BUNDLE` to a canonical bundle containing the
current guest agent; never pass that source directly as the writable test image.
The test skips unless both real-E2E and launchd-restart opt-ins are set.

```bash
(
  set -eu
  umask 077
  source .venv/bin/activate
  swift build --package-path tools/macos-vz-helper
  python tools/macos-vz-helper/scripts/vz-helperctl.py sign \
    --entitlements tools/macos-vz-helper/macos-vz-helper.entitlements

  evidence_root="$HOME/Library/Logs/tldw/vz-launchd-recovery"
  install -d -m 700 "$evidence_root"
  evidence_dir="$(mktemp -d "$evidence_root/run.XXXXXX")"
  printf 'Retaining evidence in %s\n' "$evidence_dir"
  bundle="$(python tools/vz-linux-image/scripts/prepare-smoke-bundle.py \
    --source-bundle "${SOURCE_BUNDLE:?Set SOURCE_BUNDLE to a prepared canonical bundle}" \
    --store-root "$evidence_dir/image-store" --run-id launchd-recovery)"

  TLDW_SANDBOX_VZ_LINUX_E2E=1 \
  TLDW_SANDBOX_VZ_LINUX_LAUNCHD_RESTART_DRILL=1 \
  TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE="$bundle" \
  TLDW_SANDBOX_MACOS_HELPER_BINARY="$PWD/tools/macos-vz-helper/.build/debug/macos-vz-helper" \
    python -m pytest \
      tldw_Server_API/tests/sandbox/test_vz_linux_launchd_recovery_host_gated.py \
      -q -rs --junitxml="$evidence_dir/pytest.xml" --basetemp="$evidence_dir/pytest"
)
```

Acceptance requires **1 passed, 0 skipped, 0 errors**, not merely pytest exit 0.
`launchd-recovery.json`, the generated plist, and helper/serial logs live under
the pytest artifact tree. The receipt includes helper generations, VM IDs,
command output, and cleanup checks. Only the short private socket directory is
removed automatically after service absence and socket unavailability are
confirmed. Evidence and disposable disks are retained deliberately; remove that
run's evidence directory after review when it is no longer needed. Hard host
termination can bypass Python cleanup; inspect the receipt's unique label and
plist before any manual cleanup. Do not add this opt-in to scheduled CI.

### Reproducible Guest Failure Workflow

Use this explicit, manual-only command to prepare and run the capability-mismatch,
acknowledged-handshake readiness-timeout, guest protocol-version mismatch,
advertised-workspace mismatch, missing-agent startup, and initramfs boot-stall drills.
It also runs a negative control for each drill. Production guest code, normal
smoke behavior, and scheduled CI are unchanged.

Prerequisites: Apple Silicon macOS, the project Python environment (including
pytest-timeout), Go with this repository's agent dependencies already cached,
native `cpio`, an explicitly selected signed helper, and a known-good Debian arm64 bundle.
The bundle must use an ext4 `rootfs.img` and contain `e2fsck`, `debugfs`, `cmp`,
`sha256sum`, `sed`, `mv`, `/bin/sleep`, and `unmkinitramfs`. The manifest must name
a regular initrd with a simple filename, containing Debian's shell `/init` and
its normal early-userspace utilities. It must not be in use or modified by another process. Preparation
is offline: the command does not download Go dependencies or provision Debian.
Use the existing build/sign instructions above for the helper.

```bash
source .venv/bin/activate
# This parent already exists on a prepared macOS host; choose a new run name.
evidence_dir="$HOME/Library/Logs/tldw-vz-failure-$(date +%Y%m%d-%H%M%S)"
python tools/macos-vz-helper/scripts/vz-failure-drill.py \
  --allow-fault-injection \
  --source-bundle "${SOURCE_BUNDLE:?Set SOURCE_BUNDLE to the canonical healthy bundle}" \
  --helper "${HELPER_BINARY:?Set HELPER_BINARY to the signed helper executable}" \
  --evidence-dir "$evidence_dir"
```

The evidence directory must be new and its parent must already exist. The
workflow builds four **test-only Go overlays** and stages a test-only shell
launcher and initramfs wrapper. A separate disposable healthy VM prepares each artifact in an
**offline image-store clone**, verifies the installed bytes, and checks the
filesystem. The missing-agent installer also preserves and verifies the
original agent under a second path. The launcher records a fresh nonce and VM
ID in the guest workspace before withholding agent startup; its negative
control starts the preserved original agent through that same launcher.
Each test attempt gets fresh healthy/fault clones;
neither canonical nor prepared fault sources are booted. The command manages
its own direct helper with a unique private socket and PID file. It never
attaches to an existing helper, installs launchd services, or reboots the host.

Exit zero requires six passing live tests, six negative controls failing at
their specific execution assertions, no skipped tests, no cleanup errors, empty
VM inventory, closed disposable disks, helper shutdown, and unchanged source
boot-artifact/manifest/build-provenance hashes. This is not a full directory
inventory: unrelated files such as operator notes are outside the fingerprint.
An unrelated boot failure is not a successful negative control.

The missing-agent fixture replaces the guest executable in a disposable rootfs
with a shell launcher. A nonce-matched proof in the guest workspace must show
that its service started before the host accepts `guest_transport_timeout` as
the intended failure. No fault-VM exec may be dispatched, and helper and
session-control state must be empty afterward. The negative control boots a
separate clone of that same launcher, asks it to exec the preserved original
agent, and requires completed real execution. Healthy recovery then runs two
commands on one VM. This proves service startup and missing VSock connection;
it does not prove kernel boot-hang recovery or mount isolation.

The boot-stall fixture instead wraps initramfs `/init`, before mounting the rootfs
or starting the guest agent. The preparer reads the original `/init` from the
offline cloned initrd; the host preserves it in an appended aligned `newc`
archive. Rootfs and kernel bytes are not modified by this preparation. Each run
clone receives a fresh nonce and stall/continue setting. Its helper serial log
must contain exactly one marker matching that nonce, VM ID, mode, and
`stage=initramfs`. Missing, stale, unrelated, malformed or oversized proof fails
acceptance; a transport timeout alone is insufficient.

The positive test requires bounded `guest_transport_timeout`, no exec dispatch,
empty reusable control state, then healthy execution and same-session reuse.
The negative control boots the same wrapper in continue mode, executes the
preserved original `/init`, and must complete a real command before the intended
failure assertion. The workflow also checks VM inventory and disk handles,
stops its helper, and verifies unchanged canonical and prepared fault-source
hashes. Per-case initrd challenge changes are expected only in disposable run
clones. This proves an early-userspace stall, **not** arbitrary kernel-hang or
stalled Apple VZ start-callback recovery, host reboot recovery, or mount isolation.

The rootfs installers recover any pending ext4 journal on their **offline
disposable target** before raw `debugfs` writes. Only `e2fsck -p` status 0 (clean)
or 1 (corrected) permits installation; other statuses fail before writes. A
read-only filesystem check alone skips journal replay and can leave later boot
recovery overwriting freshly installed agent data or permissions. The final
read-only check and installed-byte verification remain mandatory.

The protocol fixture changes only the guest's initial VSock handshake version
to `999`, not the host-helper JSON protocol or guest capability metadata. A
fresh workspace challenge and proof identify the attempted version and VM;
the positive test additionally requires the helper's `guest_protocol_mismatch`
rejection before any exec dispatch. Its negative control changes only the test
challenge back to the supported guest version. The real helper validation stays
enabled, and completed execution with exact stdout is required to accept that
control. Each positive drill then proves healthy recovery and same-session reuse.

The workspace fixture changes only the handshake's advertised root to
`/workspace-mismatch/<nonce>`. Its actual workspace remains `/workspace`, and
protocol/capabilities remain valid. The helper's real returned metadata must
match that run's nonce; the runner must reject with only
`vz_linux_guest_agent_workspace_mismatch` before exec. The negative control
restores only the advertised root, with real admission still enabled, and must
execute successfully. This tests metadata admission, not mount isolation or
path-escape resistance.

Retained artifacts include `receipt.json` (including hashes of helperctl and
the image-store materializer), per-case `result.json`, JUnit and
guest receipts, build overlays/binaries/hashes, installation logs, helper/serial
logs, and image-store manifests/provenance. Treat these as private operator evidence;
review them before sharing. **Disposable rootfs/kernel/initrd payloads are removed
by default**, including after failed or canceled drills. Removal happens only
after canonical/completed prepared-source hash verification, confirmed VM/helper teardown,
and a fresh closed-handle check. `receipt.json` records final payload hashes,
removed filenames and any retention/cleanup failure. Bundle metadata, test
binaries, wrappers, logs and receipts remain; canonical inputs and older evidence
are never cleanup candidates. Partial copies are tracked before materialization.
Setup copies that fail before becoming prepared sources have no completed-source
baseline; their final payload hashes are retained before removal under the same
ownership and teardown checks. Interrupted final source verification retains
payloads, records the failure and still writes the final receipt.
Receipt rewrites are atomic. Allocation-time filesystem identities and final
payload size/change timestamps are rechecked before deletion. Directory handles
anchor each atomic claim into a private staging directory; a claimed replacement
is restored without overwriting newer names, or retained at the receipt's
`retained_path` if restoration fails. Replacement trees are not adopted as owned
bundles. Handled signals are deferred across claim/restore/unlink and
its deletion record. An interruption during one bundle's cleanup records a failure and
retains its remaining payloads while still attempting other safe allocations.

Pass `--keep-bundles` only when disk inspection or reuse is deliberately needed;
this retains all allocated boot payloads and records the override in the receipt.
Unknown safety checks, changed source hashes, invalid paths or deletion failures
retain affected payloads and make the run fail. Review the receipt before any
manual deletion. No background cleanup scans or removes previous runs.
A failure retains logs and returns nonzero; unavailable
cleanup checks are not reported as empty. Ctrl-C/SIGTERM and command timeouts
terminate the active build/test process group and reap its direct child before
helper cleanup (three-second TERM grace, then KILL). Signals arriving during
process creation coalesce into one cancellation after
child ownership is registered; later signals retain their normal behavior.
An installation error stays primary if preparer cleanup also fails, with the
cleanup diagnostic attached to the retained traceback.
SIGKILL, a host crash, or power loss can bypass cleanup. In that case inspect the
receipt's unique runtime/socket/PID paths and any `.payload-cleanup-*` staging
directory in an owned bundle before manual recovery. Never enable
these fault fixtures on a production guest or run this in scheduled CI.

### Native Payload Cleanup Test (No VM)

On macOS, explicitly opt in to tiny-file cleanup tests with the real
`/usr/sbin/lsof` and native filesystem claim/unlink operations:

```sh
source .venv/bin/activate
TLDW_TEST_NO_DOCKER=1 TLDW_SANDBOX_VZ_LINUX_NATIVE_CLEANUP=1 python -m pytest \
  tools/macos-vz-helper/Tests/test_failure_payload_cleanup.py::test_native_payload_cleanup_with_real_lsof \
  -q --override-ini=addopts=
```

An open file handle must retain every payload; the closed-handle control must
remove only the owned payloads while preserving canonical files, hashes and
provenance. These tests use synthetic source-verification and VM-teardown receipts;
they do not build images, start a helper, boot VMs or run Docker, and are not live
VZ/APFS image acceptance. They skip unless opted in on macOS. Once enabled,
unavailable `lsof` or denied host process access is a failure, not a skip.

The standalone tests below remain useful when operating an already isolated
helper or investigating one drill independently.

### Guest Protocol Mismatch Drill

The repository workflow above prepares the protocol fixture and runs both
controls automatically. For standalone diagnosis, the test entrypoint is
`tldw_Server_API/tests/sandbox/test_vz_linux_protocol_host_gated.py::test_vz_linux_protocol_mismatch_then_healthy_session_reuse`.
It requires `TLDW_SANDBOX_VZ_LINUX_PROTOCOL_DRILL=1` in addition to the normal
real-E2E opt-in, a fresh disposable protocol-overlay bundle in
`TLDW_SANDBOX_VZ_LINUX_PROTOCOL_BASE_IMAGE`, a separate healthy disposable bundle
in `TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE`, and an explicit isolated helper socket.
Use a helper rebuilt from this checkout so protocol rejection has its specific
diagnostic instead of the older `helper_internal_error`. The retained
`guest-protocol.json` records the challenged version/VM, failure, exec dispatches,
recovery/reuse output, and cleanup. Proof written before a handshake alone is
not acceptance: the specific helper rejection must also be observed.

### Guest Workspace Metadata Mismatch Drill

The workflow prepares this fixture and runs both controls. The standalone
entrypoint is
`tldw_Server_API/tests/sandbox/test_vz_linux_workspace_host_gated.py::test_vz_linux_workspace_mismatch_then_healthy_session_reuse`.
It requires `TLDW_SANDBOX_VZ_LINUX_WORKSPACE_DRILL=1`, normal real-E2E opt-in,
a fresh disposable overlay bundle in `TLDW_SANDBOX_VZ_LINUX_WORKSPACE_BASE_IMAGE`,
a separate healthy disposable bundle in `TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE`,
and an explicit isolated helper socket. The test writes a fresh challenge into
the fault VM's workspace before boot. `guest-workspace.json` retains helper
metadata, rejection, exec dispatches, public reconciliation and cleanup evidence.
Do not change the actual guest mount or remove `exec` capability to create this
fault: either would test a different failure or mask a broken workspace gate.

### Guest Capability Mismatch Drill

This manual test exercises the existing runner's required-capability gate. It
requires an isolated, operator-owned helper and **two separate disposable
bundles**: a healthy bundle and a test-only guest advertising
`["output_cap_v1"]` without `exec`. Removing the capability from the host-side
manifest is not fault injection: the metadata must arrive from the running
guest's VSock handshake. Keep the test guest's exec handler intact so an
accidental dispatch is observable.

Never install a test agent in the canonical bundle. Build a purpose-specific
test guest, install it into an offline image-store clone, then create another
disposable run clone for each attempt. Keep source and installed-agent hashes,
filesystem checks, and helper lifecycle receipts. Ensure adequate host free
space before preparing or booting images.

With that private helper already running:

```bash
TLDW_SANDBOX_VZ_LINUX_E2E=1 \
TLDW_SANDBOX_VZ_LINUX_GUEST_MISMATCH_DRILL=1 \
TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE=/path/to/healthy/run/bundle \
TLDW_SANDBOX_VZ_LINUX_MISMATCH_BASE_IMAGE=/path/to/missing-exec/run/bundle \
TLDW_SANDBOX_MACOS_HELPER_SOCKET=/path/to/private/helper.sock \
python -m pytest -q \
  tldw_Server_API/tests/sandbox/test_vz_linux_guest_mismatch_host_gated.py::test_vz_linux_rejects_real_guest_missing_exec_then_runs_healthy_session
```

The test removes its own sessions/VMs and writes `guest-mismatch.json` under
pytest's artifact directory. The caller remains responsible for stopping its
helper and retaining the receipt. A passing run proves capability rejection,
no dispatch or reusable state for that guest, followed by healthy execution and
session reuse on the same helper. It does not prove protocol-version rejection
or host reboot recovery. Missing prerequisites/skips are not acceptance.

Local live acceptance was recorded on 2026-09-13, including a negative control
that caught actual guest execution when the runner gate was bypassed. See
`Docs/Sandbox/vz-linux-prepared-host-evidence.md` and TASK-13243.3. A low `df`
free-space value alone is not a definitive capacity check on macOS: account for
reclaimable capacity and verify the actual write path before declaring a blocker.

### Guest Readiness Timeout Drill

This separate manual drill verifies a guest that has booted and completed its
VSock handshake but never sends `ready`. It is not a missing-agent or kernel
boot-failure test. Use an isolated operator-owned helper and separate disposable
healthy/fault bundles, prepared through the same offline image-store cloning
procedure as the capability-mismatch drill. Never alter a canonical image.

The purpose-built test guest must implement this **test-only** contract after
`sendHandshake` has validated the real helper acknowledgement:

- Read `/workspace/.tldw-readiness-challenge.json`, containing a fresh `nonce`
  and boolean `withhold_ready` written by the test before VM creation.
- Write `/workspace/.tldw-readiness-proof.json` as a regular file with the same
  nonce, its actual `vm_id`, and `handshake_acknowledged: true`.
- When `withhold_ready` is true, keep the connection alive without sending
  readiness, with a two-minute guest-side watchdog. Do not block solely on
  `context.Background().Done()`: its nil channel can trigger Go deadlock exit.
- Otherwise continue the unchanged readiness/exec path. The negative control
  sets the test module's `_WITHHOLD_READY` to false and must fail specifically
  because the guest actually executes, not because the image fails to boot.

Keep this behavior in a purpose-built Go build overlay, not production source
or runtime flags. Retain the overlay, binary, offline-install comparison, source
hashes, and per-attempt lifecycle receipt. With the private helper running:

```bash
TLDW_SANDBOX_VZ_LINUX_E2E=1 \
TLDW_SANDBOX_VZ_LINUX_READINESS_DRILL=1 \
TLDW_SANDBOX_VZ_LINUX_E2E_BASE_IMAGE=/path/to/healthy/run/bundle \
TLDW_SANDBOX_VZ_LINUX_READINESS_BASE_IMAGE=/path/to/withheld-ready/run/bundle \
TLDW_SANDBOX_MACOS_HELPER_SOCKET=/path/to/private/helper.sock \
python -m pytest -q --timeout=90 --timeout-method=signal \
  tldw_Server_API/tests/sandbox/test_vz_linux_readiness_host_gated.py::test_vz_linux_readiness_timeout_then_healthy_session_reuse
```

The test requires a fresh acknowledged-handshake proof, a bounded
`guest_transport_timeout`, no execution or reusable control state after failure,
then two healthy commands in one new session VM on the same helper. It retains
`guest-readiness.json` in pytest's artifact directory and attempts all owned
cleanup even after a deletion error. A skip is not acceptance. The caller must
stop its helper and retain its logs/receipt; also check disposable disk handles
before helper shutdown, since registry emptiness alone is not shutdown proof.
Local acceptance and the failed initial test-image attempt are recorded in
`Docs/Sandbox/vz-linux-prepared-host-evidence.md` under TASK-13243.4.

### Host Reboot Validation Drill

`host-reboot-drill` records bounded helper evidence before a manual host reboot
and validates the restored helper after the machine comes back. The evidence
directory must be durable across reboot and private to the operator; use a path
such as `~/Library/Logs/tldw/vz-host-reboot-drill/<run-id>`, not `/tmp`,
`$TMPDIR`, or another volatile root.
The pre phase records a host boot marker, helper lifecycle preflight results,
and bundle dry-run validation. The post phase fails if the host boot marker is
missing or unchanged, because that means the drill did not prove a reboot.

Direct helper mode uses the managed helper socket directly:

```bash
evidence_root="$HOME/Library/Logs/tldw/vz-host-reboot-drill"
mkdir -p "$evidence_root"
chmod 700 "$evidence_root"
run_id="manual-$(date +%Y%m%d-%H%M%S)"
printf '%s\n' "$run_id" > "$evidence_root/latest-run-id"
chmod 600 "$evidence_root/latest-run-id"
evidence_dir="$evidence_root/$run_id"
socket_path="$HOME/Library/Application Support/tldw/sandbox/macos-vz-helper/helper.sock"

tools/macos-vz-helper/scripts/vz-helperctl.py host-reboot-drill pre \
  --evidence-dir "$evidence_dir" \
  --socket "$socket_path" \
  --pid-file "$HOME/Library/Application Support/tldw/sandbox/macos-vz-helper/helper.pid" \
  --bundle /path/to/canonical/bundle \
  --create-evidence-dir

# Manually reboot the host, then restore or verify the same helper socket path.

evidence_root="$HOME/Library/Logs/tldw/vz-host-reboot-drill"
run_id="$(cat "$evidence_root/latest-run-id")"
evidence_dir="$evidence_root/$run_id"
socket_path="$HOME/Library/Application Support/tldw/sandbox/macos-vz-helper/helper.sock"

tools/macos-vz-helper/scripts/vz-helperctl.py host-reboot-drill post \
  --evidence-dir "$evidence_dir" \
  --socket "$socket_path" \
  --pid-file "$HOME/Library/Application Support/tldw/sandbox/macos-vz-helper/helper.pid" \
  --bundle /path/to/canonical/bundle \
  --run-smoke
```

Launchd helper mode is explicit in both phases. Provide the same `--label` and
`--plist-output` before and after reboot so the manifests can bind evidence to
the intended LaunchAgent instead of an implicit default:

```bash
label="org.tldw.macos-vz-helper.manual-reboot"
plist="$HOME/Library/LaunchAgents/${label}.plist"
evidence_root="$HOME/Library/Logs/tldw/vz-host-reboot-drill"
mkdir -p "$evidence_root"
chmod 700 "$evidence_root"
run_id="manual-$(date +%Y%m%d-%H%M%S)"
printf '%s\n' "$run_id" > "$evidence_root/latest-launchd-run-id"
chmod 600 "$evidence_root/latest-launchd-run-id"
evidence_dir="$evidence_root/$run_id"

tools/macos-vz-helper/scripts/vz-helperctl.py host-reboot-drill pre \
  --helper-mode launchd \
  --label "$label" \
  --plist-output "$plist" \
  --evidence-dir "$evidence_dir" \
  --bundle /path/to/canonical/bundle \
  --create-evidence-dir

# Manually reboot the host, then verify launchd restored the helper.

label="org.tldw.macos-vz-helper.manual-reboot"
plist="$HOME/Library/LaunchAgents/${label}.plist"
evidence_root="$HOME/Library/Logs/tldw/vz-host-reboot-drill"
run_id="$(cat "$evidence_root/latest-launchd-run-id")"
evidence_dir="$evidence_root/$run_id"

tools/macos-vz-helper/scripts/vz-helperctl.py host-reboot-drill post \
  --helper-mode launchd \
  --label "$label" \
  --plist-output "$plist" \
  --evidence-dir "$evidence_dir" \
  --bundle /path/to/canonical/bundle \
  --run-smoke
```

When `post --run-smoke` is used, the smoke targets the restored helper socket
through the host smoke path. It must not start a new helper process for the
post-reboot proof. Diagnostics and dry-run reconciliation repair remain
operator-reviewed follow-up steps and are separate from this drill. Scheduled
or nightly CI must not reboot hosts; this validation is manual or explicitly
operator-triggered only. Blocking post failures include unchanged host boot
marker, missing boot marker, failed lifecycle readiness, metadata mismatch,
helper ping/protocol failure, and requested post-smoke failure.

`restart-drill` is an operator-managed lifecycle drill for helpers already
started through `vz-helperctl.py start`. It verifies the current managed helper
status, stops it through the pid-file/socket lease, starts a replacement on the
same managed paths, and verifies status again. It does not manage launchd,
reboot the host, or take ownership of helpers started outside this wrapper.

`stale-socket-drill` is an operator-managed check for the helper socket recovery
path. It validates private runtime/log directories, creates or preserves only a
safe inactive Unix socket, starts the helper through the normal managed start
path, and verifies helper status afterward. It is manual only and must not be
wired into normal PR/push CI.

```bash
runtime_dir="$(mktemp -d "${TMPDIR:-/tmp}/tldw-vz-stale-socket.XXXXXX")"
chmod 700 "$runtime_dir"
trap 'rm -rf "$runtime_dir"' EXIT

tools/macos-vz-helper/scripts/vz-helperctl.py stale-socket-drill \
  --helper tools/macos-vz-helper/.build/debug/macos-vz-helper \
  --socket "$runtime_dir/helper.sock" \
  --pid-file "$runtime_dir/helper.pid" \
  --log-dir "$runtime_dir/logs"
```

For evidence, record the command output, runtime directory mode, socket path,
helper stdout/stderr paths under the log directory, and whether the drill
created a controlled stale socket or recovered a pre-existing inactive socket.

For real host E2E smoke, prefer the managed wrapper:

```bash
tools/macos-vz-helper/scripts/vz-helperctl.py smoke \
  --bundle /path/to/canonical/bundle \
  --entitlements tools/macos-vz-helper/macos-vz-helper.entitlements
```
