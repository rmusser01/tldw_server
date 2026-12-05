# Task155 Hosted Header Compilation Prerequisite Implementation Plan

> **Paused before new-source hosted qualification.** The reviewed fix is in Native45744929; TEMP is unchanged at eb49 and no new isolated run has started. See the pause checkpoint below.

> Root released implementation after the reviewed two-document packet and Native
> d3b8 publication, with official Task155/parent association before source edits.
> The candidate is exactly three new sources plus these two existing documents.
> Root owns shared records, independent reviews, publication and any later run.
> This source packet releases no local compiler/SDK or hosted execution.

**Goal:** Observe actual x64 SDK/WDK header assertions in a separate compile-only
hosted prerequisite while retaining all full Task155/native gates.

**Architecture:** One new stdlib parent composes the unchanged current managed
signature helpers, retains public archives, extracts verified immutable header
snapshots and invokes exactly two syntax-only MSVC commands. Reuse the original
frozen C++ file only through an explicit data-only release. The other three held
observer files retain their existing holds.

**Tech stack:** Hosted Windows x64, Python3.12 stdlib, current reviewed PowerShell/
NuGet managed verifier, installed image MSVC and actual pinned package headers.
No package code, installed SDK/WDK fallback, native binding or local runtime.

**Spec:** [Task155 hosted header compilation prerequisite](../Design/windows_header_compile_prerequisite_task155_20261205.md).
Root associated this document pair with Task155/parent83 before edits. Root owns
canonical records, ADR disposition, implementation release and Git/publication.

## Global constraints

- Current source authority is exactly the three prospective paths below plus
  this plan/design. No task/ADR/Git/index/network/evidence or unrelated-file edit
  is authorized. All runtime/source publication remains Root-owned.
- All three packages are10.0.28000.3231 with the current exact IDs, URLs, sizes and
  SHA512 values. Reverify current signatures and controls in the same job.
- Retain one20-minute job; all runtime phases share absolute174/177/180-second
  work/retirement/hard deadlines. No timeout/output/count growth or retry loop.
- Verifier input16384, signature/compiler/capsule output65536, assembly records128,
  graph512/references128 and existing signature file100MiB limits stay unchanged.
  Existing source-only Git/blob reads retain262144; no compiler/capsule capture
  uses that cap. Archive pins are exact; selected
  headers are at most16MiB/member,1GiB total and65536 archive entries.
- Exactly two `/Zs /X` commands, both public+WDK wrappers, same compiler/roots/input;
  expected offset20→21 is their only argument difference. No compiled target/link
  artifact is produced.
- No WindowsApi/ctypes/token/NT/private root/ACL operation, code from the three
  target SDK/WDK archives or application import. The established five pinned
  installed NuGet verifier DLLs/platform closure remain unchanged and permitted.
  No renamed held observer or declaration fallback.
- New result qualifies only an ABI subgate. Original54 rows, P1/ordinary/P03/full
  owners/G1-G6/backend/product/release remain held.
- NuGet signatures do not authenticate MSVC. Root refined the initially proposed
  single-version/no-latest exclusion: one unique Enterprise installation must
  supply the exact regular/non-reparse default/current toolset declaration,
  max128B, one strict ASCII dotted version and optional single LF/CRLF. Only its
  declared Hostx64/x64 compiler/include are selected and metadata is revalidated.
  No sorted/max-installed fallback, installation, vswhere or VsDevCmd command.
  Microsoft calls this default file current/latest; this is a disclosed policy
  refinement within the public image TCB, not semantic preservation of no-latest.
  Source: [Microsoft Find-VC](https://github.com/microsoft/vswhere/wiki/Find-VC)
  and [official Windows2025 catalog](https://github.com/actions/runner-images/blob/main/images/windows/Windows2025-Readme.md).
  The catalog lists both toolset components; actual job filesystem is unobserved.
- Parent owns the exact public tooling identity until all physical child/readers
  end. Preserve primary failure separately from cleanup/timeout facts.

## Prospective files and actual dependencies

| Path | Future purpose |
| --- | --- |
| `Helper_Scripts/ci/windows_header_compile_prerequisite_task155.py` | New bounded orchestration and pure archive/command/result functions. |
| `Helper_Scripts/ci/test_windows_header_compile_prerequisite_task155.py` | New actual-parent protocol/lifetime and immutable archive-data controls. |
| `.github/workflows/windows-header-compile-prerequisite-task155.yml` | New narrow TEMP first-push diagnostic job. |
| Original `windows_anchored_contract_probe_task155_abi.cpp` | Root-released data-only syntax input from Native571, unchanged SHA9d0cf981a07494e0b9c1814c2021b1dd1c93614bc280286382f2b1d291048b38. No clone/edit or executable target. |

The current managed parent/PS1/control/workflow are unchanged imported/source-bound
dependencies. Native571 held Python is parsed only for its two existing literal
pin assignments. Do not import it or run its controls/workflow. The new parent
never calls the old managed main, which would remove its archives too early.

Use the current managed `admitted`, `public_program`, `source_bindings`,
`child_request`, `bounded_process` and `read_reply` interfaces described in the
spec. New source guards cover all three new files plus the exact C++ data input.
No generic adapter framework, new capture helper or extra dependency is required
for the proposed stdout-only compiler profile.

## Stage 1: Freeze source, data and compiler profile decisions

**Goal:** Resolve the concrete source/data and host-tooling envelope before code
release or a knowingly unsupported compilation job.

**Success Criteria:** Root releases explicit C++ data-only use and freezes the
same-job verifier composition, exact MSVC selection and strict stdout/include
profile. Root accepts ordinary installed-image MSVC as CI tooling TCB for this
public compile-only experiment; it is not NuGet-authenticated compiler or native/
private-profile acceptance. Exact archive layout and actual tool compatibility
remain unobserved; unknown results have closed refusals and no fallback.

**Tests:** Read-only source/data/command review. No package/compiler/runtime or
Actions evidence invocation occurs in this stage.

**Status:** Complete

- [x] Root reviewed both alternatives and explicitly released the original C++
  bytes as syntax-only data. Keep the other held three inactive and unchanged.
- [x] Root supplied the immutable Native571 C++ SHA9d0cf981...; current local
  bytes match it. Hosted head/blob checks remain required. Retain pin Python
  SHA72f8595c... and current managed dependency hashes in the implementation
  manifest. Do not copy native code to a new file or rewrite historical holds.
- [x] Applied Root's once-read official contracts: [/Zs](https://learn.microsoft.com/en-us/cpp/build/reference/zs-syntax-check-only?view=msvc-170)
  checks every argv source without output files and emits errors on stdout;
  [/X](https://learn.microsoft.com/en-us/cpp/build/reference/x-ignore-standard-include-paths?view=msvc-170)
  removes standard PATH/INCLUDE searches while explicit `/I` roots remain;
  [/showIncludes](https://learn.microsoft.com/en-us/cpp/build/reference/showincludes-list-include-files?view=msvc-170)
  describes included/nested files and English prefix/indentation, not top-level
  wrapper rows. Bind wrapper argv/bytes separately. VSLANG=1033 is only a request;
  stderr or unknown observed localization refuses with the unchanged helper.
  Actual compatibility remains open; no new GET is performed for this correction.
- [x] Root released one unique Enterprise installation plus its exact declared
  default/current toolset, bounded metadata/hash readback and fixed public roots.
  This refines the original no-latest exclusion as disclosed above. No sorted
  version fallback or new process is introduced. Normal hosted tooling authority exists; no new generic
  user approval flow is created.
- [x] Froze exact package-label/version/root roles for um/shared/ucrt/km/km-crt
  and actual declaring headers. Multiple/missing candidates refuse. The proposed
  10.0.28000.0 include component is an expectation to check, not observed content.
- [x] Root recorded ADR assessment in the existing official task: no new diagnostic
  durable rule; Accepted049/050 and the overall Proposed Windows ADR remain held.

## Stage 2: Genuine pure RED/GREEN for the dedicated parent

**Goal:** Implement the three released source paths with meaningful actual-body
controls and no local SDK/compiler/application/process starts.

**Success Criteria:** Real orchestration refuses damaged proof before dispatch;
closed archive/header/command/cleanup behavior passes under owned protocol/data
fixtures. Full source/held-file/inverse/static checks precede hosted release.

**Tests:** Activated approved APPENV, direct stdlib controls without conftest or
plugin autoload. Install a BaseException import/audit guard before collection,
rejecting app/SDK/ctypes/network/real process/thread/loop starts. Model only owned
process protocol endpoints and small ZIP data; never fabricate installed modules.

**Status:** Complete

Implemented orchestration contract:

```text
admit and bind -> register fresh public tooling identity
 -> current signature child once -> actual read_reply
 -> immutable pinned archive snapshots -> safe headers/inventory
 -> exact compiler/roots/wrappers -> positive call -> negative call
 -> source/input recheck -> retired children/readers -> exact cleanup -> capsule
```

- [x] Add an actual-parent RED for a missing/partial signature result that would
  otherwise reach the compiler seam. Use the real `read_reply` and fixed full
  serialized protocol fixture; assert zero compiler calls. The fixture is not
  a NuGet/signature execution result.
- [x] Add minimal orchestration around the unchanged managed helpers. Keep the
  owned public directory empty for the verifier; create header/compiler scratch
  only after a complete strict result. PS1 closes streams but leaves archives,
  and the new parent owns their later deletion. Pass `work=t0+174` and
  `retirement=t0+177` to every call; no per-phase timer reset.
- [x] Add fixed tiny valid ZIP fixtures and adversarial traversal/ADS/DOS alias,
  duplicate-case, encrypted/symlink/special-file, short/oversized/CRC/trailing-byte
  and outside-Include controls. Expected fixture digests are explicit small data;
  production pins are never patched or weakened.
- [x] Cover selected-component255/256 UTF-16 units,32/33 components and final
  path259/260 non-NUL UTF-16 boundaries; unsupported compression and inconsistent DOS/Unix
  member classes refuse before write. These are stricter public-tooling checks,
  not anchored-storage or private-ACL proofs.
- [x] Implement immutable one-archive snapshots. Tests assert exact size+extra
  byte refusal and hash validation before ZIP parsing, release before next
  archive, per-member/aggregate limits, exclusive writes and deterministic hashes.
- [x] Add actual command-builder RED/GREEN using two separate wrapper files.
  Require both translation units in both calls and compare argv elementwise:

```text
diff(positive_argv, negative_argv)
 == [("/DTASK155_EXPECT_NAME_OFFSET=20", "/DTASK155_EXPECT_NAME_OFFSET=21")]
```

- [x] Refuse injected CL/_CL_/INCLUDE/LIB/LIBPATH, response/link/output/plugin
  flags, unknown compiler/source, missing/ambiguous roots and extra compiler calls.
  Use `/showIncludes` in both calls and the exact closed environment.
- [x] Exercise actual result consumption: positive nonzero; negative zero; generic
  nonzero without marker; stderr-only marker; empty/outside trace; missing wrapper
  argv or changed wrapper bytes; absent declaring Windows.h/ntifs.h or frozen-C++
  inclusion; changed headers/source/compiler; aggregate overflow; cancellation/
  timeout/IO/unknown retirement. None qualifies the subgate.
- [x] Calibrate trace parsing with the exact English prefix, variable indentation,
  duplicate normal includes and exactly two inclusions of the frozen C++ file per
  call. A valid fixture omits top-level wrapper trace rows and banners entirely;
  it passes when exact wrapper argv/bytes and actual declaring-header trace are
  present. Missing C++ or declaring-header evidence cannot be manufactured from a
  banner. Unknown localization refuses; both normalized inventories and hashes
  must agree. These fixtures are protocol data, not actual SDK compilation.
- [x] Cover pre-dispatch expiry/failure after directory creation, failed spawn,
  reader-start failure and unknown escaping helper error. Assert exact process
  attempt/ownership facts, no invented zero-child result and no premature deletion.
- [x] Cover live child, truthy/None retirement, unknown/replaced/symlink/reparse
  tooling identity, cleanup failure and cleanup consuming the final deadline.
  Preserve the primary closed reason; qualify only after literal complete cleanup.
- [x] Run meaningful one-change inverses: missing signature gate, offset left20,
  omitted NT wrapper, accepted missing marker, renewed deadline, skipped owned
  retirement and premature public-tree deletion must each fail its real control.
- [x] Run syntax/scoped Ruff/Black/raw Bandit/quality and source preservation.
  New findings receive independent disposition without suppression/baseline
  growth. Preserve the current managed helpers and all held source fingerprints.

Use plain local function seams for process/time/filesystem control. Do not patch
installed SDK modules, forge runtime success or qualify a compiler from fake exits.

## Stage 3: Independent review and one bounded hosted observation

**Goal:** Execute the actual authenticated-header/static-assert chain once on a
new exact source, without activating the original native observer.

**Success Criteria:** Root independent ACTUAL/security and final-index reviews;
normal publication to existing TEMP; actual current signatures, both compiler
outcomes, specific negative, trace/source/cleanup/deadline proof. Every unknown
or unsupported profile remains unqualified.

**Tests:** One Windows x64 job, Python3.12 parent,20-minute job cap. Separate
bounded source/setup/pure steps precede one3-minute parent step. All runtime work
inside the parent shares174/177/180 seconds. One closed capsule upload follows
only an explicitly safe result; raw compiler output is never uploaded.

**Status:** In Progress

- [ ] Freeze exact checkout/action hashes, new three-path push filter, branch
  admission and `run_attempt==1`; no schedule/dispatch/retry or required-gate change.
  Do not trigger the old held workflow or unrelated127/journey diagnostics.
- [ ] Sparse-checkout Native571 pin Python and original C++ as data, plus the
  exact new observer/current managed dependencies. Import no application or held
  observer. Bind heads/blobs before and after the work.
- [ ] Reverify the three canonical packages and real NU3004/NU3008 controls in
  this job. Keep the public files until the new parent completes its lifecycle;
  do not obtain a prior artifact or adopt a previous PASS constant.
- [ ] Snapshot/rehash/extract actual headers, observe the exact installed compiler
  and include roots, then perform the two fixed compiler calls. No `/Bv` or third
  compiler command is added for inventory.
- [ ] Require both exact wrapper argv/bytes under the `/Zs` every-source contract,
  positive syntax success, negative nonzero with the named marker, two frozen-C++
  inclusions and real declaring-header traces per call, and unchanged hashes.
  No top-level wrapper trace row or banner is required/credited. No target output,
  entrypoint or native API is run. Unexpected file output refuses.
- [ ] Confirm returned owned children/readers are retired and exact public-tree
  cleanup/reporting finish before180seconds. No path-based or global process
  cleanup fallback and no deletion after unknown ownership.
- [ ] Root binds complete source/run/job/actual-step/annotation/capsule evidence
  once under the existing protocol. Package/compiler incompatibility, stdout
  profile refusal, timeout or missing capsule is not an ABI pass. No repeat of
  unchanged inputs or limit growth is implied by this stage.

Public receipt fields are closed labels/counts/hashes/codes/booleans, including
fresh signature outcome, compiler trust basis/hash, input inventory digest,
positive/negative/marker/trace, source integrity, owned retirement, cleanup and
elapsed time. All original native/P1/ordinary/P04/NT/G1-G6/product flags are false.

## Stage 4: Record the narrow result and preserve full holds

**Goal:** Make the actual compiler finding usable without promoting it into a
complete native observer, runtime ABI or product qualification.

**Success Criteria:** All source/evidence identities are exact; pure controls and
real compilation are reported separately. A positive result closes only this
explicit header/compiler subgate on the observed tooling profile.

**Tests:** Read-only provenance/schema/fingerprint review and independent result
assessment. Any later integration has a separately released exact source and
original combined budget; this plan provides no execution shortcut.

**Status:** Not Started

- [ ] Root records the actual compatibility, timing and remaining exclusions in
  official Task155/parent notes, retaining prior evidence/history/criteria.
- [ ] Preserve all27x2 original IDs and their held state; do not emit original
  P03 PASS, ordinary eligibility, private-root or NT proof from the new capsule.
- [ ] Keep the other held three inactive and the original C++ immutable. No
  production/native backend, policy/ADR adoption or feature-availability change.
- [ ] For an actual failure, record its closed source-bound boundary and stop
  for causal review. A modified helper/tooling profile or further hosted attempt
  requires a concrete reviewed source change; there is no retry/limit-escalation
  loop in this packet.

## Historical documentary verification

At that original documentary stage only this plan and its design were written. Their local checks are Markdown links,
scope, frozen source/data references, complete stage coverage, whitespace and
hash/mode freezing. No test, compiler, SDK, archive acquisition, target/native API,
service/application/model/DB/browser, Git mutation or evidence GET runs here.
Current compilation/header-layout/trace/retirement/timing compatibility is OPEN.
Root must review the two-document decision packet before any implementation.

## Historical Root documentary correction and preserved limits

Predecessor544892 and its two exact document snapshots remain private and
unchanged. This successor corrects only the include-trace/TU proof distinction,
adds Root's three official source attributions and records the accepted narrow
CI-image MSVC trust basis. It introduces no implementation, compiled result,
header/endpoint assumption or execution/data release. All four future stages,
actual compatibility/timing, independent review and original Task155/native holds
remain open. CPP data-only release was still pending at that stage; the current source-only
release is recorded above. The other held three remain unchanged. No source/runtime/GET/task/ADR/Git mutation occurs in this correction.

## Current source/control verification and limits

The five-file implementation candidate follows `executing-plans` and TDD. The
current managed four and original held four are fingerprinted before/after;
accepted ADRs, canonical task/criteria, application source, CI admission and all
original27x2/five-stage observer holds are untouched by this author. Root owns
all shared metadata. No new architecture decision is introduced.

Genuine local RED/GREEN receipts: initial archive/extractor/builder/consumer
contracts **4 FAIL ->4 PASS**; actual-parent/signature/lifetime contracts **4 FAIL
+4 PASS ->8 PASS**. Marker/diagnostic/exception-exit controls exposed **4 failing
subcases**, then passed. Cleanup-overrun **1 FAIL +28 PASS** exposed an overwritten
timeout reason and now preserves it. Source cancel/timeout/overflow categories
exposed **3 failing subcases**, then passed. Changed/symlink metadata roots
exposed **2 failing subcases** before preparation; ownership is now checked before
preparation and each dispatch. These are new diagnostic-contract proofs, not
historical Windows failures or actual SDK/ABI observations.

The refined declared-default actual function gave **1 FAIL /1 PASS in0.023s**
against the old two-version refusal, then **2 PASS in0.021s** with a declared
14.44 fixture and separately installed14.99. Missing/malformed/ambiguous/default-
changed/selected-path/refused-reparse cases use ordinary owned data and explicit
Windows-spelling/metadata boundaries. No installed compiler, SDK/module, native
library or real process is substituted or executed. One intermediate fixture
propagation run had a local undefined-declaration setup error; it is uncredited
and corrected. The earlier temporary expected-digest projection in a recheck
control was removed: final controls read the actual unchanged canonical source
hashes, never patch production pin/hash constants or create a fake SDK.

The final pure suite includes real small ZIP CRC/class/path/length/codec/resource
checks, immutable snapshots, shared expansion/count limits, exact wrappers and
argv, actual strict managed result consumption, actual source readers with owned
Git metadata endpoints, and actual main/cleanup with owned process/time/source/
discovery delegates. Data-only forest preparation runs real extraction/role/hash
bodies with explicit local path/discovery/environment delegates; it is a different
profile from authenticated hosted headers. Portable symlink/reparse controls use
non-follow metadata protocol records and require no privilege or settings change.
All import, thread, process/network/FFI, signal and explicit-GC guards are fatal;
all patched entry points restore by identity. No fake installed modules are used.

Nine separately retained one-change private source inverses cover the signature
gate, wrong offset, missing NT argv unit, missing marker, renewed deadlines,
retirement proof, premature cleanup, NT macro and installed-version fallback.
Each fails its actual consumer/parent control; every byte inverse restores
its source and the private fixed loader/path projection reconstructs the exact
checked-in control. These private mutation files/captures are not published or
SDK/runtime evidence. Final counts and frozen hashes are in the source manifest.

The initial scoped quality0 was non-traversing because unittest classes lacked
the detector's Test* prefix; it is not credited as full control quality. Renamed
Test* classes make the unchanged analyzer traverse every actual method. Fresh
scoped analyzer/offense/baseline results are recorded without baseline writes or
an unrun whole5736-file scan. Ruff, Black use only the new sources (Black stdin,
no manager/listener); syntax checks compile without imports. Raw per-source
Bandit remains unsuppressed: the trusted exact-source managed-parent loader has
one B102; new controls have no findings. Independent review must assess this
fixed hash-bound operation; it accepts no environment/user code, never invokes
managed main and avoids cached bytecode ambiguity.

The workflow has exactly one first-attempt TEMP push cell, Python3.12/x64,
20-minute total and3-minute parent bounds. Source-only Git captures keep262144;
compiler/signature/capsule stay65536, request16384, archive/member/forest/closure
caps do not grow. All physical work retains the same absolute174/177/180 clock.
Actual package acquisition, signatures, MSVC/default metadata, declaring headers,
include stdout grammar/localization, timings, both `/Zs` outcomes and process
retirement remain **UNEXECUTED** locally and unqualified for hosted use by this
packet. Independent ACTUAL/security/final-index review and Root normal publication
remain required; Stages3/4 and every original native/product gate stay OPEN.

Final local verification on the frozen candidate code: **55 PASS in0.371s**, no
skips/errors and zero forbidden import/startup attempts; import/thread/signal/GC
hooks restored by identity. All nine final source mutations fail by assertion
(**14 failing subcases**, no errors or forbidden starts), including strict
signature policy/provider rejection, fixed wrappers/argv and declaration-selected
version. Final helper/control source hashes are read after this run and bound
again by the unchanged code/inverse snapshots; they are not represented as a
hosted runtime fingerprint.

The fresh unchanged quality detector actually traverses **all55 Test* methods**:
flags{}, enforceable counts{}, new offenses[]. No baseline write or full5736
scan occurs. Ruff/syntax and both single-file Black stdin checks pass. Cached
actionlint1.7.12 passes only this new workflow. Raw final-source Bandit is exactly
**one MEDIUM B102 at parent line80**, zero control findings, zero LOW/HIGH/errors
and no suppressions or baseline growth. The loader verifies a fixed regular
sibling source and exact SHA256 before executing those same pure source bytes;
managed main/user/environment/SDK code is not accepted. This is an intended
trusted-source operation assessed as non-vulnerable for independent review.

All eight unchanged managed/original-held file hashes and modes are exact,
including pin Python72f8595c... and original CPP9d0cf981.... The canonical literal
package pins, current signature policy/provider implementation and original
27x2 observer remain unchanged. All local cells finished with no retained process,
reader, thread, listener or service. No Git/index/task/CI/network/evidence action
or local PowerShell/.NET/compiler/SDK/app/native/DB/model execution occurred.
Actual hosted compilation, header/declaration layout, include trace, timing and
retirement remain **UNEXECUTED**, and independent review/publication plus Stages3/4
remain open. The two original documentary snapshots and earlier receipts remain
private historical files; no external packet or evidence is overwritten/exported.

## Narrow exit-fact diagnostic successor

Root/NativeFinal independently accepted a814 source/security, including the
unsuppressed B10280 as a demonstrated fixed trusted-source non-vulnerability.
Root associated this diagnostic-only refinement through official Task155 before
edits. Existing positiveCode/negativeCode now record each validated integer
immediately after checked_capture, before compiler_proof; post-proof duplicate
assignments are removed. No schema/proof/trust/child/deadline/admission/cleanup
change is made. The a814 manifest and all five original bytes remain separately
preserved in the same private scratch.

Genuine actual-main RED: **2 assertion failures in0.023s**, retaining None/None
instead of validated0/0 and7/2 on two proof-rejection outcomes. Minimal GREEN:
**1 method/two scenarios PASS in0.022s**; all **six affected main methods PASS
in0.077s**, zero forbidden attempts and all hooks restored. Qualification remains
false and compiler_rejected/owned cleanup/three calls are asserted. The earlier
55-method/9-inverse proof remains the accepted predecessor evidence; it is not
relabeled an unrun full56-method successor result.

Scoped Ruff, syntax, both Black stdin checks and baseline/current per-source
Bandit pass their defined contracts. Raw Bandit retains exactly the same B10280
and zero control findings, no new findings/errors/suppressions. The unchanged
quality detector traverses all56 methods with zero flags/new offenses; no baseline
write or broad suite replay. Whole-byte diagnostic inverse and all-other-parent-
node/original55-test-method AST preservation are recorded in the successor.
Workflow and all eight protected files retain exact hashes/modes; its prior
source-bound actionlint is reused without an unchanged workflow replay. Stage3
is In Progress for accepted ACTUAL/security review plus pending delta/index,
publication and hosted observation; Stage4 and every original native/product gate
remain open. No hosted/compiler/SDK/app/native/Git/network/evidence action occurs.


## Verified source publication and hosted release

The accepted five-file implementation is committed in Native edac1b2001d122a7b4ab9fe919584da810d5ceee. The exact three sources, two P03 documents and existing Task155 record were independently reviewed in the TEMP final index, passed normal configured checks and were published normally at eb49c52f82f4559ddeb2130f3c8b1cfa4627a4a1. Root released one first-attempt push-triggered Windows header prerequisite. Native returned with all144 owned bytes/modes exact and zero stash operations. Actual compiler/header compatibility, signatures, tracing, deadline fit and cleanup require the new hosted capsule; no original native or release criterion has closed.


## First hosted control failure and causal repair

Exact TEMP eb49c52f82f4559ddeb2130f3c8b1cfa4627a4a1 run47522026029, push/attempt1, failed in guarded controls (job145680272627, assigned runner1000992985). All56 controls ran:54 passed, one failed and one errored in1.453s; forbidden attempts were zero and hooks restored. Signature verification and compilation were skipped. Complete3/3 annotations preceded a single retained40382-byte log read (SHA256554d708246813bea1a2dbb3706832f22113564561f1c6c92d5db56b84ac149ba). Artifact inventory was empty; no capsule was fetched.

The unsafe-name fixture exposed a diagnostic validation gap: CPython normalizes ZIP names on both writing and reading. The original spelling must be validated before selection; a normalized member cannot stand in for that proof. The separate wrapper test used translated text output, although actual prepare_inputs already writes exact binary bytes. Root released the minimal original-name check, raw malicious ZIP fixture and binary wrapper fixture, with genuine Windows-semantics controls. Source, signatures, raw path restrictions, original ABI assertions and limits remain held exact outside this causal delta. Actual compiler/header compatibility, deadline fit and every native safety gate remain open. No same-head retry is authorized by this repair.


## Reviewed Windows raw-name and byte-fixture repair

The two-code-file successor d029110903216d6786ea5d48a2132d280a2d69ee599e73e02a01db048b848148 is ACTUAL/security CLEAR at Root and the independent reviewer. The parent refuses changed original ZIP spelling before selection. Test data preserves malicious raw names, and wrapper fixtures use the same binary bytes as the real preparation path. Five narrow Windows-postcondition controls produced four assertion REDs, then passed; the complete actual local suite passes61 methods in0.328s with zero forbidden attempts and restored hooks. Three isolated inverses fail2/2/1 assertions without errors. All110 original assertion ASTs remain exact; scoped style/syntax/security and actual61-method quality checks pass without detector/baseline growth. The existing unsuppressed B102 disposition remains; workflow/protected sources are exact.

This repairs the existing strict archive contract; it introduces no new durable architecture or native policy. Final index, normal configured checks and source publication are pending. Hosted signature/compiler compatibility and all native, cold, full-owner and release gates remain open. The in-progress Task127 source is excluded and preserved during this publication.


## Paused before new-source hosted qualification — 2026-12-05

The reviewed raw-name/byte-fixture fix is published in Native45744929eb445551bc31af9a54e73aaf35d77a14 and its61 pure controls pass. The requester then asked to push the current work to PR #4264 and pause. The TEMP publication window was returned before commit/push; TEMP therefore remains eb49c52f82f4559ddeb2130f3c8b1cfa4627a4a1. That first attempt failed controls before actual signature verification or compilation and produced no capsule. No compiler/ABI or native gate is qualified.

Resume by normally publishing the accepted P03 subset on TEMP and running its first attempt at the new source. Bind provenance/actual steps, complete annotations before any genuinely needed failed log, and fetch a new closed capsule only once. Retain consumed evidence hashes and never refetch the old log. All original Windows native, P1/ordinary, ctypes, G1-G6, full-owner/product/release gates stay open. No new isolated hosted run is started by this pause checkpoint.
