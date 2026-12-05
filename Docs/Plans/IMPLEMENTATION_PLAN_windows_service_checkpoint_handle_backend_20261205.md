# Windows Service Checkpoint Handle Backend Implementation Plan

> Future execution requires Root's explicit source-scope release and the reviewed
> owner decision. Use `executing-plans` for authorized inline work; this packet
> starts no implementation, delegation, publication or hosted run.

**Goal:** Qualify a checkpoint-specific Windows service filesystem boundary while
preserving the existing confinement, state and writer-lifetime contracts.

**Architecture:** Approach A in the [design](../Design/windows_service_checkpoint_handle_backend_20261205.md)
adds a narrow native filesystem adapter behind the existing synchronous
CheckpointPort. Approach B retains the current fail-closed Windows service mode
until every required A gate has evidence; it does not close the Windows gap.

**Tech stack:** CPython 3.12/3.13, proposed Windows x64/local NTFS profile,
standard-library file objects/msvcrt, reviewed Win32/NT calls and actual declaring
SDK/WDK headers. Installed headers/compiler availability is unobserved here.

**Tracking:** Root associated these two documents with
`TASK-13260.278.18.83` before edits. Task15472's Done status/history and Accepted
[ADR-105](../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md) are
immutable. Root owns shared tracking, any later ADR and Git/publication.

## Global constraints

- Current authorization is **two Markdown files only**. No source, tests, task,
  ADR/index, shared plan, workflow, configuration, Git/index/ref or runtime edits.
- Service authorization comes from the existing trusted CheckpointScope/root;
  never infer it from stored data, client options or a trusted-local fallback.
- Preserve wire/version/budget/privacy/current-policy rules, public interfaces,
  all original assertions/verdicts and physical writer ownership. No new skips,
  accepted statuses, timeout/cap increases or admission changes.
- Checkpoint publication is atomic **replacement**, not Task155 hardlink
  publication. Task155 ACL/ABI/signature/product decisions do not qualify this
  backend; existing required dependency-verification gates are not bypassed.
- No privilege enablement, token transform, new account, host ACL/owner repair,
  settings change, automatic startup probe or unreviewed API fallback.
- Proposed strict existing objects have TokenUser ownership and the protected,
  closed TokenUser/SYSTEM access set from O1/O2. SYSTEM ACEs are part of that
  profile; alternative SYSTEM/Administrators ownership or broader ACEs require
  separate disposition. Other ordinary data reads as well as writes are excluded.
- Actual source/index review precedes Root-owned hosted execution. Ordinary
  necessary hosted dependencies already have user authorization; missing concrete
  setup is resolved through source review, not another generic permission flow.

## Prospective file boundaries after a later release

| File | Future responsibility |
| --- | --- |
| `tldw_Server_API/app/core/Web_Scraping/crawl/checkpoints.py` | Delegate real filesystem operations and resource contexts; retain codec/state validation and public methods. |
| `tldw_Server_API/app/core/Web_Scraping/crawl/checkpoint_windows.py` | Proposed new private native adapter, lazy native loading, owned handle/fd ledger, identity/ACL/open/replace/remove boundary. |
| `tldw_Server_API/tests/CI/test_checkpoint_windows_backend_contract.py` | Proposed pure builders, refusal and actual-source ownership controls; no local native/SDK/app imports or installed-module fabrication. |
| `tldw_Server_API/tests/Web_Scraping/test_phase5_checkpoint_windows.py` | Proposed genuine Windows filesystem/ABI/race cases and closed outcome records. |
| Existing `test_phase5_checkpoint_security.py` / `test_phase5_checkpoints.py` | Preserve all assertions/inputs/budgets; rebind only necessary syscall fault/barrier injection to the actual canonical backend seam after a demonstrated RED. |

No models, existing distributed-lock helper, Sync/chat code, Task155 helper,
service admission or global filesystem framework change is proposed. A separate
finite hosted diagnostic launcher/workflow would require its own concrete Root
source release; none is created or selected for execution by this plan.

## Stage 1: Resolve policy and source contracts

**Goal:** Turn O1-O4 and C1-C4 in the design into a source-bound decision before
implementation or a knowingly ineligible hosted job.

**Success criteria:** The owner dispositions specify new-object ACL principals,
existing-root trust, service-account eligibility and local-filesystem/architecture
scope. Final per-call rights/sharing and actual declaring headers are identified.
Exact directory-handle interoperability, safe bootstrap/relative/reparse behavior,
replacement and delete identity have an adequate contract; unresolved security
semantics retain B.

The production root must already satisfy the selected protected-DACL/readback
profile. The store creates no directories and repairs no ACL/owner. Current
`tmp_path` inheritance and a normal Windows account are not eligibility proof;
the actual O4 proof environment is not yet identified. O3's non-elevated and
no-enabled-backup/restore rule remains a proposal, not an adopted profile.

**Steps:**

- [ ] Root reviews the two approaches and presents the exact O1-O4 policy table
  to the owner. A process-user+SYSTEM checkpoint proposal is not Task155 P1 reuse.
  Existing SYSTEM access ACEs are consistent with the strict proposal; SYSTEM or
  Administrators ownership, Admin ACEs and broader access are distinct decisions.
  Confirm exclusion of other ordinary principals' data reads and writes.
- [ ] Record a separately authorized new Proposed ADR for A's native authority,
  ACL and eligibility rules; do not edit/promote ADR105 or reopen old acceptance.
- [ ] Source-review the candidate basic Win32 rename/delete path, NT open flags,
  bootstrap privilege behavior, CRT adoption/mode and local-NTFS classifier.
  Treat the CreateFileW directory-handle route as a source-supported candidate,
  neither prohibited nor explicitly guaranteed. Review its exact object type,
  rights, process context, lifetime, flags and bootstrap/relative/reparse contract.
  Do not add an absolute-NT reacquisition solely to satisfy factory wording; an
  independently chosen NT-first bootstrap needs its own acquisition/race proof.
  Record Microsoft's conditional rename-header resolution as source evidence only;
  actual declaring host headers/compiler/wrapper ABI and atomic replacement stay
  open. Prove the object-disposition/name-race boundary before choosing the
  proposed short-lived deny-delete-share removal handle.
- [ ] Establish whether the selected hosted profile actually has declaring
  headers and an eligible token/attack-fixture capability. If missing, prepare
  the smallest official dependency/profile setup for Root review. Never invent
  declarations, download target Task155 tools, alter privileges or silently reuse
  its held verification results.

**Tests:** Source/decision review only. A successful metadata inventory is not
an ABI, signature, syscall or ordinary-profile pass.

**Status:** Not Started — policy and engineering gates remain open.

Source findings carried from the [design's cited contracts](../Design/windows_service_checkpoint_handle_backend_20261205.md):
[NtCreateFile](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntcreatefile)
names NtCreateFile as an acquisition route without stating factory exclusivity.
[OBJECT_ATTRIBUTES](https://learn.microsoft.com/en-us/windows/win32/api/ntdef/ns-ntdef-_object_attributes)
defines a directory-handle root without an origin restriction;
[CreateFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew#directories)
provides directory handles, while the
[kernel-object contract](https://learn.microsoft.com/en-us/windows/win32/sysinfo/kernel-objects)
binds handles to process context/access. Interoperability is a supported inference,
not an explicit cross-API or confinement guarantee; generic attributes still do
not resolve the narrower per-call flags. The
[WinSDK mirror](https://raw.githubusercontent.com/microsoft/win32metadata/main/generation/WinSDK/RecompiledIdlHeaders/um/WinBase.h)
uses conditional leading rename declarations, not duplicated fields.
[SetFileInformationByHandle](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfileinformationbyhandle)
and [FILE_DISPOSITION_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_disposition_info)
provide an object operation without a parent/name/expected-ID predicate;
[delete-sharing rules](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)
motivate the unqualified leaf-handle candidate. These are read-only source
findings/inferences, not observed Windows results or permission to enable A.

## Stage 2: Pure RED/GREEN and the smallest filesystem seam

**Goal:** Implement only after Stage1 and Root's explicit code release, using
source-independent negative controls and fixed actual-source lifecycle bodies.

**Success criteria:** Current POSIX/trusted-local behavior and unchanged codec
contracts survive the narrow seam; Windows availability remains disabled until
native evidence. No eager DLL loads, new executor or artificial capability flag.

**Steps:**

- [ ] Add failing pure cases for UTF-16 lengths/invalid aliases, known class/flag
  builders, wrong parent/file identity, nonregular/reparse/multilink objects,
  unknown privilege/ACL/profile and pending/incomplete status refusal.
- [ ] Add actual ownership cases for native-handle adoption failure/success,
  non-inherit/binary flags, `closefd=False` stream closure, fdopen/flush/close
  failures and retained source authority through replace/cleanup. Assert exact
  forwarding and no close of borrowed/transferred or reused descriptor values.
- [ ] Add the minimum private adapter/delegation to make those cases GREEN.
  Inject native calls as explicit local boundaries; a mock is not native proof.
- [ ] Demonstrate each original fault/cancel test's old syscall patch fails to
  exercise the native seam, then rebind the real delegate without changing its
  original inputs/assertions/verdicts/deadlines. Record an inverse for each edit.
- [ ] Check all source/codec/assertion inverses and scoped syntax, Ruff, Black,
  raw Bandit and quality results. New findings receive explicit independent
  security assessment; no suppressions or fake SDK/app modules.

**Tests:** Fixed owned pure controls only locally. No native/FFI/compiler/SDK/app,
DB/browser/service/model/network start or downloaded payload execution.

**Status:** Not Started — no implementation source exists in this unit.

## Stage 3: Finite hosted ABI and adversarial filesystem proof

**Goal:** Exercise the actual reviewed adapter on Windows CPython3.12 and3.13
under the approved observed profile, without changing host policy to get a pass.

**Success criteria:** Every required case below actually executes, its attack
setup occurs, and its expected effect/refusal and cleanup are observed. Header
ABI and syscall compatibility are independently demonstrated. A blocked mutator,
ineligible token, missing header or cancelled cell yields incomplete qualification.

**Proposed diagnostic bound:** One explicit job per Python axis, 20-minute total
cell cap including setup/retirement; original Windows300-second/thread test cap
unchanged. These are proposed finite diagnostics, not edits to existing CI or a
claim they fit. Root freezes the actual launcher, lifetimes and commands before
publication. No retry/warmup loop or automatic startup probe.

| Case | Required actual observation |
| --- | --- |
| N01 | Actual token/privilege/volume/ACL eligibility, including protected closed TokenUser/SYSTEM access and no ordinary-other data reads/writes; unknown or unapproved profile refuses without changing it. |
| N02 | Actual declaring-header ABI compile succeeds; same frozen source with one wrong rename-name offset fails. Compiler output remains RAM/public-tooling context before private bootstrap. No backend NT call before ABI proof. |
| N03 | Explicit approved fixture bootstrap and owner/DACL readback before bytes; production roots already satisfy the profile, and existing mismatches refuse without repair or store-created directories. |
| N04 | Actual trusted-root bootstrap and directory-handle interoperability have the exact object/rights/context/lifetime/flags and held identity/security expected; alias and nested relative roundtrips retain scope. Exercise the selected candidate, including reparse refusals, without assuming a factory prohibition, cross-API guarantee or wording-driven absolute reopen. |
| N05 | Checkpoint, lock and descendant reparse/junction objects reject without victim I/O. |
| N06 | Parent rename/substitution setup completes; load/save/clear refuse the substituted namespace and preserve the victim. |
| N07 | Late checkpoint unlink/rebind setup completes; original victim-preservation assertions hold. |
| N08 | Late persistent-lock unlink/rebind setup completes; writer cannot act through the substituted lock. |
| N09 | Held-parent reparse conversion at a native-operation barrier cannot redirect to the separately owned victim root. |
| N10 | Two-link files, ADS/device/drive-relative/dot/length aliases and wrong-parent handles refuse. |
| N11 | Exclusive temp collision fails; bytes remain bounded and only the exact owned temp can be cleaned. |
| N12 | Actual class-3 replacement yields old or new whole state; injected failure/overflow preserves prior valid state. |
| N13 | Object-disposition/name race, wrong identity and any short-lived deny-delete-share strategy preserve the bound entry/victim; basic disposition alone is not conditional-name proof. |
| N14 | Clear retains the stable lock identity and removes only the intended continuation. |
| N15 | Same-process aliases and genuine independent-process contender observe native writer exclusion. |
| N16 | CRT fd/stream transfer, binary bytes, non-inheritance and fault cleanup match the ledger with no double close. |
| N17 | Caller cancellation/eager dispatch/held filesystem operation retain writer ownership through real physical completion. |
| N18 | Native/open/unlock/cleanup faults stay sanitized and preserve primary failure/cancellation; all owned resources are retired. |

Use known public test bytes and two fresh owned private fixture roots, including
the victim outside the authorized root. No host path is an attack target.
Reports use case IDs, closed outcomes/statuses and boolean predicates; no raw
paths, SIDs, ACL text, exception content or checkpoint data.

- [ ] Confirm header/token/fixture eligibility before scheduling the full pair;
  do not launch a qualification job for a known-ineligible account/ACL profile
  or assume inherited `tmp_path` ACLs are private. Identify the actual eligible
  environment before the full pair; do not knowingly launch all-UNEXECUTED jobs.
- [ ] Root obtains independent actual-source and final-index reviews, publishes
  normally, and binds one new hosted execution to the immutable candidate.
- [ ] Record setup-completed separately from operation-refused. A deny-delete
  sharing failure is not N06-N08 success or an original-test pass. Resolve the
  sharing/race contract or retain B; do not delete/skip those controls.
  Evaluate short-lived leaf removal sharing separately from persistent parent/
  lock sharing. A newly prevented in-operation race does not prove the original
  before-entry parent-swap or late-unlink setup/assertions executed.
- [ ] Keep any incomplete native/retirement result unqualified. No token/account,
  privilege, Developer Mode, host ACL or filesystem setting changes are hidden
  in setup. A separately reviewed eligible environment may be necessary.

**Status:** Not Started — no hosted implementation/execution is authorized now.

## Stage 4: Complete-owner integration and disposition

**Goal:** Establish the existing service checkpoint and crawl contract end to
end before changing Windows availability.

**Success criteria:** Both Windows owners complete, all applicable original
negative controls exercise actual native operations, POSIX behavior regresses
cleanly, and owner/ADR/review decisions match the real candidate. No earlier
source-only or diagnostic result is relabelled production acceptance.

- [ ] Run the original checkpoint/security owners plus necessary engine/native
  lock/regression cohorts on the exact candidate. Preserve bounded read-before-
  parse, strict schema/counters, credential privacy and current profile/egress/
  robots readmission. Retain real writer/physical-drain/error-precedence cases.
- [ ] Verify Linux/macOS POSIX behavior and explicit trusted-local compatibility
  with all original assertions, limits and genuine syscall fault injection.
- [ ] Freeze actual files, static/raw security results, inverses and complete
  hosted provenance for independent review. Root owns task/ADR/publication.
- [ ] Enable only the approved observed profile after all gates pass; otherwise
  retain B and report the exact capability gap. Do not change admission, mark
  skipped tests passed or broaden a profile to obtain a green result.

**Tests:** Original `test_phase5_checkpoints.py` and
`test_phase5_checkpoint_security.py`, their physical-work/engine dependencies,
and the finite native/pure additions. Exact command/source manifests are frozen
by Root after code review; this design-only packet runs none of them.

**Status:** Not Started — full-owner/native/product qualification remains open.

## Current review packet

Only this plan and the design are created. ADR check: A requires a new Proposed
decision for durable Windows security/eligibility; ADR105 remains governing and
unchanged. Root must disposition O1-O4 and C1-C6 before any production source
implementation. Markdown links/scope/source-fingerprint checks are the only
local verification appropriate now; Python security scanning is not applicable
to the two Markdown files. Existing Visual/RG source candidates remain frozen.
