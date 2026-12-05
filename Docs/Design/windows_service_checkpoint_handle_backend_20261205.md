# Windows service checkpoint handle backend

Status: **Proposed design only; no implementation or Windows qualification**.
Date: 2026-12-05. Associated follow-up: `TASK-13260.278.18.83`, recorded by Root
through backlog-py before these edits. Related `TASK-15472` remains Done with its
documented Windows limitation. [Accepted ADR-105](../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md)
and its historical rationale remain unchanged. The [companion plan](../Plans/IMPLEMENTATION_PLAN_windows_service_checkpoint_handle_backend_20261205.md)
contains future gates, not permission to implement or run probes.

## Decision presented for review

| Approach | Benefit | Cost and honest outcome |
| --- | --- | --- |
| **A: checkpoint-specific native adapter** | Can supply service checkpoint functionality on an explicitly qualified Windows profile while preserving confinement and writer ownership. Reuses the existing checkpoint codec and structural port. | New native authority, ABI, ACL, replacement and lifecycle proofs are necessary. Several contracts below remain unresolved. No availability or production-enable decision follows from this document. |
| **B: retain fail-closed unsupported Windows service mode** | Preserves the accepted security boundary with no native implementation or new dependency. Explicit trusted-local legacy paths retain their current behavior. | Windows service-root checkpoint functionality and its failing positive coverage remain open. This is not completion of full Windows qualification and does not permit skipping tests. |

Recommend developing A only after the owner policy and engineering gates below
are resolved. B remains the operational behavior until A has adequate evidence.
There is no realpath fallback, automatic `trusted_local_path` switch, fabricated
descriptor capability, relaxed admission, or broadened accepted test result.

## Current source and authority

`crawl/checkpoints.py:29` computes `_DESCRIPTOR_PATHS` from real `os` support.
Service `open` refuses at line 230 when the authorized root or that capability is
missing. CPython documents that `dir_fd` operations are unavailable on Windows;
changing this boolean cannot supply them. [CPython filesystem capabilities](https://docs.python.org/3.13/library/os.html#os.supports_dir_fd)

The approved [Task 7 rulings](../superpowers/plans/2026-11-01-web-scraping-phase-5-crawl-process-local-jobs.md)
require a composition-supplied existing owner/crawl root, canonicalize only that
trusted root, reject descendant escapes, and retain the writer through physical
drain. Stored owner/namespace values bind state; they never authorize a path.
No new remote resume API is proposed.

Source snapshot checked for this packet:

| Source | SHA256 |
| --- | --- |
| `tldw_Server_API/app/core/Web_Scraping/crawl/checkpoints.py` | `aed30e4e48d83c0cea4dd7225d95b16848d7bf88521b52c9f8315f8e85ba8b2c` |
| `tldw_Server_API/app/core/Web_Scraping/crawl/models.py` | `436906126faea8833f67749a93f9f9b9e2b0c9441a21f40205e1636e8fe2c35c` |
| `tldw_Server_API/app/core/Infrastructure/distributed_lock.py` | `0ab86956e4f4486114819f4cddf756c4fe669f55bc16f5748215a975c9075496` |
| `tldw_Server_API/tests/Web_Scraping/test_phase5_checkpoint_security.py` | `37973183dfb55e1502c51d21086f13887700f45eea999f60ac073b86597ac9c4` |
| `tldw_Server_API/tests/Web_Scraping/test_phase5_checkpoints.py` | `ee7356d9cb080adf8c94ac0207dd4b52012c52ff759a2cac8b6fde182a11ca77` |

Existing comparisons establish limits, not Windows confinement proof:

- `Infrastructure/distributed_lock.py:53` supplies native `msvcrt.locking` writer
  exclusion. It does not safely resolve paths.
- `Context_Integrity/inventory.py:153` and
  `Notes/legacy_attachment_source.py:357` refuse missing descriptor/no-follow
  primitives. This is the appropriate failure pattern.
- `Skills/skills_service.py:129` checks an opened leaf's identity;
  `Ingestion_Media_Processing/path_utils.py:147` explicitly labels its Windows
  pre/post realpath checks best-effort. Neither supplies the required anchored
  read/create/replace/remove boundary.
- Task123 directory observations and Task155 Sync/chat prototypes do not qualify
  this adapter. Checkpoints replace an old state file; they do not publish a
  no-replace hardlink. Task155's P1 decision is not implicitly transferred.

## A: exact port and ownership boundary

Keep the existing public structural signatures:
`CheckpointStore.open(path, *, scope, limits)`, `load(*, plan, scope)`,
`save(state)`, `clear()`, and `close()`. Models, wire version, byte/counter limits,
URL identity, current-policy readmission and engine ownership remain unchanged.

Use one private filesystem seam inside `CheckpointStore`, rather than a general
storage framework or a dependency on Sync/chat storage. Its proposed operations
are:

| Private operation | Required result and authority |
| --- | --- |
| `open_parent(scope, relative_parts)` | Own the canonical authorized root and each existing descendant directory handle. Walk one component at a time; inspect each opened object, rejecting reparse points and non-directories. The store creates no directories. |
| `verify_active()` | Check PID/closed state, root-to-held-parent identity and the persistent lock's current name binding before load/save/clear. A changed namespace cannot retarget an operation to an attacker object. |
| `open_regular(name, access)` | Return an owned file with identity, type, link count and approved security metadata checked before private data I/O. Existing files must be ordinary disk files with one link and no reparse attribute. |
| `create_temp(name)` | Exclusive creation of a unique same-parent regular file with the selected creation-time owner/DACL; collision is refusal, never open/overwrite. Retain the exact file capability through publication or cleanup. |
| `replace_owned(temp, destination)` | Atomically replace the bound destination using the verified source capability and held destination parent. No copy/delete fallback and no publication through an absolute destination path. |
| `remove_owned(file, name)` | Clear only the verified checkpoint or clean the exact owned temporary entry; never remove the persistent lock. Changed/unknown identity refuses deletion. |
| `close()` | Close each resource exactly once after real synchronous work exits; release registry/native writer ownership last. |

`FileIdentity` is a private volume/file-ID value, not a path or a public model.
Use the actual opened lock object's identity to resolve same-process name aliases;
do not rely on `normcase` or a basename string as the native writer authority.
The native lock remains necessary for independent processes.

Reject NULs, separators inside a component, dot/parent components, drive-relative
names, alternate data streams, device namespace forms, DOS device aliases and
trailing-dot/space aliases. Do not rewrite URL/path identity or case-fold stored
names. Validate strict UTF-16 component lengths against the qualified volume and
counted NT string limits before allocation. Unsupported name forms fail safely.

### Candidate native calls and source limits

This is a candidate call envelope, not a verified interoperation claim:

| Action | Candidate and unresolved boundary |
| --- | --- |
| Existing trusted-root bootstrap | An appropriately opened `CreateFileW(OPEN_EXISTING)` directory handle is a source-supported candidate for `NtCreateFile.RootDirectory`, neither expressly prohibited nor explicitly guaranteed by the cited pair of contracts. Exact object type, rights, context, lifetime, flags and safe bootstrap remain C1 gates; no extra absolute reopen is required solely by factory wording. |
| Descendant and leaf opens | `NtCreateFile` with a non-NULL held `RootDirectory`, exactly one component and synchronous completion. Existing directories use an untyped open plus reparse inspection, avoiding an assumed `FILE_DIRECTORY_FILE`/reparse-flag combination. New objects are files only. |
| File identity/type | For the proposed NTFS-only profile, `GetFileInformationByHandle` plus `GetFileType`; compare volume and file ID while handles remain owned, and check attributes/link count. Disk type alone proves neither regularity nor locality. |
| Replacement | Prefer public `SetFileInformationByHandle`, **FileRenameInfo = 3**, `ReplaceIfExists = TRUE`, non-NULL held destination `RootDirectory` and one simple destination name. Header conditional spelling is resolved at mirror-source level only; host ABI, sharing and atomic old-or-new visibility remain gates. |
| Removal | Public **FileDispositionInfo = 4**, `DeleteFile = TRUE`, addresses an opened object, not a conditional parent/name/expected-ID delete. Name-race exclusion and delayed deletion remain unqualified; the short-lived deny-delete-share candidate below is not adopted. |
| Binary stream/native lock | Adopt an owned native file handle into a non-inheritable CRT fd, establish binary mode, and use existing bounded Python I/O and native lock helpers. Retain fd ownership separately from stream ownership as described below. |

The [NtCreateFile contract](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntcreatefile)
describes exclusive creation, synchronous access and reparse inspection. It does
not settle every held-parent reparse-conversion/interleaving here. `FILE_NON_DIRECTORY_FILE`
also permits device/volume objects, so it is not a regular-file proof. No
unlisted flag/OBJ combination, backup intent, oplock protocol or privilege
adjustment is assumed.

The NtCreateFile field description names a preceding NtCreateFile acquisition;
it does not state an exclusive factory requirement. The generic
[OBJECT_ATTRIBUTES RootDirectory contract](https://learn.microsoft.com/en-us/windows/win32/api/ntdef/ns-ntdef-_object_attributes#members)
accepts a directory handle without specifying its factory.
[CreateFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew#directories)
documents opening directory handles with FILE_FLAG_BACKUP_SEMANTICS, and
[Microsoft's kernel-object model](https://learn.microsoft.com/en-us/windows/win32/sysinfo/kernel-objects)
describes process-specific handles and granted access. Together these support
considering CreateFileW-to-NtCreateFile interoperability; they do not explicitly
guarantee this exact use. An arbitrary HANDLE alone proves neither directory
object type nor sufficient authority.

Do not add absolute-NT reacquisition merely to satisfy that wording. It adds a
new pathname lookup and identity-check interval without establishing confinement.
A separately justified NT-first bootstrap remains an alternative, with its own
acquisition/namespace proof. C1 remains **OPEN** for exact directory-object type,
rights, process context, lifetime, flags, safe trusted-root bootstrap, relative
resolution and reparse behavior; C2-C6 remain open independently.

The generic [OBJECT_ATTRIBUTES definition](https://learn.microsoft.com/en-us/windows/win32/api/ntdef/ns-ntdef-_object_attributes)
describes `OBJ_DONT_REPARSE`, while the per-call user-mode NtCreateFile attribute
list permits zero or `OBJ_CASE_INSENSITIVE`. No new combination is selected to
bridge that discrepancy. Share-delete permission also does not freeze parents.

The current [Win32 rename page](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_rename_info)
documents a directory handle for relative names. Its displayed duplicate leading
member is resolved at source level by Microsoft's
[WinSDK mirror WinBase.h](https://raw.githubusercontent.com/microsoft/win32metadata/main/generation/WinSDK/RecompiledIdlHeaders/um/WinBase.h):
lines 8511-8523 conditionally select the modern union or the older BOOLEAN,
followed by one common root/length/name tail. Those alternatives are not successive
members. This was a mutable `main` snapshot read on 2026-12-05, not a pinned or
installed host header. Actual declaring-header/compiler/wrapper ABI remains
**OPEN**. [SetFileInformationByHandle](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-setfileinformationbyhandle)
maps classes 3 and 4 to their Win32 structures. The driver
[FILE_RENAME_INFORMATION](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_rename_information)
belongs to the distinct NT interface; class 10 and NT buffer rules are not a
silent fallback for Win32 class 3. No Ex/POSIX/bypass flags are selected.
[FILE_DISPOSITION_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_disposition_info)
describes deletion intent, not proof that every adversarial moved-name case is
safe. An attempted NT disposition documentation route was inaccessible; no
unread NT declaration is credited.

Disposition's lack of a parent/name comparison creates an **inferred
check-to-use gap** if a leaf can be renamed after its identity/name check and
before the handle disposition call. No Windows race was executed here. The
[CreateFileW sharing contract](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)
states that delete access includes rename and that omitting delete sharing
rejects conflicting DELETE opens. A candidate is a fresh removal handle that
denies delete sharing, acquired before the name/identity check; existing
incompatible DELETE handles must cause refusal. This is not yet a proved
conditional-name removal primitive, and it does not settle parent reparse conversion,
hardlink or delayed-delete interleavings. C3 remains open.

### File and stream ownership

Current `save` closes its stream before replacement. A native source-handle
rename needs that source authority to remain alive. Proposed ownership:

1. The adapter owns a native handle until successful CRT adoption. Adoption
   failure leaves the handle adapter-owned.
2. Successful `open_osfhandle` transfers that handle to the fd. Never also call
   `CloseHandle` on the transferred handle. `get_osfhandle` yields a borrowed
   handle for identity/rename calls while the fd is live.
3. Wrap the fd in a binary stream with **`closefd=False`**. Closing/flushing that
   stream does not end the adapter's fd ownership. Retain the fd through the
   final identity check, replacement or exact temporary cleanup.
4. Close the owned fd once, after the operation has physically completed. A
   successful close disarms the ledger; unknown close state never justifies
   probing/reclosing a possibly reused numeric fd.

These ownership rules are supported by [CPython msvcrt](https://docs.python.org/3.13/library/msvcrt.html),
Microsoft's [CRT adoption contract](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/open-osfhandle),
and [Python closefd behavior](https://docs.python.org/3.13/library/functions.html#open).
Actual CPython 3.12/3.13 adoption, binary-mode and handle access compatibility
remain native tests. No locally computed `ctypes` layout or mocked constructor
is evidence for them.

Keep the existing streaming encoder, byte ceiling, flush-before-file-sync and
prior-valid-state behavior. [CPython fsync](https://docs.python.org/3.13/library/os.html#os.fsync)
uses the Windows CRT commit operation. Current checkpoints do not fsync the
parent directory. This proposal adds no directory-durability, power-loss or
exactly-once guarantee.

### Identity, locality and ABI envelope

The [basic file information contract](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfileinformationbyhandle)
supports comparing opened file identities.
[Its structure](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/ns-fileapi-by_handle_file_information)
provides attributes, link count and volume/64-bit identity; that identity is
insufficient on ReFS. ReFS and other unqualified filesystems therefore remain
unsupported in the proposed first profile. File IDs are not eternal identities
after ownership is released.

Locality candidate: derive a bounded volume-GUID prefix from the held root using
[GetFinalPathNameByHandleW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfinalpathnamebyhandlew),
require [GetDriveTypeW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getdrivetypew)
to classify that volume as fixed, and confirm NTFS/persistent ACL support using
[GetVolumeInformationByHandleW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumeinformationbyhandlew)
on the held root. No GUID/unknown result refuses. A drive letter, NTFS name or
[FILE_TYPE_DISK](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getfiletype)
alone is insufficient. This metadata path is not used to open checkpoint leaves;
no raw path or volume identifier is emitted. Exact combined classification and
alias/race behavior remain C1 proof obligations.

The following are **source-derived expected Windows x64 values**, never a
passed ABI check. Natural alignment follows the
[Microsoft x64 rules](https://learn.microsoft.com/en-us/cpp/build/x64-software-conventions).

| Type | Expected layout to verify against actual declaring headers |
| --- | --- |
| Scalars | pointer 8; DWORD/BOOL/NTSTATUS 4; WCHAR 2; BOOLEAN 1 |
| `UNICODE_STRING` | lengths 0/2, pointer 8, size 16 |
| `OBJECT_ATTRIBUTES` | length 0, root 8, name 16, attributes 24, security 32, QoS 40; size 48 |
| `IO_STATUS_BLOCK` | status/pointer union 0, information 8; size 16 |
| `BY_HANDLE_FILE_INFORMATION` | attributes 0, three FILETIMEs 4/12/20, volume 28, size 32/36, links 40, ID 44/48; size 52 |
| Win32 `FILE_RENAME_INFO` | one conditional leading field/union at 0, root 8, name-byte-length 16, inline name 20; source-derived expected size 24, host header/compiler ABI still OPEN |
| `FILE_DISPOSITION_INFO` | BOOLEAN at 0; expected size 1 |

Do not pack pointer fields. For rename, a conservative zeroed allocation is
`sizeof(verified structure) + UTF16_name_bytes + 2`, with counted length excluding
the NUL; actual SDK/API acceptance is a gate. Require exact synchronous success
and correct created/opened disposition. Pending, unsupported, incomplete or
unknown results cannot publish success or release physical ownership early.
Headers, target compiler, Python architecture and wrapper signatures must be
bound in hosted evidence; none has been exercised for this checkpoint adapter.

## Sharing, substitution and original-test fidelity

No deny-delete sharing choice is accepted by this packet. The proposed
short-lived removal-handle denial is distinct from sharing on persistent parent
and lock handles; neither can be credited without its own source/race proof.
Two original tests
actually rename the opened parent and unlink/rebind the checkpoint or persistent
lock. If a proposed sharing mode prevents those setup mutations, record the
setup as not realized. That is not a pass of the original negative or a basis
for removing its assertions.

The compatibility candidate permits delete sharing on persistent directory/lock
handles so those attacks can occur, then relies on real relative opens and
identity checks. It remains **unverified**, especially for a directory converted
to a reparse point while its handle is held. A private temporary-file handle can
use stricter sharing, but that does not prove parent safety. C2 must establish
the exact access/sharing/race contract or A remains unavailable.

Define linearization at owned native operation dispatch and never retarget
already-owned physical work to a newly substituted path. Revalidate the live
root/parent chain at entry and retain the pinned identities through the call.
Do not claim a global namespace freeze from a pre/post path check. Explicitly
test mutation before entry and at barriers around native open/replace/remove.

Existing failure/cancellation tests patch `os.open`, `os.replace` and `os.unlink`.
A native implementation would bypass those patches. Future implementation must
bind their real fault/barrier delegates to the canonical backend operation,
with genuine RED and unchanged inputs, verdicts, assertions and budgets. Passing
an untriggered old patch is not native coverage. Retain native independent-process
writer exclusion, PID ownership, unlock/cleanup errors and physical-drain tests.

## Owner policy inputs: not yet approved for checkpoints

These are specific proposed choices, not a request to create objects or change
accounts. Root will present the reviewed packet to the owner.

| Input | Concrete proposed initial policy | Still requires owner disposition |
| --- | --- | --- |
| O1 new-object ACL | Explicit owner = process TokenUser; protected DACL grants that user and SYSTEM full reviewed access; no added Administrators ACE. Read back owner/DACL through the held handle before private bytes. | Confirm these principals for service checkpoint, lock, temp and private diagnostic objects. Task155 P1 is not this approval. |
| O2 existing root/files | Inspect only. Proposed strict profile: owner = process TokenUser, protected non-null DACL with the closed TokenUser/SYSTEM access set and selected rights from O1, verified through held-handle readback. SYSTEM access ACEs belong to this strict profile. Other ordinary principals must receive neither data-read nor write/delete access; inherited/broader allow ACEs or unknown ACE/owner refuse. | Confirm the strict profile. SYSTEM or Administrators ownership instead of TokenUser, Administrators ACEs, and any broader principal/access set are separate broader-profile decisions. No automatic repair, owner rewrite or ACL update is proposed. |
| O3 service account | Initially an ordinary non-elevated service user, with no enabled/unknown backup/restore privileges; actual token facts recorded truthfully. | Confirm the supported service-account/elevation envelope. An elevated diagnostic is not ordinary-user qualification. No privilege/token transform, restricted child, new account or host setting change is authorized here. |
| O4 filesystem/architecture | Initially local fixed NTFS on verified Windows x64, CPython 3.12/3.13. Other profiles refuse until separately qualified. | Confirm this initial deployment envelope. A genuinely eligible proof environment has not yet been identified; do not launch a known-ineligible qualification job. |

O1 and O2 describe the same proposed closed privacy boundary: SYSTEM is an
allowed access principal, not automatically an allowed alternative owner. A
data-read grant to Everyone, Users, Authenticated Users or another ordinary
principal is not implicitly acceptable merely because writes are restricted.
No checkpoint ACL, account or filesystem profile is adopted by this packet.

The production root must already match the selected existing-object profile
before the store opens it. Trusted composition owns any deliberate prior root
creation; the store creates no directories and repairs no existing owner/DACL.
An existing root or file with broader inherited access is ineligible under the
strict proposal, rather than a candidate for automatic tightening.

Source/profile note: a current `tmp_path`, a normal Windows account, a runner
label and inherited test-directory ACLs do not establish fixture eligibility.
The proposed non-elevated/no-enabled-backup-or-restore service-account rule in O3
is still unapproved, and O4's eligible environment remains unidentified. If the
selected account/ACL profile is already known ineligible, do not launch its
qualification job. Resolve the specific owner/source/environment disposition;
existing authorization for ordinary necessary hosted services is not a reason
for a new generic services-permission question.

Use public [security-descriptor construction](https://learn.microsoft.com/en-us/windows/win32/api/sddl/nf-sddl-convertstringsecuritydescriptortosecuritydescriptorw)
and [held-object security inspection](https://learn.microsoft.com/en-us/windows/win32/api/aclapi/nf-aclapi-getsecurityinfo),
with explicit buffer ownership. Construction returns an opaque self-relative
descriptor; its exact creation-call compatibility must be source-checked.
Inspection requires READ_CONTROL and is not a race-prevention primitive. No SACL
access or privilege enablement is needed/proposed. Never infer creation owner
from the elevated token's default owner or repair a mismatch after creation.

## Engineering gates and acceptance

| Gate | Exact unresolved proof |
| --- | --- |
| C1 open/classifier contract | Qualify the exact directory-object type, granted rights, process context, lifetime, flags, trusted-root bootstrap, relative resolution/reparse behavior and held-root local-NTFS classification. CreateFileW-to-NtCreateFile use is a source-supported candidate, not a factory prohibition or explicit guarantee. No absolute-NT reacquisition is required solely by wording; C1 remains OPEN. |
| C2 held-parent/share semantics | Actual parent swap, late unlink and held-parent reparse conversion with setup completed; no attacker-target I/O through every relevant interleaving. A favorable finite probe alone cannot settle an ambiguous security contract. |
| C3 replacement/removal | Qualify class-3 relative destination and atomic old-or-new visibility; preserve prior state on failure. Close the object-disposition/name-race gap; prove or reject fresh deny-delete-share removal handles and exact cleanup/clear without crediting blocked original setup. |
| C4 ABI/completion | Mirror conditional declaration resolved only at source level. Actual declaring host headers/compiler/wrapper ABI, widths, disposition, synchronous completion and unknown/pending refusal remain OPEN. |
| C5 writer/lifetime | Same/native cross-process exclusion, alias identity, CRT/stream transfer, fdopen/close faults, eager registration and lock retained through real syscall drain/cancellation. |
| C6 policy/full owner | O1-O4 approved and observed, creation/readback/refusal tests, original wire/privacy/admission regressions and both Windows owners complete without new skips or budget changes. |

Public errors remain only existing sanitized `checkpoint_failed` or
`checkpoint_in_use` as appropriate. Preserve primary cancellation/failure and
previous valid state; OS messages, paths, names, article contents, credentials,
SIDs and ACL text do not enter public errors or diagnostic capsules. Diagnostics
may record bounded case IDs, closed outcomes, native status numbers and boolean
identity/security predicates. Unknown cleanup ownership never authorizes deletion.

ADR check: **new Proposed ADR required before adopting A's native authority,
ACL and eligibility policy**. Governing path remains ADR-105; B needs no changed
decision. This two-document packet creates no ADR and promotes none. Root owns
any later decision record, source release, independent review, Git publication
and hosted execution. No production/test/task/accepted-ADR/CI/admission edit,
native/FFI/SDK/compiler/app/service/DB/browser/model start, payload download or
Actions evidence GET occurred in preparing this packet. Visual and RG sources
remain frozen.
