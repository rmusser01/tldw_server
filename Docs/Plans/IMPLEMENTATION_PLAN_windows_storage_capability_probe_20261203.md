# Hosted Windows storage capability probe

Task: TASK-13260.278.18.83.123. This is a fixed diagnostic spike, not a production
storage adapter. Root alone reviews and publishes to the existing temporary branch.
No local native execution, services, installation or Git/index/ref mutation.

## Stage 1: Pin contracts and scope
**Goal:** Separate documented parameters from empirical acceptance.
**Success Criteria:** Primary references, fixed operation matrix and bounded public
receipts; no inference of race containment or power-loss durability from API success.
**Tests:** Pure ABI, literal-child, NTSTATUS and receipt-schema controls.
**Status:** Complete

## Stage 2: Pure fault controls and minimal probe
**Goal:** Exercise actual ctypes argument construction through fixed fake APIs.
**Success Criteria:** Every obtained handle is noninheritable and retired on success
and faults; no-replace collisions preserve both identities; malformed fields refuse
before native dispatch. Non-Windows entry never loads a Windows library.
**Tests:** Layout/offset checks, NTSTATUS/refusal/collision, query/close faults and
non-Windows no-native entry. No application or Windows calls occur in local tests.
**Status:** Complete

## Stage 3: Freeze and review
**Goal:** Prepare one disjoint Windows3.12/3.13 workflow and exact source hashes.
**Success Criteria:** Pure/static/security/actionlint results, independent root
review, application5ed and original workflows/cases untouched; no retries.
**Tests:** Full pure module, Ruff/Black/Bandit/actionlint and source/profile guards.
**Status:** Complete

## Stage 4: Root publication and hosted facts
**Goal:** Observe actual ordinary-user API results in a fresh runner-temp child.
**Success Criteria:** Closed receipts only, complete cleanup/fault accounting,
diagnosticOnly=true/nativeAcceptance=false. Actual capabilities stay unqualified
until hosted evidence exists; no production routing or privileged changes.
**Tests:** Root-owned first-push Windows cells; no local native replay.
**Status:** In Progress

## Fixed contract and evidence limits

- [NtCreateFile](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntcreatefile)
  documents a directory handle obtained from NtCreateFile as RootDirectory and a
  relative child name. FILE_CREATE refuses an existing target. Directory synchronous
  and write-through options are documented; the directory/open-reparse combination
  is not in its compatibility list. Probe that combination separately as empirical,
  contract-uncertain, with no OBJ_DONT_REPARSE assumption.
- [FILE_RENAME_INFORMATION](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_rename_information)
  supplies the target directory handle/simple relative name and ReplaceIfExists=false.
  [NtSetInformationFile](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntsetinformationfile)
  documents DELETE access and handle disposition; after successful disposition the
  probe only closes that handle.
- [File ID](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_id_info)
  and [attribute/tag](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_attribute_tag_info)
  queries check identity/type/reparse state internally; raw identities are never emitted.
- [FlushFileBuffers](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers)
  requires write access; volume-wide flushing needs administrative privileges and is
  excluded. [NtFlushBuffersFile](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-zwflushbuffersfile)
  is the documented user-mode name of the synchronous native flush. Record both API
  results on ordinary metadata-access and generic-write directory handles after
  create/rename/delete; success is not a crash/power-loss or reparse-race proof.
- [Python ctypes](https://docs.python.org/3/library/ctypes.html) describes explicit
  foreign signatures and native layout. Use fixed Windows-width integers and UTF-16
  buffers, not host-dependent c_long/c_wchar widths, so Linux tests inspect real ABI.

The bootstrap uses a fresh synthetic child of RUNNER_TEMP, not an application path.
No symlink/junction creation, ACL/settings/admin changes, volume handles, model,
browser, server or database. Only fixed literal child names are passed after the
trusted bootstrap. Handles are verified noninheritable and reparse/type checked.
Created synthetic bytes and receipts are the only writes. Bounded API/status/phase,
boolean and count fields exclude paths, content, arguments, environment and credentials.

ADR assessment: diagnostic evidence establishes no new durable rule, so no new ADR
is needed here. Accepted ADR-050 remains unchanged. A later Windows storage or
durability backend requires a separate proposed ADR and qualification; no successful
probe automatically authorizes it.

## Source qualification and limits

The initial31 controls failed on the missing implementation; these were feature
contract REDs, not Windows causal evidence. The first implementation passed31.
Five additional ownership/refusal controls then produced4FAIL/1PASS: three unowned
handle operations reached the fake API, and access denial falsely counted as removal.
Those dispatch guards and exact STATUS_OBJECT_NAME_NOT_FOUND admission are fixed.
A preexisting-output-directory control causally failed, then passed after refusing
adoption/publication there. An old-name-preservation negative failed because rename
credited a second name; the probe now verifies both new identity and old-name absence.
All failures remain recorded; no native result or historical-cause claim follows.

Final full pure module45PASS/3inherited warnings/no skips/errors/natural0 in0.31pytest
seconds on macOS/Python3.12. It uses only fixed fake native APIs and temporary receipt
files, not Windows libraries, services, sockets, application imports or real databases.
The fixed-width layouts are Linux-portable test code; no Linux or Windows execution
is claimed here. Actual NtCreateFile/NtSetInformationFile buffers/signatures, NTSTATUS
errors/pending refusal, handle retirement on every exercised fault, close uncertainty,
collision/rename identity, output ownership and closed failure packets are covered.

Configured Ruff/Black and cached actionlint pass; formatting changes are AST-identical.
AST/whitespace checks pass. Raw Bandit exits1 with55LOW(52B101,1B404,2B603),0MEDIUM,
0HIGH/errors, no suppressions. B101 is test assertions; the other findings are the
subprocess import and two fixed read-only Git source-guard calls through an explicitly
resolved executable with10-second bounds. They await root's exact-site disposition;
this is not a Bandit-green/zero-findings claim.

The workflow has only Windows3.12/3.13 and a10-minute job bound; its three push paths
and concurrency are disjoint from the existing diagnostics. It installs only Python,
not application dependencies, and leaves frozen application5ed/original cases alone.
Closed receipts are capped1024; capsule size is capped262144B. Root refusal/partial
coverage, any unconfirmed handle close and every failed invariant remain explicit.
Publication/source/runtime fault packets always retain diagnosticOnly=true and
nativeAcceptance=false. No real reparse point or concurrent race is exercised; the
default hosted token/ACL/filesystem and hardware/power-loss guarantees are not proven.
No volume-wide flush, ACL/settings/admin change, privilege adjustment or production
storage routing exists. The mandatory existing native durability barriers are intact.

Prior source freeze reviewed by root before the bounded follow-up below:
- Workflow2597B SHA `b343321294b399833ca5fc9b8a0d0dd08546def6b62e93475585918457ebe337`
- Probe20765B SHA `f31e6f4f436b5bc71619b6708761cbf999c7cf85d62ec28d739c1ceec651254c`
- Pure tests15072B SHA `efd355ed63ce2080f8d3f3dea8f66dbc373d57ec684889735d120012213b00b3`

Stage3 remains pending root review; Stage4 is unexecuted. This implementer has not
mutated Git/index/refs, published/dispatched, read GitHub/logs/artifacts, installed
dependencies or run any Windows/native/application/server/model/browser operation.
Only official Microsoft/Python primary documentation was browsed for API contracts.

## Root review follow-up: write-capable parent observations and coverage

Root approved the remaining diagnostic/security boundaries, including unsuppressed
read-only Git B404/B603, and identified two reporting limitations. Eight new fake-API
controls causally failed8/45deselected in0.13pytest seconds: only the metadata root
was opened, so write-access identity/refusal/property branches were absent, and six
early refusals or a pre-removal exit still reported probeComplete=true. These are
diagnostic defects, not Windows capability findings. One patch-context mismatch made
no source write; no failed test or native result is promoted.

The original metadata/traversal root remains. A second NtCreateFile opens that same
synthetic root with the existing generic-write access mask. Its volume and file ID
must match the metadata root, with the same current no-reparse/noninheritance checks;
identity/property mismatch stops mutation. Refusal is retained as an observed result,
without ACL/admin/volume fallback. Root receipts explicitly label root_metadata or
root_generic_write. Both available handles observe parent flushes after directory
create/removal, so the write-capable result is no longer obscured by read-only access.

casesAttempted and attemptsComplete retain attempt completion; the original process
verdict still rejects observer/invariant faults or incomplete attempts. The new bounded
casesReachedFinalObservation count distinguishes zero early-refusal cases from five
completed cases plus one rename refusal. probeComplete now additionally requires all
six final observations and rootWriteAvailable. A successfully recorded negative
capability result is not full-phase coverage, and nativeAcceptance is always false.

All original45 controls, including all19 original test-function ASTs/decorators, are
unchanged; only the controlled Fake API supports the new root/refusal scenarios.
Final whole module53PASS/3inherited warnings/no skips/errors/natural0 in0.60pytest
seconds. Configured Ruff/Black/actionlint pass, formatting is AST-identical, and
AST/whitespace checks pass. Raw Bandit exits1 with72LOW(69B101,1B404,2B603),0MEDIUM,
0HIGH/errors;17 added assertion findings, no new suppression or executable security
boundary. The six mode/access probes, workflow, production and budgets are unchanged.

Current frozen sources for root's final delta review:
- Workflow2597B SHA `b343321294b399833ca5fc9b8a0d0dd08546def6b62e93475585918457ebe337`
- Probe22051B SHA `2894023221a35af23daf98bd65098d8ec7e64eda03dbf9efe1ea421e28cb691e`
- Pure tests20028B SHA `7f721f6d4259ec13bf5eb189a7e09c2d59248007a3610a88e9f921b305109873`

Stage3 remains In Progress for root delta review and Stage4 remains unexecuted.
No native/local Windows call, install, service, production edit, Git/index mutation,
GitHub/CI/log/artifact read or further network access occurred in this follow-up.

## Independent final clearance and publication handoff

Root final actual-source/security review is CLEAR on the revised b3433212 workflow,
28940232 probe and7f721f6d tests (full hashes above). Root reconstructed the original
f31e source byte-exactly from retained source reads, then reviewed the entire delta
and all8newcontrols. The same-root write identity/property checks, refusal facts,
coverage separation, synthetic namespace, fixed ctypes arguments, handle retirement,
exclusive closed outputs and source/observer guards fit this diagnostic boundary.
Raw72LOW remains reviewed and UNSUPPRESSED; no zero-findings or native-pass claim.

Stage3 is Complete. Stage4 publication/actual-hosted findings is In Progress, but no
publication or Windows result has yet been observed. Root owns the existing guarded
temporary-branch window for only these five files after the separate RAG125 Native
publication. Source remains frozen; no additional test/native/Git/network action was
taken here. nativeAcceptance=false and all directory-contract, adversarial/ACL/crash
and production-backend limitations remain unchanged. Task status/AC3 stay open for
the remaining publication/hosted record.

## Verified publication; hosted creation not yet bound

Root normally committed/pushed and verified e37e0accc30431f63a070ae51c27a962c8993873,
parentfd92dfafab77b4276946c62f03106b8814a07f1e,
tree dcaeacf0e737b55b6bda7a935585446fe150efb4, exact5files/70188B,
patchSHAeac0bd2942dc66a7c40e44d2613849c526ffcc5012b4c6061abd859f92ac9439.
Normal hooks and independent root source/security review plus exact composite index
proof are retained. Remote REST/GQL identity matched; Nativefe2854/all23checkpoint
paths were restored byte-exactly and the guarded branch window closed.

The initial matching run-creation list was EMPTY. No run identity, queue/execution,
capability or artifact outcome is claimed; the publication is reserved, not replayed.
Stage4 and hosted AC3 remain open/In Progress. This is publication evidence only,
not native acceptance or a Windows durability proof. Source remains unchanged.
