# Chat streaming fixture database lifetime

Associated task: `TASK-13260.278.18.83.147`.

Goal: close the private test-owned database after its in-process TestClient has
exited and before the existing strict main/WAL/SHM deletion. Preserve every
original endpoint, usage, auth, provider, cleanup and budget assertion.

Own only this plan, the canonical147 record and
`tldw_Server_API/tests/Chat/integration/test_chat_endpoint_streaming_normalization.py`.
Root owns Git, publication and future native acceptance. No local listener,
service, browser, model/cache access, install or hosted log/API/artifact read.

ADR required: no. This is test-owned resource retirement through the existing
public `CharactersRAGDB.close_all_connections` API, not a new database lifecycle
rule. ADR-020 and ADR-080 ownership boundaries remain unchanged, including no
shared PostgreSQL pool closure; ADR-059/084 govern task editing and identity.

## Stage 1: Bind source and static baseline
**Goal**: confirm the missing owner cleanup before writing regressions.
**Success Criteria**: current module matches the inspected source; production
database/pool and shared fixture hashes are recorded. Baseline static exits and
findings are retained without formatting, policy or baseline changes.
**Tests**: source/fixture analysis and authorized static-primary Ruff/Black/Bandit.
**Status**: Complete

## Stage 2: Prove the real-handle leak without a listener
**Goal**: demonstrate genuine causal RED before changing the shared helper.
**Success Criteria**: an actual private SQLite handle remains usable after the
old helper returns; ordering and entry/health/body/exit/cleanup failure controls
show missing retirement. Fake TestClient boundaries never start app lifespans
or listeners. Unrelated private database/pool survival is required.
**Tests**: the new real SQLite handle control and parameterized boundary controls
with unchanged helper under APPENV/private/offline/named-plugin fixtures.
**Status**: Complete

## Stage 3: Retire only the owned database after client exit
**Goal**: wrap the existing shared helper in one outer try/finally.
**Success Criteria**: all six original client consumers receive cleanup only
after their TestClient exits; exceptions remain visible; every original test
body, assertion, parameter, provider seam and strict unlink is unchanged.
**Tests**: causal controls GREEN and complete affected module with original
300/thread timeout, explicit synthetic key/USE_OPENAI_MOCK_SERVER=0, noDocker,
private Jobs/TMPDIR/cache paths, models offline and no installs. Scoped syntax,
baseline/current Ruff/Black/Bandit and source/AST inversion checks.
**Status**: Complete

## Stage 4: Independent review and publication
**Goal**: freeze exact source/record/plan for root's actual-source review and
normal same-PR publication.
**Success Criteria**: review and actual publication recorded before closure;
Windows, real PostgreSQL, provider/model, whole-shard/CI/release gates remain
separate and open. Retain this plan while required publication is pending.
**Tests**: root-owned exact source/index review and normal configured checks.
**Status**: In Progress

## Local causal and full-module evidence

Baseline module25713B/SHA6f231e2d2491b2a3091c0190bb13cea3a176c87f761dcea0d55129d32e4f69a8.
With only the new controls appended, the entire original byte/AST prefix was
unchanged. Genuine original-helper RED:7failed/11deselected/2warnings/16.95s,
natural exit1. The real saved private SQLite handle remained usable, normal
and failure paths had no database-close event, and a cleanup exception was
never reached. This proves missing retirement on POSIX; it is not a fabricated
native WinError32 reproduction.

The sole helper correction wraps its existing body in outer try/finally, with
public database cleanup after the TestClient context exits. All original test
bodies, parameters and40assertion nodes are exact; current assertions49.
Removing only the three new control definitions and unwrapping the helper
restores the whole original module AST. No global pool drain, raw live-thread
closure, sleeps/retries or exception suppression was added.

Causal GREEN:7passed/11deselected/2warnings/29.99s/natural0. It proves normal,
entry, health, body, exit and cleanup failure ordering/identity, real handle and
private-pool retirement, main/WAL/SHM deletion and unrelated database/pool
survival. This subset is included in the complete module, not additional cases.

After root supplied the frozen Task151 migration, the complete unchanged
18-case selection finished18passed/0skips/deselections/failures/errors,
411warnings/183.93s/natural exit0. All11original cases, including all five
usage-chunk variants, passed along with the seven new controls. Source binding
BEFORE and AFTER was exact for both:

- Task147 test30120B/SHA5d048928c91cc3456150ed5712ecafbcd8651af417d55aaea2ffb172d7b4bdb7.
- Root-owned Jobs migrations57282B/SHA6ce433a84f76c916e52fe83b4a1f4e0056c4c2dce432d6d1ca4953efcb183e49.

The shared Jobs change is separately owned and reviewed; this result does not
qualify its full subsystem or the repository's mutable head. No source edit or
second test process from this unit overlapped the full run.

All full tool-returned outputs and natural exits are retained in RAM. RED
output9318B/SHA1727e9cf28b5e4330217d54e40d74d08d4858922064442e7d4d3bfe76abd4c25;
causal GREEN4996B/SHAd8bce35cf1568824461ef598c364418b12133bf2ecd06aaf30e3c50becff785a;
complete module5683B/SHA0482b3693408299d526e3b9f54f10cd3905bf1db20c5be1470fe23fdb105a239.
Private local JUnit3896B/SHA4ac435c8f432b6ade5f75fa7afdbe264e18cc9f68b7cdb9ea200be5bc812e63e
independently records18unique names/allpassed, including the five original
failed Windows parameter identities. It is not hosted/native evidence.

Both commands activate existing APPENV3.12.13 and use the approved overlay
first in PYTHONPATH, private task-specific TMPDIR/basetemp/HF/ST/XDG/Jobs paths,
named asyncio/timeout/mock plugins, no cacheprovider/bytecode/autoload,
original300/thread watchdog, noDocker/model downloads, HF/transformers offline,
telemetry disabled, USE_OPENAI_MOCK_SERVER=0 and an explicit synthetic key.
The new controls use a no-listener fake client; the full scope retains the real
in-process TestClient and original controlled external-provider seams.

Authorized static-primary3.11 baseline/current Ruff both report the exact same
ONE inherited I001 at line1, exit1, rawJSON fingerprint
c187bb7d28750bb9f68d8f6c5a0614a181638affb1526639ea6b2882566aa69f.
Black passes before/after, with no formatting change. Bandit40→49LOW B101
assertions only, no MEDIUM/HIGH/nonassertion/errors/nosec, actualexit1both.
An initial fake fixed-CSRF value introduced2B105 findings; replacing only that
new fixture value with secrets.token_hex(16) removes them while keeping exact
CSRF transfer assertions. No original credential, suppression or baseline was
changed. Final raw BanditJSON SHA
d6cc1108fbf75549a92af99c4136e6520cbe5eda39b039df624f7090c357388a.
APPENV3.12 syntax/whole-original AST inversion pass.

Root independent actual-source review is requested at the final hash. Normal
publication and actual native Windows/realPG/provider/model/whole-CI/release
qualification remain OPEN. No Git/index/ref, hosted API/log/artifact action,
install, model, browser or standalone listener/service was performed here.

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.
