# QuickLaunch fake HTTP fixture setup — Task131

Associated task: TASK-13260.278.18.83.131, official 130→131 renumber. The plan
write overlapped completion of the tracking command; final 131 was confirmed
before all source/test edits.
ADR required: no. This removes an incidental synthetic-fixture DNS lookup without
changing production DNS, networking, API behavior, timeout or durable policy.
ADR-059/084 govern records; root alone publishes and performs hosted qualification.

## Stage 1: Bind observed setup and deterministic mechanism
**Goal:** Preserve the actual Task95 result and prove the fixture dependency.
**Success Criteria:** Actual generated fixture/real stdlib server binding fails a
bounded held getfqdn control with sockets replaced; no local listeners or DNS IO.
**Tests:** New pure module, unmodified original fixture RED, refusal/cleanup controls.
**Status:** Complete

## Stage 2: Minimal fixture correction
**Goal:** Override only HTTPServer.server_bind in the generated fake API.
**Success Criteria:** Delegate real TCPServer.server_bind, retain numeric bound
server_name/server_port, HTTPServer reuse and close-on-constructor-failure behavior,
real BaseHTTPRequestHandler200/503 and all original launcher/proxy/budget assertions.
**Tests:** Real stdlib constructors/HTTP parsing with fake socket IO; exact probe
snippet under a fixed fake opener for refusal/timeout; original AST/source retention.
**Status:** Complete

## Stage 3: Verify and freeze
**Goal:** Hand source/raw security findings to independent root review.
**Success Criteria:** Complete pure controls/static/Bandit; no production/script,
original assertions, admission or budgets changed; no local server/native replay.
**Tests:** Pure module, scoped Ruff/Black/AST/Bandit; source and canonical records.
**Status:** Complete

## Stage 4: Root publication and actual original qualification
**Goal:** Normal semantic publication followed by the unchanged original hosted case.
**Success Criteria:** Fresh candidate real-HTTP proxy-health result under the original
5s health/2s probes/90s launcher/300s watchdog; no retries or observer acceptance shortcut.
**Tests:** Root-owned hosted Mac312/313 qualification. Local pure GREEN is not this gate.
**Status:** Not Started

Root-supplied, once-read Task95 evidence: run47257923337/fd92/push1, Mac312
job144789833963/runner1000985171. PortAudio/dependencies succeeded; actual original
case failed04:50:26–04:50:52Z; source guard/upload succeeded. AnnotationSHA
20a3c843bcf91b4d7766353d385ea813b698a1ced2e09e8a1e394cdfe8e412c5;
binding984bb197bf7153711a1e4fb03c436442a7091acc99ed3fbb15f3f3a0c50eb097.
Artifact15810306808 ZIP709B/SHA298472e6b519f84775a0153b3f14bcd2ab1d1382389606f82cde52bdc9052d49;
JSON3493B/SHA319c7f32539d275f195d4591e1713f31d9c8ccf34320a49dabc55b7f4904cc89.
These receipts are supplied by root; this implementer never reads/refetches them.

27 closed events place import end1.694s/socket-bind end1.6948s/fqdn begin1.6949s,
without fqdn/bind end or listen. Two probes each fail after~2.004s and parent fails
11.8586s; teardown passes12.2012s. This identifies the observed FQDN/setup boundary,
not a specific external resolver cause or proof excluding observer effects. The
separate deterministic control proves the unnecessary dependency can cause this
failure shape. At this initial checkpoint, Mac313 was not yet job-bound/read;
the later supplied corroboration is recorded below.

Only fixed checked-in generated code may execute inside the pure harness, with
restricted imports, fake os/sys/open/socket/serve boundaries. No local native socket,
server, process, DNS, application/provider/model, install or network execution.

## Local source qualification and remaining gates

The unchanged generated fixture failed the actual stdlib/getfqdn held-boundary
control: 1 failed, 7 passed, 3 inherited warnings, 0.46 pytest seconds, natural
exit 1. The first implementation used nested triple-double-quoted docstrings in
the generated string and produced 5 failures/3 passes in 1.39 seconds; this was
an editing syntax error, not additional causal or native evidence. Correcting
only those delimiters gave 8 pure passes in 0.21 seconds. A later selected
three-case tool result was lost to context output truncation and is UNKNOWN.

After normal formatting, the final stable whole pure module passed all 11 cases
in 0.09 pytest seconds, natural exit 0, with 3 inherited warnings and no skips or
errors. The tool wall time including formatting was 2.003 seconds. Real stdlib
constructors, bind/listen delegation, HTTP handler/wire parser and urllib error
processing run behind fake socket IO. Controls preserve healthy 200/unhealthy
503, poisoned-proxy handling, exact refusal/timeout identity, the two-second
probe timeout, crash-before-bind and constructor cleanup. This is not a local
execution of the original real-HTTP launcher case.

Only the generated fake-API literal changes. Replacing that literal restores
the outer module AST exactly; all 93 original `_require` verdict ASTs remain.
Removing the import/subclass/constructor change restores the nested program AST
exactly. The original nested program matches Task95's pinned SHA b623fc5c… .
All three production quick-launch scripts are byte-exact Native HEAD
fe2854d10835870574e1f39a298365d232ac55a1. The original 5-second wait, 2-second
probe, 90-second launcher and 300-second watchdog are unchanged.

Configured Ruff: original baseline/current one identical inherited I001;
new pure module zero. New pure module Black clean; outer/nested AST and scoped
whitespace checks clear. Raw Bandit: original baseline/current zero findings;
new pure module 25 LOW B101 and 1 MEDIUM B102 at line 42, errors zero, exit 1.
The B102 remains UNSUPPRESSED with independent root's trusted-test-code
false-positive disposition: only the two
fixed checked-in programs execute with restricted imports/fake IO, and no
user/environment-derived code enters `exec`. No zero-findings/security-green
claim is made. Existing original formatting/import drift is not broadened.

Initial independently reviewed source freeze (superseded pure-module hash below):

- Original fixture module: c1b25be680c36d10b9c32fb4462e07e32b9db6cf8e5fd5cac97ca6433cdcda84.
- New pure module: 4cdc7ba374fc64df34ffbad7f2633a97c6451dcab2fdb2c222a471b3930dd396.

Independent root actual/security review is CLEAR at the two frozen source
hashes above; normal publication and actual hosted qualification remain pending.
Root will update only the Mac diagnostic
application-source pin/expected-source guard after the reviewed Native candidate
commit is known. Task95 workflow/plugin/tests are unchanged here. Immutable 5ed
must remain unchanged; a repaired-candidate result is never an original-5ed
pass. The actual failures and the earlier unbound checkpoint stay retained.

## Independent review and Mac313 corroboration

Root independently read the complete harness and generated fixture/probe,
confirmed both AST inverses, all 93 verdicts and three production launchers,
and reviewed the real stdlib delegation and failure controls. The single raw
MEDIUM B102 at line 42 is trusted checked-in TEST CODE: two fixed literals,
explicit kind, restricted imports and fake IO; no untrusted input or production
execution is introduced. The finding stays UNSUPPRESSED, not a Bandit-zero claim.

New root-supplied evidence binds the same run47257923337/fd92/push1 Mac313 cell:
job144789834149/runner1000985190, three-annotation binding
cb9c38f6d8a9dede8685db42e966383033861fc08ad0479d39d0f9eea7d72a6b.
Artifact15809584716 was consumed ONCE by root in RAM60081, never refetched:
ZIP722B/SHA609cbceaec9b4e4491fa3e2e97bbae7c0da42303f3168b09bb0c157aa74bceb5;
JSON3516B/SHA57a5e76d9a8e52fb4f2a7dc0bfdcb819f1fd4626bbb6537ae3be0240b081cd86.
The 27 events show import end2.39653s, socket bind end2.397515s, fqdn begin
2.397676s and no fqdn end/listen; probe intervals8.605335→10.615803 and
12.035191→14.040204 end in URL errors (root reports delegated durations about
2.0049/2.0046s). Parent fails14.07796s; teardown passes14.44360s. This is the
same observed setup boundary; external resolver cause remains unknown and
observer effects are not excluded. Both original cells remain failed, and
actual repaired-commit hosted GREEN remains OPEN. No new artifact/log read,
test/native run, or diagnostic pointer edit was performed for this update.

## Publication-quality correction and current freeze

The initial global publication check FAILED: unchanged `test_quality_triage`
scanned 5721 files/992 flagged and found one new enforceable offense in the
pure module, `tautology_suspect=1`, `assert inside fake class Request:94`.
The baseline and detector remain byte-exact HEAD; no suppression was added.

`Request` now records all requested `makefile` modes. The real stdlib HTTP
handler's healthy/unhealthy tests assert exactly `['rb']` outside that fake,
retaining the mode verdict alongside the actual 200/503 wire and closure
checks. A new fault control injects `wb` into the real handler boundary and
requires that wrong mode to remain observable, plus real 200 wire and closure.
It first failed on the old in-fake assertion: 1 failed/11 deselected,
3 inherited warnings, 0.13 pytest seconds, natural exit 1.

The complete corrected pure module passed 12 cases with 3 inherited warnings,
no skips/errors, 0.15 pytest seconds, natural exit 0. Ruff and Black are clear.
One-file analysis by the unchanged actual analyzer returns no report/zero flags.
Root must rerun global quality after this source change; no global-green claim
is made. No original real-HTTP case or local native IO ran.

Current pure module: 11855 bytes, SHA
e67d60b973956be9c6c32e96730e284a9fdcef80ef7ff6ec450fe2dcc52fcc9a.
Inverting only the recorded modes/external verdict/new fault control restores
the independently reviewed 4cdc7ba3… bytes exactly. The original fixture stays
c1b25be6…; all 93 original verdicts, scripts and budgets stay unchanged.
Raw Bandit is 28 LOW B101 plus 1 MEDIUM B102 at unchanged line 42, errors zero,
exit 1. Root's trusted checked-in-literal disposition remains applicable to
that unchanged boundary; the finding stays UNSUPPRESSED.

This bounded delta awaits independent root review (Stage 3 reopened); actual
hosted qualification remains OPEN. No exports or temporary manifest files were
created for this correction. No diagnostic pins, Git/index or publication edits.

Root final bounded delta review CLEAR on pure module e67d60b973956be9c6c32e96730e284a9fdcef80ef7ff6ec450fe2dcc52fcc9a. Independent whole-AST inverse restores the previously reviewed harness after only the mode recorder, external rb verdict and one wrong-mode observation control. Original fixture c1 and all93verdicts remain unchanged. Full unchanged quality detector rerun:5721scanned files/991historical flagged, ZEROnew/worse, natural0; baselineSHA110ba359d5b0462418d509a0cda7592dfee8b00dd9def3dff38f29a2b4e3a5b3 unchanged. These are file counts, not cases. No native/hosted outcome follows.
