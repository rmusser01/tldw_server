# Exact Chatbook active-sync fixture bytes — Task145

Associated task: TASK-13260.278.18.83.145, officially created before this plan
and all source edits. Own only the linked-content test module, this plan and
the canonical145 record. Root owns independent review and publication.

ADR assessment: no new durable architecture rule. This preserves the existing
exact note-content/export/import/fingerprint contract and changes only a test
fixture writer. ADR-059/084 govern records. Production newline handling,
content fingerprints, links, revisions and capture behavior remain unchanged.

## Stage 1: Bind source and historical failure
**Goal:** Identify the boundary without rereading hosted logs or artifacts.
**Success Criteria:** Preserve root-supplied original5ed Win312
chatbooks-streaming job144555973037/run47175053907 failure and source diagnosis.
**Tests:** Read-only fixture/import/export/active-capture and existing exact
LF/CRLF/CR controls; no runtime or source mutation.
**Status:** Complete

Root supplied a once-consumed log256599B/2374lines,
SHA016131cb0f77a4a2a2a6e084123f49491d828f88929469e1c092fc9c2d37728f,
footer1FAIL623PASS8SKIP/480.92s. The sole failing original case compares captured
CRLF Markdown with its declared LF NOTE. This implementer never reads/refetches
that log or any API/artifact. The original failure stays failed.

The fixture uses Path.write_text without newline control; production exports
and imports with newline='' and forwards the retained body into the active
notes.note fingerprint/payload. Existing CRLF/CR roundtrip tests forbid solving
this by production or expected-value normalization. This is a source diagnosis;
actual Windows qualification remains separate.

## Stage 2: Prove and correct the owned writer
**Goal:** Reproduce Windows text translation at the exact fixture boundary.
**Success Criteria:** A persistent control delegates the unchanged real
active-sync case, forcing newline='\r\n' only for its owned note_source-note.md
text writer. Original exact tuple must fail before correction; an explicit
UTF-8 byte writer then passes without changing the expected tuple or capture.
**Tests:** Focused genuine RED, then whole affected module including existing
LF/CRLF/CR roundtrip cases and exact link/domain/count checks.
**Status:** Complete

## Stage 3: Verify and freeze the bounded source
**Goal:** Prove assertion/source retention and static/security limits.
**Success Criteria:** Full module passes naturally in the authorized isolated
APPENV; original test ASTs inverse exactly after restoring only the byte writer
and removing the new control. Scoped baseline/current Ruff/Black/Bandit findings
are recorded without suppressions or baseline changes.
**Tests:** APPENV3.12 plus existing overlay/private TMPDIR/named plugins and
offline/no-Docker settings; static tools only from the authorized3.11 profile.
**Status:** Complete

## Stage 4: Root independent review and publication
**Goal:** Hand frozen source/record/plan to root; keep actual native gates open.
**Success Criteria:** Independent actual/index review and normal publication
are recorded before bounded closeout. No new Windows/whole-CI/provider claim.
**Tests:** Root-controlled source/index review and later hosted qualification;
no local Windows, listeners, services, browsers, models or dependency installs.
**Status:** In Progress

Private baseline captured before source edits:13239B,
SHAad5491a51c42dfd028fceb57103f33b6eb51248358a080ef57bac2665bd38540.
No Git/index/ref, network/API/log/artifact action is part of this unit.

## Local causal and verification evidence

The persistent control changes only Path.write_text for the exact owned
content/notes/note_source-note.md to delegate through newline='\r\n'. All other
text writers delegate unchanged. It invokes the original real active-sync test,
then additionally checks exact UTF-8 Markdown bytes, with no production or
expected-value normalization. The original code failed naturally at its existing
content/conversation/message tuple: CRLF note body versus LF NOTE.
RED: 1 failed/12 deselected, 7 warnings, 13.66 pytest seconds, natural exit 1.

The sole fixture correction uses write_bytes((frontmatter + NOTE).encode('utf-8')).
Whole affected module GREEN: 13 passed, 6 warnings, no skips/errors/deselections,
88.59 pytest seconds, natural exit 0. Existing LF whitespace/link tests, CRLF and
CR roundtrip cases, item counts and notes.note-domain verdicts are unchanged.
This is local real SQLite/active-sync behavior, not a native Windows pass.

Both commands activate APPENV3.12.13 and use the existing FastAPI overlay first
in PYTHONPATH. Plugin autoload and bytecode writes are disabled; named plugins
are pytest_asyncio.plugin, pytest_timeout and pytest_mock, with no cacheprovider.
Only this module is selected; RED uses -k windows_text_writes. Private task145
TMPDIR/basetemp/HF/ST/XDG paths, TLDW_TEST_NO_DOCKER=1, AUTO_DOWNLOAD_MODELS=false,
HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, OTEL_SDK_DISABLED=true and
USE_OPENAI_MOCK_SERVER=0 are explicit. Original 300/thread watchdog is unchanged.
No real browser/provider/model/listener/service/PG/Windows or install is started.

Source proof: removing the one new control and inverting only write_bytes plus
UTF-8 encode restores the whole original module AST. All 7 original functions
and 24 assertion nodes remain; current assertions 25. Imports and production
content/fingerprint/capture code are unchanged. Only the authored writer statement
was Black-formatted after GREEN; whole-module AST before/after is identical.
The new control and writer region both match configured Black120 formatting.

Static-only authorized Python3.11 profile: Ruff baseline/current zero/exit0.
Whole-file Black baseline/current both retain the same inherited exit1/message
SHA8b9a286fff4f6bde853e32893cb3a4ffee56848687e3ecd398e51312df065de7;
no broad original formatting. Configured Bandit baseline0/current1 LOW B101;
ignore-nosec raw baseline24/current25 LOW B101, errors0, current exit1, no
MEDIUM/HIGH or non-assertion findings. Existing suppressions are unchanged;
none added. Unchanged quality analyzer baseline/current zero flags.

Initial local test source before root's simulation refinement:13964B/SHA
df4b640103880304eb44c99eff030f481d5123258e9866fbda130af34d4e54df.
Independent root actual/index review, normal publication and current native
Windows qualification remain OPEN. Existing original hosted failure, supplied
log boundary and all broader CI/model/release limits are preserved. No test
was rerun to recover missing output and no passing scope was replayed after
AST-identical formatting.

## Root review refinement and final freeze

Root confirmed the production-preserving byte-writer direction and found one
simulation issue: Windows default text translation must not overwrite an
explicit newline keyword. The regression helper now applies CRLF only for the
exact owned path when newline is absent/None; explicit empty/LF/CRLF settings
and every other path delegate unchanged. The fixture's original text call has
no positional newline. Concise test/helper docstrings were added.

Read-only extraction of that fixed checked-in nested helper with fake string
paths/delegation confirms absent+None translation, explicit empty/LF/CRLF
preservation and foreign-path preservation, without file IO. These finite
checks are not additional pytest/native cases. The affected real regression
then passed:1PASS/12deselected/7warnings/13.15pytest seconds/natural0. The
unchanged 88.59-second whole-module scope was not replayed. Retain the prior
13-case full result plus this one overlapping corrected-control finish; do not
count it as14unique cases or a fresh full-module run.

Final source14171B/SHA
0ac2aaabce71b46385564c6489ec81281737f652cc84b69cf8e8b477bcfaec6d.
Whole baseline AST inversion still restores all7original functions/24original
assertions, current25. Every inherited nosec line remains byte-exact. Final
Ruff0, new-function Black clean, inherited whole Black fingerprint unchanged,
quality flags0. Final Bandit remains configured1LOW B101/raw25LOW B101/errors0,
no MEDIUM/HIGH/non-assertion findings or added suppressions. Original tuple,
link/count/domain and production content/fingerprint verdicts stay unchanged.
Final independent delta/index review, publication and native Windows remain open.

Root independent ACTUAL SOURCE review is now CLEAR at the final 0ac2aaab… hash.
Reviewer read the final default-only simulation and production newline=''
export/import/capture forwarding, and independently inverted the whole module
to the original with all 24 original assertions exact/current 25. No production
or expected-value normalization. The final affected control result above is
complete (1 pass/13.15s/natural0); no further code change or test replay followed
review. Stage4 remains In Progress for exact index review, normal publication
and the separately open actual Windows/whole-CI qualification. Source frozen.
