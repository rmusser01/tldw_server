# Owned Claims property Media lifetime — Task149

Associated before edits: TASK-13260.278.18.83.149. Own only the two assigned
property modules, a focused lifetime-control module, this plan and canonical149.
ADR assessment: no new durable rule; fixture-owned SQLite construction/cleanup
preserves existing database ownership and publication contracts. ADR020/059/084
remain governing. No production, Jobs-bootstrap or Chroma change is in scope.

## Stage 1: Reproduce the owned Media leak
**Goal:** Establish real-handle lifetime RED before the held Task151 change.
**Success Criteria:** Execute each supplied minimal generated inner case with
normal Media SQLite operations; at the TemporaryDirectory exit boundary its
actual connection must already be closed. A separate registered foreign pool
must retain its real row and remain usable. Preserve business assertions.
**Tests:** order=[1]/skips=set(); order=[1,2,3,4,5]/skips=set()/duplicates=[];
text_size=1/excess=1. No local services/listeners/models/PG/native Windows.
**Status:** Complete

## Stage 2: Make ownership and teardown explicit
**Goal:** Give every generated Media DB a private SQLiteBackend and retire only it.
**Success Criteria:** Original property assertions/examples/deadlines and real
DB operations stay exact; close session then its explicitly owned pool before
directory deletion, including body failure. No factory-wide drain, worker
cross-close, swallowed deletion error, sleep or manual GC.
**Tests:** Same minimal controls, foreign-pool survival and focused fault paths.
**Status:** Complete

## Stage 3: Verify preserved properties and static limits
**Goal:** Run affected properties and relevant safe controls once source is stable.
**Success Criteria:** Original settings/strategies/assertions remain exact;
full affected scope and baseline/current Ruff/Black/Bandit are recorded honestly.
**Tests:** APPENV3.12/approved overlay/private TMPDIR/named plugins/offline/no
Docker, unchanged property examples/deadlines; authorized3.11 static profile.
**Status:** Complete

## Stage 4: Independent review and publication
**Goal:** Freeze for root actual/index review and normal publication.
**Success Criteria:** Scope/hash/evidence/known limits recorded, no self-publication.
**Tests:** Root independent source/index review. Actual Windows/PG and unrelated
original Chroma/Jobs failures remain open; no broader native/CI pass inferred.
**Status:** In Progress

Source-first finding: Media close_connection releases persistent references but
SQLite return_connection does not close the pool's thread-local connection.
Current generated fixtures never own or close that backend lifetime. Original
29FAIL733PASS54SKIP receipt is supplied by root; no log/API/artifact/ref read.
Task151 must stay held until the initial real-handle RED is bound and reported.

Initial bounded controls completed before root released the151 production hold:
all three supplied minimal inner cases reached the original property body's end,
then failed at the real-handle check before TemporaryDirectory removal: SELECT1
did not raise the required closed ProgrammingError. RED3FAIL/6warnings/3.47pytest
seconds/natural1. The new control observes a real constructor/SQLite connection,
not a DB double. Controlled failure cleanup closes only recorded fixtures.

Fix: each generated case explicitly constructs a normal private SQLiteBackend,
registers its pool.close_all with an ExitStack before MediaDatabase construction,
and passes that backend to the original Media constructor. Existing try/finally
db.close_connection remains unchanged. ExitStack exits before the original
TemporaryDirectory, and still closes the pool if constructor/body/session-close
fails. No global factory drain or Jobs/Chroma production change.

The same three real minimal cases now PASS/6warnings/9.93pytest seconds/natural0.
All actual Media handles/pools close before directory cleanup; a separate
registered factory pool's actual row/handle survives until its own test cleanup.
No live worker is created or cross-closed. Private APPENV3.12/overlay/TMPDIR/
HF/ST/XDG, named asyncio/timeout/mock plugins, no cacheprovider, offline and
no-Docker profile; original300/thread watchdog remains unchanged.

Whole-module AST inverses restore both originals exactly after removing only
the explicit backend/ExitStack additions; all8+15 original assertions and every
settings/strategy/deadline are exact. Static-only3.11 Ruff/Black baseline/current0
on both properties and new control. Raw Bandit23→30LOW B101 only/errors0/exit1;
no non-assertion finding or suppression. New control quality flags0. Full original
property modules wait for root's151 source quiescence/binding before execution;
no full-property, native Windows/PG or unrelated failure qualification yet.

## Full original property verification at frozen151 migration

Root released the full cohort after freezing Jobs/migrations.py at57282B/SHA
6ce433a84f76c916e52fe83b4a1f4e0056c4c2dce432d6d1ca4953efcb183e49.
Source check first confirmed that these properties do not construct Chroma:
publication uses hand-checked calculations; recovery invokes the calculator with
read_vectors=None, returning exact calculations or no_embeddings before vector
reading. Enqueue only admits Jobs; no worker/vector-reader context is called.
Imported Chroma classes are not constructed. Root153's separate work is outside
this verification claim.

The two complete original modules pass all3 original property nodes,6warnings,
no skips/failures,161.39pytest seconds, captured natural exit0 and170.889s outer.
Hypothesis statistics explicitly stop at unchanged max_examples20/25/20;
strategies, deadlineNone and original300/thread watchdog remain exact. The
three already-passing minimal lifetime controls were not replayed here. These
are3 full properties plus3 distinct lifetime-control nodes, not68independent
tests or additional native coverage for overlapping generated examples.

All four before/after hashes match: frozen151 migration above; publication
21e6172d5e85476efa2c7fc491497ad6fc8135a465522acc520bebc0b59a9220;
recovery32014909abfffa12693004d326f7cc16c78d4e201c8ab951c2fd52edcebf5f4a;
lifetime controlfdb861d302f841afc65e1084b64eea95dcb02dcec243aa044e9e808c009cd67f.
No149 source changed after its minimal GREEN/static checks. The full command
uses only the two original modules, -v --tb=short --show-capture=no and
--hypothesis-show-statistics, with named hypothesis.extra.pytestplugin alongside
asyncio/timeout/mock. Hypothesis storage is private task149 storage, not an
existing example cache. All other private/offline/no-Docker settings remain.
The controller captures complete output in RAM before selecting bounded node/
statistics/footer metadata; no output recovery rerun or log/artifact read.

Stage3 local verification is complete; Stage4 root actual/index review and
normal publication remain open. Actual Windows/PG, original broader29failures,
Chroma and whole-CI qualification are not established by these local results.
All source remains frozen; no production edit or self-publication.

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.
