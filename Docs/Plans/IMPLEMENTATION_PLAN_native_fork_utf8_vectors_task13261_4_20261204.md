# Native fork UTF-8 fixture follow-up

Task: TASK-13261.4. 2026-12-04 (LA), associated BEFORE edits: current native full run47438334852/fcab5ada443c03e904d366677ff4676461fe6624 Windows312 db-management-n job145413528614/runner1000990573 actual OS test step failed. Complete annotation1 SHAeffde6f6411c3bed814fd23b8f543b5982209686b9309ba1b66fea740ab2ec25 /binding2cf5a32accb0aaebbe3b54eafba785f5beb2cb254cbb2a53d63c78bd23c0ebfc preceded ONE consumed log9544994B41660lines SHAc7be4c808c7bd092729fe55e5b4397dab9ff95bb8efc37a7a77bc3128e40297e. Distinct from the unsupported Windows blob path, two scoped False/True native-fork transaction guards fail reading fixtures/native_fork_v1.json with bare Path.read_text at test_native_fork_commit.py457: cp1252 cannot decode0x9d at1503. Scope only that existing read's explicit UTF-8 encoding, unique Docs/Plans/IMPLEMENTATION_PLAN_native_fork_utf8_vectors_task13261_4_20261204.md and this official task record. Preserve fixture bytes, request/model/transaction assertions, backends, budgets/admission and all production. Pure actual-read-expression cp1252 RED then same GREEN, byte/AST inversion and scoped static/Bandit; no local SDK/app/native/PG/loop/process/thread starts. Full native/PG operation tests remain hosted qualification. ADR assessment: existing UTF-8 JSON fixture and native-fork ownership contracts, no new durable decision or ADR.

## Stage 1: Causal read-boundary proof
**Goal**: Reproduce the exact source read with Windows cp1252.
**Success Criteria**: Original read fails before any schema/database operation; fixture unchanged.
**Tests**: Actual selected read/JSON expression against real fixture and closed Windows-default Path facade.
**Status**: Complete

## Stage 2: Explicit fixture encoding
**Goal**: Decode the existing JSON fixture as UTF-8.
**Success Criteria**: Same causal control passes; all other bytes and assertion ASTs preserved.
**Tests**: Same read-boundary test, byte/AST inverse, explicit invalid UTF-8 refusal.
**Status**: Complete

## Stage 3: Review and normal publication
**Goal**: Validate and review the narrow test-only change.
**Success Criteria**: Syntax, scoped baseline/current lint and Bandit; independent review and normal publication. Actual Windows and full module remain hosted-only.
**Tests**: Scoped static/security, source identity and fresh native evidence after publication.
**Status**: In Progress

## Verified local evidence and limits

2026-12-04 (LA) bounded UTF-8 repair locally verified. Exact actual JSON-read expression under an owned Windows-default Path facade first RED1FAIL/1deselected/.03s/natural1 with UnicodeDecodeError0x9d; LF working-copy offset1455 and exact CRLF transformation offset1503 reproduce the hosted offset without changing fixture bytes. Explicit encoding="utf-8" in the one existing read then same-positive plus invalid-UTF8 refusal GREEN2PASS/no warnings/skips/deselections/.01s/natural0. These are read-boundary controls only, not execution of the schema/backend/transaction case. Private trusted AST expression evaluation is confined to fixed checked-in read/JSON expression and actual vector, not shipped; fatal app/SDK imports, no plugin autoload/faulthandler/watchdog threads/loops/sockets/DB starts. All76 original assertions, every other byte after exact inverse, fixtureSHA dd0af007f14fb22671709c3f61000803518520065fd2a27da99d47b094aa28ae and all production stay exact. Candidate36285B SHA69222df9545a28e421f83ff7a1a250f23093ae468b596545653575714da63fa5; baseline36255B SHAd0bc4d5c784e834cff4ebceb182e63fab784477b4dd78bb112ea6bd9acde1a3c. SyntaxPASS; Ruff baseline=current0; Black120 formatted inverse exact. Raw Bandit baseline=current78 (76LOW B101 and2MED B608 inherited),0errors/new/suppressions. Independent ACTUAL/index review, normal publication and actual Windows/full module/PG qualification remain OPEN; native storage failures are not reclassified as fixed by this encoding repair. Existing status/description/AC/DoD remain unchanged.
