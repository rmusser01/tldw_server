# Strict existing-only Chroma construction on Windows — 2026-12-03

Associated task: TASK-13260.278.18.83.153. Repair branch: codex/uat-native-ci-repairs-20261203; original application source remains 5ed9317ce0a8b82dd20a65cf2ecff777718ca963.

ADR check: ADR required: no. This is an SDK compatibility repair within the proposed [ADR-095](../ADR/095-coordinated-chroma-sdk-storage-lifetimes.md) existing-only storage contract. It changes no durable ownership, locking, data-layout, no-create or bounded-work rule; ADR-095 remains Proposed.

## Evidence and bounded design

The original Windows/Python 3.12 Claims core job 144555979019 uses chromadb 1.5.9 and fails during actual Bindings construction with Windows error 123. The 29 failures include three distinct SQLite fixture lifetime failures (tasks149/151), three collision/rebuild cases, seventeen existing-only cases and six round1 vector cases. Constructor failure precedes the observed SDK wrapper; a missing destructor event therefore does not establish a destructor-order defect.

The official versioned Chroma Rust config passes its URL value through Path::new and create_dir_all(parent) before passing it to SQLx filename(...). Its ordinary Python adapter supplies a filesystem path. SQLx 0.8.6 enables SQLITE_OPEN_URI. Passing a normal file: URI creates a synthetic parent path before SQLite can interpret it; that parent is invalid on Windows. Passing a plain path would allow missing database creation and is rejected.

Candidate: encode every separator and reserved byte of the absolute SQLite URI pathname, retaining the file: scheme and exact ?mode=rw query. Rust then sees a single path component with an empty parent; Rust documents that creating an empty path makes no directories. SQLite decodes the pathname and applies its noncreating read/write mode. Prove this with actual SQLite ordinary fixtures, pure factory/Windows-path controls and then the real hosted Windows SDK. No stubs in hosted qualification, no new package pin, no exception fallback, no assertion or timeout weakening. Do not infer the candidate works merely from source inspection.

Primary contracts:
- https://raw.githubusercontent.com/chroma-core/chroma/1.5.9/rust/sqlite/src/config.rs
- https://raw.githubusercontent.com/chroma-core/chroma/1.5.9/chromadb/api/rust.py
- https://raw.githubusercontent.com/chroma-core/chroma/1.5.9/Cargo.lock
- https://raw.githubusercontent.com/launchbadge/sqlx/v0.8.6/sqlx-sqlite/src/connection/establish.rs
- https://www.sqlite.org/uri.html
- https://doc.rust-lang.org/std/fs/fn.create_dir_all.html

## Stage 1: Bind actual failures and constructor contract
**Goal**: Separate fixture lifetime failures from actual vector constructor failures.
**Success Criteria**: All29 labels classified; installed SDK provenance and versioned constructor/URI contracts recorded.
**Tests**: Bounded retained-log queries and source comparison, no consumed log replay.
**Status**: Complete

## Stage 2: Prove noncreating URI semantics before changing the factory
**Goal**: Demonstrate the Windows parent-path defect with the original factory and preserve actual SQLite semantics.
**Success Criteria**: Original factory fails pure Windows-parent/encoding controls; actual private SQLite opens the intended existing database, rejects an absent database, preserves unusual pathname bytes and creates no synthetic directories. Missing-file mode cannot silently degrade into creating behavior.
**Tests**: Focused factory controls using capture-only bindings, private SQLite fixture checks with mode=rw, Windows drive/Unicode/reserved-byte and UNC pathname representation checks.
**Status**: Complete

## Stage 3: Minimal repair and connected verification
**Goal**: Change only strict SQLite URI construction.
**Success Criteria**: Causal GREEN, exact unrelated source/locking/identity/budget/destruction preservation, scoped static/Bandit, independent actual and staged review.
**Tests**: New pure/SQLite controls plus existing relevant no-create, identity and lifetime tests where allowed. Real SDK/native execution remains hosted; no local runtime or model starts.
**Status**: Complete

## Stage 4: Real hosted qualification and normal publication
**Goal**: Exercise the original real Windows SDK and connected Claims scopes at the reviewed repair.
**Success Criteria**: Exact-head/run/attempt/runner/actual-step binding; audit missing-file refusal and inventory/ownership/order controls; normal hooks/commit/exact-lease publication. Do not close native acceptance or the original full matrix from local controls.
**Tests**: Genuine Windows 3.12/3.13 current repair qualification, original tests/assertions/deadlines retained.
**Status**: In Progress

Historical provider inputs remain unavailable. Historical original causes beyond the observed constructor failure remain unknown. No Windows/native/release completion claim.

Local evidence: original factory produced 3 failures and 3 passes in 3.74 seconds, natural exit1; the changed factory passed the same 6 controls in 4.96 seconds, natural exit0. Actual SQLite controls retain exact existing bytes and refuse missing files and parents. Windows drive and UNC checks are pure pathname representations only. Whole production AST inversion is exact; no locking, validation, resource budgets or SDK destruction code changed. Ruff/Black pass after correcting the new test's import ordering/formatting. Raw Bandit production baseline=current0; new tests contain11LOW B101 assertions only, with no suppressions or errors. Independent review and real hosted SDK/native acceptance remain open.

## Verified publication at 8d514d3150

Verified normal publication to existing PR4264: commit8d514d31507b574dd660caec65c5a59bac4dc219, parent15f1138c906d4e4581bd50553090f1acf879651b, treec1603ba482d7e27ea3e446000fbcf72a9d887593. Exact34-file/218173-byte reviewed staged and committed patch SHA2563e09dcf763a40df8e3bd7c5b5df58e60dd1f0cc3c88a0b2dac2f2d3b861d1e21. Independent actual/source/security and FINALSTAGED reviews CLEAR; normal cached hooks pass (one Chroma-plan final-LF correction), no bypass. Normal commit and exact15f lease fast-forward push exit0; fresh local/remote/REST/GQL head exact8d, own basee08e, OPEN/ready/unarmed/not merged. Fresh complete new-head census9checks4QUEUED4SKIP1NEUTRAL, no executable failure; review0/inline0/threads0 with complete pagination. Body update changed only known AI intro and added seven-unit description, full existing suffix preserved SHA1fd31b718f331c5a8077a82baec64322c2bbefc45c8e98514781bf80030bd2c2; bodySHA56b44f4aaa04e6e5c0006c215ab696199ca11af15ce9f6ee5182d4a2f0347ea3. Publication and local evidence do not qualify repaired-head Windows/IOCP/Chroma/PG/provider/full1210 native execution. All outstanding native acceptance stays OPEN; no unavailable historical input/cause inferred.
