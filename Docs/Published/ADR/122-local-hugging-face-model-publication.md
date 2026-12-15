# ADR-122: Publish complete local Hugging Face installations with a recorded source

**Status:** Proposed

**Date:** 2026-12-02

**Decision owner:** Local inference maintainers

**Related tasks:** TASK-15721.3538, TASK-15721.3539

## Decision

The local Hugging Face handler publishes each installation by renaming a verified sibling staging directory into the requested destination. A native cross-process lock covers inspection, download and publication for that destination. An exact repeat can reuse a complete installation whose manifest identifies the requested source.

## Context

The tokenizer and model writers produce multiple files. They can fail independently and some models split weights across indexed shards. A model configuration can be present before any weights have been saved. Two Hub repositories can also share a basename. Existing local directories may contain an operator's model, annotations or unrelated files.

## Publication and lookup

The default directory name includes a readable repository basename and the SHA-256 digest of the complete, case-sensitive identifier. A caller can still choose an allowed destination. A new installation can occupy a missing or empty directory. An occupied destination can be reused only when its managed source and file inventory verify. A conflicting or incomplete destination stays in place.

The private `.tldw-hf-install.json` file records format version 1, the requested source and relative artifact names with their saved sizes. The publisher checks the model configuration, reloads the saved tokenizer offline, and checks a conventional safetensors or PyTorch weight file or every shard referenced by its index. Availability checks inspect the installed files and sizes. These checks establish structural completeness. They do not authenticate upstream bytes or detect a later replacement of equal length.

Completed legacy models remain usable through their existing allowed directory or unqualified local name. A qualified Hub name never resolves to a conflicting or unidentified local source. Explicit filesystem paths can still open those directories. A legacy model configuration can name a fine-tuning base, so it cannot establish the provenance of an existing installation. Operators can keep using a local directory directly or request a verified managed installation alongside it.

## Consequences

Readers see a completed directory in one rename. On cancellation, the handler waits for the current synchronous provider call to finish and releases its stage and lock. Competing publishers reuse the winner or report a destination conflict. An interrupted process releases its native lock. Its hidden staging directory can be removed when operators have confirmed the process exited. A zero-byte lock file remains available to future publishers.

The two-step Windows commit removes only an empty destination immediately before the rename. A rename error restores a missing pre-created directory. On POSIX the rename can replace an empty directory atomically. Independent processes must share a filesystem with working native file locks and atomic directory renames.
