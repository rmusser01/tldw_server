# ADR-119 — Verify local audio pack files under operator-approved roots

**Status:** Proposed
**Date:** 2026-11-30
**Decision owner:** Repository maintainer
**Related tasks:** TASK-15721.1475 and TASK-15721.1476

## Context

Setup exchanges v1 manifests by filename. Filesystem paths in a portable manifest describe the exporting machine. Import needs to verify a model present on this host without letting the manifest authorize additional filesystem reads. The v1 checksum historically covered the manifest with an empty `checksums` object, leaving per-file digest entries outside that check.

## Decision

Import and export resolve each regular asset file against local model roots before opening it. Those roots are the project's `models` directory, the Hugging Face hub cache when installed, the active configuration directory's `audio_packs/assets` directory, and additional directories named in `TLDW_AUDIO_PACK_ASSET_ROOTS`. Entries in the digest map do not grant filesystem access.

New v1 exports store `asset_checksums_sha256`, a SHA-256 digest of the canonical JSON per-file digest map, in the portion covered by the existing manifest checksum. Readers of historical v1 data continue to verify any supplied per-file digest. Missing files and available legacy files without a digest are reported as warnings. A changed local file, a changed protected digest map, or an unapproved existing regular file prevents registration.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Require a new format version | Existing v1 readers would reject otherwise compatible manifests. |
| Hash every path named in the manifest | The manifest could select which local files the importer reads. |
| Trust paths in prior imported readiness entries | One import could authorize additional reads for the next. |

## Consequences

Operators with external model storage configure its root on each host. Checksums detect inconsistent bytes and metadata. Trust in the publisher still comes from how the operator obtains and stages the manifest. Existing readers can verify the general manifest checksum on a new pack while newer readers also check the digest map.
