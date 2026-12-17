# ADR-296: Publish verified setup models at their configured paths

**Status:** Proposed

**Date:** 2026-12-11

**Decision owner:** Setup and local inference maintainers

**Related task:** TASK-15721.1473

## Decision

Setup stages the Kokoro model or voice tree on the destination filesystem. The publisher measures the downloaded files, checks the completed stage, and switches the configured path to that stage in one operation. A native per-destination lock covers downloads, publication, and cleanup after an interrupted publisher.

## Context

Kokoro consumes a configured file or directory. A user can install a different ONNX variant at that path. The previous installer copied directly into the live path, and forced voice refreshes removed the previous directory before copying. Existing machines can have independently installed assets without provenance metadata.

## Compatibility and recovery

Setup keeps the lock and its versioned inventory in `.tldw-setup-assets/<destination-name>/` beside the asset. Each inventory entry records the Hub repository, path and configured revision, the installed file sizes, and the filesystem identity of the staged file or tree. Before the atomic rename, setup records both the visible and incoming identities. A retry can identify the visible generation when the original process stopped on either side of the rename.

An ordinary retry repairs missing or truncated managed files and carries independent additions into a repaired voice tree. Operators can explicitly force a full replacement or a different source. A nonempty file or tree without a matching inventory keeps the pre-upgrade offline skip behavior. This preserves externally installed ONNX variants. A pre-upgrade partial copy without an inventory needs an explicit forced refresh. File-size checks establish structural completeness and do not authenticate upstream content.

On POSIX, a directory listing can open the old tree just before the exchange and read its entries afterwards. Setup keeps the displaced voice tree under the destination's metadata directory until the next populated-directory refresh. Under the publication lock, it reclaims only directories bearing its previous-generation marker. This costs space for one extra voice tree. A handle held across multiple refreshes has no snapshot guarantee. Single model files and Windows publication retain their existing cleanup behavior.

## Alternatives considered

| Approach | Tradeoff |
| --- | --- |
| Copy into the live path, or move the old directory aside before copying | Readers can observe missing files or a partial tree, and an interrupted refresh can displace a working installation. |
| Point all callers at a new versioned path | Existing TTS configurations and independent readers use the configured filesystem path. |

## Platform behavior

New installations and file replacements use ordinary filesystem renames. Replacing a populated voice directory uses atomic directory exchange on macOS and Linux. On Windows, setup moves the two trees in one transaction when the volume supports transactional NTFS. If the filesystem cannot provide the operation, the refresh fails with the previous populated tree still available. Microsoft documents the platform and filesystem limitations of the Windows API. [MoveFileTransactedW](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefiletransactedw)

The local Hugging Face handler has its own source-bound publication rules. Setup adds a forced-refresh contract for existing configured asset paths. [ADR-122](122-local-hugging-face-model-publication.md)
