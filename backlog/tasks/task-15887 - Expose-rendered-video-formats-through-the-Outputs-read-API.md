---
id: TASK-15887
title: Expose rendered video formats through the Outputs read API
status: In Progress
labels:
- backend-audit
- collections
- outputs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A real presentation-render Jobs receipt downloads its MP4 file, but the generic Outputs detail and list endpoints return 500 for the same record on SQLite and PostgreSQL. The read model only accepts md, html and mp3, and download headers report application/octet-stream for supported videos. Expose both supported rendered video formats consistently across mounted read routes and the generated API contract. This follow-up was verified on dev as well as on the Slides publication PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 GET by output ID and listing a mixture of existing output formats and rendered MP4/WebM metadata succeed through the mounted Outputs API on both stores.
- [x] #2 MP4 and WebM downloads and HEAD responses return their registered video MIME types by ID and by name where supported. Existing text and audio behavior is preserved.
- [x] #3 The published read schema and generated client artifacts reflect the two video formats. Manual text creation and re-encoding retain their existing supported inputs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to TASK-15721.3294. Native review independently reproduced the read-model error on unmodified dev and on the Slides PR. PostgreSQL purge eligibility is separately tracked by TASK-15721.1120.

Started on `codex/read-rendered-video-outputs` from dev at `436fa06f44`. Restore the generic Outputs detail, list and download response contract for registered MP4 and WebM artifacts while retaining the existing manual-write formats.
ADR assessment: the existing frontend contract package and proposed ADR-069 document the canonical OpenAPI exporter, committed fingerprint and path union. The read model and MIME responses will describe formats already registered by the presentation renderer. Storage and manual creation/re-encoding policy stay governed by their existing contracts. No new ADR is required.
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) makes registered presentation MP4 and WebM rows readable in the mounted Outputs detail and mixed list, returns their stored workspace tag, and serves video/mp4 or video/webm on downloads by ID or title and HEAD by ID. Template creation and manual text conversion retain their supported input formats. The Slides API reference documents these reads. Exact implementation [613ed5de83](https://github.com/rmusser01/tldw_server/commit/613ed5de8359f145e9f586758cc23552e96c8157) passed 15/15 on project Python 3.14 and 15/15 on CI Python 3.12 using native SQLite and PostgreSQL 18.1. The frozen baseline had 7 failures and 8 passing controls. After fixing the read format, both native stores also demonstrated detail losing workspace_tag until the result forwarded its existing selected value.

On the original PR base 436fa06f44, source 613ed5de83 changed only the read-format enum and two media types for each GET. Its pre-merge fingerprint was a3691b1742cc81ebe7ce08c896e06961e5a18b7815ff3b43700c599e70dc9e4f with 2,162 paths and 3,356 schemas. The path union is byte-identical and the generated rich TypeScript declarations include both formats and both MIME responses. The current exporter/package convention is described by proposed ADR-069. No new architecture decision.

Both source merge orders with [Slides PR #3959](https://github.com/rmusser01/tldw_server/pull/3959) at e3c351aecb7e3556531512a068afdea97700f203 produced e9276e8a41654274c62b1e1e4b0c57cece02d9f3. All four actual FFmpeg→Jobs→HTTP combinations (MP4/WebM × SQLite/PostgreSQL) failed the metadata check without this implementation, then passed on the integrated tree cbe8a91237f68f008d0ae6b9b0018013ffc468f9 against dev 619d81896c. ffprobe verified the actual video/audio streams, both GET routes served identical bytes, HEAD exposed the corresponding MIME and byte length, and a retry returned the same Jobs receipt. The integrated CI-version exporter matched the fingerprint and path union.

All 113 adjacent Collections, Outputs service and presentation rendering tests passed without skips. Compiled three touched Python modules. Ruff retained its two baseline findings, Bandit remained at zero, and the new test module passes Ruff format. The repository file hooks and all 15 canonical backlog gates passed. Human Change summary reserved in the regular dev PR. In Progress pending merge.
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) now includes dev at bff63e70e67bc652369d715215377298ed508323 in [6ba3512c0f](https://github.com/rmusser01/tldw_server/commit/6ba3512c0f778f52ea6f603a6a31641a10331870). A newly merged dev API change touched the same generated fingerprint. Regeneration from the actual combined FastAPI app, followed by an independent whole-schema comparison against the exact clean dev app, found only the two video values on the stored output enum and the MP4/WebM response media types on the two existing download GETs. The canonical path union matched byte-for-byte. The corrected fingerprint is a52a7b256a60e12737edadcd321c0151cde4c545af850dda71735c530f5aee42 across 2,162 paths and 3,356 schemas. All 15 SQLite/PostgreSQL contract checks passed again. Previously verified 113 neighboring tests and four native FFmpeg-to-HTTP combinations also passed. In Progress pending merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) exposes saved MP4 and WebM outputs in detail and list responses, serves the registered MIME types and bytes by ID and name, and retains the manual creation formats. Every supported real database/codec pairing passed a render-to-HTTP download. All 15 output contract tests passed on the dev-integrated source, and the checked-in path set matches dev. In Progress pending merge.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
