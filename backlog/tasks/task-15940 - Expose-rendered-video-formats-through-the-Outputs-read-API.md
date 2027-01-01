---
id: TASK-15940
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

On the original PR base 436fa06f44, source 613ed5de83 changed only the read-format enum and two media types for each GET. The first video fingerprint, before either dev merge, was `a3691b1742cc81ebe7ce08c896e06961e5a18b7815ff3b43700c599e70dc9e4f` with 2,162 paths and 3,356 schemas. The path union is byte-identical and the generated rich TypeScript declarations include both formats and both MIME responses. The current exporter/package convention is described by proposed ADR-069. No new architecture decision.

The first integration check used the original video implementation `613ed5de83` and the earlier snapshot `e3c351aecb7e3556531512a068afdea97700f203` of Slides PR #3959. Both source merge orders produced tree `e9276e8a41654274c62b1e1e4b0c57cece02d9f3`. All four actual FFmpeg→Jobs→HTTP combinations (MP4/WebM × SQLite/PostgreSQL) failed the metadata check without this implementation, then passed on the integrated tree cbe8a91237f68f008d0ae6b9b0018013ffc468f9 against dev 619d81896c. ffprobe verified the actual video/audio streams, both GET routes served identical bytes, HEAD exposed the corresponding MIME and byte length, and a retry returned the same Jobs receipt. The integrated CI-version exporter matched the fingerprint and path union. [Slides PR #3959](https://github.com/rmusser01/tldw_server/pull/3959)

All 113 adjacent Collections, Outputs service and presentation rendering tests passed without skips. Compiled three touched Python modules. Ruff retained its two baseline findings, Bandit remained at zero, and the new test module passes Ruff format. The repository file hooks and all 15 canonical backlog gates passed. Human Change summary reserved in the regular dev PR. In Progress pending merge.
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) first incorporated dev at bff63e70e67bc652369d715215377298ed508323 in [6ba3512c0f](https://github.com/rmusser01/tldw_server/commit/6ba3512c0f778f52ea6f603a6a31641a10331870). A newly merged dev API change touched the same generated fingerprint. Regeneration from the actual combined FastAPI app, followed by an independent whole-schema comparison against the exact clean dev app, found only the two video values on the stored output enum and the MP4/WebM response media types on the two existing download GETs. The canonical path union matched byte-for-byte. That first dev merge produced the intermediate video fingerprint `a52a7b256a60e12737edadcd321c0151cde4c545af850dda71735c530f5aee42` across 2,162 paths and 3,356 schemas. All 15 SQLite/PostgreSQL contract checks passed again. Previously verified 113 neighboring tests and four native FFmpeg-to-HTTP combinations also passed. In Progress pending merge.

[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) subsequently incorporated dev `a86a71b0ad` in merge `722cc4707a`. That merge produced the latest video fingerprint `228d8759f6f04eee00ff7c86d44b166543d7458f60b029b1f502e0afd7ba5836`. Git identified one conflict, in the generated fingerprint. The source and tests merged cleanly. [Integration commit](https://github.com/rmusser01/tldw_server/commit/722cc4707aefbbebf2cdaa8e9400ccb5c71fd558)

Verified OpenAPI SHA-256 values in order of integration

- Original dev `436fa06f44` → `1f9321ee469b8860c25fcbf472eadc2ae974af2f90161206bf6b6e7ad187a1e9`. The first video source `613ed5de83` → `a3691b1742cc81ebe7ce08c896e06961e5a18b7815ff3b43700c599e70dc9e4f`.
- Earlier dev `bff63e70e6` → `ee32f250c6dd7cb5ee9edc84d78bb4ad0fdf0789d503a804795ae00a3cf474bd`. The resulting contract at the previous PR head `88bcc6b489` → `a52a7b256a60e12737edadcd321c0151cde4c545af850dda71735c530f5aee42`.
- Watchlists dev `7c45e15e4d` → `ee32f250c6dd7cb5ee9edc84d78bb4ad0fdf0789d503a804795ae00a3cf474bd`. Account security dev `a86a71b0ad` → `5254d834abd29ea9056833e36f716490f0be57d9e454efa4204637cd6790da43`.
- Latest video contract after the second dev merge `722cc4707a` → `228d8759f6f04eee00ff7c86d44b166543d7458f60b029b1f502e0afd7ba5836`.

CI Python 3.12.12 exported each complete FastAPI app independently. Across 2,162 paths and 3,356 schemas, the only semantic changes from dev a86a71b0ad were adding mp4 and webm to the stored OutputArtifact response format and video/mp4 and video/webm to both existing download GET responses. Both canonical path unions matched the tracked dev declaration byte-for-byte. The project package generator refreshed the local rich TypeScript declarations with openapi-typescript 7.13.0, and the canonical fingerprint and path drift checks passed.

All 15 mounted contract cases passed on both Python 3.12.12 and 3.14.3 with real SQLite and PostgreSQL 18.1. All 113 adjacent Collections, Outputs and Slides tests passed. A separate native FFmpeg/ffprobe rerun paired video merge `722cc4707a` with `89fa4edbd6`, a later snapshot of the same Slides PR #3959 and a descendant of the earlier tested `e3c351aecb`. All four combinations passed. They covered MP4 H.264/AAC and WebM VP9/Opus on both stores, compared byte-identical GET responses by ID and name, checked HEAD MIME and length, and replayed the Jobs receipt. No test was skipped. Three Python files compiled. Ruff retained its two dev diagnostics, Bandit found zero, the regression module passed Ruff format, all 15 backlog gates passed, and the normal source and fast pre-push hooks passed. The generated contract follows Docs/ADR/069-frontend-api-contract-package.md. In Progress pending merge.
Renumbered from the historical TASK-15887 to TASK-15940 after dev assigned TASK-15887 to the separate November 29 test-repair record. The implementation, acceptance evidence, and original review stay with [video Outputs PR #3962](https://github.com/rmusser01/tldw_server/pull/3962).
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) incorporated dev `6106d7040164a5be44781a3cc181d8f4ece80c96` in [the generated fingerprint resolution](https://github.com/rmusser01/tldw_server/commit/ea2eaac04a0b22f28ec2a6c4b900af044359a38a). The sole Git conflict was apps/packages/api-types/openapi.fingerprint.json. CI Python 3.12.12 reproduced the committed canonical dev fingerprint `3077d44332e4d015595df98b1843caa634bff673b31826698a309583932b8ec4` and path union before generating the video fingerprint `6fe89811abaf0e95f781cd28cf727fa52466370bad5ef6ebc13f882934fbb667`. A subsequent UI-only dev advance to `9afc0e11fdba80aac47385341adfb2e0dcb300aa` merged cleanly in [the verified integration](https://github.com/rmusser01/tldw_server/commit/39955516aaa164f37b390a108c77de4dddb207b6). Both dev revisions have byte-identical backend and exporter inputs. The original video code, tests and documentation have the same changes against the new base.

The full canonical schemas contain 2,165 paths and 3,360 components/schemas. Only the response enum gained mp4 and webm, and only the two existing download GET responses gained video/mp4 and video/webm. The committed path union matched dev byte-for-byte. The package generator refreshed the rich declarations with openapi-typescript 7.13.0. Both canonical drift checks passed. On the final integration, all 15 mounted Outputs tests passed separately on CI Python 3.12.12 and Python 3.14.3 using native SQLite and the repository’s disposable PostgreSQL fixtures. Neither run skipped a case. If [PR #4001](https://github.com/rmusser01/tldw_server/pull/4001) lands first, regenerate and verify the fingerprint against the resulting dev contract. ADR-069 governs this generated artifact.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
[PR #3962](https://github.com/rmusser01/tldw_server/pull/3962) exposes stored MP4 and WebM in Outputs detail and list responses and serves the registered MIME type and bytes by ID and name. The manual creation and conversion formats remain supported as before. The earlier [dev integration](https://github.com/rmusser01/tldw_server/commit/722cc4707aefbbebf2cdaa8e9400ccb5c71fd558) passed all 15 mounted SQLite/PostgreSQL tests on each supported test runtime, all 113 adjacent cases and all four real codec/storage combinations. The path union matches dev and the complete schema comparison covers both video response types. In Progress pending merge. The [latest dev integration](https://github.com/rmusser01/tldw_server/commit/39955516aaa164f37b390a108c77de4dddb207b6) passed the same 15 mounted SQLite/PostgreSQL cases on both runtimes. The complete app schema differed only in the video response enum and the two download MIME types.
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
