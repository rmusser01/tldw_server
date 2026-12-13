---
id: TASK-16158
title: Design the AudioMass fork for Audio Studio section editing
status: Done
labels:
- audio-studio
- webui
- design
references:
- Docs/Design/2026-12-10-audio-studio-audiomass-fork.md
- Docs/ADR/157-audio-studio-section-editing-and-ready-mixes.md
- Docs/superpowers/plans/2026-12-10-audio-studio-audiomass-implementation-plan.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Specify how Audio Studio adopts a vendored AudioMass editor for chapter and segment editing. Define save, render, explicit Ready selection, and project export before implementation planning.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide a reviewable design for chapter and segment editing, artifact persistence, and explicit export selection.
- [x] #2 Record the architecture decision and link the design for maintainer review.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR-157 proposes browser ownership of individual section editing and server ownership of revisions, immutable audio, Ready selection, and project export. ADR-003 governs background export and ADR-020 governs content storage. Maintainer review of the written design is pending. The Ready selection and five-minute pilot are design defaults for review.
Verified documentation links and headings, ADR index membership, Backlog canonical format and unique task IDs. Bandit is not applicable to this Markdown-only change under ADR-006. Browser qualification and implementation planning are pending.
Design review requested before planning. Reviewed pinned AudioMass 21f5ee1 and current Audio Studio paths. Revised the spec and proposed ADR to isolate section audio concurrency from the generation revision, allow explicit Ready selection of a generated take, freeze the reviewed export snapshot with replay before preconditions, and specify storage recovery, browser sandbox qualification, PCM frame boundaries, compressor tail and large transfer limits. Browser and runtime qualification remain pending. The revised design is ready for maintainer review before the implementation plan.
Second design review. A dedicated Ready-export job type avoids the typed Jobs receipt lookup colliding with legacy export while retaining the shared project job list. The spec also defines explicit omissions in export review, save receipt recovery after reload, bounded staged uploads with one quota allocation, archived audio access and pilot-scoped cleanup, standalone asset packaging and export access when the editor is unavailable. ADR-157 remains Proposed. Maintainer review and runtime qualification are pending.
Maintainer approved the design, including per-export omissions and operator-managed pilot cleanup, on 2026-12-10. The linked implementation plan covers five staged milestones, starting with a packaged-editor qualification before persistence work. ADR required. Proposed ADR-157 records the durable ownership boundary for section revisions, retained audio and Ready exports. ADR-003 and ADR-020 continue to govern Jobs and content storage. Implementation slices will use their own Backlog records. Runtime qualification is scheduled in the implementation plan.
Reviewed the approved implementation plan against pinned AudioMass and current Collections, Jobs, and WebUI code. Moved the 27-frame regression to the arithmetic task, made the fixture harness and Python setup executable, specified pre-decode memory and recording limits, and added exact Ready status after Jobs archival. Tightened upload reservation, expiry, bounded FFmpeg conversion and purge handling. Verified the 27-frame upstream truncation and actual FFmpeg output for short and resampled WAVs. ADR-157 remains Proposed. The review preserves the approved pilot scope and is documentation-only under ADR-006.
Opened [draft PR #4591](https://github.com/rmusser01/tldw_server/pull/4591) against dev with the pilot off by default. Both feature-disabled API tests passed before publication.
Resolved the draft PR #4591 conflicts with dev by regenerating the API contract (ADR-069) and combining the AuthNZ UTC session setting with read-only connections for the archive preview. Added coverage for both settings on the inspection pool. The pilot remains default-off.
Verification after merging dev. 75 AuthNZ tests, 86 SQLite and PostgreSQL Jobs receipt tests, 220 UI tests on CI’s Node 20, both default-off API checks and the WebUI typecheck passed. The OpenAPI drift check matched both artifacts and Bandit reported no new issues. The broader Audio Studio and Collections run passed 420 tests. The one failing Collections file export test reproduced on dev with a missing AuthNZ user 2 in its fixture.
Final review of [draft PR #4591](https://github.com/rmusser01/tldw_server/pull/4591). Cover editor recording capacity and stop timing, pending effects and save receipt recovery, staged WAV cancellation and quota denial, and Ready export recovery and generated WAV normalization. ADR assessment: no new ADR. The fixes preserve the existing pilot and ownership boundaries in ADR-157, Jobs in ADR-003, and storage accounting in ADR-020.
Final review fixes completed. Recording preflights clip, frame and memory limits, and trims brief overrun or codec padding. Pending effects protect navigation, and save receipts accept a matching edit after a Ready-only update. Cancelled stage uploads drain file I/O and definitive quota denials release the stage intent. A retried Ready job reclaims its unpublished scratch quota, validates and converts generated IEEE float WAVs, and excludes known music cues from direct speech selection.
Final review verification. Passed 462 Audio Studio and adjacent backend tests with PostgreSQL required, 86 SQLite and PostgreSQL Jobs receipt tests, 255 UI tests, 23 PCM and packaging tests, and 8 proxy tests. All 24 packaged Chromium, Firefox and WebKit checks and three live Chromium checks passed, including recording with a synthetic microphone through the Quickstart proxy. OpenAPI, WebUI typecheck, frontend lint, shared UI hook and import checks, and pre-commit passed. Bandit found no new issues. The initial parallel WAV property test timed out on a wall-clock deadline. Its assertions passed after removing that deadline, including a full rerun with the same seed. Both default-off API checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed the approved design and reviewed its five-stage implementation plan. The revised plan fixes milestone order and specifies save recovery, memory checks, archived Ready Job recovery, bounded conversion and safe quota cleanup. The next implementation slice qualifies the packaged editor with fixture audio.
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
