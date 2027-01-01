---
id: TASK-16005
title: 'Horizon 2.3: Build Canvas Revision Workspace and Revision-Anchored Review
  Annotations in Zone 4'
status: Done
labels:
- webui
- chat
- canvas
dependencies:
- TASK-16002
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.3 (R06-R09, D4, ADR-098): additive Dexie tables (chatCanvasDocuments, chatCanvasRevisions, chatReviewAnnotations) scoped per owner/conversation/branch; upgrade useArtifactsStore and ArtifactsPanel with immutable revision graph (v1..vN, expectedParentRevisionId stale-parent guard, branch-from-older-parent, Pin/Follow latest, rename, separate Source saved vs Preview failed badges, explicit D4 On-this-device Not-synced chip, OpenUI Canvas promotion with draft-fenced actions); add Annotate (LGTM/Comment/Request change) with SHA-256 + context re-anchoring and stale disclosure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 ArtifactsPanel supports immutable revision history, stale-parent rejection, Pin/Follow latest, rename, Source saved vs Preview failed health, OpenUI Canvas, and explicit D4 Not-synced disclosure
- [ ] #2 TranscriptSelectionPill and Canvas support Annotate (LGTM/Comment/Request change) with re-anchoring staleness detection without overwriting composer draft
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.3: Added Dexie v19 additive tables, immutable Canvas revision workspace (v1..vN, stale-parent guard, Pin/Follow latest, rename, separate Source saved vs Preview failed banners, D4 On this device badge), OpenUI Canvas promotion + draft-fenced DynamicUI action bridge, and TranscriptSelectionPill Annotate + ReviewAnnotationDrawer with SHA-256 + 240-char re-anchoring. Verified with Vitest (22/22 across 5 test files).
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
