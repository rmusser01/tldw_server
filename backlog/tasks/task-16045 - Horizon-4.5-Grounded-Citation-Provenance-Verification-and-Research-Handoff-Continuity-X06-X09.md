---
id: TASK-16045
title: 'Horizon 4.5: Grounded Citation Provenance Verification and Research Handoff
  Continuity (X06, X09)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- rag
- research
dependencies:
- TASK-16040
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Preserve exact source/chunk/revision citation provenance end-to-end with deleted/locked/drifted verification disclosure, and enable initial linked Research launch, resilient staged context persistence, and retained research provenance in /chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Backend citation verification endpoint inspects source/chunk/revision state and reports verified, drifted, deleted, or locked without silently redirecting
- [x] #2 ragMode.ts, format-docs.ts, chatModePipeline.ts, and workspace-rag-sources.ts preserve complete provenance across media, note, chat, and web sources
- [x] #3 MessageSource and PlaygroundChat wire validated onSourceClick and render clear status badges for deleted, locked, or revision-drifted citations
- [x] #4 Users can launch linked Research directly from /chat composer, keep staged context and active run stack stable without resurrecting dismissed context, and retain research provenance on grounded turns
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered X06 grounded citation provenance verification (/api/v1/rag/citations/verify, citation-provenance.ts, ragMode.ts, format-docs.ts, chatModePipeline.ts, MessageSource disclosure badges) and X09 research handoff continuity (direct initial Research launch in PlaygroundForm, dismissed-attachment non-resurrection in Playground, poll-stable ResearchRunStatusStack, duplicate-attach guard in PlaygroundChat, and persisted research_provenance_v1). Verified with 1/1 backend pytest + 18/18 frontend Vitest.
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
