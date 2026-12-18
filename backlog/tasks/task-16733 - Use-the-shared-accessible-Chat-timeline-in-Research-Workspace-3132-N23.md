---
id: TASK-16733
title: Use the shared accessible Chat timeline in Research Workspace (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Enable keyboard and screen reader navigation for Research Workspace Chat without losing search, streaming or bounded rendering.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide skip navigation, named turns and Alt+Arrow navigation in short and virtual chats.
- [x] #2 Keep focus and the pending reply mounted, marking the message log busy until settled.
- [x] #3 Verify offscreen search reveal, bounded rendering and auto-scroll.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing VirtualChatTimeline, reading model and skip link in the canonical Research Workspace shell (ADR-007). No new architecture or persistence contract.
Red tests reproduced missing skip navigation and a missing offscreen reply. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 ResearchWorkspace/__tests__/ChatPane. VirtualChatTimeline. ChatTranscriptNavigation ChatReplyAnnouncer pending-reply.test Message.heading-offset.integration.test.tsx passed 206/206 across 13 files. Browser check with node /private/tmp/verify733.cjs used the ChatPane timeline markup and scroll wiring, real shared timeline and completion hooks, fixture articles and 1,000 synthetic messages at 360px. Chromium passed skip link, 14 Alt+Down moves, offscreen reply retention and settled completion without moving focus (14 articles mounted). Separate real message integration coverage verifies heading depths. Shared UI lint passed 7,032 files, strict tsc, strict ratchet (36 files), scoped UI tsc and git diff --check passed. Updated Docs/Development/Chat_Screen_Reader_Smoke.md. Native screen reader listening and full live workspace browser run untested. No Python touched by this task, Bandit not applicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Research Workspace now uses the shared virtual Chat timeline and completion announcer. Keep recovery actions outside the message log, preserve search reveal and focus across windowing, and expose the workspace heading hierarchy and keyboard skip route.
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
