---
id: TASK-16000
title: 'Horizon 1E (H1.5): Add Transcript Text Selection Pill (Quote, Save to Note,
  Ask side-chat) and Ephemeral Selection Side-Chat'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15996
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement Horizon 1 Slice H1.5 (R04-R05): calm 3-action floating pill (and keyboard action) on highlighted message text supporting (1) Quote inserting Markdown blockquote at Composer caret, (2) Save to Note with conversation/message/revision/excerpt provenance, and (3) Ask side-chat opening Zone 4 Side-Chat tab seeded with exact excerpt + turn context; plus isolated ephemeral Selection Side-Chat Q&A (Stop, Retry, Copy, Save to Note) that never mutates main ADR-049 conversation history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Highlighting text in a chat message reveals Quote, Save to Note (with provenance), and Ask side-chat actions
- [ ] #2 Selection Side-Chat runs isolated Q&A in Zone 4 Side-Chat tab without appending to main conversation history and cleans up cleanly on close
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Slice H1.5: marked message prose containers with data-message-body='true' in Message.tsx and PlaygroundUserMessage.tsx; created TranscriptSelectionPill.tsx (Quote into Composer via append event, Save to Note with conversation/message/revision provenance, Ask side-chat) and PlaygroundSelectionSideChat.tsx (isolated dedicated TldwChatService + watchChatAccountChanges, Stop/Retry/Copy/Save to Note/Discard, zero mutation of main ADR-049 history); wired into Playground.tsx Zone 3 and Zone 4 Side-Chat tab; 3/3 Vitest tests passing.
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
