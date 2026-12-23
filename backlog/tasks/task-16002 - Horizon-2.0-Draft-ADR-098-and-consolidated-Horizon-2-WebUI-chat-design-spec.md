---
id: TASK-16002
title: 'Horizon 2.0: Draft ADR-098 and consolidated Horizon 2 WebUI /chat design spec'
status: Done
labels:
- webui
- chat
- adr
- design
dependencies:
- TASK-16001
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Draft and index ADR-098 covering local-first Dexie Canvas revision graphs & review annotations (D4 disclosure), client-owned Semantic Trace capture & credential redaction (D04-D06), and backward-compatible Voice WS turn_id + rich context hydration (M08-M09, D6), plus Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 ADR-098 drafted using 000-template.md and indexed in Docs/ADR/README.md
- [ ] #2 Horizon 2 design spec committed under Docs/Design/ linking ADR-097 and ADR-098
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Rebase onto origin/dev: renumbered Horizon 2 ADR from colliding ADR-098 to ADR-139 (Docs/ADR/139-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Drafted and indexed ADR-098 (Docs/ADR/098-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md) and Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md; created Backlog tasks TASK-16003..TASK-16008 for Horizon 2 slices H2.1-H2.6.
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
