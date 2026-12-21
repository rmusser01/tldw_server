---
id: TASK-16928
title: RPG - Solo adventures and campaign tools roadmap
status: Done
labels:
- rpg
- roadmap
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track the 24 ordered enhancements from the LoneQuest product review. Implement 1 through 7 on codex/rpg-solo-adventures, based on RPG head 8dd4b447000. Keep the remaining 17 available for future work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record each of the 24 enhancements separately with testable criteria before implementation.
- [x] #2 Verify Quick Play through the solo oracle on the dedicated branch.
- [x] #3 Track the remaining 17 enhancements through their own follow-ups.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
User-approved sequence. Keep PR #5832 and its queue-managed branch untouched. ADR assessment for the first seven follows the gameplay contracts in Docs/ADR/345-rpg-session-continuation.md, Docs/ADR/346-rpg-roleplay-link.md and Docs/ADR/347-rpg-explicit-party-projection.md.
All 24 tasks recorded before implementation. Design and staged checks in Docs/Design/RPG_Solo_Adventures.md. No new ADR needed. Retain existing event, continuation, chat and participant contracts.
Tasks .1–.7 complete. .8–.24 remain in To Do. Final verification in .7. Full UI type check retains the parent diagnostics. No queued branch changes.
Draft PR #5925 (https://github.com/rmusser01/tldw_server/pull/5925) stacks items 1–7 on codex/rpg-gameplay. TASK-16928.25–.28 cover the live PostgreSQL and RVN playthrough, publication and refresh fixes. See Docs/superpowers/evidence/TASK-16928.25/README.md. Items 8–24 remain open.
Items 8–11 completed in order on codex/rpg-campaign-progression, branched from 31a1321ece4 on codex/rpg-solo-adventures. PR #5925 contains the first seven and the review fixes in .29–.31. Items 12–24 remain open. See Docs/Design/RPG_Campaign_Progression.md and .11 for verification. Existing ADRs 345–347 apply.
Draft #5931 (https://github.com/rmusser01/tldw_server/pull/5931) stacks TASK-16928.8–.11 and .32–.35 on #5925, codex/rpg-solo-adventures at 31a1321ece4. Playthrough evidence in Docs/superpowers/evidence/TASK-16928.32/README.md. Tasks .12–.24 remain open.
TASK-16928.12–.16 and validation fixes .36 and .37 implemented locally on codex/rpg-adventure-tools from draft #5931 at 7a83bda3c43. See Docs/Design/RPG_Adventure_Tools.md and proposed ADR 348 for the historical branching rule. TASK-16928.17–.24 remain open. No push or new PR in this phase.
Adventure tools TASK-16928.12–.16 and follow-ups .36–.41 are in draft https://github.com/rmusser01/tldw_server/pull/5935 on #5931. Evidence in Docs/superpowers/evidence/TASK-16928.38/README.md covers the PostgreSQL playthrough with two accounts, the existing model on port 9931 and the retests after fixes. ADR 348 proposes the historical checkpoint decision.
Completed TASK-16928.17–.22 in order on codex/rpg-voice-and-campaign-tools, from codex/rpg-adventure-tools at d462cf0ada5 (#5935). The approved design in Docs/Design/RPG_Voice_and_Campaign_Tools.md includes the ADR assessment. The existing principles for session replay, owner scope, explicit disclosure, audio and account billing remain in force. Campaign rates are optional estimates for workspace reservations. No new ADR was required.

Review and verification follow-ups .50–.65 are closed. All 354 WebUI tests passed. The full backend run passed 409 of 410 before the replay-aware test helper correction. The corrected test passed alone and the complete five-test PostgreSQL file passed on rerun. Audio retention tests passed and local synthetic Kokoro to Whisper round trips and browser WAV assembly were verified. Checked ordinary chat tools and isolated NPC requests at the gateway with mocked providers. No live player microphone or paid model request was required.

OpenAPI files reproduced byte-for-byte. The Python diff checks and RPG TypeScript checks passed, with no new ESLint or Bandit findings. The wider UI check previously matched 69 existing diagnostics on the base. This work remains local. The remaining roadmap items are .23 procedural world generation and .24 optional 3D tabletop.
All 24 feature tasks now implemented in order. #5925 covers .1–.7, #5931 .8–.11, #5935 .12–.16, #5941 .17–.22, and codex/rpg-world-and-tabletop .23–.24. See Docs/Design/RPG_World_and_Tabletop.md, Docs/superpowers/evidence/TASK-16928.74/README.md and TASK-16928.68 for release work. The human summary is waived for this workstream.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All 24 individual roadmap items are implemented and tracked. GitHub release and queue progress remain separate in TASK-16928.68.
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
