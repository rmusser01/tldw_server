---
id: TASK-16459
title: Link Persona shell reactions and negotiate scoped visual state calls
status: Done
labels:
- persona-visuals
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement both deferred plans from TASK-16449. Establish trusted owner binding, ephemeral rendering and opt-in provider admission for native character streams.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Owners can link and unlink a Persona for one character chat with scoped expiry and no replay.
- [x] #2 Approved exact shell states react once under the existing timing and motion rules.
- [x] #3 Native streaming supports explicitly shared expression IDs and one negotiated mode with safe text fallback.
- [x] #4 Test browser and stream paths and record the ADRs, guide and verification.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. New owner binding and opt-in provider presentation contract. Governed by ADR-046, ADR-049, ADR-050, ADR-075 and ADR-149.
Open PR inventory reserves TASK-16454. ADRs 334 and 333 cover the view-only owner link and explicit provider negotiation.
ADR required: yes. Docs/ADR/334-persona-shell-links.md defines view-only owner binding. Docs/ADR/333-visual-state-tool.md requires explicit operator and per-view consent, a bounded header and fresh stream events. The backlog ID and ADR numbers were selected after checking open PRs. Base 65c268b503c.
Implemented the two TASK-16449 plans. ADR required: yes. ADR-334 covers an explicit link to the open character conversation, invalidated on context changes. ADR-333 governs the separate per-view choice to share exact names on eligible native streams. The operator flag TLDW_VISUAL_STATE_TOOL_ENABLED defaults off. The linked view rechecks active artwork after a tab switch. Temporary companion actions preserve the sharing choice and suppress unavailable offers. Saved Roleplay and snapshot forks retain the original text path.

Verification during implementation
- python -m pytest -q tldw_Server_API/tests/Chat/unit/test_visual_state_tool.py tldw_Server_API/tests/Chat_NEW/integration/test_visual_state_tool_stream.py passed 78 cases. TestClient observed one gateway call, mode acknowledgment before content, approved names only, no replay or extra tool result, and text fallback for a custom endpoint. The fixture pins the effective endpoint independently of Chat/unit collection ordering. The gateway was stubbed.
- python Helper_Scripts/ci/run_local_ci.py --fast --base 65c268b503c --jobs 0 with a native temporary pytest directory passed all 225 tests and 117 static cases. Compilation, repository guards and Ruff and mypy comparisons passed. The command exited nonzero only for existing Bandit findings in tool_auto_exec.py. A separate scan of all changed production Python files on 27378e19032 and the feature branch confirmed the same two B101 and one B105 findings, zero new findings and no scan errors. A temporary environment exposed the local profile package for fresh-interpreter tests without modifying shared installations.
- Vitest passed 1083 tests in 35 affected suites. The browser regression command in Docs/Code_Documentation/Buddy_Legacy_Emote_Recovery.md passed 10/10 across WebUI and extension Options with loopback services and synthetic data, including edit and fork, linked Persona, native negotiation, stale unlink and reduced motion. No live provider was called.
- After review, reproduced ambient consent loss, stale foreground artwork and a busy-only offer. Rechecked BuddyShellHost.integration.test.tsx, CharacterReactionSettings.test.tsx and character-visual-state.test.ts with vitest run --maxWorkers=1. All 68 passed, including five new regressions and a valid sharing grant in the ambient scenario. Chrome production build passed. The TypeScript compiler found zero errors in all 44 changed TS/TSX files. The full UI typecheck before final review had 69 pre-existing errors, identical to dev. Shared hooks and strict new-file checks passed during implementation. The browser suite preceded this last UI hardening.
- python -m pytest -q tldw_Server_API/tests/Docs passed 211 tests with three published-tree parity failures. Compared clean generated outputs on dev and the branch using Helper_Scripts/refresh_docs_published.sh. Published differences from source fell from 37 to 36, with no new drift. Only the two decisions, corresponding index entries and Buddy guides were published. The standalone python -m mkdocs build --strict -f Docs/mkdocs.yml with a temporary site directory passed after the separate pytest wrapper timed out under load.
- Final rebase onto 27378e19032 retained all four patches unchanged by git range-diff. No feature source or test bytes changed. git diff --check passed. These tests ran during implementation, not as a fresh full suite on the new base.
Publication check on dev 27378e19032. Renumbered this task and the shell decision to avoid collisions with open PRs #5694 and #5696. No runtime changes.
PR #5703 review. The Chat copy gate rejected the Persona selector as ambiguous. Clarified that it selects artwork in the English source, extension mirror and component fallback. The copy gate, its 5 tests, 339 tests across 14 changed UI suites, 78 stream and visual-state tests and scoped ESLint passed. Bandit differences were test assertions only. ADR-333 and ADR-334 still apply. This wording change makes no new architectural decision.
PR #5703. Requester waived only the local Change summary requirement. Qodo reported no credits. Superpowers found three issues. Reproduced two delayed settings revocation cases and 15 reasoning or malformed fragment failures. Pin the exact sharing grant until dispatch. Use the stream thinking and signature predicate on every fragment and prevent malformed reserved calls from entering ordinary tool history. Seven affected UI suites passed 166 tests. The scoped compiler reported zero errors in 44 TypeScript files. The visual-state, streaming utility, automatic tool and integration tests passed 253 with one skip. Both touched production Python files passed Bandit with no findings. Verified that the concurrent artwork wording matches in all three files.
PR #5703 follow-up review reproduced revocation after stream creation while the transport awaited configuration. Recheck the pinned permission just before fetch or extension handoff and dismiss the unsent journal entry. Delayed dispatch regression failed before the fix and now passes, including retained rows and empty recovery. Seven UI suites passed 167 tests, 44 changed TypeScript files had zero diagnostics, and Superpowers re-review approved the fix. The requester waived the local change summary for #5703.
PR #5703 CI follow-up on dev 96d45727aff. Reproduced the mypy 1.20.1 call-ID narrowing failure and four-line frozen hook overage. Validate the key in the construction branch, cover invalid IDs, check the real executor signature with autospec, and extract Roleplay draft capture without changing lint ceilings. Local verification passed both Python diff ratchets (9 mypy, 13 Ruff), focused Bandit and direct mypy, 257 server tests with one skip plus an 82-test final rerun, 971 UI tests, all 44 scoped TS checks, copy checks and shared UI lint (6977 files). Superpowers re-review approved the integration.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Owners can link a Persona to one open character conversation and separately opt in to sharing reviewed expressions with a supported native OpenAI model. Playback respects consent, visibility, pack changes, reduced motion, busy states and successful settlement. The default path remains text-based. The work includes regression tests, ADR-334, ADR-333 and the Buddy guides.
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
