---
id: TASK-16159
title: Compare outputs from two saved Prompt Studio versions in Chatbook
status: Done
labels:
- prompt-studio
- chatbook
references:
- https://github.com/shirkattack/PromptCraft/blob/f828959016d1b07ba4ffec66725433ae8256c37b/API/app/services/try_service.py
- https://github.com/rmusser01/tldw_chatbook/blob/dd2ef076d9492add70a9334fe8eefc19985dda39/tldw_chatbook/Prompt_Studio_Interop/server_prompt_studio_service.py
- https://github.com/rmusser01/tldw_chatbook/blob/dd2ef076d9492add70a9334fe8eefc19985dda39/Docs/superpowers/specs/2026-08-01-console-prompt-improvement-design.md
- Docs/Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/ADR/153-prompt-studio-reviewed-case-provenance.md
- https://github.com/rmusser01/tldw_server/pull/4454
- https://github.com/rmusser01/tldw_chatbook/pull/4059
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let a Chatbook user decide whether to adopt a saved Studio prompt revision by trying the revision and its parent on one real input. The first release targets the server-backed Prompt Studio workflow in tldw_chatbook.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The user can select two saved versions from the same prompt lineage in the active project, with the parent preselected when available.
- [x] #2 One action executes both versions on the same captured variables, provider and model using the existing Studio execution path. The view identifies each version and displays its output or its own failure.
- [x] #3 Retrying a failed side reuses the captured input and target. A stale completion cannot replace the results of a newer comparison.
- [x] #4 A user can open an editable test-case draft from the input and explicitly save it to the project. Simply running or cancelling a comparison leaves both saved versions intact.
- [x] #5 Parent selection uses the stored project-scoped family_uuid. A surviving descendant stays in the family after a root or intermediate hard deletion. An empty provider completion offers retry on that side.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Start in Chatbook's server-backed Studio workflow. Use the lineage read, get_prompt and execute_prompt on saved IDs. Resolve the default parent by parent_version_id among live family members. Capture the input, provider and model once for both calls. Check partial failure and edits during a run with a fake provider. The compare action reuses the existing project-scoped execution API.
Design and implementation plan drafted on 2026-12-10. Stages 1 and 2 deliver the compare-and-save journey with TASK-16161. Existing execution is reused. Proposed ADR-153 covers the shared lineage read. Implementation is pending.
Stage 1 uses the indexed family_uuid read and parent_version_id only to preselect the live parent. Exercise backfill, every version writer and deletions on SQLite and PostgreSQL. Existing execution is reused. ADR required: yes for the shared durable family identity in proposed Docs/ADR/153-prompt-studio-reviewed-case-provenance.md.
Implemented the Library comparison and editable review draft. Chatbook commits a9a6f5d27e and 494f8894b8. Verified with 74 focused client tests and a loopback Studio journey at 80x24 and 140x45.
Server 7ad81426a0; Chatbook a9a6f5d27e and 494f8894b8. Verification is recorded in Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md. The scoped server and client scans introduced no new Ruff or Bandit findings. The broader Library fixture and runtime audit also fail on the original client branch. The 74 focused client tests passed.
Ready-for-review CI on the linked Chatbook PR found unguarded Textual lookups after server calls in the compare, family-case and scoring dialogs. Track the shared dialog repair and mounted-screen regression here across TASK-16159 through TASK-16161.
Chatbook commit 3623a510c5 fixes asynchronous updates to removed Studio controls. The new mounted-screen test first reproduced NoMatches and then passed with the rest of the focused suite (41 tests). The repository-wide Textual worker contract, Ruff and production Bandit all passed locally.
The local #4059 replay on the combined Chatbook repair stack found two held-out scoring tests reading results before the dialog rendered them. The fixtures now wait for selected cases and the visible preview, launch receipt, and report. The stale-preview test verifies the server conflict path, and the refresh test verifies the transition from a running job to a completed report. The 18 Studio UI and API client tests passed. Tracking: https://github.com/rmusser01/tldw_chatbook/pull/4059.
The broader smoke recheck also exposed a Library keyboard test selecting a project before its options arrived. Wait for the loaded project and candidate, the default baseline, and the rendered answers. The corrected Studio UI and API client suites passed all 18 tests against the combined repairs. The other selected smoke suites passed, including the 2,446 CI contract tests (2 skips). The GitHub recheck against dev remains pending repair integration.
Chatbook #4060 landed the checked Console repaint and deferred saved-cost startup read on dev at d8e6e3b175. Rebased the five #4059 commits onto that exact dev commit and published abe213a129. The post-merge local replay passed nine boot checks, 41 Studio UI, API, and runtime-policy tests, and all selected smoke suites (2,587 passed and two skips). The landed Console repair passed 38 targeted tests. #4070 reported a conflict with the implementation already on dev. Hosted #4059 recheck: https://github.com/rmusser01/tldw_chatbook/actions/runs/48867635166.
Chatbook #4059 now targets repaired dev 647f3e6484 at afcbc7cace. The Studio fixes cover the modal width registry, focus contrast, the 60×20 Prompts entry, and dialog styles in a dedicated source module in the existing lazy Library sheet. Previous head c119ecce0d passed hosted performance and smoke and cleared the four original Studio failures. The dedicated source resolves its later stylesheet-size failure locally. The still-open Notes import failure also reproduced on a branch without Studio. Notes PR #4097 passed that hosted shard and remains separate. The afcbc7cace local CI-selected replay reported 2,633 passes and two skips; its process-supervisor failure and a separate local destination-tour plugin shutdown failure both reproduce on unchanged dev. Hosted recheck: https://github.com/rmusser01/tldw_chatbook/actions/runs/48897810876. The rebased test-only #4070 is armed again, with both cost-chip geometry cases and the hosted smoke job passing at a8cfab3c69.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chatbook compares two saved Studio versions on one captured input and target. It preserves each result independently, retries a failed side and opens an editable case draft from the chosen answer.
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
