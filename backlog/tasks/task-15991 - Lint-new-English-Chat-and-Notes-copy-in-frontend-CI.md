---
id: TASK-15991
title: Lint new English Chat and Notes copy in frontend CI
status: Done
labels:
- frontend
- i18n
- ci
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/3735
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the copy lint slice of Q14 in GitHub #3132. Apply the UX review's terminology rules to newly added or edited English primary copy in the shared Chat and Notes dictionaries, with guidance at the reported key.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run the copy check inside the existing frontend-required gate on dev PRs, comparing the checked-out catalog with the PR base commit.
- [x] #2 Report discouraged chat names, note tag synonyms, selected jargon, and raw values such as UUIDs, snake_case codes and HTTP errors at the affected locale key.
- [x] #3 Allow unchanged entries and explicit help, tooltip and technical details keys. Ignore interpolation keys and generated extension mirrors.
- [x] #4 Lint changed English recovery messages in the common catalog used by Notes and Chat, including nested and dotted locale keys.
- [x] #5 The reusable frontend workflow selects the copy lint step through its current frontend change input and checks changes against the base of the dev PR merge checkout.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adds a lightweight terminology check to the existing frontend lint lane and uses the policy in the UX review. It preserves gate names, triggers and release tiers under Docs/ADR/096-tiered-development-and-release-ci.md and the implementation described in Docs/ADR/106-dev-pr-sanity-only.md.
Plan: (1) reproduce missing lint with Git-backed English catalog fixtures. (2) Compare changed leaf values with the PR base under the Chat and Notes dictionaries and report the UX review wording rules at the key. (3) Wire into frontend-required for dev, then verify pass and failure paths, workflow contracts and minimal diff. Use source catalogs because both clients mirror these values.
Verification: the added and edited copy fixture failed before implementation. The independent review fixtures exposed missed /chat copy and a false positive in Model Playground. All four Node 20 fixtures now pass, including a real Git merge with drift on the base. The current English catalogs pass against origin/dev. The 248 focused workflow contract tests, actionlint, scoped ESLint and diff check passed. Bandit reported zero findings in the touched source directories. Run the check from the repo with `node apps/packages/ui/scripts/check-chat-notes-copy.mjs origin/dev`.
Renumbered the copy-lint record to avoid the unrelated TASK-15722 already on dev.
Renumbered from TASK-15982 after PR #4190 reserved that ID concurrently.
Refresh against current dev and follow its reusable frontend lane. Fix the copy step’s obsolete job output condition and add the shared requestError catalog to the existing changed-copy check. ADR required: no. This follows the implemented workflow structure in Docs/ADR/115-single-required-check.md and the existing Chat and Notes terminology policy.
Current dev workflow verification passed. Five Node 20 fixtures passed and the merged English catalogs from #3735 and #4240 passed against the first merge parent. Actionlint passed. Of 214 focused CI and Backlog contract tests, 213 passed. The remaining Embeddings shard coverage assertion also fails in an isolated checkout of this dev revision because test_dedup_banding.py is unassigned. Bandit found no findings apart from pytest assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The required frontend lane checks changed English Chat, Notes and shared recovery copy for discouraged terms and raw identifiers. The reusable lane reads its frontend change input and compares the merge checkout against its first parent. Explicit help, tooltip and technical details remain eligible for expert terminology.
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
