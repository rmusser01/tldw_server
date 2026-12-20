---
id: TASK-16937
title: Research Radar Phase 5B passage inspection and Phase 5A review
status: In Progress
labels:
- research
- watchlists
dependencies:
- TASK-16936
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review Phase 5A and implement RR-12 and A9 from Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review 5A and cover fixes with regressions
- [x] #2 Search authorized personal Media and revalidate exact quoted spans
- [x] #3 Bound and independently gate explicit external passage leads
- [ ] #4 Offer scoped live and frozen card inspection with accessible states
- [ ] #5 Document consent, verification, rollout and test results
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new rule for this transient reader. ADR-018 and ADR-026 cover ingress and egress. ADR-145 governs evidence integrity. ADR-343 to ADR-345 govern retained identity and Media provenance. No automatic import, persistence, job or claim.
Plan: Docs/superpowers/plans/2026-12-20-research-radar.md Stage 5B. Review the authorization and identity path, use a separately gated read-only provider, and bind exact local excerpts to the authorized current Media version. Verify before delivering.
Two 5A regressions reproduced and corrected. Malformed titles previously split identity groups, allowing a self-link or a duplicate. The evidence GET lacked an explicit no-store directive for scoped access rechecks. All 23 exploration unit and API tests passed.
5B reader API and Media verification complete. Exact Unicode offsets and the version digest must resolve against the retained paper, active grants and current readable Media. Pinned arXiv revisions need affirmative evidence on the current version, and a replacement cannot inherit proof from its original URL. Generic 422 errors protect authored inputs. Four bounded windows per question, with an explicit incomplete-search signal when matches are omitted. The Firecrawl read mode uses an independent flag, a separate manual request and lead-only output. Fast local CI, OpenAPI drift check, TypeScript generation, all 18 handoff cases with the isolated PostgreSQL fixture and Bandit on 9 production plus 7 test files passed (test assertions excluded).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
