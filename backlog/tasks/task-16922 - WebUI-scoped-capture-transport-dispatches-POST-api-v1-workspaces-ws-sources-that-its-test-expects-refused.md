---
id: TASK-16922
title: 'WebUI: scoped capture transport dispatches POST /api/v1/workspaces/ws/sources
  that its test expects refused'
status: Done
labels:
- webui
- auth
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
apps/packages/ui/src/services/__tests__/background-proxy.web-clipper-scope.test.ts > 'public article capture through actual scoped direct transport' > 'rejects unsupported capture route /api/v1/workspaces/ws/sources POST before dispatch' fails on dev (dac3b68ba9) and on every branch built on it: the promise resolves with a saved clip ({clip_id, note_id, status: 'saved', ...}) instead of rejecting. The nine sibling cases (GET/PUT on other /workspaces/ws/sources shapes, encoded and traversal paths) still reject. Either the transport's capture allow-list now admits POST /workspaces/{id}/sources (a guard regression), or that route became a supported capture route and the test case is stale. Found while verifying TASK-16920 (#5919), which does not touch this transport.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Decide from the transport's allow-list history whether POST /api/v1/workspaces/{id}/sources is a supported capture route
- [x] #2 Either the transport refuses it again before dispatch, or the test case is replaced by one that asserts the supported behaviour; the file passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Not a guard regression. 7ca65b197a (2026-12-11, 'Exchange ordered Research sources with Chatbook and persist edits from the web editor') deliberately admitted POST /api/v1/workspaces/{id}/sources in service-prompt-scope-error.ts:132 (GET and POST), so the scoped transport dispatches it. 2386d4a74a (TASK-16564, 2026-12-18) then moved that case from the reject list to 'dispatches a canonical write to /api/v1/workspaces/ws/sources with the captured principal' and added DELETE and PUT rejections. Branches cut before 2386d4a74a reached dev (dac3b68ba9, f34f2c70eb) still carry the stale case. Bandit: not applicable (no code change). Docs: none.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
No change needed: the test was stale on older bases and is already fixed on dev. background-proxy.web-clipper-scope.test.ts at origin/dev ee37bbf261: 81 passed. #5919 shows the failure only because its base predates 2386d4a74a; it passes once merged with dev.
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
