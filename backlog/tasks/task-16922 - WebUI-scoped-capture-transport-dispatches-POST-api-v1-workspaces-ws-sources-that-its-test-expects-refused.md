---
id: TASK-16922
title: 'WebUI: scoped capture transport dispatches POST /api/v1/workspaces/ws/sources
  that its test expects refused'
status: To Do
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
- [ ] #1 Decide from the transport's allow-list history whether POST /api/v1/workspaces/{id}/sources is a supported capture route
- [ ] #2 Either the transport refuses it again before dispatch, or the test case is replaced by one that asserts the supported behaviour; the file passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
