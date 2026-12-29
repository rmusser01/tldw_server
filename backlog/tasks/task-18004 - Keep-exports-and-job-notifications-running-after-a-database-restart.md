---
id: TASK-18004
title: Keep exports and job notifications running after a database restart
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. The export and import worker and the job notification bridge retried only a fixed list of errors that leaves out database driver errors. One PostgreSQL restart ended both for good: every later export stayed pending and no job notification arrived until the server was restarted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exports finish and job notifications continue after PostgreSQL was restarted, without a server restart
- [x] #2 Server logs do not print variable values, so a database password cannot appear in a traceback
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both loops now log any error, wait and go on; cancellation and shutdown behave as before. One test each, red before the fix. Live check: before the fix a comparison of running tasks showed both gone after a PostgreSQL restart; after it nothing was gone and the exports that were stuck finished. Other loops with the same list are TASK-18005. No documentation change.
The review found that tracebacks in the server log printed the database password while PostgreSQL was down (also on dev, in the general error handler). Every server log sink now passes diagnose=False, with a test over main.py, the MCP server and the MediaWiki import. The export worker logs only the error type, because its standalone mode uses the default sink. The bridge claims its lease on a worker thread, so an outage does not freeze the server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A PostgreSQL restart no longer stops exports, imports or job notifications.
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
