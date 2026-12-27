---
id: TASK-18481
title: Make the Docker provider-key guard count the database the server uses
status: To Do
labels:
- docker
- authnz
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
count_existing_byok_payloads in Dockerfiles/entrypoints/tldw-app-first-run.sh stops a new BYOK_ENCRYPTION_KEY from being generated over stored provider keys. In single-user mode it counts 0 in two cases, so a lost key is silently replaced: the default sqlite:///./Databases/users.db is read as /./Databases/users.db, and an ignored PostgreSQL DATABASE_URL is counted instead of the SQLite file. Found in the review of TASK-18480 and left out of it, because a working guard refuses to start containers that start today: before the .single-user.env persistence the generated key lived in the container layer while users.db lived on the volume. The owner must decide between refusing and warning.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With stored provider keys in the default SQLite file, the real entrypoint script does not silently generate a new key, also with an ignored PostgreSQL DATABASE_URL.
- [ ] #2 Multi-user containers whose AUTH_MODE exists only as a process variable still count PostgreSQL; the script unsets AUTH_MODE early, so the guard's Python block does not see it unless it is passed on.
- [ ] #3 The message and CHANGELOG say what to do when the old key is lost: set a new key and enter the provider keys again.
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
