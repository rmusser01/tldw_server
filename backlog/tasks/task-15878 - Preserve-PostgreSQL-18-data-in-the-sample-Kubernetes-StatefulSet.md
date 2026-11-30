---
id: TASK-15878
title: Preserve PostgreSQL 18 data in the sample Kubernetes StatefulSet
status: To Do
labels:
- backend-audit
- deployment
references:
- TASK-15721.1230
- Helper_Scripts/Samples/Kubernetes/postgres-statefulset.yaml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The sample at dev c5549047dd pins postgres:18-bookworm but mounts the persistent volume claim at /var/lib/postgresql/data. The image uses /var/lib/postgresql/18/docker, under its declared /var/lib/postgresql volume. A pod can fail initialization or keep the actual cluster outside its claim. The separate Compose finding TASK-15721.1230 covers the same image change in Compose. Correct the StatefulSet example and include recovery guidance for an existing installation before operators replace a pod.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Render or validate the tracked manifest with the PostgreSQL 18 image and confirm the declared claim covers the image's active PGDATA directory.
- [ ] #2 On an isolated StatefulSet, write a sentinel, replace its pod with the same claim, and confirm the database and sentinel survive. Document how to locate and copy existing data before changing an existing deployment.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered after checking dev and open PRs with the current backlog-py allocator.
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
