---
id: TASK-15749
title: Keep chat attachments and failed reads visible in Data Management backups
status: Done
labels:
- webui
- settings
- backups
references:
- TASK-15723.410
- TASK-15723.411
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repair the two verified Settings > Data backup findings TASK-15723.410 and TASK-15723.411. Include file content and retrieval preferences for each exported local conversation. Refuse to download an apparently complete backup when a history cannot be read and allow an explicit retry.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An export followed by a fresh import restores each included conversation, message, file and retrieval preference. Legacy archives import and reimporting a new archive keeps file IDs unique.
- [x] #2 A rejected history or attachment read prevents the download, produces a visible error, and permits a subsequent successful export through Settings.
- [x] #3 File restore shares the chat import transaction and uses the existing merge behavior. Other conversations and their attachments retain their ownership.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Separate follow-up to audit PR #3732. Plan is to reproduce the failures through the public Settings exporter/importer, adapt per-history backup data and recovery, then verify rollback, legacy files, and ordinary UI retry. Open PR #3269 still drops failed history reads and does not export session files.
ADR required: no. The existing local JSON format gains an optional per-conversation field. The repair uses the current Dexie tables, import transaction, normal merge behavior, and backup access scope.
Five regressions failed on the base: recovered files were missing, two kinds of read failure downloaded ordinary backups, mismatched attachment owners were silently accepted, and Settings had no visible retry feedback. The fixed exporter reads the chat list, messages and attachment rows in one Dexie read transaction. Restore validates each attachment record against its enclosing history and calls the existing merge helper inside the public import transaction.
39/39 package tests passed across backup, prompt ownership, Settings and Dexie migration. A separate run of the real Dexie schema over fake-indexeddb passed all seven restore and retry cases. Checks included true and false retrieval preferences, repeated imports without duplicates, orphan exclusion, 120 messages, no download on a read failure, successful retry and rollback on late errors. Scoped TypeScript and ESLint passed. Both English locale catalogs agree. No Python source changed.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3746 against dev.
Renumbered the chat backup record when PR #3759 independently opened a different task with the same previous ID. The product work and original audit references are unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Data Management JSON backups include the files and retrieval choice for each saved conversation and reject incomplete reads. A failed export shows an accessible retry message. Legacy files and ordinary reimports retain existing merge and transaction behavior.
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
