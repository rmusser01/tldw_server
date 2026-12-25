---
id: TASK-17880
title: Fix multi-user grouped_briefing_markdown template rendering and read-only/metadata
  edge cases (#5067)
status: Done
labels:
- backend
- watchlists
- retro-review
- critical
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate retroactive code review findings from PR #5067: fix stale group.items -> group["items"] in _PUBLISHED_TEMPLATES["grouped_briefing_markdown"] (Critical), avoid unconditional mkdir on read/delete in template_store._resolved_dir (Important), reject reserved watchlists_templates quarantine metadata before INSERT/UPDATE in Collections_DB/outputs_templates (Important), create .owners with mode 0o700, and narrow _load_owned_template exception catch to InvalidTemplateNameError. ADR required: no (bugfix and hardening in existing Watchlists and Collections_DB template handling).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Published grouped_briefing_markdown renders grouped briefings without TypeError in multi-user mode
- [x] #2 Read and delete template operations work cleanly on read-only template directories without creating .owners/<owner_id>
- [x] #3 create_output_template and update_output_template reject reserved watchlists_templates quarantine metadata before mutating DB
- [x] #4 All Watchlists template and Collections_DB output template tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive code review findings from PR #5067. Fixed critical stale group.items -> group["items"] in _PUBLISHED_TEMPLATES["grouped_briefing_markdown"] preventing TypeError on multi-user grouped briefings; added create=False to template_store._resolved_dir for read/delete operations so read-only template directories work without creating .owners/<owner_id> and ensured .owners is created with mode 0o700; rejected reserved watchlists_templates quarantine metadata before INSERT/UPDATE in Collections_DB and mapped ValueError to HTTP 400 in outputs_templates.py; narrowed _load_owned_template catch to InvalidTemplateNameError. ADR required: no (bugfixes and hardening inside existing Watchlists and Collections_DB template handling). Verification: pytest Watchlists + Collections output template suites (75 passed), ruff diff-ratchet (6 files, 0 new), mypy diff-ratchet (4 files, 0 new), suppression guard PASS, Bandit 0 findings.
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
