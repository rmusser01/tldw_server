---
id: TASK-16505
title: RPG - Prevent linked AI GM turns from exceeding the default browser request
  deadline
status: Done
labels:
- rpg
- webui
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Trace live model time and transport behavior on port 9931. Fix the source of the 10-second abort seen in TASK-16504 while preserving linked GM state, idempotency and explicit publication.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce and explain which phase exceeds the deadline, with regression coverage.
- [x] #2 Avoid the routine timeout and receipt retry without extending deadlines or changing the model. Preserve recoverability for genuine interruptions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan in Docs/superpowers/plans/2026-12-16-rpg-gm-inference.md. Trace the 25.331 s llama.cpp call in the 27.120 s API request. ADR required: no, preserving proposed ADR-346 and ADR-347 and the existing completion contract.
Full linked diagnostic took 50.05 s, with 506 generated tokens and 2129 hidden characters. Two uncached direct replies took 5.998 and 6.231 s. Both omitted the required events array. Track this separately before the replay. HTTP regression failed on absent chat_template_kwargs, ordinary linked-chat request passed.
The HTTP-level integration regression failed with the template option missing, and passed with direct generation restricted to explicit llama.cpp game turns. Twelve scoped Python tests passed. Ruff lint and formatting checks on changed lines and diff checks passed. Venv Bandit had no production or changed-line findings. The preexisting test file contains 194 B101 reports outside the changes. No hidden reasoning in three final generations. TASK-16508 corrected the independent timeout classification. Longer prefill stays tracked under TASK-16509. Evidence and plan results in Docs/superpowers/evidence/TASK-16506/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stopped hidden token generation on the tested model using its supported template setting. The configured chat deadline now applies through TASK-16508. All original receipts returned without retries in the final two-account replay.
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
