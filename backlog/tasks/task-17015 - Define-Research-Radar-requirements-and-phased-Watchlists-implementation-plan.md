---
id: TASK-17015
title: Define Research Radar requirements and phased Watchlists implementation plan
status: Done
labels:
- research
- watchlists
- documentation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Design recurring academic discovery, evidence-linked briefings and Research Workspace handoff using existing product surfaces. Documentation only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PRD covers current behavior, scope, requirements, trade-offs and measurable release criteria.
- [x] #2 Phased plan maps requirements to implementation boundaries, tests, release gates and rollback.
- [x] #3 Record ADR assessment, review and verification for both linked documents.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Draft Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md. Requester confirmed the first release includes daily academic Watchlists, evidence-linked cards and Workspace handoff. Baseline origin/dev 83b1c595280. ADR check — ADR required: no for planning only. ADR paths: Docs/ADR/003-jobs-vs-scheduler-default.md and Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md plus dev ADR-141. ADR required: yes before implementing durable academic identity, owner-scoped monitoring and replay semantics. Allocate a new number for the proposed Research Radar decision on integrated dev.
Independent PRD and plan reviews passed after clarifying abstract evidence, daily selection and late matches, queue timing, verification order and mixed import recovery. Validated relative links and pinned dev paths, JSON, Bash syntax, Markdown tables, ten requirements, seven release cases and five stages. Bandit does not parse Markdown. Directory scan of docs and task scope found no Python to scan. No runtime change or release tests in this planning task.
Renumbered from TASK-16928, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Created the Research Radar PRD and a five-stage plan. Stages 1–4 deliver daily academic Watchlists with evidence-linked cards and Research Workspace handoff. Stage 5 covers later opt-in improvements. All implementation work is unstarted.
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
