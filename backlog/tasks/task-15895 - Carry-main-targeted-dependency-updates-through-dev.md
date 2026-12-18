---
id: TASK-15895
title: Carry main-targeted dependency updates through dev
status: In Progress
references:
- https://github.com/rmusser01/tldw_server/pull/3969
- TASK-13895
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Carry the KaTeX, websockets, PyPI publishing action, FastAPI, and C# parser updates from #3393, #3442, #3481, #3566, and #3567 through dev to the next main promotion. Track the deferred pytest update from #3482 under TASK-13895.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify representative compatibility and open a single independently reviewed PR against dev.
- [x] #2 Update the five dependency requirements and publisher action pins, with the shared UI manifest and committed Bun lockfile kept consistent.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR required. Existing dependencies and the existing PyPI publishing workflow are retained; this is a version refresh within those choices.
FastAPI 0.165.0 removes the generic keyword arguments used by the Swagger constructor and by the prompts export parameter. Registered the bundled Swagger routes through FastAPI's OpenAPI helpers and moved the export choices to JSON Schema metadata to preserve request behavior.
The FastAPI minimum is 0.162.0 because intermediate releases starting at 0.147.0 changed how omitted multipart booleans use defaults. Media upload and processing Forms rely on their declared true defaults. Release notes: https://fastapi.tiangolo.com/release-notes/#01620.
Independent review identified that released pytest 9.2.0 still traverses the mutable logger registry. Retained the current bound and recorded the upstream fix in TASK-13895.
A Bun workspace override keeps rehype-katex's HTML generation aligned with the stylesheet imported by the shared UI. A fresh frozen Bun 1.3.2 install resolved the expected renderer version. Chromium confirmed Markdown fraction, root, and matrix layouts and rendered a Mermaid math label.
Local validation: 610 focused Python tests passed and three skipped for uninstalled optional Java, Kotlin, and C++ grammars; 35 frontend tests passed. Confirmed Linux resolution, real WebSocket handshakes, and the FastAPI multipart defaults boundary. Bandit found no issues in the three touched Python files.
PR #3969 review reproduced two stale full-suite assertions. Updated the FastAPI dependency floor contract to the verified range and the MCP PyPI Trusted Publishing contract to the new exact action SHA. The maintainer waived the Change summary for PR #3969 on 2026-12-01.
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
