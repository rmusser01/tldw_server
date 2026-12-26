---
id: TASK-17974
title: Phase 16 preserve schema field behavior without Pydantic shadow warnings
status: Done
labels:
- testing
- maintenance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the two remaining model declaration warnings for chat structured output and workflow JSON validation. Preserve schema as a required public field and verify dump, copy, mutation and nesting behavior. ADR required: no. No public contract or module boundary change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce both declaration warnings and snapshot behavior
- [x] #2 Eliminate both warnings without filters or alias regressions
- [x] #3 Verify targeted and consumer tests, lint and Bandit
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
IMPLEMENTATION_PLAN_phase16_schema_fields.md. ADR required: no. Preserve existing request schemas, field names and workflow model configuration. Confirmed the warnings in both model definitions with Python 3.12 and Pydantic 2.13.5. Captured before-state for both models, nested ResponseFormat and ChatCompletionRequest.
Reproduced two failed declaration checks and nine passing compatibility checks on 9a1c8f9c415. Plain annotated field mixins preserve the real schema name, required fields, field order and the inherited class method. Before and after snapshots matched byte for byte for both model signatures, fields, dumps, copy updates and generated validation and serialization schemas including nested ResponseFormat and ChatCompletionRequest. No production warning filters or alias changes.
Python 3.12.13 and Pydantic 2.13.5. 11 contract tests, 228 chat, text adapter and re-export tests and all 24 Phase 15 auxiliary tests passed with zero warnings and schema shadow warnings treated as errors. Compileall, Bandit and diff checks clean. Ruff has no findings on changed lines. Existing import ordering in chat_request_schemas.py and unrelated formatting in text/_config.py left alone. All stages of IMPLEMENTATION_PLAN_phase16_schema_fields.md completed and retired.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved both schema shadow warnings while preserving public keys, Python updates, workflow extensions and nested chat payloads. Added regression coverage for fresh class declarations and serialization behavior.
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
