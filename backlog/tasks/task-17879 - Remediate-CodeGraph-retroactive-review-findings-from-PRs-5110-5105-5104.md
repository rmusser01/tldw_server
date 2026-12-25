---
id: TASK-17879
title: 'Remediate CodeGraph retroactive review findings from PRs #5110, #5105, #5104'
status: Done
labels:
- backend
- codegraph
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix live Important and Minor findings from retroactive code reviews of PRs #5110 (default_export_id top-level scope tracking, _resolve_target_in_file import/module fallback, dotted Python import shadowing, TS overload default export, reconcile_import_edges key, find_module_node index & per-pass caching), #5105 (same-line collision disambiguation across JS/TS/Python extractors + duplicate-column fallback + deterministic SQL tie-breaking), and #5104 (thread-bound parser cache in tree_sitter_loader, parser.reset() on cache hit, case-insensitive .tsx suffix, non-vacuous TS-without-TSX test). ADR required: no (bugfixes and hardening inside existing CodeGraph module).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix JS/TS default_export_id top-level tracking, _resolve_target_in_file fallback, and dotted Python import shadowing (#5110)
- [x] #2 Disambiguate same-line node collisions across JS/TS/Python/JVM extractors and add deterministic SQL tie-breaking (#5105)
- [x] #3 Bind tree_sitter_loader parser cache to creating OS thread, reset cached parsers, normalize .tsx suffix, and fix TS-without-TSX test (#5104)
- [x] #4 All CodeGraph tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive code review findings from PRs #5110, #5105, and #5104 across CodeGraph. #5110: tracked explicit top_level scope for JS/TS default_export_id (ignoring object methods/callbacks/block locals and TS overload signatures), eliminated _resolve_target_in_file fallback to import/module nodes, fixed bidirectional Python dotted-import shadowing, aligned reconcile_import_edges key calculation, added idx_nodes_kind_qualified_name index, and shared per-pass functools.cache lookups. #5105: extracted shared allocate_node_identity with collision_column and duplicate-column collision_ordinal fallback across JVM, JS/TS, and Python extractors, plus deterministic SQL ORDER BY tie-breakers. #5104: bound tree_sitter_loader parser cache to creating OS thread, added parser.reset() on cache hits, normalized .tsx case-insensitively, and replaced the vacuous TS-without-TSX test. ADR required: no (bugfixes and hardening inside existing CodeGraph module). Verification: pytest CodeGraph suites (76 passed, 13 skipped on targeted suites; 214 passed across full suite), ruff diff-ratchet (13 files, 0 findings), mypy diff-ratchet (9 files, 0 new), suppression guard PASS, Bandit 0 findings.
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
