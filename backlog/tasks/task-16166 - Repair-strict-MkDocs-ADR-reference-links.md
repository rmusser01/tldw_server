---
id: TASK-16166
title: Repair strict MkDocs ADR reference links
status: Done
labels:
- docs
- mkdocs
- adr
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repair current dev's broken related-reference links in the curated ADRs so the Buddy closeout can pass the existing strict MkDocs gate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All existing strict MkDocs ADR link warnings are resolved at their canonical source and generated mirrors.
- [x] #2 Published site and GitHub repository links resolve to the intended references.
- [x] #3 Published docs refresh is repeatable and the public/private boundary and documentation gate checks pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This repair corrects reference destinations without changing ADR decisions or the publication manifest. The untouched strict MkDocs baseline reproduces ten broken ADR links.
Corrected ten destinations across nine canonical ADRs and their generated mirrors. References kept outside the curated site link to their verified GitHub sources. The Embedding A/B link points at the live published guide. Regenerated the curated tree with the official refresh, which also synchronized existing changes in the published Evaluations API reference and Doc Researcher features guide.
Strict MkDocs passed with zero warnings. Verified the ten hrefs in generated HTML. The Docs and public/private boundary pytest run passed all 225 cases, including deterministic publish-tree parity. No production code changed.
Renumbered the documentation repair after dev assigned TASK-16156 to the MediaWiki vector-store error follow-up. The documentation repair is in PR #4456.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored all ten ADR references and a zero-warning strict MkDocs build. The committed published tree matches the official refresh.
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
