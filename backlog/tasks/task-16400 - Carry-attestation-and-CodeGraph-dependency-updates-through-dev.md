---
id: TASK-16400
title: Carry attestation and CodeGraph dependency updates through dev
status: Done
labels:
- ci
- dependencies
references:
- https://github.com/rmusser01/tldw_server/pull/4412
- https://github.com/rmusser01/tldw_server/pull/4413
- TASK-13895
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Carry the proposed pins from #4412 and #4413 through dev ahead of the next main promotion, following #3969. Retain the pytest cap while TASK-13895 remains open.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both image publication workflows use the verified actions/attest-build-provenance v4.2.2 commit and preserve their inputs and release gates.
- [x] #2 Allow tree-sitter 0.27.0 and exercise all declared CodeGraph grammars on that release.
- [x] #3 Check the previously failing test areas and retain the existing pytest constraint.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR. Existing dependency choices, artifact publication rules and ADR-096 release qualification remain unchanged. Source PRs #4412 and #4413 target main. Do not publish or bypass qualification.
Verified that the proposed 0.27.0 installation and both v4.2.2 action assertions fail on fd809ccd2f. Compared the two original pull requests with main and verified the action tag and nested actions/attest v4.2.1 pin against their upstream refs.
On fd809ccd2f, the combined version and input checks passed, followed by 362 tests on Python 3.12 covering release workflow contracts, CodeGraph with tree-sitter 0.27.0 and all eight grammar packages, proposal expiry, Redis failure modes and ACP turn lifecycle. No skips. Separate main-based copies with the existing date fix 522c14617e passed 127 and 293 selected cases. No publication or full release qualification was run. No Python source changed for Bandit, and the public interface and setup documentation are unchanged. Confirmed the 9.2.0 logger registration race independently and retained the cap for #3482.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ported only the two verified v4.2.2 attestation action pins and the tree-sitter upper bound from the main-targeted proposals. Release gates and workflow inputs are unchanged. The original PRs remain open for the next promotion.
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
