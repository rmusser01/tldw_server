---
id: TASK-17878
title: Confine Stable Diffusion CLI request paths, enforce extra_params allowlist,
  and block output-flag overwrite (#5108)
status: Done
labels:
- security
- image-generation
- bugfix
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important security findings from retroactive review of PR #5108 in stable_diffusion_cpp_adapter.py, image_adapter.py, and listing.py: stop accepting arbitrary filesystem paths in request.model and sanitize unavailable errors; enforce sd_cpp_allowed_extra_params inside StableDiffusionCppAdapter and block reserved/output flags (-o/--output/--out/etc.) across extra_params and cli_args; resolve structured extra_params path flags separately from cli_args; validate sd_cpp_llm_path upfront; redirect stdin=DEVNULL; restore safe operational metadata logging and fallback exception logging; align listing.py _is_sd_cpp_configured.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 request.model cannot probe or open arbitrary host files and HTTP unavailable details do not leak path-kind oracle
- [x] #2 Adapter enforces sd_cpp_allowed_extra_params and blocks -o/--output and reserved control flags in extra_params and cli_args
- [x] #3 Structured extra_params path flags and sd_cpp_llm_path are validated cleanly without token-stream confusion
- [x] #4 stdin=DEVNULL, safe metadata/fallback logging, listing.py parity, regression tests, and static gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #5108 retroactive code review findings: confined request.model and allowlisted extra_params/cli_args input paths to configured asset roots with uniform non-oracle errors, enforced sd_cpp_allowed_extra_params and blocked output/core CLI flags inside StableDiffusionCppAdapter, validated sd_cpp_llm_path upfront, handled structured extra_params without token rescanning, added fallback exception wrapping + safe metadata logging + stdin=DEVNULL, sanitized FileArtifactsError detail on ImageBackendUnavailableError, and aligned listing._is_sd_cpp_configured with file+executable checks. ADR required: no (hardens existing Image_Generation adapter and catalog checks without architectural changes). Verification: pytest tests/Image_Generation (119 passed), ruff diff-ratchet (0 new), mypy diff-ratchet (0 new), suppression guard PASS, Bandit 0 findings.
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
