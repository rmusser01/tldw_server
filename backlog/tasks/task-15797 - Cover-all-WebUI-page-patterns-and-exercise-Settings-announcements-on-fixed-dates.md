---
id: TASK-15797
title: Cover all WebUI page patterns and exercise Settings announcements on fixed
  dates
status: Done
labels:
- webui
- testing
- routing
references:
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3801
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the smoke inventory at its normal entry point, keep manual and excluded routes explicit, and make the Settings announcement browser check deterministic. Follow-up to audit findings TASK-15723.1 through .3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every WebUI page pattern resolves to one concrete smoke sample or an explicit policy exclusion. Static pages win over parameterized siblings and extension-only paths remain excluded.
- [x] #2 The responsive metadata checks, unavailable control, and 390px model settings and research checks respect current route policy.
- [x] #3 Fixed active and expired announcement dates verify the badge toggle, persistence, and absence with real Chromium regardless of the calendar.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reconcile the evaluated inventory with tracked Next pages, exercise the existing 390px contracts, and run active and expired Settings journeys. Current dev already has explicit active metadata for model settings and Research Workspace. PRs #3269 and #854 do not provide complete pattern parity or repair the badge calendar. No new ADR is required for existing WebUI release checks.
Receiving dev had 134 effective samples and six explicit exclusions covering only 140 of 156 Next UI patterns. Two new Next matcher tests failed initially. The final table classifies all 156 exactly once: 99 active samples, 50 deliberate skips with a concrete URL, and seven explicit debug/redirect exclusions. The test uses Next precedence, so sources/new and presentation-studio/new cannot cover the respective detail pages. Existing MLX manual, image settings include, and extension-only policies stay enforced. Receiving dev already corrected the historical metadata and responsive policy for Research and Settings Model. Seven Chromium checks passed, including both real 390px routes with controlled data, an ineligible-sidepanel control, and active/expired badge windows. The old real-date badge test failed waiting 30 seconds for its expired toggle. The active fixed date navigated, hid, reloaded, and restored the badges. On the expired date the Prompt Studio link was visible while badges and toggle were absent. The shared and WebUI packages passed 35 and 40 tests, with scoped TypeScript and ESLint clean. The production pages for the browser runs matched dev. Bandit does not scan the touched TypeScript files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The WebUI smoke inventory now represents every shipping page pattern and retains operator, labs, data-dependent and debug policies. The Settings badge smoke check covers both sides of its announcement deadline on any test date.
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
