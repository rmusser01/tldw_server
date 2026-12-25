---
id: TASK-15864
title: Apply the chosen font scale once to nested Markdown
status: Done
labels:
- webui
- accessibility
- typography
references:
- TASK-15723.415
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3828
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.415 persists on dev. With the real appearance controls at 1.5, a nested quoted Markdown code sample scales from 14px to 70.875px. Apply the chosen font scale once while preserving hierarchy in headings, lists and prose variants.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The .prose, quote, paragraph and inline-code chain measures approximately 24/24/24/21px at 1.5 and 16/16/16/14px at 1.0 in an actual browser.
- [x] #2 The 0.8 and 2.0 bounds, nested ordered and unordered lists, headings, prose sizes and standalone text utilities keep their intended ratios, and restored/live settings apply after navigation or reload.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: the shared existing preference and renderer continue to own typography. Fixing how descendant em units inherit the preference introduces no new API, persistence, design-system rule or ADR. Stages: reproduce native scaling in the real control and renderer, cover the inheritance contract, then verify both client styles and phone/desktop metrics.
Red native receipt on c5549047dd: canonical compiled WebUI Tailwind CSS and actual SystemSettings + Markdown, at 390px. The default chain is 16/16/16/14px; five clicks yield 24/36/54/70.875px and a nested list grows to 54px. The public provider is mounted by both WebUI AppProviders and the shared extension AppShell.
Changed only descendant em declarations; the proportional root, variants, text utilities and storage controls are unchanged. The permanent mounted regression failed on the old quote size and now passes with live change, persisted value and remount checks. Chromium exercised actual SystemSettings buttons, both Safe and compatibility Markdown renderers, the real web storage shim and separately compiled production WebUI/extension Tailwind configurations in a small isolated document. At widths 390/1440, scale 1.5 yielded 24/24/24/21 CSS px; at 1.0 returned to 16/16/16/14; at 0.8 and 2.0 code measured 11.2/28px. Verified all heading levels, nested ordered/unordered lists, six prose variants, figcaption, ordinary text-sm utility, full document navigation and reload. Each stylesheet recorded 28 measurements of 12 elements plus variants. The browser fixture used shared components and synthetic content; it did not launch an installed extension. 40 WebUI tests across eight suites and 63 shared tests across eleven suites passed, plus scoped TypeScript and ESLint. Bandit is inapplicable to the TypeScript-only diff.
Review PR #3828 against dev contains the verified typography correction and mounted preference tests at a23fac8ccc642659c4a152f1e128756f6c7a9529.
PR #3828 hook follow-up: the standard trailing-whitespace hook removed whitespace on 17 lines of FontSizeProvider.tsx. The provider diff is empty with Git’s ignore-space-at-eol comparison. Scoped pre-commit passed. The mounted font preference and Markdown tests passed (2 WebUI tests, 56 shared Markdown and SystemSettings tests across nine files). Bandit cannot parse the TSX scope.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Nested Markdown now inherits the chosen reading scale once from the prose container. User-selected zoom preserves normal code, heading, list and caption ratios across WebUI and extension typography.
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
