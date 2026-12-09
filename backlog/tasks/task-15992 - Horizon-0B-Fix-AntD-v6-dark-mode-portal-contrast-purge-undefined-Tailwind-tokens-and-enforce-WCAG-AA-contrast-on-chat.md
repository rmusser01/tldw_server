---
id: TASK-15992
title: 'Horizon 0B: Fix AntD v6 dark-mode portal contrast, purge undefined Tailwind
  tokens, and enforce WCAG AA contrast on /chat'
status: Done
labels:
- webui
- chat
- a11y
- design-system
dependencies:
- TASK-15990
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add Select theme tokens and dark portal CSS bridges for AntD v6, fix tailwind.css import ordering vs @tailwindcss/forms, set color-scheme, fix invalid rgba(var(--color-warn),...) syntax, purge undefined Tailwind classes (destructive/warning/error/info/bg-background/surface-hover/surface3) and bg-primary text-white contrast failures across /chat scope with a Vitest token guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 AntD v6 Select dropdown, modal confirm, and input placeholders meet WCAG AA contrast in Dark and Light themes
- [x] #2 All undefined Tailwind semantic classes and bg-primary text-white pairings in /chat scope are replaced and guarded by a Vitest regression test
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added AntD v6 Select focus & dropdown tokens in antd-theme.ts; added color-scheme, @layer base form-control theme defaults, AntD v6 Select dropdown/control/borderless/status/InputNumber/Modal.confirm bridges, readable placeholder color, body var(--font-family), and valid rgb(var(--color-warn) / alpha) syntax in tailwind-shared.css; removed .arimo body override in _document.tsx; fixed chat-rich-text-style.ts, TableBlock.tsx, ArtifactsPanel.tsx; purged all 55 undefined Tailwind tokens and all 9 bg-primary text-white contrast pairs across /chat scope with tailwind-semantic-tokens.guard.test.ts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Horizon 0B completed and verified with 4/4 Vitest suites (44/44 tests) passing: tailwind-semantic-tokens.guard, antd-reading-contrast (36 preset/mode contrast assertions), chat-rich-text-style, state-token-aliases. No Python files touched (Bandit N/A).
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
