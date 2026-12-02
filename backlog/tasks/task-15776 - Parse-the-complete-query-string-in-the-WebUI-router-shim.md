---
id: TASK-15776
title: Parse the complete query string in the WebUI router shim
status: Done
labels:
- webui
- navigation
- reliability
references:
- apps/tldw-frontend/extension/shims/react-router-dom.tsx
- apps/tldw-frontend/__tests__/navigation/react-router-search-params-dynamic.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
WebUI query reads currently split the resolved URL at every question mark and include fragments. The legacy prompt page can open the wrong segment from a copied link. Use the same URL semantics as the WebUI location hook, keep dynamic path segments concrete on writes and retain push and replace behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read fragments, encoded delimiters, repeated keys and literal question marks like a browser URL, including after navigation and reload.
- [x] #2 Verify the prompt segment from a deep link and preserve the resolved path and existing fragment-clearing policy on push and replace.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Current dev 99bb66c1ae and overlapping PR #3269 both still split router.asPath on every question mark. Use mounted regression tests before the implementation, exercise a real browser, then run the neighboring Next navigation suites. The existing WebUI Pages Router shim owns these semantics. No new architecture rule or ADR is required.
On dev 99bb66c1ae, the four focused read cases failed while both concrete-path write controls passed. The native WebUI opened Custom and replaced /prompts?tab=studio#help with /prompts. The fix parses router.asPath with the same URL semantics as the location hook and preserves the existing write code. The six mounted cases cover fragment-only links, literal delimiters, repeated keys, encoded question marks and hashes, reactive navigation, and clear/replace on concrete paths. Native Chromium on the real Next Prompts page opened Studio, retained the selected workspace on refresh and Back/Forward, and preserved literal and encoded query values during its normal default-Projects replace. A preselected Projects subtab left its original fragment intact. An isolated dynamic Next fixture imported the shipping hook and demonstrated push, replace, Back, Forward and clearing the old fragment on the resolved source-123 pathname. Browser fixtures controlled backend responses; navigation and history operations came from Next and Chromium. All 93 navigation and 403 Prompt assertions passed. Scoped ESLint had only the existing unused RouteParams warning on line 37. Bandit found no Python in the changed scope. The only active PR sharing the production shim in the paginated path census was #3269.
The WebUI package typecheck and git whitespace checks passed. The disposable Next server on loopback port 18476 was stopped and the private Next build cache was released after verification.
Submitted to dev as PR #3779 (https://github.com/rmusser01/tldw_server/pull/3779). The full native Prompt route and dynamic-router checks are recorded above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The WebUI router reads URL search parameters using the platform URL parser, so query values retain literal or encoded delimiters, duplicate keys retain their order, and fragments remain outside the query. Native Prompt Studio and dynamic-route history controls confirmed the behavior from copied links through refresh, Back, Forward, push and replace.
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
