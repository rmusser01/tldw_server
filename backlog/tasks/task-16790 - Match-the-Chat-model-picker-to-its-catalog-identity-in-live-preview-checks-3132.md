---
id: TASK-16790
title: Match the Chat model picker to its catalog identity in live preview checks
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The provider proof sees the model in Ready to use but fails to locate the row, leaving the Request preview keyboard assertions untested.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identify how the catalog key differs from the short model label.
- [x] #2 Select exactly the intended provider and model without relaxing payload checks.
- [x] #3 Verify the live preview keyboard and provider workflow and run the contract tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify existing catalog and API identities in the browser test without changing model routing.
The rendered row key was custom_openai_api:gpt-4.1-mini. The fixture wrongly looked up custom-openai-api:gpt-4.1-mini. The new contract failed before correcting the key. The payload then confirmed the hyphenated API name. Require one matching row and check the exact model, provider, route and keyboard disclosure. In apps/tldw-frontend, playwright test e2e/workflows/chat-cockpit.real-server.spec.ts --project=chromium --workers=1 --retries=0 -g 'preserves the picker catalog key|normalizes configured provider|qualifies deployed name|rejects missing or ambiguous|uses the running server and keeps cockpit|keeps mobile cockpit panels and focus composer usable against the live server|proves real prompt|selects and clears a real disposable character|selects and clears a real persona|proves model provider confidence' passed 11 checks using the isolated FastAPI server and local deterministic provider. The four contracts and provider proof passed again with final local and llama.cpp assertions. In apps/packages/ui, vitest run resolve-api-provider.test.ts pageAssistModel.provider-selection.test.ts passed 66 tests. WebUI typecheck passed. E2E ESLint zero errors and 53 existing warnings. No Python changes for Bandit. Native speech still pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the unique catalog provider and model key for Chat picker selection. Check API routing separately so the live workflow exercises Request preview and sending with provider aliases.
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
