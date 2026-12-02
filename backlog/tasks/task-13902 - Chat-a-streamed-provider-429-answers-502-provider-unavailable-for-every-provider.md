---
id: TASK-13902
title: 'Chat: a streamed provider 429 answers 502 provider_unavailable for every provider'
status: Done
labels:
- llm
- chat
- errors
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while planning TASK-13883. Measured on e06eeec68c: the remote streamed 429 (and the groq endpoint test test_chat_endpoint_streaming_error_groq) answers 502 provider_unavailable, while the non-stream 429 answers 429. PROVIDER_STREAM_ERROR_MESSAGES (streaming_utils.py) has no rate-limit code. This is why TASK-13883 AC #2 'streamed' is a no-op for local providers (pinned by tests, not changed). A real fix is a product choice (new stream code, status, Retry-After), so it is its own task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A streamed provider 429 has a defined, tested chat response that says rate limited
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev c67eebfaaf. The stream normalizer returns provider_unavailable and 502 for a typed ChatRateLimitError. Verify the public response before output, the terminal SSE event after output, and a local adapter returning HTTP 429. ADR-025 governs the existing adapter and stream contract.
The streaming endpoint returns HTTP 429 with detail.error_code provider_rate_limited before it opens the stream. After output, it keeps the earlier content, emits one bounded error with that code, and ends with a single [DONE]. The message covers rate limits and exhausted quotas. The public error supplies the code and message, without inventing a Retry-After interval or forwarding a raw provider header. Local HTTP 429s and typed remote failures use the same code. Both Chat API documentation copies describe the contract. ADR required: no. Docs/ADR/025-llm-provider-adapter-routing-and-overrides.md already governs error normalization and SSE framing.
On 2026-12-02, four regression checks failed before the fix. After the fix, all 65 local streaming, HTTP status extraction, authenticated local/remote endpoint and midstream tests passed together. Bandit reported zero findings in the three production files. The Python 3.12 exporter reproduced OpenAPI fingerprint 3077d44332e4 and the committed path union. Full Ruff reported three pre-existing diagnostics on both base and head. The first broader pytest run hit temporary disk pressure, and the complete rerun passed.
Verified interoperability with the TASK-13265 WebUI client. Three FastAPI endpoint cases used deterministic Groq and llama.cpp adapter failures. Replaying their actual HTTP status, Content-Type and response bodies through the shared chat transport produced provider-specific quota guidance for both HTTP 429 responses and preserved the first answer before the terminal SSE error. All three endpoint cases and all three client cases passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Provider rate and quota limits now reach streaming chat clients as a bounded, recognizable error before or after the answer starts. Verified the HTTP response, preserved partial answer and terminal SSE sequence.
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
