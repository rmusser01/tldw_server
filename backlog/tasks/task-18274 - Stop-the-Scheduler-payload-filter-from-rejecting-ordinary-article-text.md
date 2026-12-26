---
id: TASK-18274
title: Stop the Scheduler payload filter from rejecting ordinary article text
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Scheduler._contains_suspicious_content and _has_code_injection match fragments such as "requests.", "../", "open(" and "eval(" anywhere in a payload, prose included. A Watchlist audio briefing carries article titles and summaries, so one sentence ending in "requests." fails the audio with scheduler_submit_failed. Retry audio sends the same text and fails again, and the email or Chatbook delivery that waits for the audio is never queued. Found in the Opus review of TASK-18263. The most common trigger is an ellipsis: the check runs on the JSON text, where "..." before a line break, a double quote or a non-ASCII character becomes "...\\n" and matches the "..\\" path pattern. "socket.", "profile(s)", "Union select committee" and https://requests.readthedocs.io are rejected too. The status is enqueue_failed, so Radar never retries by itself. The filter is shared by every Scheduler job, so loosening it needs an owner decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An audio briefing whose items contain "requests.", "socket.", "../", "open(", an ellipsis before a line break, quote or non-ASCII character, or such a source URL is queued
- [x] #2 Handler names, queue names and payload keys are still checked
- [x] #3 The owner has approved which payload text is no longer checked
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes, ADR-372.
Scheduler.submit takes article_list, the keys leading to a list of articles. Their title, summary and url skip both pattern checks. Only trigger_audio_briefing passes it. Audio now sends only the article fields the script step reads, because an unused domain or tag could still be rejected.
The Opus review found two older fallbacks where article text was not treated as plain text. The single-voice step rendered it as a template, and the system voice could read a title starting with "-" as an option, for example to read a server file aloud. The script step now removes braces, and the voice programs receive the text after "--". PocketTTS.cpp gets a leading space instead, because it may not support "--". With sanitize_text switched on for a speech provider (off by default), its own filter can still drop a section. Tests cover both, and the real say and espeak-ng programs were tried. Other workflows that use the speech step: TASK-18310.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ordinary article text no longer blocks an audio briefing. The owner approved exempting article titles, summaries and links on 2026-12-26. All other payload text, keys, names and the size limit are still checked.
Verification: tests with a real Scheduler cover code-like titles, an ellipsis, a source URL, a domain and tags (queued), and a code-like article id or custom instruction (rejected). Scheduler tests cover the limits of the exemption.
Lands in PR 5965. Known limit: code-like wording in custom instructions is still rejected.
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
