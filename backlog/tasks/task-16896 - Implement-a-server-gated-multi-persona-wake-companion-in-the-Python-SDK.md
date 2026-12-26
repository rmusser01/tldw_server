---
id: TASK-16896
title: Implement a server-gated multi-persona wake companion in the Python SDK
status: Done
labels:
- persona
- wake
- sdk
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add an opt-in cross-platform process for offline phrase detection, authenticated one-shot Persona Live capture and local replies. Follow up on the headless validation in PR #5900.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep idle audio local and disarm on server loss; route unambiguous wake phrases to the configured personas.
- [x] #2 Require verified TLS off loopback, reject redirects, and send PCM only on prepared, accepted turns.
- [x] #3 Play complete correlated replies locally, release resources, and document setup and repeatable verification.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/349-persona-wake-companion.md (proposed). Records the new client microphone and transport boundary, retaining ADR-046 server admission. No server changes.
Built and installed sdks/python[persona] in an isolated Python 3.11 environment on macOS. With TLDW_KWS_MODEL set to the extracted English GigaSpeech model, python -m pytest -q -c sdks/python/pyproject.toml sdks/python/tests passed 27 tests (2 warnings). The installed CLI --check-wav matched Light Up to the first route and Lovely Child to the second. The loopback fixture exercised authenticated HTTP and WS including rejection, disconnection, malformed or unrelated reply chunks, text-only fallback, redirects and cleanup. The saved Persona Live MP3 from PR #5900 played on MacBook Pro speakers via the new decoder and sounddevice (2.52s including setup).
Ruff passed for new Python files. Bandit reported no issues in the two new SDK modules. Backlog duplicate ID check passed. See sdks/python/README.md and persona.example.json for setup.
Limitations: recorded phrases and simulated microphone input, not a live microphone-to-production turn. Windows, Linux, remote TLS deployments and manual device permission flows have not been exercised on hardware.
PR #5902 review: verify terminal session handling, hard microphone deadlines and recovery from transient transport or audio errors. Existing ADR-349 applies.
PR #5902 review: honored informational session-stop and wake deactivation notices, required actual notice events before capture, and discarded late mic blocks after commit. Bounded reads and uploads to the 10-second capture window; blocked uploads abort rather than committing partial commands. Invalid server JSON, inconsistent audio metadata and PortAudio failures disarm the turn. Stalled output is aborted after the expected duration plus three seconds.
Verification: TLDW_KWS_MODEL set, PYTHONPATH=sdks/python python -m pytest -q -c sdks/python/pyproject.toml sdks/python/tests: 40 passed with two existing WebSocket deprecation warnings. Cue and saved MP3 played on MacBook Pro Speakers (reply 1.75 seconds). Ruff passed on SDK code/tests, Bandit reported 0 new runtime findings, and the duplicate task ID check passed.
Review gates: python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev passed (117 static tests, 27 warnings; changed-test and Bandit phases exclude SDK paths, run directly above). Local TLS smoke: both HTTPS and WSS refused an untrusted certificate before sending an authenticated request, then accepted it with process-only trust. No system trust changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added an optional Python SDK companion with local keyword spotting, server availability checks, multi-persona routing, guarded one-shot voice capture and local playback. No listener is installed or enabled by default.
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
