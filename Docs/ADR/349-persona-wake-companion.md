# ADR-349: Local Persona wake detection and command capture

**Status:** Proposed
**Date:** 2026-12-19
**Backfilled from:** not backfilled
**Decision owner:** Persona Live and Python SDK maintainers (proposed)
**Related task:** TASK-16896
**Related spec/plan:** [Persona wake design](../superpowers/specs/2026-04-30-persona-wake-word-support-design.md), [ADR-046](046-persona-live-conversation-and-voice-runtime.md)

## Decision

An opt-in local SDK process owns wake detection and opens a separate command
stream only after the selected Persona Live session is prepared and accepts
the configured wake phrase.

## Context

Browser wake listening is scoped to a visible session. Headless users need a
way to select different personas by voice without uploading idle audio or
granting a server process access to desktop devices.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Stream continuously to a new server endpoint | Exposes idle audio and consumes server resources before a wake. |
| Reuse the focused session | Could change another client's configuration or stop its session. |
| Keep pre-wake audio to avoid a pause | Could transmit bystander speech or the trigger itself. |

## Consequences

- Offline detection uses optional local Sherpa-ONNX assets. No automatic startup
  or model downloads. Idle capture starts only after an authenticated Live
  check and stops on a failed check (five-second interval, three-second timeout).
- The server still validates the saved phrase and owns admission and tool policy.
  The companion never confirms plans. Creating a new session can move Buddy focus.
- Use verified HTTPS/WSS outside literal loopback or pinned localhost. Refuse
  redirects, send authentication in headers and never retain recordings on disk.
- Wait for the ready tone before speaking. Capture and playback are sequential,
  trading barge-in and follow-up turns for isolation from speaker feedback.
  Network loss can prevent confirmation of session cleanup.

## Follow-up

See the [SDK setup and verification guide](../../sdks/python/README.md#headless-persona-live)
for the device checks required on each target platform.
