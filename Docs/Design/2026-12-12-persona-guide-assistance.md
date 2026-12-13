# Contextual Persona Guide (TASK-16372)

The [existing guide](2026-12-12-persona-tutorial-guide.md) can answer a
deliberate page-help question. Keep ordinary avatar conversations and tool
permissions unchanged. Use the selected Chat model through authenticated
Chat with saving and tools disabled. The only context supplied by the guide
is localized, authored help for eligible controls on this page. Keep selectors,
DOM text, route parameters, credentials and drafts out of the prompt.

## Interaction

Page Help and the avatar controls lead to the same question form. An answer
can identify a single offered target by a request-local identifier, or give
plain text without pointing. Validate the message and expression, recheck
the exact element and retire stale requests on close, navigation, model or
account changes. Use a one-step Joyride run that cannot mark a tour complete.
Never interpret generated HTML, selectors, links or commands. On failure
leave the question editable and keep the authored tours available.

Narration is opt-in and uses configured TTS for the displayed authored step.
Stop on step exit, skip or cancellation. Do not automatically speak model
output. Use pack reactions for greetings, explanations and success, with
bundled poses for unconfigured onboarding. Local pats must not send a request
to a model or take priority over a busy state. Respect static and reduced motion.

## ADR check

ADR required: no. This is a local consumer of existing authenticated Chat,
TTS and Joyride. [ADR-009](../ADR/009-quick-chat-docs-assistant-modes.md)
continues to govern Quick Chat modes and [ADR-046](../ADR/046-persona-live-conversation-and-voice-runtime.md)
governs Persona Live. No server tools, persistence contracts or Live capabilities change.
