# Avatar-guided tutorials (TASK-16371)

An avatar accompanies the current Joyride step. The existing localized tooltip
is its speech bubble, with the same controls, focus handling, progress and
spotlight. Users can turn off the guide in Page Help → Tutorials. This local
preference applies to every launcher. Resetting completion keeps the preference.

## Presentation

Use the resolved step after optional targets have been filtered. Only a
displayed tooltip can request artwork. Place the guide beside the target
with a pointer and move between steps. If the viewport, tooltip or target
leaves insufficient space, keep a small portrait in the tooltip. Respect
reduced motion and static artwork. Movement never writes a dock position.

The existing shell host supplies only its visual through a short-lived portal.
The host keeps its conversation, unsent draft, lifecycle and permissions.
The independent attachment already takes precedence over the Persona dock.
Keep urgent status visible. Without usable artwork, show a bundled Pixel
Migu pose so first-time users need no server setup. End, skip, replacement
and unmount release the presentation. No model, microphone or speech service
is invoked. Model-directed pointing and narration remain separate follow-ups.

## ADR check

ADR required: no. This changes local presentation in the existing tutorial
and avatar surfaces. [ADR-046](../ADR/046-persona-live-conversation-and-voice-runtime.md)
continues to govern Live admission and voice. No API, permission, provider
or server persistence change is involved.
