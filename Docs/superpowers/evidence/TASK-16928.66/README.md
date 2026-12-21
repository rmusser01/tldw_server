# TASK-16928.66 · Voice and campaign tools

## Live setup

On 21 December 2026, Chromium 159 exercised a Next.js development build against a multi-user API with separate PostgreSQL authentication and content fixtures. The campaign used Fate, Nera Vale and a linked Tidekeeper conversation. The owner and player used different local accounts. The client had no custom request or chat timeouts. The standard 10-second request deadline and the longer built-in media and generation deadlines remained in effect. The content pool used 20 connections with 40 overflow slots. No pool tuning, request interception or mock model was used.

## What happened

| Task | Action and evidence |
| --- | --- |
| .17 | Chromium supplied a prerecorded WAV through a simulated microphone. Whisper tiny.en recognized “I open the ancient door and look for the silver key.” The player could edit the transcript before insertion. A saved GM response came from llama.cpp running RVN-Q8_0-multilingual-mtp.gguf on loopback port 9931 in 7.7 seconds. Kokoro produced 96,300 bytes of speech. |
| .18 | Equipping Tideglass increased Athletics from +2 to +4. The server rolled 4dF+4 for a total of 6. After unequipping, Nera used one of three potions to restore Fate points from 1 to 3 and transferred one to Reef Warden. Reloading preserved one potion per character. |
| .19 | The released lantern milestone downloaded as a text card with session and event attribution. With no configured PNG provider, the UI explained why illustration was unavailable and kept the text download usable. Live image generation remains unverified. |
| .20 | The journal, book and JSON downloads contained the approved lantern milestone and excluded the private marker. The same excerpt produced a 417,838-byte RIFF audio download. |
| .21 | The NPC received only its own brief and direction. RVN proposed “The harbor opens at dawn.” Generation and queueing left snapshot 17 at cursor 23. The GM explicitly applied the proposal. |
| .22 | Campaign generation preferences persisted through reload. A zero budget blocked an NPC draft before another completion request. Restoring the budget allowed play to continue. The estimates are local planning values. |

## Findings and repeat checks

- TASK-16928.69 and .70 cover the event-loop stall during transcription and the live environment's missing audio provider configuration. A repeat with the repository provider configuration produced 29 successful browser responses during the voice and audio export checks, including concurrent session reads.
- TASK-16928.71 covers a stale event sequence when adding a contact and immediately saving its profile. The repeated pair returned 200 twice, including the session refresh between saves.
- TASK-16928.72 covers the provider rejecting a tool choice without tools. The same isolated request returned 400 with the redundant selection and 200 without it. No automatic tools or saved chat history were added.
- TASK-16928.73 distinguishes the budget notice from a provider failure. Restoring the campaign budget clears the notice and leaves the draft available for retry.

## Saved state and privacy

An independent repository read confirmed a resume-eligible chat with two messages, two NPC profiles and a saved version of 18 at event 24 after approval. The player projection excluded the private marker, private NPC profiles and the approved decision. Withdrawing the milestone at event 25 removed the card download. These were separate, repeated checks against one saved campaign. Developer automation was adjusted where a panel closed after saving, including checking the stored decision after the pending panel disappeared.

The RPG backend suite passed 410 tests with PostgreSQL available. The RPG UI suite passed 355 tests before the final NPC changes. Targeted NPC tests covered the amended request and both error paths. The scoped TypeScript check and ESLint passed. Bandit reported two pre-existing test fixture findings, B106 and B108, on unchanged lines.

The design and ADR assessment are in [Voice and campaign tools](../../../Design/RPG_Voice_and_Campaign_Tools.md).
