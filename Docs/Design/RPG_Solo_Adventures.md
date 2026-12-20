# Solo adventures in the RPG workspace

TASK-16928 · Owner-only additions to the RPG branch at 8dd4b447000.

## Design and verification plan

Each stage starts with a failing test. Follow the numbered sequence within stages.

1. Launch (.1–.2). Quick Play and manual creation coexist. Freeze setup inputs per attempt, use separate stable write keys, batch the starting events, and create a distinct resumable character conversation if selected. Verify recovery, account isolation, system-appropriate sheets, and four original starters.
2. Decisions and dashboard (.3–.4). Parse bounded, optional suggestions and copy into the editor. Keep check, approval and retry gates authoritative. Project the current snapshot beside play. Test legacy replies, stale state, mobile wrapping and separation of the host and participant views.
3. Campaign memory (.5–.6). Record reviewed entries with source session and event, search them alongside current world entities, and derive a return briefing from accepted data. Verify continuation and context limits. Never promote pending proposals implicitly.
4. Model-free play (.7). Resolve oracle questions, scene checks and tables as server dice commands. Store inputs and interpretation with the roll. Exercise boundary values, replay, persistence and owner isolation.

## ADR assessment

Follow [ADR 345](../ADR/345-rpg-session-continuation.md) for durable world state, [ADR 346](../ADR/346-rpg-roleplay-link.md) for opt-in roleplay and [ADR 347](../ADR/347-rpg-explicit-party-projection.md) for participant visibility. The journal is an owner-authored world record. Ordinary notes and rolls remain session-local. Use the existing event log, server dice, command replay and snapshot contracts. No new storage layer, permission model or durable architectural rule is proposed.

Items .8–.24 remain independent backlog work. This branch does not update the queued parent.
