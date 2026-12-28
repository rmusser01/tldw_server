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

## Play and record decisions

Choose Solo and New campaign, then pick a starter, name the hero and select a rules system. An optional character uses the server's configured model or the supplied provider and model. Setup creates a private chat without sending a completion. Retry setup in the same tab after a network error. Each completed stage is retained while the form is mounted. Leaving during setup can leave an incomplete campaign in the normal campaign list.

Opening moves fill the note editor or the linked GM action editor. A GM outcome can include up to four optional text choices of at most 240 characters. No action is submitted until the player confirms. The dashboard displays the current snapshot alongside the turn.

Save an entry in Campaign journal to make an owner's interpretation durable. The events endpoint accepts `journal.upserted` with a stable `entry_id`, `kind`, `text` and boolean `resolved`. The server stamps the originating session and sequence. Source links read the original event, including after continuation. A resolution updates the entry in the current timeline. The event log retains prior versions. The linked GM can see these records within the context budget. Invited accounts cannot. Ordinary session notes stay local.

## Resume a session

Resume adventure reads the party, objectives, outstanding promises and threats, most recent recap and up to three committed developments from the journal's current 20-event page. No completion is requested. A continuation starts at event zero with its own copy of durable world records. Use Continue playing to return to the linked chat or manual log, and Review journal to see the source of an entry.

## Resolve uncertainty without a model

Open Oracle from the dashboard. The question and scene modes use chaos levels 1–9. Table mode offers two editable tables. Each nonblank line is an equally likely outcome. The last five answers appear with their dice. The complete record stays in the session log.

The existing rolls endpoint accepts an optional `oracle` object. All commands still require the current event sequence and an idempotency key. Reuse that key with identical input to recover an uncertain save. The same transaction records the die, parameters and interpretation. A new session starts with no rolls.

| Kind | Expression | Fields and interpretation |
| --- | --- | --- |
| question | `1d100` | A prompt of 1–500 characters, chance from 5 to 95 and chaos. Adjust chance by five points per level away from 5, clamped to 5–95. At or below the result means yes. The lowest fifth of yes and highest fifth of no are exceptional, rounded down. Doubles through 11 times chaos add a twist. |
| scene | `1d10` | At or below chaos, odd alters the scene and even interrupts it. Higher results leave it as expected. |
| table | `1dN` | Supply 2–100 entries, each 1–120 characters. N is the number of entries. Select the one-based die index. |

```json
{
  "expected_last_event_sequence": 6,
  "expression": "1d100",
  "oracle": {"kind": "question", "prompt": "Is the landing clear?", "chance": 70, "chaos": 4}
}
```

An answer is a prompt for play. It never updates a quest, a sheet or a journal fact by itself.
