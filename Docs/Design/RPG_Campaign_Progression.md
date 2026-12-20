# Character and world progression

TASK-16928.8–.11 build on the solo adventure workspace. The existing editor, starter campaigns, shared table and linked GM remain usable.

## Character workshop

Offer a guided path alongside the existing manual sheet editor. Choose an origin and a specialty, inspect generated attributes and starting gear, and review before recording the actor and inventory in a single batch. Use a standard score array for 5e, direct modifiers for PF2e and named skills for Fate. Generated values are editable starter suggestions. The game still uses its configured adapter to resolve checks. Advancement increments level or milestone on a selected sheet, preserves damage and other pools, and previews the proposed change. Capture a version when editing starts and require reopening stale edits. The custom rules editor stays authoritative for homebrew.

## People and affiliations

Turn known NPC names in narration into links to a contact profile. Use the NPC and faction records in the current snapshot. Display only discovered relationships with known endpoints and provide person and faction filters. Create contacts, factions and ties from the owner workspace. Shared table responses continue to use an explicit projection. Neither hidden ties nor private motivations belong in generated player narration.

## Quests and reputation

Let the owner define ordered objectives, dependencies and a faction reward for an existing or new quest. Apply a step and any earned reputation atomically in the event reducer. Keep a durable record of completion across continuations. Avoid granting a reward twice even if a client sends a new key. Explain blocked steps, remaining work and standings in the workspace.

## World time

Use campaign time measured in whole days. Configure a calendar, schedule events and set quest deadlines. Show elapsed days and known consequences before committing travel, rest or a decision. Resolve each due item exactly once in the same reducer transition. Keep undiscovered events out of the player view, generated context and preview. Time advances on explicit actions only. No background job or wall clock is involved.

## ADR assessment

No new ADR is required. [ADR 345](../ADR/345-rpg-session-continuation.md) governs durable snapshots, [ADR 346](../ADR/346-rpg-roleplay-link.md) governs opt-in linked sessions and [ADR 347](../ADR/347-rpg-explicit-party-projection.md) governs shared visibility. The features extend the existing versioned, idempotent event log with additive data and commands. They introduce no new database schema, services or permission model.
