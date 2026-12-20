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

## Using the features

1. In **Game state → Character sheets**, choose **Guided creation**. Pick Courier, Warden or Scholar for a starting ability and editable item. Scout, Guardian and Envoy prioritize different attributes. Review the suggestions before creating the character. Expand a saved sheet to advance a level or milestone. You can change the resource gain and add a named ability. Current and maximum values increase together to preserve the amount spent.
2. In **Objectives → Manage factions**, create a group. In **People → Manage contacts**, add or select someone and set their allegiance. A relationship points from one person to another, so *Jun → Owes → Sella* means Jun owes Sella. Click a linked name in a scene or GM reply to focus its profile. Ambiguous names remain plain text.
3. In **Objectives → Plan a quest**, choose an existing active quest or enter a title. Enter up to 20 steps. A prerequisite can only reference a previously planned quest. This prevents dependency cycles. A reputation change from −100 through +100, excluding zero, can be attached to the final step. Faction adjustments outside a quest require a reason.
4. In **Calendar**, review the destination date and any known events before advancing. The built-in calendar has four months of 30 days. You can configure 1–24 distinct names and a common month length of 1–100 days. Day one is the first day of year one. Scheduling uses absolute day numbers. Reaching a deadline fails a still-active quest. Finish its objectives before advancing if you want its reward.

## Event contract

The owner submits batches through `POST /api/v1/rpg/sessions/{id}/events` with the displayed `expected_last_event_sequence` and an `Idempotency-Key`. Retry an uncertain write with the same key and body. Reopening a stale preview uses the latest snapshot. A continuation inherits plans, standings and the calendar independently of the original session.

| Event | Required payload and behavior |
| --- | --- |
| `actor.upserted` and `inventory.item.upserted` | Guided creation commits both in one batch using the same actor ID. Advancement updates the sheet without replacing actor metadata. |
| `npc.upserted` | Keep the contact ID when changing `faction_id` or updating `ties`. Each tie has a target ID, a kind of Ally, Rival or Owes, and a boolean `known`. The linked GM only receives disclosed contacts and explicitly known edges. |
| `quest.planned` | Send `quest_id`, `title` and `steps`. Optionally add `requires`, or a `faction_id` and `reward` together. Each quest can be planned once. |
| `quest.step.completed` | Send `quest_id` and the zero-based next `step`. The reducer checks prerequisites and grants any final reward atomically. |
| `faction.reputation.changed` | Send `faction_id`, `delta` and `reason`. |
| `calendar.configured` | Use `calendar_id` of `world`, `months` and `month_length`. |
| `calendar.scheduled` | Send `schedule_id`, future `day` and `title`. Add an active `quest_id` for a deadline. API clients may set `known` to false for a private reminder. Private entries cannot trigger public quest failures. |
| `calendar.advanced` | Send `advance_id`, `from_day`, `days` (1–10,000) and `reason` (Travel, Rest or Decision). A single advance may cross multiple events. |

The owner's source records remain available in the private session. Shared participants receive the existing explicit table projection. The generation context includes up to three recent known calendar events and five upcoming ones.
