# RPG workspace play modes

The existing WebUI route `/rpg` should let someone start playing, run a game, or participate from a different account. The design follows the three-view interactive prototype while preserving the existing campaign and session model. Use shared WebUI controls, theme tokens and stacked columns at small widths. Keep the campaign and session choices within reach while playing.

## Play Solo · TASK-16520.1

Open here by default. The owner can create, resume or continue a campaign, link a saved resumable character chat, and play with AI GM enabled initially. Keep the existing check confirmation, proposal review and roleplay recovery flow. A player can still play manually with notes, character sheets, rules, dice and the tabletop. Switching views never changes grants on an existing session.

Character completions use the 120-second generation default. A configured chat timeout or per-request override takes precedence. Ordinary browser requests keep their 10-second default.

Reopening a session loads up to 50 recent messages from the linked character chat. **Open chat** gives access to the full conversation. The inline view shows player actions, recorded checks, GM narration and matching rules. Reading it never rolls dice, submits model requests or queues proposals. Only saved messages survive a reload. Use **Retry** if history fails to load.

## Host a Game · TASK-16520.2

Use the same owner session. Put the shared conversation in the center. Public messages are explicit table.message events with the displayed cursor. Give the DM separate access to party grants, private scene and journal entries, character and encounter tools and the editable map. Never post a scene, private note or AI response automatically. The DM chooses the exact narration to publish. Only active sessions accept writes.

## Join a Game · TASK-16520.3

Mount only the shared workspace. Ask for the GM and session IDs from Manage party. The signed-in account needs a grant. Render the party projection, turn, public transcript, visible map and permitted actions. A spectator has no composer. Discard shared content on lost access and remount on account changes. No prototype seat links, sample messages or local host. Do not guess missing server data such as HP, whispers or linked chat history on another account.

## ADR check

ADR required: no. This UI composes the existing [session continuation](../ADR/345-rpg-session-continuation.md), [roleplay link](../ADR/346-rpg-roleplay-link.md) and [party projection](../ADR/347-rpg-explicit-party-projection.md) proposals. It introduces no new persistence, API, identity or provider conventions.

## Playing a session

1. Open **RPG** in the WebUI. Create a campaign and choose its rules system, then create a session. Use **Continue in new session** to carry the current game state forward. Link chats and grant party access again for the new session.
2. For **Play Solo**, select **Link chat** and pick a resumable saved character conversation. Enter a player action. The AI GM can request a check or suggest events. Confirm rolls and review queued changes before applying them. The saved conversation is available under **Open chat**. Manual play works without a chat.
3. For **Host a Game**, create characters in **Game state**. In **Manage party**, enter the invited account's user ID. Choose **Player** and assign characters, or choose **Spectator** for read-only access. Save the grant and give that person the displayed join code. Write your narration in **Public message**. **Insert scene title** fills an empty draft for review. Only **Send message** posts it. Private DM notes are still part of the owner's game state and can inform a linked AI GM.
4. Each participant signs into the same server with their own account. Under **Join a Game**, enter the join code and choose **Join**. Select an assigned character to post an action. Everyone at the table sees public actions. The map shows visible tokens, and movement follows turn permissions.
5. **Leave** closes a shared view. To remove access, the host uses **Revoke** in **Manage party**. Save unfinished work before leaving a view. Opening Solo does not remove a grant.
