# Player persona pins for tracked character chats

TASK-16180.3 gives the player a visible, reusable identity separate from the selected AI. The role-play drawer edits a player profile with a name, optional portrait and plain description, or imports SillyTavern persona JSON. Account and character preferences belong to the verified account on this device. A chat keeps its accepted name and description in its existing server behavior snapshot. The profile ID can resolve a local portrait. Only the name and description enter the prompt.

An explicit chat choice wins over a character preference and then the account default. Resolve defaults on starting a new tracked chat. A reviewed transcript retains its player. A saved chat uses its frozen settings until an explicit replacement or reset. A reset takes the current default as a new snapshot. A deleted local profile leaves existing chat snapshots usable. Existing names, stored message text and historical speaker labels must survive later changes. No default affects unrelated plain chats, AI personas or workspaces.

Dispatch and reopen use the verified owner. Review cancellation leaves the original binding intact. Save failures preserve the draft and show recovery. Use the server settings write path for existing chats, with acknowledgement and stale-target handling. Verify forks and literal placeholder-looking input. The role-play setup drawer and greeting preview are the integration points for the ongoing menu work.

ADR required: no. [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) governs native history and retained snapshots. The optional character startup input reuses these boundaries and the existing public settings shape. The API artifacts follow ADR-069.
