# Move a SillyTavern scene into the WebUI

Start with one scene you know well. Keep your original SillyTavern exports. You can check the character, lore and last reply independently before moving the rest of your library.

| What you want to bring | What to export | Where to go |
| --- | --- | --- |
| A character and greetings | V2 or V3 character card, PNG or JSON | **Characters**, or the empty character picker in **Chat** |
| Lore that should activate during a scene | World Info JSON or card JSON with an embedded book | **World Books → Tools → Import JSON** |
| Player names and descriptions | SillyTavern persona backup JSON | **Character & scene → You play → Manage player** |
| An existing one-to-one conversation | The chat’s JSONL export | **Characters → Bring a SillyTavern chat** |

## Bring the character

In an empty chat, open **Explore chat modes → Character chat / role-play**. If you have no cards yet, use **Import character card**. With an existing library, use the import action in **Characters**. You can also prepare cards before a chat model is available.

1. Choose the original card. For JSON, expand **Greetings and prompt fields** to check the opening, alternate greetings and instructions. The preview identifies embedded World Info. For PNG, the server reads the metadata when you save. Export the saved card as V3 JSON if you want to inspect it or import its embedded book.
2. Select **Save card to library** in the empty picker. Focus returns to the saved character. Choose that character when you want to use it. Saving the card leaves your draft in place and sends no message.
3. In **Character & scene**, **AI plays** identifies the character or AI persona. **Scene role** describes your part in a scene draft for compatible prompt overlays.

## Choose who you play

Select a tracked character in a personal chat. If you selected the character inside the setup drawer, apply it first. Open **Character & scene → You play → Manage player**. This works before the first send and in a saved character chat.

1. Select **New player**, or choose a SillyTavern persona backup under **Import SillyTavern personas**. Review the names and descriptions before importing. A single JSON profile with `name` and `description` also works. Backups are limited to 2 MiB. Add separate avatar files with **Edit**. Portraits can be PNG, JPEG or WebP up to 512 KiB and 4096 pixels per side.
2. Choose a profile. **Pin to this chat** changes the next turn. **Use for new chats with …** sets a character default. **Use as my default** applies to your other characters. A chat choice takes priority over the character default, which takes priority over your account default. Player changes save separately from the scene’s **Apply** button.
3. Check **You play** and the greeting preview. A draft choice lasts in this tab until the first send or opening saves it. The server saves the player’s name, description and profile ID with the chat. The model receives the name and description. Reusable profiles, portraits and defaults stay on this device for the signed-in account.
4. Reopening a chat or forking a story keeps the saved player. Imported chats keep the reviewed transcript name for `{{user}}`. To switch, pin a different profile or select **Use current default**. With no default this restores **User**. Earlier turns keep their names. Editing or removing a profile in the library leaves saved chats alone.

Player pinning is available for personal tracked character chats. Plain, temporary and workspace chats do not use these defaults. A Sync v2 profile that cannot store the player will refuse creation. Clear the character and account defaults, then start a fresh chat without a pin.

## Activate the lore you want

An embedded book stays on the imported card and remains inactive. In **World Books**, open **Tools → Import JSON**. Choose the standalone book or the card JSON, read the conversion changes and confirm them before saving. Attach the resulting book to the character when you are ready to use it.

Use **Test Keywords** to check a phrase that should trigger a rule and a similar phrase that should leave it inactive. Suppose a rule requires both *lighthouse* and *storm*. The preview identifies the secondary condition and leaves that rule inactive when the native matcher cannot reproduce it. Do not enable it until its new behavior fits the story. The preview also identifies rules it will skip and changes to placement, priority or matching. Keep the source file if you need the original rule later.

## Resume a conversation

1. Configure a chat model and import or create the character first. In **Characters**, choose **Bring a SillyTavern chat**. **Bring a saved chat** in **Character & scene** also opens this importer.
2. Choose **Character for this copy**, **Model for future replies** and the JSONL file. Give the copy a recognizable name. The original speaker can have a different name from the card you select. Check that the mapping is intentional.
3. Check the player name and **Resume after**. Expand **Read transcript** to inspect turns and alternate assistant replies. The visible reply, including edits, is the one used for continuation. The importer lists changes to dates, skipped records and metadata before saving.
4. Confirm the review, select **Import a new copy**, then **Open imported chat**. Check the last visible turn before sending your next message. If the import is unconfirmed, keep the dialog open and retry with the same settings to reuse the same copy. If you closed it, check chat history before importing again. To remove a copy, choose **Move to trash** in chat history. The original SillyTavern file stays intact.

## What transfers differently

* Assistant swipe texts become alternate branches. The copy uses the visible turn’s date for those alternatives. It omits individual generation records and player swipe variants. Missing, future, ambiguous or out-of-order dates are flagged and reconciled to preserve the order of the story.
* Only one identifiable player and one identifiable character are supported. Group chats and ambiguous speaker changes are refused. Narrator and hidden system records are skipped with a warning. External attachments, author’s notes and third-party extension state do not become active scene content. A native saved chat may refuse a card with unsupported extensions. Keep your full export and prepare a separate card with supported fields if you want to continue that scene.
* **SillyTavern-style message formatting** changes how messages are displayed. **SillyTavern-style character sections** changes how card fields are assembled for the model. Post-history instructions in this preset go into the opening system text. Choose the settings separately and check a short exchange before migrating a long-running story.

See the [character roleplay quickstart](Character_Roleplay_Quickstart.md) for writing a fresh scene.
