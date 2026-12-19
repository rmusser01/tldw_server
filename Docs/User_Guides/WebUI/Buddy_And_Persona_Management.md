# Avatar Settings

An avatar is a visible companion for an existing conversation or workspace. Its artwork is independent of a Persona: you can use an avatar with no Persona, and choosing artwork does not change a conversation's identity or behavior. Deleting the source Persona does not delete artwork already copied into an independent avatar.

## Choose An Avatar And Target

1. Open **Avatar** from the chat composer, a workspace header, or an active workspace's list entry. **Avatar settings** opens with the current conversation or workspace selected when available.
2. Choose from **Your avatars**, or expand **Choose a ready-made avatar** to preview artwork before selecting it. No Persona setup is required for ready-made artwork.
3. Choose **One conversation** or **Workspace**. For a conversation, choose its location and named conversation. Workspace mode lets you select an individual conversation when you reply.
4. Select **Apply** to save, or **Cancel** to discard unapplied selections. Apply becomes available after the choices and target have loaded.

If Apply reports an error, read the message before retrying: a new avatar or workspace default may already have been saved even if attachment failed. Cancel closes the editor; it does not undo saves already confirmed by the server.

The composer entry shows the conversation's current Persona and offers **Edit conversation Persona & behavior**. Finish or cancel staged avatar changes before opening those settings. Artwork selection itself keeps the existing conversation identity.

For a workspace, **Default Persona for new conversations** applies only when a new conversation has no explicit assistant choice. Explicit **None** and other explicit choices win. Existing conversations keep their identity. Changing the default here uses read-only Persona memory; advanced memory choices remain in workspace settings.

## Read And Reply Without Leaving Your Page

One active avatar stays in the application shell while you move between pages. Its label identifies the attached conversation or workspace; navigation does not silently switch its target. The saved attachment is restored from the server when you return. Unsaved reply drafts and speech controls belong to the current application session.

Select the avatar to open its interaction panel. Read the conversation history and check **Reply to [conversation name]** before pressing **Send**. In workspace mode, choose a conversation first, or select a named **New response** entry. **Mark read** acknowledges that exact result; it cannot clear a newer response. Conversations with the same title show their creation time first; a short identifier distinguishes missing or matching timestamps. The same label appears in the picker, results, reply context, and speech introductions. Saved titles stay unchanged.

Replies use the conversation's configured provider and model, shown above Send after the target is checked. An explicit model selection in an ordinary workspace Chat is saved for later avatar replies. If either setting is missing, **Reply model settings** opens with the required fields and Send stays unavailable until both are supplied. Your draft stays in place. You can also set optional overrides for one avatar reply; those overrides do not replace the conversation's saved defaults. Queued and Working describe accepted avatar replies. Approvals remain in the originating workflow's existing controls.

## Stop And Detach Mean Different Things

**Stop** beside a queued or working reply asks the server to stop that turn. A reply already saved remains in the conversation. Closing the panel, changing pages, or choosing **Detach avatar** removes no accepted work: the server continues to own it. To stop before detaching, use Stop first.

This continuity depends on the running server process. A server restart does not replay unfinished replies. If a turn reports failure or interruption, inspect its conversation before intentionally retrying; an earlier message or effect may already have been saved.

If a target is deleted or becomes unavailable, the attachment needs attention. Open management and select an available target; a stale saved selection does not grant access to another user's conversations.

## Motion And Position

Open **Avatar options** and choose **Expressions → Static** or **Dynamic**. Your system's reduced-motion preference keeps expressions static even when Dynamic is selected.

Drag the movement handle below the avatar with your pointer, or focus it and use the arrow keys. Hold **Shift** for larger keyboard steps. **Home**, or **Reset position** in Avatar options, returns it to the upper-right starting position below the navigation, clear of the bottom composer. Previously saved placements are preserved. The position stays within the application viewport.

### Character expressions

In WebUI and extension Options, attach an avatar to a specific character conversation to see it react to that character’s replies. The portrait can change while the reply streams. After a successful save, the avatar can show the last matching expression for up to two seconds. It skips the reaction if it stays busy for a second, if you stop the reply, or if you reopen a saved turn.

For example, a character’s standalone `Emote: sad smile` line requests `sad-smile`. The avatar needs that exact custom state in its sprite pack. An asset named `sad_smile` won’t match. Static mode and reduced motion require a still PNG. Animated PNGs are skipped. Speaking, thinking and other built-in states stay under app control. Workspace attachments and Persona Live keep their usual behavior.

## Take a guided tour

On a page with a tour, press **?**, choose **Tutorials**, and select **Start**
or **Replay**. **Guide tours with an avatar** is on by default. Clear the
checkbox to use standard tours. Your choice stays in this browser.

Try **Getting Started** on Home. Your active avatar points to each highlighted
control. Transparent-video avatars use their reviewed raster artwork during
the tour. If no artwork is available, Pixel Migu steps in without creating an
attachment. On narrow screens, when space is tight, or with
reduced motion enabled, look for the portrait in the tour bubble.

Use **Back**, **Next**, **Skip tour** or **Finish** as usual. The avatar
greets you, explains the steps and celebrates the last one, then returns
to its saved position. For a small reaction outside tours, move your mouse
back and forth over an idle avatar with **Dynamic** expressions enabled.
The hearts are local and respect reduced motion.

Choose **Narrate tour** inside a guided step to hear that step and the
ones you visit next. This sends the written instructions to your configured
speech service. A step stays silent while other browser speech is playing.
**Stop narration** keeps the tour open. Skipping, finishing or hiding the tab
also stops narration. Each tour starts silent.

## Ask the guide to point something out

Choose a model in Chat. On Home, open **? → Tutorials** or choose
**Help with this page** from the avatar controls. With **Guide tours with
an avatar** enabled, select **Ask about this page**, enter “Where can I
find my knowledge library?” and choose **Ask guide**.

The guide sends your question and the written help for available tutorial
controls to the displayed model. It doesn't include your drafts or attached
conversation. The answer can point to one control or appear as text in Help.
You decide what to click. Answers aren't narrated and don't count toward
tour completion. On pages without tours, the question form is unavailable.

For a local setup, select the model your llama.cpp server is serving in
Chat. For narration, choose the tldw speech provider, model `kokoro` and
voice `af_heart` with the backend on automatic. This uses the server's
installed Kokoro voices. If a small model points to the wrong control,
try a more capable model or follow the written tour.

## Optional Speech And Dictation

**Read new responses aloud** is off until you enable it. Newly detected responses join a single speech queue and are introduced by their conversation name. Use **Pause speech**, **Resume speech**, or **Skip** to control playback. Enabling speech does not replay the initial history or mark results read. Playback uses the application's configured speech service.

**Dictate a reply** is available only for an avatar attached to one conversation. Start dictation explicitly, select **Finish dictation**, review or edit the transcript, then press **Send** yourself. Dictation does not send automatically. Starting capture pauses speech playback; changing the selected target or closing the panel stops capture. Workspace mode has no microphone input.

## Persona Live Is A Separate Workflow

The full Persona Live session remains available in Persona Garden for its existing conversation and voice controls. It retains its connection-owned behavior: a Persona Live disconnect can cancel its active work. The navigation continuity described above applies to accepted avatar replies, not to legacy Persona Live sessions.

## Related Guides

- [Persona user guide](../Server/Personas_User_Guide.md)
- [Chat, characters, and assistants](Chat_Characters_Assistants.md)
- [Speech setup](../WebUI_Extension/Getting-Started-STT_and_TTS.md)
- [Independent avatar API (Buddies)](https://github.com/rmusser01/tldw_server/blob/dev/Docs/API/Buddies.md)
- [Accepted avatar turns: operation, failures, and restart](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Operations/Buddy_Turns.md)


## Downloaded avatar packs and credits

1. Open **Avatar settings** in WebUI or the extension. Under **Import an avatar
   pack**, choose the downloaded `.tldw-persona-vpack` file.
2. Review the pack name, contents and any artwork credits.
3. Select a conversation or workspace and choose **Apply**. The artwork is
   saved to **Your avatars** and attached to your selection. If the attachment
   fails after saving, refresh and apply the saved avatar.

This import works on SQLite and PostgreSQL and does not require a Persona.
To import artwork into a Persona's own visual pack, use the Persona visual-pack
editor or its preview and commit API. That import job still requires SQLite.

Credited packs keep their embedded creator, license, source URL and notices
through new imports, independent copies and native exports. Older imports may
have lost those fields; recover them by re-importing the original download and
making a new avatar copy. Keep the accompanying license files when the original
archive did not embed notices.
