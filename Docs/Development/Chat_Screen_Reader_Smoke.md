# Chat screen reader smoke test

Use this check for [#3132](https://github.com/rmusser01/tldw_server/issues/3132) and [AX-11 and AX-14](../Design/2026-10-02-notes-chat-ux-review.md). Run it separately on WebUI `/chat`, in full-page extension Chat and in the extension side panel. Record one result per client and screen reader combination.

Use a test account and a streaming model. Start a screen reader such as VoiceOver or NVDA and listen with speech enabled. Use the reader's heading navigation for the outline check. For application shortcuts, pass keys through to the browser if the reader intercepts them. On macOS, use Option for Alt.

## Listening and keyboard checks

1. **Streaming.** Start a fresh chat. Ask for a short reply with a Markdown heading and subheading. Leave focus in the composer. Listen for the settled reply once and one “Response complete” cue. Flag repeated fragments, toolbar labels, rereading history or focus moving into the reply.
2. **Reading order.** Tab to **Skip to messages** and press Enter. Expect focus on **Chat messages**. Press Alt+Down to reach the first message and again to reach the reply. Listen for the role and position in the full chat, plus the model when recorded. A character name alone should never be presented as the model. Alt+Up returns to the previous message.
3. **Outline.** Navigate the mounted messages by heading. Expect a level-two speaker heading per turn with a time when available. The reply's Markdown headings start at level three or deeper, below the speaker heading.
4. **Long history.** Open a test chat with more than 100 messages. From **Chat messages**, Alt+Up enters at the last message. Re-enter the log and use Alt+Down to reach the first. Scroll to the end without clicking another control, then press Alt+Down. The second message should come into view with focus and its original position. Flag any replay of old replies as new completions.
5. **Draft and interruption.** Type a draft and press Alt+Up in the composer. Check that focus and text stay there. Send a request for a long answer and stop it mid-stream. Listen for any false completion cue. Send a short follow-up and verify the completion cue returns once. Regenerate that reply and stop before the first token arrives. When the previous answer returns, listen for any false completion cue. Regenerate again and let it finish. Expect one completion cue.
6. **Reading during generation.** In the long chat, send a follow-up. While the answer streams, use **Skip to messages** and Alt+Down to read the first turn. Listen for one completion cue when the answer settles. Check that focus and the viewport stay at the first turn. Re-enter the log and use Alt+Up to reach the reply. Listen for a repeated completion cue and flag it if heard.

7. **Chat summary.** In clients that offer **Summarize**, apply a summary of earlier messages. Listen for “Summary applied to this chat” once. Switch away and reopen the chat. Loading the saved summary should stay silent. Tab to **Clear summary** and press Enter. Check that focus returns to **Chat messages** and listen for “Chat summary cleared” once when the summary disappears. Repeat both actions with a simulated settings write failure. Listen for a single warning that identifies which change could not be saved and suggests how to recover. Switch chats before a delayed failure and check that no warning follows you into the next chat.

8. **Rename a saved chat.** Open the title editor, change the title and press Escape. Check that the original title remains and no success cue plays. Repeat with Enter and listen for “Chat title updated” once after the save completes. In the side panel, also try **Rename** from the tab menu. If the server accepts a rename but the device copy fails, listen for the device warning alone. Check that switching chats during a pending rename keeps the next chat silent about the previous title.

9. **Markdown footnotes.** Open two replies that each use the same footnote number with different sources. Follow the reference in the second reply with Enter. Listen for the source from that reply. Follow its return link and check that focus moves back to the exact reference, even when the same source is cited twice. The tab and chat address should stay unchanged.

## Research Workspace Chat

Repeat checks 1–6 in the **Chat** pane. Expect level-three speaker headings under the pane’s level-two heading, with Markdown headings starting at level four. In an empty chat, check that **Skip to messages** appears only after the first message arrives. If a recovery prompt appears above the messages, verify that its actions remain reachable without being announced as new replies.

In a chat with more than 100 messages, use workspace search to open a result outside the visible range. Check that the matching message comes into view and the highlight fades. Return to **Skip to messages** and repeat the long-history keyboard check.

## Release evidence

Record the build, client, OS, browser and screen reader versions, locale, input mode and any shortcut pass-through used. For each step record **pass**, **fail** or **untested**, the words heard, where focus landed and any defect link. Use synthetic text and omit private chat content.

The [WebUI keyboard smoke test](../../apps/tldw-frontend/e2e/smoke/chat-message-views.spec.ts), [packaged extension smoke test](../../apps/extension/tests/e2e/sidepanel-chat-reading.spec.ts) and [side panel component tests](../../apps/packages/ui/src/components/Sidepanel/Chat/__tests__/body.message-memo.test.tsx) check browser or DOM behavior. Leave listening checks marked **untested** until someone hears the output.

The extension test opens the packaged full-page and side panel views in Chromium tabs against a local fixture. It checks keyboard navigation across 120 saved turns in both themes, then exercises interruption and a streamed Markdown follow-up in each view.

```sh
cd apps/extension
bun run build:chrome:prod
TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0
```
