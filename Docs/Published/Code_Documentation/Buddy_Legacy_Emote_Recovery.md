# Recover a native chat with stale Buddy emotes

An older server could save a shortened assistant reply while leaving an emote beyond the end of its text. A strict fork that includes that reply can fail at capture with HTTP 409 and `detail.code` set to `unsupported_native_fork_metadata`. Other metadata errors share this code. **A 409 alone does not identify a stale cue.**

The server fix in [PR #5066](https://github.com/rmusser01/tldw_server/pull/5066) trims cues when an edit shortens a previously valid reply. Upgrading keeps existing history intact. It cannot establish whether an out-of-range cue was valid before an earlier edit.

## Keep the source unchanged

In WebUI or extension Options, select the last valid message **before** the affected reply and fork from that message. Exclude the following response if offered. Check that the new conversation ends at the selected turn. This leaves the affected reply and later turns in the original chat.

Use this option when the original text is unknown, editing is unavailable, or the original must stay unchanged. If no earlier selection can be forked, keep the original and start a new conversation.

## Recover the reply in place

Use this route only as the owner of an editable, settled, text-only native assistant reply on an updated server. You need a trusted copy of the original visible text and confidence that shortening alone stranded the cues. Sync v2 M1 does not support message edits.

**Both saves change the source.** The original text can become visible again and will remain saved if the second edit fails. Keep a private copy of the intended short text first. If restoring the original would disclose removed information, use the earlier-turn fork instead.

1. In the same account, server and workspace, open **Edit** on the affected assistant reply. Restore the original visible text exactly, without emote directives or padding. Choose **Save**.
2. Wait for confirmation and reopen the reply. Verify the restored text before continuing. This save leaves the existing cues in place. They must now fit the text.
3. Edit the same reply again. Save the intended short text and verify it after reload. The server keeps cues at or before the new UTF-16 length and sets the mood to the last surviving state. If none fit, it removes both emote fields.
4. Start a fresh strict fork through the corrected reply. Check the saved text and surviving mood in the copy.

If a save is ambiguous, another edit intervenes, or capture still fails, stop and reload the source before deciding what to do. Avoid blind retries. Saving the same short text or shortening it further cannot repair an already invalid track.

## Verify through the owner API

Keep the same authentication and scope on every request. For workspace chats include `scope_type=workspace` and the same `workspace_id`.

- Read `GET /api/v1/messages/{id}?include_metadata=true`. Check the conversation, sender, content, version and `metadata_extra`. For this recovery, `emote_events` must have one to five well-formed cues in nondecreasing offset order and `mood_label` must match the final state. All offsets must fit the known original. Each `at_char` counts UTF-16 code units, so `😀` has length two.
- For each save use `PUT /api/v1/messages/{id}?expected_version={version}` with only the `content` field. Read back the message after each save. Verify the version advanced by one and the text and metadata match the expected result before using that version for another edit.
- Use a fresh `POST /api/v1/chat/native-forks/capture` with strict fidelity and an `after_message` cursor on the chosen turn. Capture is read-only. Use the normal fork flow to create a copy.

Do not rewrite the database, run a blanket backfill or weaken capture validation. A stale offset cannot prove the prior text, sender or integrity of other metadata. Mismatched moods, invalid states, unordered cues and unexpected event fields require separate investigation.

[The regression test](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/Chat/unit/test_native_forks_h2_api.py) exercises both recovery paths with versioned store edits and strict API capture and commit. See [ADR-049](../ADR/049-chat-history-selection-ownership.md) and [ADR-050](../ADR/050-native-chat-fork-storage-lifecycle.md) for ownership and fork guarantees.

## Browser regression

[The Playwright test](https://github.com/rmusser01/tldw_server/blob/dev/apps/extension/tests/e2e/buddy-emotes.spec.ts) exercises WebUI and Chrome extension Options against [a loopback fixture](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/Chat/buddy_emote_browser.py). The fixture uses temporary SQLite, one synthetic owner, stub artwork and a deterministic provider. It runs the server's saved Roleplay completion, message edit, history selection and native fork handlers. The separate legacy test above covers previously damaged rows.

Use an environment with the backend test dependencies, the app dependencies and Playwright Chromium installed. From the repository root, start the fixture with the Python environment active. Leave the native temporary directory setting intact.

```sh
TESTING=true AUTH_MODE=single_user SINGLE_USER_API_KEY=h1-fixture-key-test \
  python -m tldw_Server_API.tests.Chat.buddy_emote_browser
```

In a second terminal, serve WebUI against the loopback port.

```sh
cd apps/tldw-frontend
NEXT_PUBLIC_API_URL=http://127.0.0.1:18450 ./node_modules/.bin/next dev --webpack -p 18449 -H 127.0.0.1
```

Once both servers are ready, build the extension and run the browser matrix in a third terminal. The tests share one attachment, so use one worker. The extension case grants the loopback origin to a temporary copy of the build.

```sh
cd apps/extension
bun run build:chrome
CI=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 TLDW_EMOTE_FIXTURE=1 \
  TLDW_BUDDY_WEB_URL=http://127.0.0.1:18449 \
  ./node_modules/.bin/playwright test tests/e2e/buddy-emotes.spec.ts --workers=1
```

Require five passes per surface. The saved Roleplay control covers edit and strict fork. Other scenarios cover the shell link, explicit native streaming with mixed directives, missing and duplicate calls, unlink during the stream and reduced motion. The fixture supplies synthetic reviewed artwork and captures the outgoing provider request without contacting an external model. It enables the optional tool only in the fixture process. The reply contains an emoji before its second cue. The test checks the UTF-16 offset, fresh Buddy reaction, retained portrait and stage, and the shortened reply in both source and child. It reads the committed strict fork receipt to identify the copy and watches for replay on reload. Stop the two servers after the run. The fixture deletes its disposable database on normal shutdown.
