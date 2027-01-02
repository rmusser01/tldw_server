# Shared list density trial for Notes and Chat

The [shared workspace proposal](../specs/2026-12-18-3132-shared-workspace-design.md) describes the five trials, the existing page layouts and the decisions awaiting review.

TASK-16875 · #3132 S6 · [UX review](../../Design/2026-10-02-notes-chat-ux-review.md#83-strategic-bets-larger-redesigns)

**ADR required: no.** [ADR-151](../../ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md) keeps the WebUI Chat workbench and retires Casual/Pro. This trial only changes spacing inside the existing lists. Both pages keep their current address handling and skip links.

- [x] Check the current list surfaces and reproduce missing controls in tests.
- [x] Add a default-off control shared by Notes and saved Chat history. Keep all previews, tags, state labels, target sizes and existing keyboard behavior.
- [x] Check the two layouts, including keyboard and narrow screens. Leave rollout pending usability sessions.

## Run the trial

Start with a fresh profile. Earlier WebUI builds enabled all five trials on first launch. Existing profiles keep their saved values, including any set automatically by those builds.

Before a participant session, run the keyboard checks from `apps/tldw-frontend`. They exercise each switch in a separate browser context, then all five together at phone and desktop widths (TASK-16793).

```sh
./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'works independently|combined workspace trials'
```

Use a disposable WebUI browser profile with saved chats and notes. In that site's developer console, run `localStorage.setItem("ff_workspaceListDensity", "true")` and reload. The WebUI storage adapter reads this flag as a JSON boolean. Remove it with `localStorage.removeItem("ff_workspaceListDensity")` and reload after the session.

Open the Notes results or recent Chat history and activate **Compact rows**. Its checkmark indicates the pressed state. Each list starts at normal spacing when mounted. Toggling removes four pixels of padding from each vertical edge. In Notes it also puts the pin and copy-link buttons side by side. Notes and Chat keep separate choices. In Chat, one control applies to server and on-device rows together, including when switching sources. Folders and collapsed history hide the control.

## Usability session

1. Ask a participant to find a particular note and a saved chat with similar titles. Check whether they can find and reverse the density control without prompting.
2. Repeat with search matches, a pinned chat and a tagged note. Check whether the participant can distinguish the rows, open the intended item and keep their place when switching density.
3. For TASK-16586, open All with both server and on-device matches. Toggle spacing, switch to On this device, and check that the selected chat and search stay in place. Check the shortest rows on a touch screen.
4. Try the same tasks with keyboard navigation and a screen reader, and on a narrow touch display. Check focus, announced pressed state, accidental activations, clipping, and the readability of excerpts in light and dark themes.
5. Record whether participants expect the preference to persist across lists or visits. Record task outcomes without saving personal titles or content.

The prototype stays off pending usability results. The automated checks cover layout and interactions. Participant results and decisions about persistence and rollout remain open.

## Side panel Chat history (TASK-16772)

In a disposable extension profile, set `ff_workspaceListDensity` to boolean true in extension storage and reload the side panel. Open Chat history, search for the current tab and press Space on Compact rows. Check that focus stays on the toggle, the query and active chat stay in place, and Enter restores the original spacing. Repeat with recent chats and local and server search results. Compact mode removes 4 px of padding from each vertical edge without changing the font. The setting lasts while the sidebar stays mounted.

Run the packaged keyboard check from `apps/extension` at phone width.

```sh
bun run build:chrome:prod
TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --grep 'Compact rows' --workers=1 --retries=0
```

The same test emulates touch at 320 px (TASK-16773). It checks that the chat, menu, pin and close buttons each have at least a 44 × 44 px target in both spacing modes. It also taps the edge of the selection label and checks that the checkbox changes. The larger touch targets apply even with the trial off.

Verify row actions on a touch device and listen for the current chat and toggle state with a native screen reader. Keep the trial off by default pending participant feedback.

## Companion trial for save details

TASK-16876 · #3132 S6. This independent prototype reuses the save state each page supplies. It leaves the existing save, retry and announcement logic in place.

In the disposable WebUI profile, run `localStorage.setItem("ff_workspaceSaveDetails", "true")` and reload. Use `localStorage.removeItem("ff_workspaceSaveDetails")` and reload to restore the original headers.

Ask the participant to identify where the current chat and note are saved. Try an acknowledged server save, a temporary chat and an offline note. Check whether participants discover the information button, can read its explanation by touch and keyboard, and distinguish inspecting the status from retrying a save. Verify that Escape closes the explanation without changing the draft. Check the same interactions at narrow widths and high zoom.

Keep the trial off by default pending participant feedback.

## Packaged Chromium keyboard check

For TASK-16693, TASK-16701 and TASK-16795, run the [workspace trial test](../../../apps/extension/tests/e2e/notes-ux.spec.ts) from `apps/extension` after changing a shared control.

```sh
bun run build:chrome:prod
TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --grep 'workspace trials' --workers=1 --retries=0
```

The test opens the extension’s full-page view in a disposable profile with a sample note. It checks that Compact rows and the New menu start hidden, then enables all five trials. At 1440 px it checks list density, removing a tag while keeping a search, title focus, the Notes menu and Chat save details. At 390 px it checks the Chat drawer’s New menu order. Escape returns to **New…**, then a second Escape closes the drawer and returns to its opener. Reopening the drawer and choosing **New note** should focus the blank title. After a simulated rejection of the first save, **Stay on this note** should return focus to the body so another keystroke appends to the draft.

The 390 px check also opens **New Chat** from that edited note. The simulated server responds with HTTP 403. Notes retries the original request with the same content and idempotency key. **Stay on this note** keeps the latest keystroke, the note address, editor focus and the prior conversation. Choosing **New Chat** again and explicitly discarding the test note opens one fresh chat. Use only disposable test data for this step.

Record participant feedback and native screen-reader results separately. Leave the trials off by default while those checks are pending.

## Long drafts on a phone

For TASK-16783, the [shared composer check](../../../apps/extension/tests/e2e/utils/workspace-composer.ts) fills a draft with 24 lines and a 400-character unbroken string. It resizes the same draft from 390 to 320 CSS pixels at a height of 780 px. The text must wrap without horizontal scrolling. The editor and Send must stay inside the viewport and uncovered.

Run the WebUI check from `apps/tldw-frontend`.

```sh
./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'long draft'
```

Run the packaged checks from `apps/extension`.

```sh
bun run build:chrome:prod
TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --grep 'long draft' --workers=1 --retries=0
```

In WebUI, full-page extension Chat and the Pro side panel, open Tools with Enter and dismiss it with Escape. Check for horizontal scrolling inside the panel, focus returning to Tools and the draft staying intact. The Casual side panel has no Tools disclosure. Repeat on a phone with its software keyboard open to check how much writing space remains.

## Saved links and browser history

For TASK-16781, run the following from `apps/tldw-frontend` with all five trials enabled by the test.

```sh
./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'keeps saved item|workspace landmarks'
```

For TASK-16784, run the same checks from `apps/extension` against the packaged options page. Both clients use a local server with a sample account, notes and chats.

```sh
TLDW_E2E_EXTENSION_HEADLESS=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --grep 'keeps saved item|skip links preserve' --workers=1 --retries=0
```

At 1440 px, open a saved note or server chat by link. Choose a second item from the list with Enter. Reload, go Back to the first item and go Forward to the second. Check the browser address, tab title and editor or transcript content at each step. The extension keeps the route after the hash and uses the chat title alone. The WebUI appends the site name to the chat title. These checks exclude live account switching, temporary chats and chats saved only on this device.

For TASK-16796, type a two-line reply in the second chat without sending it. Open **New…** with Arrow Up and choose **New note** with Enter. The note should be empty, with focus in the title field. Go Back to the second chat and check that the reply is editable. Go Back again and check that the first chat has an empty composer. Forward should restore both lines in the second chat.

For TASK-16797, check both themes at 1920, 1440, 1024, 768, 390 and 320 px. Check for horizontal overflow. On phones, open **Browse notes** and press Escape to return focus to the button. Use Enter on each skip link and check that focus reaches its target. In the extension, the full saved item address should stay unchanged.

## Companion trial for editable titles

TASK-16879 · #3132 S6. Run `localStorage.setItem("ff_workspaceTitle", "true")` in the disposable WebUI profile and reload. To restore the usual headings, run `localStorage.removeItem("ff_workspaceTitle")` and reload.

Ask participants to rename a saved chat and a saved note by keyboard and touch. Check whether the pencil helps them find the action, whether they can cancel a chat rename and whether they notice focus moving to the existing note title field. Include long titles, high zoom and screen reader navigation by heading. Check that entering Notes Studio preview removes the action until the title field returns.

Keep the trial off while participant feedback is pending. The existing Chat rename action remains available with the trial off.

## Companion trial for the New menu

TASK-16566 · #3132 S6. In a disposable WebUI profile, run `localStorage.setItem("ff_workspaceNewMenu", "true")` and reload. Use sample conversations and notes. Restore the default with `localStorage.removeItem("ff_workspaceNewMenu")` and reload.

Before a session, run `./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1` from `apps/tldw-frontend`. This [keyboard check](../../../apps/tldw-frontend/e2e/smoke/workspace-trials.spec.ts) enables all five trials in an isolated profile. At 390px, the first item must keep focus inside the navigation drawer and Escape must return focus to **New…**. At both widths, check that the first action matches the current page and that the second opens the other workspace.

TASK-16700 adds two keyboard checks at 390 and 1440 px with a simulated API. In a temporary chat, dismiss the discard prompt and check that the transcript and unsent reply remain. On a phone, Escape from **New…** should then close the drawer and return focus to its opener. In Notes, make an edit, request **New note** and choose **Stay on this note** after a rejected save. Check that the address still names the original note and that typing continues in the draft without another click.

For TASK-16794, leave a sample conversation open and edit a note while writes are rejected. Choose **New…** → **New Chat**, then **Stay on this note**. Check that the original note address and edits remain, that typing continues in the editor, and that returning to Chat still shows the earlier conversation. Repeat at 390 and 1440 px.

Ask participants to start a note and a chat from each page using the expanded rail, collapsed rail and narrow drawer. Observe whether they find both actions, understand why the current page’s action comes first and can dismiss the menu by keyboard. Check that Notes keeps chat history out of the rail. Try starting a second note with a draft in progress and cancelling a temporary chat reset. Confirm that cancellation keeps the drawer open and preserves the chat.

Keep the menu off by default pending participant feedback.

## Companion trial for active filters

TASK-16582 · #3132 S6. ADR required: no. The trial uses each list’s existing filter state and changes no storage or API contract.

The [WebUI keyboard check](../../../apps/tldw-frontend/e2e/smoke/workspace-trials.spec.ts) for TASK-16699 uses two sample server results and seeds the open chat in the client. Run `./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 -g 'saved Chat keeps'` from `apps/tldw-frontend`. At 1440 and 390 px it checks that **Archived** hides the open chat, removing the filter returns focus to the selector and restores the current row, and the search and compact spacing stay selected.

In a disposable WebUI profile, run `localStorage.setItem("ff_workspaceFilterChips", "true")` and reload. Remove the setting with `localStorage.removeItem("ff_workspaceFilterChips")` and reload after the trial.

- In Notes, search and pick two tags. Collapse Filters. Ask the participant to drop one tag while keeping the search and the other tag. Check focus after removing the first and last chip. Try a saved filter and verify its required tags stay in place.
- For TASK-16583, open a saved filter that requires Work. Pick Work, Red and Blue, then choose **Any of these tags**. Ask which notes match before and after removing the Work chip. The saved filter still requires Work. The results should now also require Red or Blue. Check that **Select all matching** clears after the change.
- In saved Chat history, search and select Archived. Ask the participant to return to All Chats without clearing the search. Check whether the remove button and the type selector convey their different actions.
- Repeat with a keyboard and screen reader, long tag names, light and dark themes, and a narrow touch screen. Check that labels wrap, the results remain reachable, and focus returns to the selector or search field.

Keep the trial off by default pending participant feedback.
