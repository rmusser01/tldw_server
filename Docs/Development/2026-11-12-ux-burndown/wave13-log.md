# Wave 13 log: frontend follow-ups (2026-12-11 to 12-12)

Wave 13 is the frontend part of "Waves 12–17: finishing the workstream" in
`../2026-11-12-ux-burndown-plan.md`. None of its lanes touch the files of the
open #3132 drafts [38, 39]. Four lanes (13A–13D) were built in parallel from
`44a07ccc53`, then joined into one straight-line branch one commit at a time.
There was one review, its fixes, and the gates.

Per the plan's process rule, this log doesn't change the plan's Status table
or decisions. A small docs PR updates the Status row after the wave lands.

## 13A: filed issues and Wave 9 follow-ups

- **#4271, `ViewMediaPage.permalink`** (`6246871725`). The test failed on dev
  whenever another test in the file ran first, and the bug was in the
  product. A settled detail request could re-run the pending-permalink effect
  with an old id after a 404 had already been handled, and send the GET
  again. A ref now guards the pending id, so a failed permalink stays failed.
- **#4270, duplicate unread-count read** (`cedd37edcb`).
  - The cause was neither commit named in the issue. It was b500f941f4
    (TASK-15755), which made `NotificationLifecycleProvider` read the count,
    then the cursor, then the count again at the stream's opening heartbeat.
  - It now reads the cursor first and the count once. A row created between
    the two reads is still caught, because the stream replays from the
    cursor.
- **W9-1, the coalescing key** (`c380850e90`). In single-user mode,
  `bgRequest` merged identical GETs across different API keys, which then
  shared one response and one 429 cooldown. The scope now ends with a one-way
  SHA-256 digest of the key the request sends. The key itself never appears
  in it.
- **W9-2, the request budget** (`a09bac8c5f`). The three duplicates that
  appear only under `next dev` are now annotated "StrictMode only (dev)",
  with a note on when to delete them. The ratchet still measures `next dev`,
  so removing them would fail it.

## 13B: Notes filters and views

- **The 20-token cap [40]** (`4923a77c3d`).
  - A notes search with more than 20 tag tokens gets a 400 from the server.
    The client now caps the merged list at 20: Inbox and saved-filter tags
    first, then picked tags.
  - The tag picker stops at 20 and says why. Export uses the same capped
    list.
- **NL-12** (`927fe2417e`). Notes and Trash are now a segmented radio group.
  The views moved to a "View" select, whose options each carry a one-line
  description. The header names the current view.

## 13C: small chat fixes

- **W8-4** (`718b7862de`). A Stop pressed during the turn's selection read
  showed the raw `request_config_scope_changed` code. It now ends as a quiet
  cancellation, and the composer gets the question back. A real account or
  scope change still reports an error.
- **W8-5** (`def702fba4`). Once a saved-question Retry has answered, the
  earlier attempt's card reads "Earlier reply not confirmed" and no longer
  asks for a reload.
- **W7-9a** (`d99f87b3ff`). "Open in full page" from the side panel now
  carries the draft into a new Character or Persona chat. The copy names the
  chat's route.
- **W7-9b** (`73f50bb31f`). When Notes is refused for the account, the `@`
  and `/note` picker says why instead of searching again on every keystroke,
  and the slash menu stops offering `/note`.

## 13D: command palette, Notes Dock and contrast

- **W5-9** (`960c684ffa`). The palette shows each surface's own shortcut.
  Ctrl+E and Alt+W are bound only in the side panel. On /chat the full page
  shows Mod+E on Switch model.
- **W7-8 / XP-11, small slice** (`edcdc4f89f`).
  - The Dock now has its own `NotepadText` icon.
  - Its button and dialog are named "Quick note".
  - Its list column says "Notes", not "Archive".
- **W5-7, contrast [41]** (`ae51a0b701`).
  - Status text is now derived against its /10, /15 and /20 tints, and must
    reach 4.6:1 on each.
  - The default-light shades changed:

    | Shade | Before | After |
    |---|---|---|
    | primary | `43 92 188` | `41 84 168` |
    | success | `7 112 82` | `11 99 75` |
    | warn | `154 77 10` | `134 70 15` |
    | danger | `174 44 71` | `158 43 67` |

  - **Owner sign-off still needed.** Decision 41 asks for screenshots of the
    affected spots. These are still outstanding (see "Left open" below).

## Review

The wave review said "with fixes". Each fix has a test that failed first:

- **W7-9a** (`a344c612a1`). A held side-panel copy stayed current anywhere
  on /chat, and later navigation raised "Sidepanel handoff unavailable".
  - The hold now records the address the hook navigated to. It also accepts
    the same address with the character id removed, which the chat page
    strips once the character is applied.
  - Expiry is quiet.
- **W8-4** (`2b1d7637c3`). The comment now states exactly which scope errors
  a Stop quiets: an aborted signal, or an owner lease lost after the Stop.
  An account switch stays loud, and a test pins it.
- **W7-9b** (`247a31f406`).
  - A remembered 403 now lapses after five minutes, so an admin's grant
    takes effect without a reload.
  - Only a refusal of the picker's own list or search query counts for the
    account.
- **W7-4** (`051717572a`, `d9df2bc592`).
  - A trimmed local saved filter keeps the left-out tags by name, so they
    are no longer lost on the next settings write.
  - The notice names them.
  - The unused server normalizer is removed.
- **NL-12** (`b2f6dc748f`). The closed View select is now described by the
  current view, through `aria-describedby`.

## Gates

Node 20.19.5. The base is `44a07ccc53`, run in another worktree.

- **Shared hooks and `lint:ui`:** clean.
- **`tsc`:** the ui package has 41 errors and the web app has 0, identical
  file by file to the base.
- **Vitest:** the full ui and web runs happened while the machine's load
  average was 40–54, from other projects' test runs.
  - Every failing file, plus every test file the wave touched, was run again
  with three workers on the wave. Files still failing were run on the base.
  - **One real regression:** `playground-locale-mirror`. W8-5's two strings
    and W7-9b's refusal string were not mirrored into the extension's
    `_locales`. The twelve new Notes strings from W7-4 and NL-12 were missing
    from the extension's option mirror too. `0ba74660f9` mirrors all fifteen,
    and the extension's duplicate-key and coverage checks pass.
  - **Four failures were timing flakes:** `ServerAdminPage.privileged-scope`,
    `EvaluationCatalogs.pagination`, `EvaluationsTab.wizard` and
    `MediaReviewPage.stage4`. They passed when run alone on the wave.
  - **`background-proxy.test.ts`:** under the web app's config, the whole
    file fails on the base too. Its new W9-1 cases pass under the ui
    package's config, which is the one that owns the file.
  - **Everything else that failed on the wave also failed on the base.**

## Left open

- **W5-7 screenshot sign-off [41].** Decision 41 needs screenshots of the
  status chips, banners and badges on /20 tints, in light and dark mode. The
  owner signs them off before the shades count as final.
- **The #4240 rebase.** Once #4240 rebases onto this wave, its NL-12
  stage42/stage8 tests need `openNotesViewSelect` and `toBeChecked`.
- **The request-budget end-to-end run** needs a Python 3.12 server and
  `next dev`, so it wasn't run here. W9-2 changed only annotations.
- **Closing issues.** #4270 and #4271 are closed by hand after the merge,
  because `dev` isn't the default branch.
