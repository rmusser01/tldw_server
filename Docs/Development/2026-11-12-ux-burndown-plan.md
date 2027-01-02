# UX remediation burn-down (2026-11-12)

Owner request (2026-11-12): "burn down the rest" of the /notes and /chat UX
review (#3101) after the chat-recovery lane (#3356, #3368) landed.

Scope: the 17 open review groups (G05–G09, G11–G15, G17–G23) and the
standalone issues #3149, #3157, #3182 and #3343. The enhancement epics E1–E8
(#3125–#3132) are product work and are planned separately.

## Re-triage against dev @ 28b6806698

Five read-only passes checked every remaining item in code. The tables, with
file:line evidence, are in `2026-11-12-ux-burndown/`:

| Area | File | Items | Fixed | Partly | Open |
|---|---|---|---|---|---|
| Chat core (G05, G06, G17) and D7 frontend | `retriage-chat-core.md` | 11 | 0 | 1 | 10 |
| Composer and chrome (G11, G12) | `retriage-composer-chrome.md` | 11 | 1 | 6 | 4 |
| Notes (G09, G13, G15, #3149, #3157) | `retriage-notes.md` | 14 | 0 | 3 | 11 |
| Cross-surface (G07, G08, G14, G18, #3182, #3343) | `retriage-cross-surface.md` | 24 | 0 | 4 | 20 |
| Side panel, performance, a11y (G19–G23) | `retriage-ext-perf-a11y.md` | 18 | 0 | 7 | 11 |

One more open follow-up: an empty notes list shows "Loading…" on every refetch
(`NotesListPanel.tsx:194`).

### D7 frontend status

Wave 4 was deferred "until D7 frontend Phase 1 and the Sync v2 outbox". On dev:
P4 and P6 are mostly done, P5, P9 and P10 are partly done, and P7 and the
outbox (P15–P17) have not started. Only three item parts still need D7:

- CM-03 (a), the lost output-limit marker after reload, and CM-04's model and
  generation info for client-settled turns need P5 finished.
- XP-18's side-panel tab pins need P7.

Everything else can be done now.

## Waves

Each wave lands as one integration PR (the merge queue is off and `dev`
requires 8 checks on an up-to-date head). Within a wave, lanes are built in
separate worktrees, red test first, then merged into the wave branch.

### Wave 5: small fixes, no decisions

**Lane 5A — Notes data and list**
- #3157: a tags-only PATCH bumps the version (data loss with two clients).
- SQLite: non-ASCII capitalised tags match (copy the Media fix `3300ab7b87`;
  lower the keyword ratchet baseline).
- #3149: Review notes paging uses the real list contract.
- Connections: cancel superseded neighbour requests; don't repeat a 403.
- An empty list shows its empty state, not "Loading…", on a refetch.

**Lane 5B — Chat actions and side-panel Stop**
- CM-01 follow-ups: a refused Continue withdraws what the refusal covers
  (server `reason` on the refusal); Continue's recovery action, disabled
  reason and error codes use Continue wording; the Continue prefix drops
  trailing whitespace; no role-play steering in saved character chats.
- "Copied" is announced; clipboard failures say so.
- CM-04 (part): saved RAG sources show again after a reload.
- G19 follow-ups: Stop on the pending reply bubble before streaming starts;
  Stop no longer replaces attach and dictation for the whole request; the
  scroll-to-latest pill sits on the composer only when it is pinned.

**Lane 5C — Navigation, readiness and titles**
- G18 follow-ups: New chat keeps the previous chat's history entry; no stale
  pending-navigation marker; a failed history handoff doesn't stop address
  writes; a visible tutorial prompt survives a same-page address change;
  correct the review's XP-10 recommendation for macOS.
- G14: title-restoring cleanups (AdminRouteShell, voice chat) no longer undo
  XP-19's title reset.
- #3343: side-panel model dot without evidence; Pro + v5 blocked send opens
  the picker; readiness counts only provider-shaped failures and clears on an
  account change; the "All models" catalog shows its failure.
- XP-14: raw IDs and machine strings.

**Lane 5D — Accessibility and composer chrome**
- AX-01, AX-02, AX-14 (remaining parts).
- Contrast: the a11y ratchet also scans the light theme and the side panel;
  the status and primary `/10` tints meet 4.5:1 through the tokens.
- Smooth scroll: the 24 conflict-free files (plus
  `option-quick-chat-popout.tsx`) respect reduced motion; the 4 files that
  #3435/#3071 change wait.
- CC-11 (quick part): the web app stops promising "@" mentions, and the
  "@tab" setting shows only in the extension.
- CO-03: remove the decorative "Composer" pill. CO-06: a 1024×768 test.

### Wave 6: medium items, no decisions

Started 2026-11-13 on `ux/burndown-wave6` from dev @ 4b6b9ec446 (#3461).

**Lane 6A — Notes list, bulk and Trash**
- NL-04: a plain-text one-line preview, a "From chat" link instead of the
  conversation id and message id, batch-resolved chat titles, relative dates
  and denser rows. Moving search above Views waits for decision 16 (NL-12).
- NL-05: select all on the page and all matching, a running bulk state with
  progress, failures with Retry, and in Trash checkboxes, search and
  "Restore selected". Restore stays in Trash. Undo for bulk delete waits for
  decision 8.

**Lane 6B — Notes search, Graph and ⌘K**
- NL-07: a backend snippet and server-side sort, "Best match" while a query is
  active, and the snippet in the row.
- NL-14: tag labels, a node legend, a "Graph settings" popover with plain
  labels, and a hint when the focus note is a fallback. The cap and filters
  wait for decision 15 (NL-11).
- XP-06 slice 1: Chats and Notes groups in the global palette, and "New note".

**Lane 6C — Chat**
- CM-03 (b): Continue and saved-status actions in the side panel.
- CM-12: a fork keeps its parent, with a title, lineage and a way back.
- CM-N2: legacy branched chats default to the newest-leaf path, with a hint
  that alternative replies exist.
- The full-page pending Stop (a Wave 5 follow-up).
- CS-09: per-chat Export (read from the server) and Move to folder on the
  full page, plus a visible ⋯ on side-panel tabs.

**Lane 6D — Composer and accessibility**
- CO-01 with CO-N1: a slim top bar in phone focus mode (chat list, title, New
  chat, Exit focus).
- CC-11 slice (a): `/new`, `/prompt` and the server commands in the WebUI.
- AX-11: a narrower transcript live region.
- AX-12: the slash, mention and wikilink suggestions become comboboxes.

**Moved out of Wave 6:**
- XP-03, XS-13 slice 1 and XP-04 go to Wave 8. They edit the files #3226
  rewrites (`NotesEditorHeader.tsx`, `NotesDockPanel.tsx`,
  `NoteQuickSaveModal.tsx`, `notes-capture.ts`), and the re-triage puts them
  after #3226.
- Measuring AX-04 and XS-15 goes to Wave 7, with decisions 12 and 14.

### Wave 7: after owner decisions

Started 2026-11-19, after the owner's answers (see "Owner decisions"). It is
built on `ux/burndown-wave7`, from the Wave 6 head 45188b5e13, while #3526
landed. Dev, with #3526, was merged in on 2026-11-22. The numbers in brackets
are the decision numbers.

**Lane 7A — Composer names, search and size**
- CC-08 [1]:
  - Keep the redesign's names ("Search & Context", "Runtime") and update the
    glossary.
  - Move the Modes menu's toggles to where they belong.
  - Give web search one home and one spelling.
- CC-10 [2]:
  - Search stays in the composer, with its own height cap.
  - Sources are shown first.
  - The generated answer is opt-in.
- Size tokens [3]: 32px desktop controls and 44px touch, applied to the
  remaining toolbar controls. D9 and D10 are dropped.
- CO-04: the rails at 1024px (width-aware, one rail at a time), and the
  leftover jargon, using the names from [1].
- AX-04 [14]:
  - In short viewports the toolbar row collapses first; the input and Send
    stay.
  - Reflow tests at 320×256 and 640×400.
  - Measure the composer share.

**Lane 7B — Notes views, Graph and filters**
- NL-11 [15]:
  - Graph filters, and an All-notes cap of 500.
  - Picking a note re-centres the graph and opens a preview without leaving
    Graph.
- NL-12 [16]: keep the Inbox view, and fix the tag-match toggle counting
  Inbox's hidden token.
- Move notes search above Views.
- Saved filters always match all of their tags [19].

**Lane 7C — Delete policy, Undo and shared copy**
- XP-17 and AX-06 [8]:
  - One delete policy: soft deletes get a persistent inline Undo, and only
    permanent deletes ask for confirmation. Message delete keeps its confirm.
  - A shared undo helper, which also covers the G07 Trash Undo keyboard
    follow-up and Undo for the Notes bulk delete.
- XP-13 [7]: the glossary terms (Character, Persona, Buddy and the product
  name).
- XP-11 [6]: the chat list leaves routes that aren't chat.
- `text-subtle` merges into `text-muted` in the light theme [9].
- XS-12 [10]: "Open dashboard" becomes "Flashcards".

**Lane 7D — Side panel, temporary chats and notes in chat**
- XP-09 [11]: one "Open in full page" action. The extension may open a
  configured WebUI.
- XP-12 [12]: align the side-panel composer's strings and menus with the full
  page; no rebuild.
- XS-15: the Pro composer's share of the side panel, as the review specifies
  it, plus the measurement.
- XP-01 [5]: a temporary chat's answer can be saved to Notes.
- Web "@" Notes and `/note` [4]: attach a note's content as a removable chip
  in the composer. XP-04's note-side action waits for #3226.

**Still blocked (Wave 8):**
- NL-06 [17] and NL-10 [18] wait for #3226.
- XP-18 [13] needs D7 P7 and the server pin field, which collides with #3226's
  migrations.
- #3182 [20]: the outbox is approved, but it is sequenced after #3226 and
  #3071/#3159.

### Wave 8: blocked by other work

- XP-16 duplicate reads: after #3435 (webui HTTP architecture) merges.
- NO-03, NL-06, NL-10 and the G08 Notes side: after #3226 (Notes structured
  editing) lands or is rebased.
- Finishing P5 (CM-03 (a), CM-04 model info) and CM-14: they change the send
  files that #3071/#3159 rewrite. **Unblocked 2026-11-23:** the owner parked
  those PRs [21], so these are Wave 8's first lanes.
- XP-18 tab pins: D7 P7.
- #3182: the Sync outbox (backend, L). The migration is approved [20]; it is
  sequenced after #3226.

The scope, evidence and tests for the lanes below are in
`2026-11-12-ux-burndown/wave8-p5-cm14-scope.md`. The lanes run in parallel;
merge order is 8A, 8B, 8C.

**Lane 8A — P5 Edit and send (S)**
- Edit and send is settled on the server (`tldw_history_edit_v1` on
  completions; the server already supports it).
- A wrapped 409 edit or branch refusal is classified as refused.

**Lane 8B — P5 saved-question Retry in plain chats (M) [22]**
- A plain server chat can retry an unanswered saved question. Today only
  character chats can.
- The retry is server-settled, with the System and Prompt instructions.
- Backend: existing-input requests accept system-only messages, behind a
  capability sub-flag.
- Docs: the turns that stay client-settled [23], and sync-v2 Q2.

**Lane 8C — CM-14 first-send bubble (M)**
- The user bubble shows on Enter.
- A new chat's first load no longer flashes "Loading selected history";
  other loads show it after 300 ms.

### Waves 9–12: after Wave 8

Wave 8 landed P5 and CM-14 (#3611). Its other items were waiting on #3435,
#3226 and D7 P7. #3435 merged on 2026-11-16, and #3226 is parked [24], so
they run in this order, one wave at a time:

- **Wave 9:** XP-16 duplicate reads (the rest after #3435), using the
  bootstrap's verified principal [25], plus the four KnowledgeQA and
  ResearchWorkspace smooth-scroll files.
- **Wave 10:** Notes: NO-03, NL-06 [17], NL-10 [18], the G08 Notes side,
  XP-03, XS-13 slice 1, the XP-04 note side and the backlink resolving state.
  NL-10 and XP-18 share one server-side pin field [13].
- **Wave 11:** D7 P7 (side-panel tabs become views, snapshot v3) plus the
  XP-18 tab pins.
- **Wave 12:** #3182, the Sync v2 outbox (backend, L) [20].

### Waves 12–17: finishing the workstream (2026-12-11)

The owner asked for every remaining item to be finished [33, 38]. The
inventory, re-checked against dev `7afe0a73fc`, is
`2026-11-12-ux-burndown/remaining-items-triage.md`. It holds each item's
status, evidence, files and draft overlaps. Waves 12, 13 and 14 run in
parallel, because their files don't overlap.

- **Wave 12, now:** #3182, the server Sync v2 outbox (backend, L).
  Lanes 12A schema and store, then 12B drain, 12C completion wiring and
  12D worker in parallel, then 12E deferred tombstones [35]. The scope is in
  `2026-11-12-ux-burndown/wave12-outbox-scope.md`.
- **Wave 13, now** (frontend):
  - 13A: #4270, #4271, the request-budget baseline and the coalescing key;
  - 13B: the saved-filter cap [40] and NL-12;
  - 13C: small chat fixes (the raw scope code on Stop, the "Reply not
    confirmed" wording, the draft carry, the Notes permission check);
  - 13D: the palette hint, Notes Dock naming and the tint contrast [41].
- **Wave 14, now:**
  - 14A: the Graph, meaning #3558 and the event-loop build;
  - 14B: Notes and Chatbooks data (semantic advance, the link/unlink
    version, the payload flag, id-first conflicts [42]).
- **Wave 12b, after Wave 12:** server-settled turns for Sync owners [37],
  saved system rows in the model context [45], and the CM-04 (3) design
  note.
- **Wave 12c, after Wave 12:** the other chat and note writers, and the
  conversation-update routing [33].
- **The scope of 12b and 12c** is in
  `2026-11-12-ux-burndown/wave12b-12c-scope.md` [48–57].
- **Waves 15 and 16, after the #3132 drafts:**
  - 15: Wave 10's frontend (10C–10E);
  - 16: #3609, export with images and XP-06 slice 2, Undo [43], AX-11,
    the payload trim, then the locale mirror.
  - The lanes are in the inventory. When Waves 12 to 14 are done, the
    drafts are looked at again [38].
- **Wave 11, after Wave 12 and the side-panel drafts:** conversation
  pins [47], D7 P7, and the pins UI.
- **Wave 17, after Wave 11:** the Sync v2 pin domain [36].
- **Not code:**
  - #3705's notice [44];
  - screenshots for [41];
  - the VoiceOver pass (NVDA needs Windows);
  - the real-server /chat gate.

## Owner decisions

**Answered 2026-11-19:** the owner accepted the recommended answer for every
question below ("go with your recommendations"):

1. CC-08: keep the redesign's names ("Search & Context", "Runtime") and
   update the glossary to match. The Modes menu's toggles move to where they
   belong.
2. CC-10: search stays in the composer, with its own height cap. Sources are
   shown first; the generated answer is opt-in.
3. Sizes: 32px controls on desktop, through the size tokens, and 44px on
   touch. D9 and D10 are dropped (the redesign replaced them).
4. Web "@" attaches a note's content as a removable chip. `/note` does the
   same.
5. XP-01: a temporary chat's answer may be saved to Notes.
6. XP-11: the chat list leaves routes that aren't chat.
7. XP-13: adopt the review's glossary (Character, Persona, Buddy and the
   product name).
8. XP-17 and AX-06: soft deletes get a persistent inline Undo, and only
   permanent deletes ask for confirmation. Message delete keeps its confirm.
9. Merge `text-subtle` into `text-muted` in the light theme.
10. XS-12: "Open dashboard" becomes "Flashcards".
11. XP-09: one "Open in full page" action. The extension may open a configured
    WebUI.
12. XP-12: align the side-panel composer's strings and menus only; no
    rebuild.
13. XP-18: a server-side pin field for conversations and notes. UI mode stays
    per surface.
14. AX-04: in short viewports the composer's toolbar row collapses first; the
    input and Send stay.
15. NL-11: add Graph filters and raise the All-notes cap to 500. Picking a
    note re-centres the graph and opens a preview, without leaving Graph.
16. NL-12: keep the Inbox view.
17. NL-06: Trash is auto-purged after 30 days. A permanent delete reaches
    Sync v2 devices as an id-only tombstone, as in the #3198 rule.
18. NL-10: server-side pins. Folders go with the notes epic E7 (#3131).
19. Saved filters always match all of their tags.
20. #3182: the outbox migration is approved. The current save behaviour stays
    until it lands.
21. #3071/#3159: the recommendation was to leave this to the owner, so it
    stayed open until 2026-11-23, when the owner parked both PRs. They stay
    open but no longer hold anything up, so finishing P5 and CM-14 goes ahead
    on dev. If they come back, they rebase onto that work.

**Answered 2026-11-23** (Wave 8 scoping, both as recommended):

22. Plain-chat saved-question Retry: the existing-input request may also carry
    system-only messages. This amends B02's contract, so Retry keeps the
    System and Prompt instructions. An older server refuses Retry while an
    instruction is active.
23. Replies that stay client-settled keep losing the output-limit marker and
    model after a reload. This is accepted and documented; the client does not
    write generation metadata (D7 §4.2(d)). Wave 12b moves eligible Sync turns
    to server settlement; earlier replies and client fallbacks are unchanged.

**Answered 2026-11-29** (sequencing after Wave 8, both as recommended):

24. #3226 (Notes structured editing): the owner's draft has been untouched
    since 11-02, conflicts with dev, and uses migrations 78 and 82, which dev
    has long since taken (dev is at 86/92). It is parked like #3071/#3159
    [21]: it stays open but holds nothing up. NO-03, NL-06, NL-10, the G08
    Notes side and #3182 go ahead on dev.
25. XP-16: the Notes graph-authority check may reuse the principal that the
    bootstrap verified, for the same token generation.

**Answered 2026-11-30** (Wave 9, both as recommended):

26. XP-16: the Notes title-settings admin gate may reuse the verified
    principal as well. Its role is only a hint; the server enforces admin.
27. XP-16: `resolveServicePromptScope()` may reuse it too. Without this, the
    shared profile read would add an auth/me on multi-user /chat. The read it
    guards carries `X-TLDW-Expected-User-ID`, which the server enforces.

**Answered 2026-12-10** (Wave 10, all as recommended; the evidence is in
`2026-11-12-ux-burndown/wave10-notes-scope.md`):

28. NL-06: decision 17 stands over ADR-142 §5. A permanent delete
    publishes an id-only tombstone under the #3198 rule, unless Sync
    already tombstoned the note when it went to Trash. It never blocks.
    Trash is purged automatically after 30 days, on by default. Earlier
    revisions stay in the Sync log, as ADR-142 says, and ADR-142 §5 is
    amended.
29. NL-10: one migration adds a nullable `pinned_at` to notes and
    conversations [13], with pin and unpin endpoints and a pinned-first
    list sort. A pin changes neither the version nor `last_modified`.
    Wave 10 is REST only; the Sync v2 pin domain lands with #3182.
30. Wave 10 builds its backend lanes (NL-06, NL-10) first. Its frontend
    lanes wait for the owner's open #3132 drafts (#4446, #4444, #4240,
    #4332, #4202), which edit the same files, and build on them.
31. XP-04: "Chat about this note" starts a new chat with the note attached
    through decision 4's note chip. The note's text never goes in the URL.
32. NL-06 (answered after the backend review): the first auto-purge after
    the upgrade doesn't delete Trash that already exists. The server
    records when auto-purge first ran, and notes already in Trash get 30
    days from then. Notes trashed later follow the normal 30 days.

**Answered 2026-12-11** (Waves 12 to 17, all as recommended; the evidence
is in `2026-11-12-ux-burndown/wave12-outbox-scope.md` and
`2026-11-12-ux-burndown/remaining-items-triage.md`). The owner asked for
every remaining item to be finished in this workstream:

33. #3182 is wider than the issue says: about nine other chat writers, the
    conversation updates and several note writers also skip Sync v2. All of
    them are fixed here, in stages. Wave 12 builds the server outbox and
    wires the `/chat/completions` save; Wave 12c wires the other writers and
    routes the conversation updates. No follow-up issue is left behind.
34. Rows a completion saves are published as stored, as text. Image bytes
    stay on the server.
35. Direct deletes that couldn't publish (message delete, chat delete, the
    note purge) get a durable id-only tombstone through the outbox.
36. The Sync v2 pin domain gets its own wave (17), after Wave 11's
    conversation pins. This replaces "lands with #3182" in 29.
37. Server-settled turns for Sync owners (revisiting 23) are Wave 12b, once
    the outbox has run on dev by itself. Implemented with the outbox only [48].
38. Build everything the #3132 drafts don't block first (Waves 12 to 14,
    12b and 12c), then look at the drafts again. This refines 30.
39. A lane that touches a draft's files but none of its edited lines is
    built now, and the draft rebases.
40. Saved filters: the client enforces the server's 20-token cap on the
    combined list, with an inline reason. Older filters with more tags are
    trimmed on load, with a notice.
41. Light status text on /15 and /20 tints is derived against /20 to about
    4.6:1. The owner signs off on screenshots, together with the light
    `text-primary` shade.
42. Chatbooks import decides conflicts by id when the chat has one. Title
    matching stays only for manifests without ids.
43. Undo: Notes' bulk-tag Undo becomes inline. The shared Undo toast pauses
    on hover and focus and its Undo is keyboard-reachable; other surfaces
    keep the toast.
44. #3705: a small, code-only notice for merges into dev outside the
    queue, then the issue closes. The queue job doesn't regenerate the
    OpenAPI fingerprint. No repo settings change.
45. Saved system rows go into the server's model context, and error rows
    never do. Sources at settlement (CM-04 (3)) get a short design note
    before any work.
46. The extension composer's extra auth/me on multi-user is accepted and
    documented.
47. Conversation pins (XP-18) are REST, mirroring note pins, after Wave 12.

**Answered 2026-12-13** (Waves 12b and 12c, all as recommended; the
evidence is in `2026-11-12-ux-burndown/wave12b-12c-scope.md`, which numbers
them Q12b-1 to Q12c-7):

48. Server-settled turns for Sync owners are published through the outbox
    only. Applied capture at admission and settlement could refuse or slow
    the save (Q8). This refines 37.
49. An image in a server-settled turn is published as stored text, and the
    image bytes stay on the server, as in 34. Image inputs aren't refused.
50. Under Sync, the capture refusals for character chats and saved-question
    Retry are lifted together with the completion refusal.
51. Conversation updates (the PATCH, clustering and auto-tag) reach Sync
    through a new outbox `update` kind with its own migration, not by
    routing through the fenced capture. This refines 33's "routes".
52. An update of a chat Sync never published is dropped. Publishing it
    would enroll old chats as a side effect.
53. Agent lessons publish their note creates and updates through the
    outbox, and the apply becomes idempotent.
54. The legacy regenerate re-parent stays server-local, recorded as a
    known limit.
55. Under Sync, single-tag link and unlink advance the note's revision when
    the link set changes, after the synced-apply semantic fix.
56. A data-subject erasure enqueues an id-only tombstone for each erased
    message of a Sync owner. Content already in the append-only Sync log
    isn't erased by this.
57. Three bugs found while planning are fixed in 12c: the chat workflows
    rows' `client_id`, the Workflows notes adapter's nested database path,
    and the agent lessons apply's atomicity.

The original questions:


Chat and composer:
1. CC-08 names: the review's glossary ("Knowledge", "Compare models",
   "Temporary chat") or the October redesign's ("Search & Context", "Add
   sources", "Runtime")? Does the Modes menu stay?
2. CC-10: does search stay in the composer (capped) or move to the Context
   rail or a drawer? Should the generated answer be opt-in?
3. Sizes and layout: 32px desktop controls (tokens) or 44px? Do D9 (one Pro
   right panel) and D10 (one-row phone composer) still stand?
4. Web "@": attach a note's content or insert a reference? Does `/note` attach
   a note?
5. XP-01: may a temporary chat's answer be saved to Notes?

Navigation and copy:
6. XP-11: should the chat list leave non-chat routes?
7. XP-13: adopt the review's glossary (Character/Persona/Buddy, product name)?
8. XP-17 and AX-06: one delete policy and one undo pattern (persistent inline
   Undo or a longer toast); a message-restore endpoint or keep the confirm?
9. Keep `text-subtle` and `text-muted` as two light-theme tiers, or merge?
10. XS-12: "Open dashboard" becomes "Flashcards"?

Side panel:
11. XP-09: one "Open in full page" action or two? May the extension open a
    configured WebUI?
12. XP-12: align strings and menus only, or rebuild the side-panel composer on
    the #3309 composer?
13. XP-18: a server-side pin field for conversations and notes? Does UI mode
    stay shared across surfaces?
14. AX-04: which composer rows collapse in short viewports?

Notes:
15. NL-11: raise the 100-note Graph cap, add filters, or both? Does picking a
    note re-centre the graph or open the editor?
16. NL-12: keep the Inbox view or the Captured chip?
17. NL-06 (under D3): the auto-purge default, and how a permanent delete
    reaches Sync v2 devices.
18. NL-10: server-side pins or a synced setting? Folders now or in E7 (#3131)?
19. Tag match: do saved filters always match all their tags?

Other work:
20. #3182: approve the outbox migration; refuse the unversioned save meanwhile?
21. #3071/#3159 (chat workspace, untouched since 11-02, conflicting with dev):
    keep, rebase or close? Finishing P5 and CM-14 touch the same files.

## Process

- Each lane: a failing test first, then the fix; one commit per item.
- Gates per lane and on the wave branch: shared UI lint
  (`apps/tldw-frontend/scripts/check-shared-hooks.mjs`, frozen-file
  ceilings), `tsc --noEmit` (12 GB heap), affected Vitest suites with no
  unhandled errors, backend tests for touched modules, the CI contracts step.
- Code review of the wave branch before the PR (superpowers code-reviewer).
- Land with the strict-dev loop: merge dev when it moves, re-run a flaky
  E2E Critical at most twice.
- From Wave 12 on, waves run in parallel and land by arming them in the
  merge queue. Each wave keeps its log in its own file
  (`2026-11-12-ux-burndown/waveNN-log.md`) and doesn't edit this plan's
  Status table or decisions. Those change only in small docs PRs, so
  waves landing close together don't conflict.

## Wave 5 log

Four lanes were built in worktrees and merged into `ux/burndown-2026-11` with
no conflicts. Each lane was reviewed separately, and the review fixes were
merged on top.

- **Integration fixes:** the CI contracts step caught two ratchets.
  - `build_context_and_messages` grew past its 821-line ceiling. The
    `history_selection` imports moved to module level and the Continue strip
    moved into `_history_for_request`, so the function is back at 821.
  - `bump_note_version` grew the CharactersRAGDB surface. Callers now use
    `db.note_store.bump_note_version`. The private-member ceiling went from 551
    to 553, with the reason recorded in the baseline.
- **Lane choices accepted during integration:**
  - Continue whitespace: a continuation that starts with whitespace replaces
    the saved trailing whitespace; otherwise the saved spacing is kept.
  - Role-play steering is offered only where the server accepts it, which
    means before a character chat is saved and in temporary chats.
  - The fallback chat title uses server local time with its zone.
  - `continue` recovery records are forward-only: an older bundle refuses that
    conversation's recovery list until the record is opened or dismissed.
  - Tag and folder edits advance the note version. With semantic indexing on,
    that also re-embeds the note.
- **Pre-existing failures seen locally, unchanged by this wave:**
  - `chat-document-processing.test.ts` "reconstructs upload files" (a jsdom
    Blob).
  - `test_chat_service_streaming_tool_autoexec.py::test_a_stream_dropped_before_any_output_is_refunded_and_writes_no_row`
    (times out on the base too).
  - `test_merge_queue_gate_workflows.py` needs a `python` on PATH with
    `defusedxml`.
  - `TutorialRunner.real-joyride.test.tsx` can log an unhandled "window is not
    defined" under heavy load. The cause is react-joyride's own scroll, which
    updates the popper 10 ms after its animation ends.

### Follow-ups from Wave 5

- **Chat:**
  - The full-page Playground has no Stop on the pending reply bubble
    (Wave 6, with CM-03 (b)).
  - Note backlinks have no "resolving" state; this waits on #3226.
  - Chatbooks import detects conflicts by title, so server-titled chats and
    voice fallback titles can collide.
- **Notes:**
  - Advance a note's semantic record without re-embedding when only its
    version moved.
  - `update_note` metadata-only bumps don't mark the note semantic-dirty.
  - The keyword link/unlink endpoints don't bump the version.
- **Contrast:**
  - Light status text on `/15` and `/20` tints is still below 4.5:1, and the
    derivation margin is thin (about 4.55). Derive to about 4.6, or move those
    classes to `/10`.
  - The light-mode `text-primary` shade is now darker than the primary fills;
    it needs a visual sign-off.
- **Shortcuts:** the side panel's Ctrl+E ("chat with current page") and the
  full page's Mod+E (Switch model) share a help label.

## Wave 6 log

The four lanes were built in the Wave 5 worktrees on new branches, merged into
`ux/burndown-wave6`, reviewed per lane, and their review fixes merged on top.

**Integration:**
- Lanes 6A and 6B both changed `NotesListPanel.tsx` and
  `useNotesListManagement.tsx`. The merge keeps 6B's search snippet in front
  of 6A's plain-text preview, and 6A's `oldestFirst` is folded into 6B's
  `NotesPageFetchOptions`. The OpenAPI fingerprint was regenerated.
- A Wave 5 regression was fixed: CO-03 removed the Composer pill, but
  `Playground.responsive-parity.guard` still required it. That guard reads
  source files and isn't in a CI shard, so it went unnoticed.
- The log test for unknown search sorts now only requires that nothing is
  logged at WARNING or above, because request logging echoes the query at
  INFO.

**Choices made during integration:**
- **Notes search:**
  - Unknown `sort_by` and `sort_order` values fall back to relevance and
    desc, with no 422.
  - Relevance pages end with `id ASC`, so paging is stable.
  - `include_snippets=false` skips the excerpts.
  - Note text can't forge a highlight.
- **Graph wording:** the English values of the existing keys were reworded:
  "Distance from focus", "Most items shown", "Rings" and the focus hint.
- **⌘K "New note":** opens `/notes?new=<nonce>`.
- **Notes list and Trash:**
  - Restore stays in Trash, and row Restore is disabled while a bulk run is
    active.
  - "Select all matching" pages oldest first and is capped at 1000.
- **Chat export:** JSON is `format: "tldw-chat-export"`, `version: 1`, with
  every message, and `images_omitted` when the chat has images. Markdown
  follows the newest path and says when alternatives are omitted.
- **Folders:** "Add to folder…" (one chat) shows and edits the chat's current
  folders.
- **Composer:**
  - The composer and Notes textareas keep the textbox role, with
    `aria-autocomplete`, `aria-controls` and `aria-activedescendant` on the
    textbox. `role=combobox` isn't allowed on a textarea.
  - ☰ in the phone Focus bar opens the chat list in a drawer, without
    changing the saved layout.
  - `/new` and `/prompt` are standalone. Any text after `/new` moves to the
    new chat, and `/prompt <text>` searches the picker.
  - Server commands are fetched when the slash menu first opens and are
    listed after the local commands.
- **AX-11:**
  - There is one polite log on the message rows, busy while a reply is
    pending or streaming, with one "Response complete" status outside it.
  - Hiding per-message chrome from the announced text was tried and
    reverted: it duplicated reply text in the DOM. It is a follow-up.
  - The empty log has no height, so the e2e checks for it use
    `toBeAttached()`.

### Follow-ups from Wave 6

- **AX-11 and AX-12:**
  - Keep the per-message chrome (name, time, toolbar) out of the announced
    text.
  - Verify the log and busy handling and the textbox autocomplete pattern
    with NVDA+Chrome and VoiceOver+Safari.
- **XP-06 slice 2:** recent items for an empty query, "Create note <q>", and
  Enter in the note title moving to the body. Also: the extension's options
  layout passes no palette content providers.
- **Chat export:** offer images (`include_images`) as an option.
- **Flaky locally under load:** `MessageActionsBar.real-popover.test.tsx`,
  which passes alone.
- **Waiting on owner decisions:**
  - NL-11 Graph cap and filters (decision 15);
  - moving notes search above Views (decision 16);
  - Undo for bulk delete (decision 8).

## Wave 7 log

The four lanes were built in the Wave 5 worktrees on new branches, from the
Wave 6 head. They were reviewed per lane (two reviewers each), and their
review fixes went on top. The lanes were then merged into
`ux/burndown-wave7`.

**Integration:**
- **Lane 7C commit order:** its `UndoOutcome` export was moved ahead of the
  commits that import it, so every commit compiles. The tree is unchanged.
- **Lane 7D conflicts:**
  - 7D conflicted with 7A in the English locale files, and with 7C in the
    side-panel header and its test.
  - The header keeps 7D's shared `openOptionsRoute` and 7C's "Flashcards"
    name.
- **Note chip:** the remove button uses 7A's composer size tokens.
- **Side-panel strings:** two strings 7D no longer reads ("Web Search",
  "Knowledge Search") now say "Web search" and "Search & Context". 7A's
  one-name guard allowlists only the /knowledge page title.
- **`getNote`:** it lives only on the Notes domain client. A delegating copy
  on `TldwApiClientBase` failed the client ownership guard.
- **Dev merges (2026-11-22):** dev @ cee4433eb2 is merged in. It brings
  #3526, the ChaCha owner-scope work (TASK-13950.23) and the first
  CharactersRAGDB shrink (TASK-13950.22). The only conflict was the OpenAPI
  fingerprint, which was regenerated from the merged tree.
  - Wave 7 was built on an earlier Wave 6 head, so this also brings Wave 6's
    CI fixes: the NL-05 selection reset now happens during render, and the
    XP-06 test waits longer.
  - The frontend tests were rerun under Node 20, the version CI uses. Before
    the merge, the NL-05 Notes → Trash → Notes test failed there.
  - Dev @ 37cc558814 (#3557, TASK-13950.22 c2) followed. It moves the note
    and keyword stores onto ChaChaContext. The only conflict was the two
    keyword-token filter calls in `note_store.py`: dev's
    `self._ctx.map_table(...)` with Wave 7's `required_tokens` argument.
- **CI fixes on #3559 (2026-11-22):**
  - The real-server cockpit spec opens the Tools tray before it checks the
    MCP control. Its CC-08 update closed the tray after the web-search step,
    and the MCP control lives in the tray. It was rerun locally against a
    live server: 6 passed, and the check fails the same way as CI without it.
  - pre-commit's whitespace nits in `note-mentions.ts` and `ocr.ts` are fixed.

**Choices made during review and integration:**
- **Delete and Undo (7C):**
  - Soft deletes of notes, chats and side-panel tabs no longer confirm.
  - They get one inline Undo that stays until it is used, dismissed or
    replaced, and that reports what was actually restored.
  - The side-panel bulk delete still confirms when any selected tab has no
    server chat (local-only or Temporary).
  - Moving the open note to Trash saves its unsaved edits first.
- **XP-11:** off `/chat` the sidebar keeps navigation and settings, under one
  name ("Menu"), and reads no chat history. The mobile drawer is named to
  match.
- **CC-10 (7A):**
  - QA search never generates an answer.
  - "Generate answer" re-runs the searched query with the answer settings
    chosen at click time.
  - The button sits in the results header and moves focus to the answer.
  - The "Enable generation" switch no longer hides those answer settings.
- **Short viewports (7A):**
  - The transcript floor is `min(42dvh, 45%)`, and the dock floor is 4.5rem.
  - A rail panel saved open isn't restored there.
  - The overlay rail stops above the dock. Closing it keeps the other rail
    closed.
- **NL-11 (7B):**
  - A tag or source filter shows exactly its notes, with no one-hop
    neighbours.
  - Graphs with no focus note get 4 links per node.
  - A lower `NOTES_GRAPH_MAX_NODES` or `_MAX_EDGES` shrinks those budgets.
    Values of 0 or less count as unset.
  - "Linked notes only" reads `has_note_links` from
    `include_link_status=true`, computed before pruning. Similarity
    suggestions don't count as links.
- **Tag match (7B):** "Any" means required AND (any picked tag). A picked tag
  the view already requires satisfies it.
- **"@" and `/note` (7D):**
  - A note attaches to one message: the chip clears after a send or a queue,
    and a failed send keeps it.
  - Notes are sent even with file retrieval on, as a labelled, fenced block.
  - An unpicked `/note …` isn't sent.
- **XP-09 (7D):**
  - In the extension, "Open in full page" always opens the extension's page,
    with the chat and the draft.
  - A configured WebUI gets its own "Open in WebUI" item in Tools, which
    carries the draft only.
  - The web-hosted panel keeps the WebUI hand-off.
- **XP-12 (7D):** the side panel's "Tools" ends with a "More tools" group
  (Images, Advanced, Quick ingest, Open in full page), matching the full page.
- **XS-15 (7D):** the textarea and Send always stay in view, which outranks
  the 60% conversation target.
  - The optional dock content scrolls above them.
  - Side-panel controls are 32px on a fine pointer and 44px on a coarse one.
  - Measured on `/__debug__/sidepanel-chat`. Send was hidden in 26 of 27
    states before, and is visible in all 27 now. At 600px tall, the Pro
    composer takes 64–71% of the panel.

**For the owner:**
- **Pro side-panel composer:** a conversation share near 60% needs a shorter
  composer: a one-row control row, or the Send-row extras moved into Tools.
- **Persona on chat surfaces:** Persona-vs-Character labels were left alone.
  Removing the word would merge two kinds of reply source.
- **Extension name:** the extension name and the toolbar title are still
  "tldw Assistant", because renaming them changes the Chrome Web Store
  listing.
- **"Avatar settings":** the dialog also holds the conversation's Persona
  settings.
- **Modes:** it has one entry while Compare is hidden (D4). Hide it until
  Compare returns?
- **Short viewports:** at 500px tall or less, Send sits beside the textarea.
  This is close to the dropped D10.
- **"More tools":** the full page's overflow menu keeps that name and icon.
- **Side-panel QA search:** the shared Search & Context panel also makes the
  answer opt-in there.
- **Other theme presets:** they keep two light text tiers. Decision 9 was
  applied to the default preset.

### Follow-ups from Wave 7

- **Graph recency filter:**
  - Not built: `time_range` on `GET /notes/graph` is documented but can't be
    reached, because a nested `Query()` model returns 422.
  - It needs a flat parameter, and a seed query for libraries over the cap.
  - Filed as #3558.
- **Graph build:** `generate_graph` still runs on the event loop. The
  suggestion routes show the `run_in_threadpool` plus
  `release_context_connection` pattern.
- **NL-12:** only the Wave 7 slice is done (keep Inbox, drop the Captured
  chip, tag match). The segmented Notes/Trash control and the View select
  remain.
- **Saved filters:** they allow 25 tags, but the server caps each token list
  at 20, so a filter with 21 or more tags gets a 400. This predates Wave 7.
- **Older servers:** they ignore `required_tokens`, so Inbox or a saved filter
  plus "Any" of two or more tags widens to OR there. That is no worse than
  before.
- **AX-06:** an app-wide announcer for antd toasts.
- **Undo toasts:** Flashcards, WorldBooks, Watchlists and the Notes bulk-tag
  Undo still use the 8 s Undo toast.
- **XP-11:** the Notes Dock icon, the "Quick note" label and "Archive" →
  "Notes".
- **7D leftovers:**
  - carrying a draft into a new Character or Persona chat;
  - a client-side Notes permission check (the picker uses the `hasNotes`
    capability);
  - trimming the note list and search payloads, which needs a backend content
    flag.
- **Locale mirror:** `public/_locales/en/sidepanel.json` drifts about 435 lines
  from `assets/locale/en`.
- **`MessageActionsBar.real-popover.test.tsx`:** "opens a native button
  Popover as an independent trigger fixture control" now fails when run
  alone. It fails on the Wave 6 branch merged with dev as well, so it is not
  from Wave 7.
- **Real-server gate:** the advisory /chat real-server cockpit gate
  (`e2e:chat-cockpit:real:focused`) wasn't run locally. It needs a live
  server.

## Wave 8 log

The three lanes were built in their own worktrees (`.worktrees/bd8-lane-a`,
`-b`, `-c`) from the Wave 8 plan commit. 8A was reviewed by one reviewer, 8B
in two halves (backend and docs, then frontend), and 8C by one reviewer. Their
review fixes went on the lanes. The lanes were merged into
`ux/burndown-wave8` in the order 8A, 8C, 8B, with no conflicts.

**Review fixes:**
- **8C:** a question that was never sent could stay in the transcript. This
  happened when the turn ended (a Stop, or a failed first load) between the
  start of the new chat's quiet load and the draft bind, because the turn's
  view setters retire in that window. The question is now removed from the
  message store by identity. The early question and the quiet load apply only
  to a new server chat or a ready chat; a local create and an unloaded
  existing chat behave as before.
- **8B, server side:**
  - Instructions go only on a plain chat's Retry; a character Retry with
    instructions gets 409.
  - Blank instructions get 422.
  - The check after moderation also compares the instructions' content.
  - ADR-068 says the capability flag is the fail-closed guard, and B02 points
    at the amendment.
- **8B, frontend:**
  - "Review saved question" shows only where the server can answer it.
  - A Stop after whitespace-only output counts as before any text.
  - Plain chats get plain wording for settings refusals, and the side panel
    gets a specific reason.
  - Selections with saved system rows, error rows, or reasoning the server
    can't keep stay client-settled.
  - Smaller changes: a double-click guard, accessibility fixes, and a leaf
    module for the store-free rules.

**Choices made during review and integration:**
- **A failed first-send create:** the question leaves the transcript. Its
  text stays in D7 P4's "Server save unconfirmed" recovery, not the composer,
  as on dev. Sending again from the same draft is refused, and a new chat
  could duplicate the server chat. The scope's "restores the composer text"
  was wrong.
- **The 300 ms delay:** only the plain "Loading selected history" panel waits.
  Error, pending, unsupported and recovery panels still show at once.
- **Plain Retry instructions:** the same set the client-managed recovery Retry
  reviews, in the same order. That is the default non-RAG prompt when no
  prompt is selected, then the temporary system prompt or the selected prompt;
  the full page adds the output-formatting appendix. Overlay, actor and
  web-search contexts are refused.
- **The side panel:** tested at hook level only; there is no side-panel
  harness.
- **8C in the side panel:** the side panel's plain first send in a new chat
  also gets 8C's early question, quiet first load and 300 ms loading delay.
  It shares `normalChatMode` and `HistorySelectionReview`, and `useMessage`
  sets `createServerChat`. A hook test covers it.

**Integration:**
- **An edited question stopped before its reply (8A with 8B):** after a Stop,
  `recover` followed the edit's capture, a selection revision that is never
  mounted. The page fell back to the original question, and only a reload
  showed the edited one. It now follows from the mounted view, as the turn's
  own follow does. Tests cover a Stop with no output, two whitespace-only
  first chunks, and a provider failure after admission. Each keeps the edited
  question and retries it through existing input.
- **The early question and a server-settled Stop (8B with 8C):** there is no
  flash. `recover` starts the follow before the pipeline's cleanup, and that
  cleanup is fenced off. A test records every published transcript and checks
  the question never drops out.
- **The test server's refusals:** they now have the server's real shape (an
  edit-target refusal, and a new stale-tip refusal on completions).
  Playground tests drive both through the real bgStream → TldwChat wrapping.
- **Side panel:** hook tests show a side-panel edit is server-settled, and a
  wrapped 409 is refused with the edit kept.
- **The model after a reload:** an edited reply keeps its model badge (CM-04
  (1)).
- **Native refusals:** a refusal is read only from the response the request
  got. The cause walk stops at the first error with an HTTP status.
- **The wave-level review:** it found that a plain Retry sent its instructions
  without filling in placeholders such as `{model}` and `{current_year}`. They
  now go through `systemPromptFormatter`, as an ordinary send does. It also
  polished the refusal wording per surface, with one alert at a time, and
  documented ADR-068's 422 and 403.
- **Dev merge (2026-11-23):** dev @ 4ebcd9ea64 (#3569, #3512) is merged in.
  The only conflict was the OpenAPI fingerprint, which was regenerated.

### Follow-ups from Wave 8
- **Plain native Retry, Regenerate and Continue:** they go through the
  character settings validator, which refuses settings an ordinary plain send
  accepts (topK, seed, minP, numCtx, thinking, historyMessageLimit, Auto model,
  client tools). Plain Regenerate and Continue also drop the default non-RAG
  prompt. Filed as #3608.
- **"Server save unconfirmed" during a slow first send:**
  `createChatWithRecovery` writes the recovery record before the create, so
  `ChatDraftRecovery` shows it while a live turn owns the create. This
  contradicts CM-14's calm first send and touches frozen P4 files. Filed as
  #3609.
- **Stopping a Retry before its first token:** it shows an "Aborted" error
  bubble and "Could not retry…". This is pre-existing in the shared send.
  Filed as #3610.
- **A Stop during the turn's selection read:** it shows a raw
  `request_config_scope_changed` notification.
- **After a successful Retry:** the earlier "Reply not confirmed" card keeps
  its reload wording.
- **CM-04 (3):** sources at server settlement (size M, needs a design note).
- **Saved system and error rows in the server's model context.**
- **The test harness:** make `nativeCompletion: true` the default.
- **Side panel, plain Retry refusals:** the side panel shows only the review's
  inline alert, with no toast. Character Retry did the same before Wave 8.
- **Side panel, switching tabs during a first send:** a tab snapshot might keep
  the early question after it is withdrawn. Not verified.

## Wave 9 log

Lane 9A (XP-16) and lane 9B (AX-19) were built in `.worktrees/bd8-lane-b`
and `-c`. 9B is the last four scripted smooth scrolls (KnowledgeQA and
Research Workspace), which Wave 5 left for #3435 and #3071; the guard has no
allow-list any more. Both lanes were rebased straight onto dev, with no merge
commits, so the queue's rebase keeps them as they are.

**XP-16 rows** (G20 in `retriage-ext-perf-a11y.md`):
- **auth/me on /notes: fixed.** The ratchet runs single-user, where the
  bootstrap makes no auth/me, so the measured pair was the graph check and
  the title-settings gate, not the bootstrap and the graph check.
  `verified-principal-reuse.ts` keeps the last auth/me result for 10 s and
  hands it back only to a caller that opts in [25–27], for the same server,
  auth mode, org and credential and the same stored-auth generation (#3435's
  signals, now counted in `authStorage.ts`). A logout, even one during the
  request, a failed auth/me and `tldw:auth-principal-changed` forget it.
  Cookie sessions, hosted mode and the extension never reuse. The bootstrap
  and the 401 logout decision stay uncached.
- **users/me/profile on /chat: fixed.** The composer and the default
  Character share one pending read per verified owner scope
  (`profile-preferences-read.ts`). Reads are never merged across owners or
  scopes, and a profile write drops pending reads before and after it.
- **config/providers on /chat: already fixed on dev.** The provider-status
  cache (TASK-13511) leaves only one way to a second request, an account
  change during load. It didn't happen in any measured load, dev included.
- **persona/profiles: StrictMode only.** It is gone in a production build.
- **buddies and buddies/attachment:** an attached Buddy was read twice on
  mount because the poll effect depended on `loadedScope`; it is a ref now.
  The ratchet's entries are StrictMode only (no attachment in its seed).

**Review fixes** (first review, "with fixes", no cross-user leak found):
the logout-in-flight epoch, forgetting on a failed check or a principal
change, dropping pending reads after a write, org, server and runtime-key
tests, and `structuredClone` for the kept principal. Its other finding, an
extra auth/me on multi-user /chat, became decision 27.

**Second review:** media-reader navigation jumps (`applyMediaNavigationTarget`)
now honour reduced motion. The AX-19 guard also catches a smooth literal in a
conditional `behavior:` value or a `ScrollBehavior` helper, so ContentViewer's
read-along scroll and the media review card jump now ask
`smoothScrollBehavior()` too. The composer drops its shared profile read after
a PATCH as well as before it, a verification from an older stored-auth
generation no longer replaces a fresh one, and every caller of the shared
preferences read gets its own copy.

**Request budget** (`next dev`, single-user, 5 loads per page per side, all
identical; production build on the branch, 3 loads):

| Entry | dev | Wave 9 | Production |
|---|---|---|---|
| /notes total | 20 | 19 | 16 |
| /notes duplicate auth/me | 1 | 0 | 0 |
| /chat total | 21 | 20 | 17 |
| /chat duplicate users/me/profile | 1 | 0 | 0 |
| /chat duplicate config/providers | 0 | 0 | 0 |
| persona/profiles, buddies, buddies/attachment (each page) | 1 each | 1 each | 0 |

The baseline drops the two fixed entries and the stale config/providers
entry, and lowers both totals. The StrictMode-only entries stay.

**Gates:** shared lint (0 failures), web-app `tsc --noEmit`, Vitest on 243
related files (6685 passed, 1 skipped), web `auth*` tests (26), and the
request-budget spec on the branch (2 passed).

**Queue eviction and rebase (2026-12-03):** the queue removed #3953 on
12-01 because pre-commit's end-of-file check failed twice: the media
navigation test ended with an extra blank line. Dev had also moved 606
commits, and three files conflicted.
- **TASK-15856 (8c54d1ff9b)** has the composer read the profile again
  when its surface becomes active. The composer now asks the shared
  owner-scoped read for a fresh read on activation, so it can't be handed a
  read that started earlier (`readScopedProfilePreferences(scope,
  { fresh: true })`); readers that start after it share it.
- **TASK-15791 (2e3ba1f620)** added an explicit browser-principal check for
  ACP. That check is always verified afresh and never reuses a recent
  verification.
- The enabled hook no longer reads while its own write is pending, so its
  during-write test now starts that read from the variant hook.

Gates after the rebase:
- pre-commit over the branch range;
- web `tsc --noEmit`;
- shared lint (0 failures);
- Vitest on the 14 touched directories: 850 files, 12102 passed, and 1
  failure that fails the same way on dev (`ViewMediaPage.permalink`, "shows
  failed permalink recovery before any record is selected");
- web authStorage tests (17).

Request budget after the rebase (one run on each side): /notes 21 on dev
and 20 on Wave 9, /chat 22 and 21. Both pages, on dev and on the branch, now
repeat `GET /api/v1/notifications/unread-count`. The baseline doesn't list
it, so the ratchet fails on dev too. It comes from dev, not Wave 9 (see the
follow-ups).

### Follow-ups from Wave 9
- **Single-user request coalescing:** `bgRequest`'s single-user coalescing
  scope doesn't separate API keys, so two in-flight reads with different keys
  can merge. The key write and the account-change abort close it in
  practice. Pre-existing; reuse keeps the result for up to 10 s.
- **The StrictMode-only baseline entries:** remove or annotate them, now
  that a production build shows they don't happen there.
- **Multi-user /chat auth/me:** measured by code reading only (about 3 → 1);
  the ratchet runs single-user.
- **Extension composer auth/me:** the extension binds no stored-auth
  generation, so nothing is reused there, and the composer's read now
  resolves its scope through `resolveServicePromptScope()`. A multi-user
  composer mount adds one auth/me. The side-panel form also mounts the
  default Character, so its total is unchanged; `ComposerStyleSettings` on
  its own is +1.
- **Repeated unread-count on /notes and /chat (dev, found 2026-12-03, #4270):**
  `GET /api/v1/notifications/unread-count` now runs twice in the first
  load, 0.2 s apart. The first call finishes before the second starts, so
  `bgRequest` doesn't merge them. The request-budget ratchet fails on dev
  because of it. Fix it rather than add it to the baseline. Suspects: the
  notification subscription changes in 1c50e2b79e and f1651dbe37.
- **`ViewMediaPage.permalink` fails on dev** (#4271; locally, Node 20): "shows
  failed permalink recovery before any record is selected" never finds
  `media-detail-fetch-error`.

## Wave 10 log (backend)

The wave was scoped on 2026-12-10 against dev `5dc32728de`
(`2026-11-12-ux-burndown/wave10-notes-scope.md`). The owner's ADR-142 work
(#4401) had fixed part of every item. Decisions 28–32 were answered the
same day, and the backend lanes went first [30]. They landed in #4529 on
2026-12-11.

- **10A, NL-06** [28, 32]:
  - **Tombstones.** A purge publishes an id-only Sync v2 tombstone,
    unless Sync already tombstoned the note at trash time. Every purge
    path goes through `core/Notes/trash_purge.py`: REST, Empty Trash,
    MCP and the job.
  - **Never blocking.** A blocked dataset, a note another dataset holds,
    or a tombstone that never applied doesn't stop a purge the user asked
    for (Q8). The job defers such a note instead.
  - **Concurrent edits.** When the log holds the note live, the tombstone
    is captured against the state that was checked, and the row is purged
    at the tombstone's revision. A device edit in between gives 409 or a
    skip.
  - **Retention job.** The 30-day job lives in
    `services/notes_trash_purge_service.py`. Trash that existed when it
    first ran gets 30 days from then; the marker is
    `Databases/notes_trash_retention.json`, written once.
  - **API.** The Trash list reports `trash_retention_days`, and Empty
    Trash reports skipped and failed counts. Both routes run off the
    event loop.
  - **Docs.** ADR-142 gains an amendment recording decisions 28 and 32.
- **10B, NL-10** [13, 29]:
  - **Migration.** SQLite 91→92 and Postgres 97→98 add `pinned_at` to
    notes and conversations.
  - **Endpoints.** `PUT` and `DELETE /notes/{id}/pin`, and
    `POST /notes/pins/import`.
  - **Sorting.** `pinned_first` on list and search. The pinned group
    keeps the requested sort.
  - **Version.** A pin changes neither the version nor `last_modified`.
  - **Restore.** Restore reports the pin a trashed note kept.

**Reviews:**
- One per lane, both "with fixes":
  - NL-06: a device edit lost to a purge, and one note stalling an
    owner's retention (both reproduced). The review also raised the
    first-run purge, which became decision 32.
  - NL-10: the order inside the pinned group.
- A re-review of the fixes found that a tombstone that never applied
  blocked the user's purge.
- All fixed with regression tests.

**Gates:** Python 3.12 with local Postgres; the counts are in the PR.
Every remaining failure fails on dev in the same environment, and the
lint ratchets' failure output is identical on both trees.

**OpenAPI:** the fingerprint checked in on dev doesn't reproduce in a
local Python 3.12 environment, so the regenerated sha also carries dev's
existing drift.

### Follow-ups from Wave 10 (backend)
- **Frontend lanes (10C–10E), after the #3132 drafts:**
  - the pins UI, which detects support from the `pinned_at` key and
    imports local pins once per device;
  - the Trash notice and confirm copy (`sync_tombstone_published`,
    `trash_retention_days`);
  - the Chat ↔ Notes items, NO-03 and the XP-04 fix.
- **Known limits:**
  - A change made outside the Sync log between the row check and the
    tombstone's projection would be overwritten. No such path exists
    today.
  - The grace marker is per host and needs hard links in `Databases/`.
  - On Postgres the job opens owners who have no notes.
  - While a dataset stays blocked, the job defers notes indefinitely. It
    warns once a note is past twice the window.
- **Pins:**
  - Note import ignores an exported `pinned_at`.
  - The Sync v2 pin domain lands with #3182.
  - `conversations.pinned_at` is unused until Wave 11.

## Status

| Wave | Status |
|---|---|
| 5 | Landed (#3461, 2026-11-13) |
| 6 | Landed (#3526, 2026-11-22) |
| 7 | Landed (#3559, 2026-11-22) |
| 8 | Landed (#3611, 2026-11-30); the rest moved to Waves 9–12 |
| 9 | Landed (#3953, 2026-12-04) |
| 10 | Backend landed (#4529, 2026-12-11). Frontend (10C–10E) waits for the #3132 drafts [30]. Scope in `2026-11-12-ux-burndown/wave10-notes-scope.md` |
| 11 | Planned: after Wave 12 and the side-panel drafts (see "Waves 12–17") |
| 12 | Landed (#5050, 2026-12-13). Log in `2026-11-12-ux-burndown/wave12-log.md`. A fix from the review after landing follows in its own PR |
| 12b | TASK-16911: selected turns and saved context [37, 45, 48–50]. [Sources design](../Design/2026-12-xx-cm04-sources-at-server-settlement.md) awaits owner review. |
| 12c | Next: other writers [51–57], scoped in `2026-11-12-ux-burndown/wave12b-12c-scope.md`. |
| 13 | Landed (#4765, 2026-12-12). Log in `2026-11-12-ux-burndown/wave13-log.md` |
| 14 | Landed (#4812, 2026-12-13). Log in `2026-11-12-ux-burndown/wave14-log.md` |
| 15, 16 | Planned: after the #3132 drafts [30, 38] |
| 17 | Planned: the Sync v2 pin domain, after Wave 11 [36] |
