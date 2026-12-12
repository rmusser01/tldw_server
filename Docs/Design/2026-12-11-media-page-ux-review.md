# `/media` Page: UX/HCI Review (Live Build)

**Date:** 2026-12-11
**Build reviewed:** `origin/dev` @ `61000a9261` (after the ADR-143 remediation, `fff70990c7`, landed on 2026-12-05)
**Setup:** Next.js dev server on `:8080`, FastAPI on `:8000` (single-user mode) running against a copy of a real library with **951 live items** (907 documents, 27 PDFs, 16 videos, 1 ebook). A second backend on `:8001` served an **empty library** with its own jobs DB. Headless Chromium 159 was driven over CDP with Playwright 1.65. axe-core 4.11 checked the WCAG 2.2 AA tags.
**Personas:** Jordan (first-time researcher), Alex (power user), Sam (keyboard/screen reader, 390 px, 200% zoom, reduced motion).
**Evidence:** screenshots and axe JSON are in [`assets/media-ux-2026-12-11/`](assets/media-ux-2026-12-11/). Network and console captures are quoted inline. Anything seen only in code is marked **code-only, unverified**.

Environment notes:
- `dev` now needs Python 3.12 (`itertools.batched`), so the backend ran from `.venv-uat-latest-dev-20261023`.
- Run two backends with separate `JOBS_DB_PATH`. With a shared `Databases/jobs.db`, one server's worker processes the other's ingest jobs. That is a test-setup artifact, not a product bug.

---

## A. Persona summaries

**Jordan (first-time researcher).** The empty library is now clear. A "Get started — ingest your first content" card takes a URL, and the URL survives into Quick Ingest by click or Enter. After ingest, **Open in Media** opens the new item. Once the library holds even one item, though, the page switches to the rail layout, and there **the results list is 0 px tall** (F1). Jordan sees a wall of filters and "No media item selected — Select a media item from the left sidebar", but the sidebar shows no items. Two other states mislead Jordan: a search with no matches says "No media found. Use Quick ingest…" (F5), and the empty-library tour prompt says "Open a saved item".

**Alex (power user, 951 items).** The foundations improved. There is one list request per load, reading progress loads in one batch request, filters are URL-synced and survive reload, bulk selection holds across pages, bulk trash asks for confirmation and items can be restored, and j/k, ←/→ and `/` work. Five problems undo that work:
- The default view hides every result (F1).
- Bibliographic edits appear to vanish (F2). Alex re-enters them and stops trusting the editor.
- Losing the server makes the library look empty, with a prompt to ingest (F3).
- "Generate flashcards from content" lands on a CSV import screen (F4).
- Browser Back leaves `/media` instead of returning to the previous item (F8). The bulk selection is dropped when Alex goes Inspector → Compare → Inspector (F9).

**Sam (keyboard/screen reader, 390 px, 200%, reduced motion).** Reduced motion is honored globally, 200% zoom does not overflow horizontally, opening a result switches to the **Content** tab, and the shortcuts overlay traps focus and closes on Esc. However:
- At 390 px the results list is also 0 px (F1), and Tab puts focus on rows that cannot be seen (WCAG 2.4.11).
- Reaching the first result takes 29 Tab presses (F12).
- A permalink opens on the Results tab, not the linked item (F6).
- Result counts and find-in-content counts are never announced (F12).
- axe reports a critical `aria-required-children` on the Sections tree, `nested-interactive` on Compare rows, primary-text contrast of 3.1–3.6:1, and text-size buttons only 18–22 px wide (F10, F11).

### What works well (keep)
- **One** `GET /media` per load (the 307 duplication stays fixed) and **one** `POST /media/progress/batch` per page (the N+1 is fixed).
- Empty library: a distinct first-ingest card, the URL handed off to Quick Ingest ("Paste links, one per line"), then **Open in Media** → the item opens.
- URL-synced search and filters (`?q=Frankenstein&types=pdf&id=109`) survive reload. `/media/[id]/view` redirects and restores the item on desktop.
- Reading position is saved (`PUT …/progress percentage:50`) and restored to the same `scrollTop` on return.
- Bulk selection holds across pages (2 + 2 = 4). Bulk trash shows a confirmation that explains recovery, and items restore from Trash.
- Inspector: click, Enter and `j`/`k` all open the item. Compare: "Click or Enter to preview. Space on a checkbox selects." Checkboxes are named and tabbable.
- The Actions menu labels scope explicitly: "Chat with this media (full content)" vs "(RAG context)", "Ask this item (Knowledge QA)".
- Version history diff includes metadata changes. Document Intelligence is now lazy and opt-in.
- Reduced motion collapses all transitions and animations to 1e-5 s. No horizontal overflow at 720×450 (200%).
- Offline: a "Can't reach your tldw server" dialog offers Retry and Health & diagnostics. Item-load failures show "Unable to load this item… Retry".
- 0 console errors and 0 "Maximum update depth" warnings across the session (≈30 scripted sessions plus the 3-run loop probe).

---

## B. Heuristic scorecard (0–4, comparable with October's 22/40)

| # | Heuristic | Oct | Now | Δ | Main reason |
|---|---|---:|---:|---:|---|
| 1 | Visibility of system status | 2 | **1** | −1 | Results hidden by default (F1). Server loss reads as "No media found" (F3). Saved metadata shows "—" (F2). Counts not announced. |
| 2 | Match with users' language | 2 | 2 | 0 | Scope labels improved. Still "Media Inspector" vs "Library", stale "Multi-Item Review", "RAG context", and "Chunking/Vector" badges. |
| 3 | User control and freedom | 3 | **2** | −1 | Back leaves the page (F8). Selection is lost between views (F9). Collapsing Find media is the only way to see results. |
| 4 | Consistency and standards | 2 | 2 | 0 | Pointer and keyboard now agree. Inspector and Compare still have separate filter rails and selection stores. |
| 5 | Error prevention | 2 | 2 | 0 | Bulk trash now confirms. Invisible metadata saves invite duplicate re-entry (F2). |
| 6 | Recognition rather than recall | 2 | 2 | 0 | Filters are in the URL. Users must *know* to collapse Find media. The shortcuts overlay lists only 7 keys. |
| 7 | Flexibility and efficiency | 3 | 3 | 0 | j/k, ←/→, `/`, density, semantic and metadata modes, cross-page bulk. Offset by 29 Tab stops. |
| 8 | Aesthetic and minimalist design | 2 | **1** | −1 | The default view is a filter wall with zero visible results. Four columns leave about 360 px for reading (F14). Indexing status is shown twice. |
| 9 | Error recognition and recovery | 2 | 2 | 0 | The offline dialog and item Retry are good. The list misdiagnoses failure as emptiness (F3). |
| 10 | Help and documentation | 2 | 2 | 0 | Search syntax help, shortcuts overlay, tour, "Review a batch" hint. The tour prompt does not fit an empty library. |
| | **Total** | **22** | **19/40** | **−3** | The decline comes almost entirely from one layout regression (F1) plus status errors (F2, F3). Fixing F1–F5 should return about **25/40**; re-scored at **29/40** after all fixes (section G). |

---

## C. Status of prior findings

Sources: June UAT (`2026-06-14-media-page-uat-review.md`) and the October critique (`.impeccable/critique/2026-10-04T23-52-07Z__…md`). Only items that touch `/media` are listed.

| Prior finding | Status | Evidence (today) |
|---|---|---|
| June #1: list fetched ~10× via 307 redirect | **Fixed** (still) | `media-list-probe.mjs`: 1 × `GET /media?page=1…` on passive load |
| June #2 / required: one `/media/{id}/progress` per visible result (N+1) | **Fixed** | 0 per-item calls; 1 × `POST /media/progress/batch` per list (`media-loop-probe.mjs`: `progressRequests=0` ×3 runs) |
| June #3 / required: "Maximum update depth exceeded" in `MediaPageContent` | **Can't reproduce** | Loop probe 0/3. 0 occurrences in all console captures this session |
| June #4 / required: empty library and no-match look the same | **Changed (partly fixed)** | Empty library → distinct card ([e01](assets/media-ux-2026-12-11/e01-empty-library-desktop.png)). Search plus a filter → "No results match your filters" ([f03](assets/media-ux-2026-12-11/f03-no-match.png)). **Query-only** no-match still says "No media found. Use Quick ingest…" ([f04](assets/media-ux-2026-12-11/f04-no-match-query-only.png)) → **F5** |
| Oct P1 / required: URL typed in empty state lost when Quick Ingest opens | **Fixed** (Inspector) | Click and Enter both queue the URL ("1 source · https://example.com/ · Ready") ([e02](assets/media-ux-2026-12-11/e02-empty-url-handoff.png)). The empty Compare view was not retested |
| Oct P1 / required: narrow screens, results pane covers loaded content | **Changed** | Opening a result now switches to Content ([g03](assets/media-ux-2026-12-11/g03-mobile-390-after-open.png)). **New:** at 390 px the results list is 0 px ([g01](assets/media-ux-2026-12-11/g01-mobile-390-load.png)) → F1, and permalinks land on Results → F6 |
| Oct P2 / required: Inspector selection cleared on pagination | **Fixed** | 2 on page 1 + 2 on page 2 = "4 selected", "Move 4 items to trash" ([b02](assets/media-ux-2026-12-11/b02-bulk-page1-two-selected.png), [b03](assets/media-ux-2026-12-11/b03-bulk-page2-four-selected.png)). **New:** lost on Inspector↔Compare → F9 |
| Oct P1 / required: preview, selection, navigation differ under pointer and keyboard | **Changed (mostly fixed)** | Inspector: click = Enter = `j` → open. Compare: click and Enter both preview, and preview switches the shown item ([d01](assets/media-ux-2026-12-11/d01-compare-click-unselected.png)). **Still:** the "Open items" strip highlights item 1 while item 5 is previewed, and rows are `role=button` wrapping checkboxes (axe `nested-interactive` ×13) → F10 |
| Oct P1: bulk controls squeezed on narrow screens | **Changed** | The toolbar now sits above the header. With Bulk on, the results area is **69 px** at 1440×900 even with Find media collapsed ([b01](assets/media-ux-2026-12-11/b01-bulk-mode-on.png)) → F1 |
| Oct P1: comma-separated URL example | **Fixed (copy)** | The wizard now says "Paste links, one per line". Parser not retested (wizard scope) |
| Oct P2: Inspector bulk delete weaker than related flows | **Fixed** | Confirmation dialog "Move 2 items to trash · Media can be restored from Trash…", toast "Moved 2 item(s) to trash.", restore works ([b07](assets/media-ux-2026-12-11/b07-trash-confirm.png), [b09](assets/media-ux-2026-12-11/b09-trash-page.png)). No Undo in the bulk toast (acceptable) |
| Oct P2: unnamed comboboxes/checkboxes; small targets | **Changed** | Sort combobox is named "Sort by". Compare checkboxes are named and tabbable. **Still:** text-size buttons 18–22 px; new unnamed icon button in the metadata editor → F10, F11 |
| Oct P1/P2 wizard items (failed-item retry, invalid counts, duplicate URLs, saved-set continuation, overwrite preset, "defaults affect future items") | **Not retested** | Quick Ingest wizard scope, excluded by the brief |
| Oct P2: import monitoring exposes batch IDs | **Not retested** | "Recent imports (1)" appears after ingest. Not exercised further |

---

## D. Findings (ranked)

Severity uses NN/G: S1 cosmetic · S2 minor · S3 major · S4 catastrophe. Priority: P1 = first repair pass.

| ID | P | S | Finding | Steps → expected vs actual | Evidence | Root cause (`file:line`) |
|---|---|---|---|---|---|---|
| **F1** | P1 | **S4** | **The results list is 0 px tall at every common viewport (regression)** | Open `/media` at 1280×720, 1440×900, 1920×1080 or 390×844. Expected: result rows visible. Actual: the results scroller measures **0 px** (57 px at 2560×1440), and wheel scrolling over the rail does nothing. The only workaround is collapsing "Find media", which leaves ~4 rows. In Bulk mode it drops to 69 px. Tab focus lands on rows that are not visible (WCAG 2.4.11). The collapse state is not persisted, so the list is hidden again on every visit (e.g. after Trash → Back to Media). | [a01](assets/media-ux-2026-12-11/a01-load-desktop.png), [a02 after 10 wheel scrolls](assets/media-ux-2026-12-11/a02-rail-after-wheel-1440x900.png), [a03 collapsed](assets/media-ux-2026-12-11/a03-find-media-collapsed.png), [b01 bulk](assets/media-ux-2026-12-11/b01-bulk-mode-on.png), [g01 390 px](assets/media-ux-2026-12-11/g01-mobile-390-load.png). Measured: `1440x900 {"scrollerH":0,…"firstRowHittable":false}`. `media-uat-driver.mjs`: `[warn] results pane height :: 0px` | `Review/ViewMediaPage.tsx:1728-1729`: `fff70990c7` replaced `min-h-0 max-h-[25dvh] shrink-0 overflow-y-auto` with `shrink-0`, inside the `overflow-hidden` column at `:1618`. The results column `:1983-1990` is `flex-1 min-h-0` and collapses to 0. `useMediaViewPreferences.ts:265-266` computes `sidebarResults*MinHeightPx`, but `:1985/:1989` only emit them as `data-*` attributes and never apply them |
| **F2** | P1 | S3 | **Bibliographic metadata saves but never displays** | Item → Info → Edit → Author "Ux Reviewer" → Save. Expected: Author shows the new value. Actual: toast "Metadata updated", `PUT /media/1 {"author":…} → 200`, but the panel still shows "—". After reload it is still "—", and the editor reopens blank. DOI behaves the same, yet **Versions → diff shows "DOI: 10.1234/ux.review.2026"**. The DB has `Media.author='Ux Reviewer'` and `safe_metadata {"doi":…}` | [h03 after save](assets/media-ux-2026-12-11/h03-metadata-after-save.png), [h04 diff shows DOI](assets/media-ux-2026-12-11/h04-version-diff.png) | `Media/ContentViewerMetadataEditor.tsx:46-49,97-105` read `raw.author` / `raw.safe_metadata`. `GET /api/v1/media/{id}` (`endpoints/media/item.py:45`) returns neither (top keys: `media_id, uuid, source, processing, content, keywords, timestamps, versions, …`). **Needs an API change (see F)** |
| **F3** | P1 | S3 | **Server loss shown as an empty library** | Cut the API (requests to `:8000` refused) and page or search. Expected: "Can't load results — server unreachable · Retry". Actual: the dialog appears, but after Dismiss the rail reads "**0 / 0 · No media found. Use Quick ingest in the header… · Open Quick Ingest**" and stats say "Total 0" for a 951-item library. The dialog stays up after the server returns until Retry is pressed | [j02 after Dismiss](assets/media-ux-2026-12-11/j02-offline-after-dismiss.png), [j01b dialog](assets/media-ux-2026-12-11/j01b-offline-modal.png) | `Media/ResultsList.tsx:457-525` has no error branch (`results.length === 0 && !isLoading` → empty or no-match copy). The search error from `useMediaSearch` is not passed to it |
| **F4** | P1 | S3 | **"Generate flashcards from content" drops the source** | Item → ⋯ Actions → "Generate flashcards from content". Expected: Flashcards → Create with this item's text staged. Actual: navigation `…/flashcards?tab=importExport&generate_handoff=<token>` → `/flashcards?tab=importExport`. The **Transfer → CSV import** tab shows, with no mention of the item | [i05](assets/media-ux-2026-12-11/i05-flashcards-handoff-full.png). Nav chain captured live | `services/tldw/flashcards-generate-handoff.ts:214-217` builds `tab=importExport`. In `Flashcards/FlashcardsManager.tsx:288-312`, after the token is consumed the clean route keeps `tab=importExport` → `setActiveTab("importExport")`. The intent is rendered only in the Create tab (`:987-991`) |
| **F5** | P2 | S2 | **Query-only no-match uses the empty-library copy** | Search `zzzqqq-no-such-media-xyz` with no filters. Expected: "No results for '…' · Clear search". Actual: "No media found. Use Quick ingest in the header to add media…" plus "Open Quick Ingest". The same sentence appears for the offline case (F3) | [f04](assets/media-ux-2026-12-11/f04-no-match-query-only.png) vs [f03 with filter](assets/media-ux-2026-12-11/f03-no-match.png) | `assets/locale/en/review.json:301`: `mediaPage.noResults` holds the empty-library sentence. It is rendered by the no-match branch at `Media/ResultsList.tsx:514-520` |
| **F6** | P2 | S3 | **Permalink at 390 px or 200% zoom opens on Results, not the item** | Open `/media?id=1` at 390×844 or 720×450. Expected: the Content tab with the item. Actual: the Results tab (filters, 0 px list). The item is loaded but hidden behind an unselected tab | [g04](assets/media-ux-2026-12-11/g04-mobile-390-permalink.png), [g05](assets/media-ux-2026-12-11/g05-zoom200-720x450.png). Measured: `contentTabPressed:"false"` | `Review/ViewMediaPage.tsx:339`: `useState<1\|2>(1)` ignores the restored `?id` |
| **F7** | P2 | S3 | **Find in content: no highlight, find bar scrolls away, count silent** | Item 1 → Find → "prompt". Count "1/103", Enter → "2/103" and the content scrolls, but **no match is highlighted** in the default Auto view (0 `<mark>`), and the find bar moves off-screen (`y=-48`). The count is not in a live region | [c03](assets/media-ux-2026-12-11/c03-find-in-content.png) | Highlights exist only in the plain `<pre>` path (`Media/ContentViewer.tsx:1650-1653`, `hooks/useTranscriptDisplay.tsx:420`). The find bar sits inside the scroller (`ContentViewer.tsx:1395`). Count span `:1429-1436` has no `aria-live` |
| **F8** | P2 | S2 | **Browser Back leaves `/media`** | Search → open A → open B → Back. Expected: A (or the previous search). Actual: the previous app page (`/chat`). Forward returns to B | Captured: `after Back: http://localhost:8080/chat` | Item and filter URL syncs use `{ replace: true }`: `hooks/useMediaNavigationState.ts:514-521`, `Review/ViewMediaPage.tsx:1074-1077` |
| **F9** | P2 | S2 | **Bulk selection lost between Inspector and Compare** | Bulk-select 4 → "Open selection" (Compare shows 4) → Inspector. Expected: still 4 selected. Actual: Bulk is off, and turning it back on shows "0 selected". Compare still says 4, so there are two disagreeing selection stores | Logs: `after re-enabling bulk: 0 selected`, `compare view selected: 4 selected`. [b06](assets/media-ux-2026-12-11/b06-open-selection.png) | Inspector selection is component state (`hooks/useMediaSelection.ts:280-284` resets it). The view switch at `Review/ViewMediaPage.tsx:378-391` remounts it. Compare keeps its own store |
| **F10** | P2 | S2 | **Names and roles (axe + manual)** | Critical `aria-required-children`: Sections `role="tree"` contains `button` children. Serious `nested-interactive` ×13: Compare rows are `role="button"` wrapping a checkbox. The metadata editor cancel button is icon-only with no name. The Compare "Open items" strip highlights item 1 while item 5 is previewed | [axe-desktop.json](assets/media-ux-2026-12-11/axe-desktop.json), [axe-mobile-empty.json](assets/media-ux-2026-12-11/axe-mobile-empty.json), [d01](assets/media-ux-2026-12-11/d01-compare-click-unselected.png) | `Media/MediaSectionNavigator.tsx:258`; `Review/MediaReviewResultsList.tsx:140`; `Media/ContentViewerMetadataEditor.tsx:356-368` |
| **F11** | P2 | S2 | **Contrast and target size** | Dark `primary-strong` text on dark surfaces: **3.6:1** (active mobile tab "Results"/"Content"), **3.13:1** (Sections toggle), plus the pressed Bulk toggle (needs 4.5:1). Text-size S/M/L buttons are 19×21, 22×21, 18×21 px and adjacent (2.5.8). Clear-search is flagged by `target-size` | axe JSON above (`#3e6ae0` on `#171a1f`/`#1e2635`) | `assets/tailwind-shared.css:159` (`--color-primary-strong: 62 106 224` used as a text colour via `text-primaryStrong`, e.g. `ViewMediaPage.tsx:1590,1600`); `Media/ContentViewer.tsx:~1272-1300` |
| **F12** | P2 | S2 | **Status not announced; long tab path** | Search "DSPy" → the count changes to 3/3, but no `aria-live` region carries it (live regions held only "Notifications are active" and a keyword-suggestion count). From the search box, **29 Tab presses** reach the first result, with no skip link | Captured: `"live":["Notifications are active","0 exclude keyword suggestions available",…]`, `tabs from search to first result row: 29` | `Review/ViewMediaPage.tsx:1650-1653` (count span), `Media/ResultsList.tsx` header. No skip target exists |
| **F13** | P3 | S2 | **Redundant requests** | Typing fires the debounced search, then clicking Search sends the **identical** `POST /media/search` again, and Enter sends a third. Every item open requests `GET /media/{id}/embeddings/status` **twice** | Captured: `after typing only: 1 POST`, `after submit click: 1 POST` (same body). Driver: `"/media/142/embeddings/status:2"` | `hooks/useMediaSearch.ts:1179-1183` (`handleSearch` always refetches). Embeddings status: two callers in `ContentViewer` (code-only, unverified which) |
| **F14** | P3 | S2 | **Reading pane squeezed** | At 1440 px the content column is ≈360 px (≈45 chars/line) between the rail (400), Sections (256) and the Info drawer (310). A transcript's generated fallback lists one "section" per sentence | [c01](assets/media-ux-2026-12-11/c01-read-item1.png) | `Review/ViewMediaPage.tsx` layout; `Media/MediaSectionNavigator.tsx` (fallback) |
| **F15** | P3 | S1 | **Counter "1/20" for an off-page item** | `/media?id=1` (not on page 1) shows "1/20" with both Prev and Next disabled | [c01](assets/media-ux-2026-12-11/c01-read-item1.png) | `Media/ContentViewer.tsx:863` |
| **F16** | P3 | S1 | **Stats show "Words (visible) 0"** | Library tools → Library stats: "Words (visible) 0" for 20 items with content. The list payload has no word counts | [k01](assets/media-ux-2026-12-11/k01-library-tools.png) | `Media/MediaLibraryStatsPanel.tsx:32-42,73` (should render "—" when unknown) |
| **F17** | P3 | S1 | **Stale or contradictory labels** | Actions menu "Open in Multi-Item Review" (the view is now Compare). Compare cards say "Generate analysis in Media" while already in Media. Header "Media Inspector" vs i18n default "Media Library" | [i01](assets/media-ux-2026-12-11/i01-actions-menu.png), [b06](assets/media-ux-2026-12-11/b06-open-selection.png) | `assets/locale/en/review.json:193`; `Review/MediaReviewReadingPane.tsx:406,428` |
| **F18** | P3 | S1 | **Tour prompt in an empty library** | Empty library shows "New to this page? Open a saved item and inspect its content." | [e01](assets/media-ux-2026-12-11/e01-empty-library-desktop.png) | Tour trigger in the page shell (code-only, unverified) |
| **F19** | P3 | S1 | **Metadata mode keeps an ignored text query** | Switch to Metadata with "marsh" typed. The box still reads "Search media (title/content)", but nothing runs until a filter row is added ("Add at least one metadata filter") | [f02](assets/media-ux-2026-12-11/f02-metadata-mode.png) | `Media/SearchBar.tsx` / `FilterPanel.tsx` (code-only, unverified) |
| **F20** | P3 | S1 | **Unhandled rejection when the server drops (dev overlay)** | Server cut, open an item: the in-page "Unable to load this item… Retry" is correct, but `loadSelectedDetails` also leaks an unhandled `Failed to fetch` (Next.js dev overlay) | [j01](assets/media-ux-2026-12-11/j01-offline-open-item.png) | `hooks/useMediaNavigationState.ts:175` |

Dropped after re-test: "Chat with this media" once seemed to stay on `/media` after the toast, but on re-test it navigated to `/chat?media_handoff=…` and the composer held the content. Not reported.

---

## E. Quick wins (low effort, high impact)

1. **F1:** give the filter block back a bounded scroller (`min-h-0 max-h-[…] overflow-y-auto`), or apply the already computed `sidebarResults*MinHeightPx` as a style, so results always keep a minimum height. Add a Playwright layout spec that asserts the results pane is ≥ N px and the first row is hittable at 1440×900 and 390×844, in normal and Bulk modes.
2. **F5:** give the query-only no-match its own copy ("No results for '{{query}}'"). Keep the "Clear search" action and drop "Open Quick Ingest" there. This is a one-key locale change plus a ResultsList test.
3. **F4:** route the generate handoff to `tab=create` in `buildFlashcardsGenerateRoute`, which fixes every caller.
4. **F6:** start `mobileTab` on Content when the page boots with `?id=`.
5. **F3:** pass the search or list error to `ResultsList` and render an error state with Retry. Reuse the connection copy and don't fall through to the empty-library branch.

## F. Out of scope or needs a backend change

- **F2 (needs approval before backend code).** Proposal: make `GET /api/v1/media/{id}` also return `author` and the normalized bibliographic `safe_metadata` (`doi`, `year`/`publication_year`, `journal`/`venue`, `license`). The change is additive and backward compatible. The editor already reads `raw.author` and `raw.safe_metadata`, so no frontend change is needed beyond a regression test. A frontend-only workaround would read `safe_metadata` from `/media/{id}/versions?limit=1`, but `author` lives on the `Media` row and no read endpoint returns it.
- **Bulk writes.** Tagging 4 items sends 4 × `PATCH /media/{id}/keywords`, and adding to a collection sends 4 × `POST /media/collections/{id}/items`. At 100+ items this is slow. A `POST /media/bulk/keywords` endpoint, plus batch collection add, would make one request. No bulk endpoint exists today.
- **F16 (optional):** include `word_count` in list items, or keep the stat as "—".
- **Compare view convergence:** its separate filter rail and selection store (F9's root) belong to ADR-143's Horizon work. This review does not redesign `/media-multi` or Compare.
- **App-shell duplicate fetches** (not `/media`): `/persona/profiles` ×2, `/buddies` ×2, `/buddies/attachment` ×2 and `/notifications/unread-count` ×2 on every load.

---

## G. After the fixes: status and re-score

Every finding has a fix PR against `dev`, armed for the merge queue. Each PR has a test that failed before its fix and passes after, and was checked live on its own branch. The last check ran on a local integration branch: `origin/dev` plus all fix branches merged, on the live dev build at 1440 × 900 and 390 × 844, against the same 951-item library. Screenshots are in [`after/`](assets/media-ux-2026-12-11/after/).

| Finding | PR | Evidence after the fix |
|---|---|---|
| F1 Results list 0 px | #4658 | The results scroller went from 0 to 325 px at 1440 × 900 and 390 × 844, and to at least 200 px in Bulk mode. On the integration build the first of 20 rows is visible and hittable on load. [f1-1440](assets/media-ux-2026-12-11/after/f1-1440-load.png), [f1-390](assets/media-ux-2026-12-11/after/f1-390-load.png) |
| F2 Metadata saves but never shows | #4699 | `GET /media/{id}` now returns `author` and `safe_metadata`. Author and DOI show after a reload, after opening from the list, and after Save (before: "—"). [f2](assets/media-ux-2026-12-11/after/f2-metadata-after-save.png) |
| F3 Server loss shown as an empty library | #4672 | "Couldn't load media … Retry". Retry restores 20 / 951 (before: "No media found…"). [f3](assets/media-ux-2026-12-11/after/f3-offline-after-dismiss.png) |
| F4 Flashcards handoff drops the source | #4667 | Lands on Create with the media content as the generate text (before: Transfer → CSV import). [f4](assets/media-ux-2026-12-11/after/f4-flashcards-handoff.png) |
| F5 Query-only no-match uses the empty-library copy | #4672 | "No results for “…”". Clear search and Open Quick Ingest are unchanged. [f5](assets/media-ux-2026-12-11/after/f5-no-match-query-only.png) |
| F6 Phone permalink opens on Results | #4682 | `?id=` at 390 px opens on Content. [f6](assets/media-ux-2026-12-11/after/f6-mobile-permalink.png) |
| F7 Find shows no highlight | #4706 | 103 of 103 matches are highlighted (before: 0), the find bar stays pinned, and the count is in a polite live region. [f7](assets/media-ux-2026-12-11/after/f7-find-highlight.png) |
| F8 Back leaves `/media` | #4682 | `/chat` → `/media?id=109` → `j` → Back returns to `/media?id=109` (before: `/chat`). |
| F9 Selection lost between views | #4688 | Select 2 → Open selection → Inspector keeps 2 selected. Compare is now `?view=compare` on the same page. [f9](assets/media-ux-2026-12-11/after/f9-selection-after-compare.png) |
| F10 Names and roles | #4713, #4718 | No `role="tree"`, the Cancel button has a name, and the Open-items strip follows the preview. Compare rows are no longer buttons that wrap checkboxes (13 → 0 `nested-interactive`). [f10](assets/media-ux-2026-12-11/after/f10-compare-row-button.png) |
| F11 Contrast and target size | #4713, #4759 | Dark `text-primaryStrong` is now 4.7:1, and the S/M/L and clear-search targets are 24 px. #4759 fixes the two Compare nodes from the original scan (3.36:1 and 4.04:1) and makes a card's capped content box keyboard-scrollable. |
| F12 Status not announced; long Tab path | #4713 | "Showing 20 of 951 items" is in a polite live region. From the search box, 3 Tabs, Enter on "Skip to results", then 3 Tabs reach the first result (before: 29 Tabs). [f12](assets/media-ux-2026-12-11/after/f12-skip-link.png) |
| F13 Redundant requests | #4730 | Typing, Search and Enter send 1 search request (before: 3). A permalink sends 1 status request. |
| F14 Reading pane squeezed | #4751 | The content column is 712 px at 1440 (before: 392). The inspector starts closed below 1600 px. A 30-minute transcript lists 25 minute blocks (before: 500 sentences). [f14](assets/media-ux-2026-12-11/after/f14-reading-width-1440.png) |
| F15 "1/20" counter for an off-page item | #4682 | The counter stays blank until the item is in the result list (before: "1/20"). |
| F16 "Words (visible) 0" | #4738 | Shows "—" (Unavailable) when no item reports a count. |
| F17 Stale labels | #4738 | "Open in Compare" everywhere, and "Open item to generate analysis". The h1 default is "Media Inspector". [f17](assets/media-ux-2026-12-11/after/f17-actions-open-in-compare.png) |
| F18 Tour prompt in an empty library | #4738 | The prompt waits for a result row (`promptTarget`). Evidence is the red-to-green test. A live empty-library capture was abandoned after three harness failures. |
| F19 Metadata mode ignores the query | #4742 | The box reads "Narrow metadata matches by title/content", and a hint asks for a metadata filter first. [f19](assets/media-ux-2026-12-11/after/f19-metadata-mode-hint.png) |
| F20 Unhandled rejection when the server drops | #4672 | Opening an item offline logs 0 runtime errors. The inline "Unable to load this item… Retry" is unchanged. |

**axe (WCAG 2.0/2.1/2.2 A and AA rules), integration build, dark theme**

| State | Before | After |
|---|---|---|
| `/media` load | 0 | 0 |
| `/media?id=1` item open | 2 nodes (critical `aria-required-children`, contrast) | **0** |
| Compare (`/media?view=compare`), 2 items selected | 15 nodes (13 `nested-interactive`, 2 contrast) | 3 on the integration build (the 2 contrast nodes plus 1 `scrollable-region-focusable`, which is newly visible once a card shows long content) → **0** with #4759 (its Playwright spec is red on `dev` with those 3 nodes and green with the fix) |

### Re-scored heuristics

| # | Heuristic | Oct | Dec 11 | After | Why |
|---|---|---:|---:|---:|---|
| 1 | Visibility of system status | 2 | 1 | **3** | Results visible (F1). Server loss reads as an error (F3). Saved metadata shows (F2). The count is announced (F12). Indexing status is still shown twice. |
| 2 | Match with users' language | 2 | 2 | **3** | One name for each view (F17). Distinct no-match copy (F5). Time-labelled transcript sections (F14). "RAG context" and the "Chunking/Vector" badges remain. |
| 3 | User control and freedom | 3 | 2 | **3** | Back stays on `/media` (F8). The selection survives Compare (F9). Find media no longer has to be collapsed to see results. |
| 4 | Consistency and standards | 2 | 2 | 2 | Roles now match behaviour (F10), but Inspector and Compare still keep separate filter rails and selection stores. |
| 5 | Error prevention | 2 | 2 | **3** | No invisible saves that invite re-entry (F2). Metadata mode says the query needs a filter (F19). |
| 6 | Recognition rather than recall | 2 | 2 | **3** | Results are visible by default. The metadata hint and the time labels show what to do. The shortcuts overlay still lists only 7 keys. |
| 7 | Flexibility and efficiency | 3 | 3 | 3 | Skip link (29 Tabs → 6 + Enter). One request per search (F13). Bulk writes still send N requests (section F). |
| 8 | Aesthetic and minimalist design | 2 | 1 | **3** | The default view shows results, the text gets 712 px at 1440, and Sections lists 25 entries, not 500. |
| 9 | Error recognition and recovery | 2 | 2 | **3** | Error state with Retry (F3). No-match offers Clear search (F5). No unhandled rejection (F20). |
| 10 | Help and documentation | 2 | 2 | **3** | The tour waits for a result (F18). An inline hint in metadata mode (F19). |
| | **Total** | **22** | **19** | **29/40** | Up 10 on December 11 and 7 on October. Remaining gaps: the separate Compare filter rail and selection store (ADR-143 Horizon), bulk endpoints (section F), duplicate indexing status, and a 7-key shortcuts overlay. |

**Merge order.** Three pairs of these PRs edit the same lines, so whichever lands second will conflict once the first is on `dev`:
- #4658 / #4713: the results `<div>`. Keep #4713's region attributes without `data-sidebar-target-list-height`.
- #4682 / #4713: appended tests. Keep both.
- #4713 / #4742: `review.json` keys. Keep both.

Each is resolved on the integration branch, and the Review and Media suites pass there.

## Reproduction

```bash
# Backends (Python 3.12 venv; separate jobs DBs)
USER_DB_BASE_DIR=<populated> JOBS_DB_PATH=<a>/jobs.db  .venv-uat-latest-dev-20261023/bin/python -m uvicorn tldw_Server_API.app.main:app --port 8000
USER_DB_BASE_DIR=<empty>     JOBS_DB_PATH=<b>/jobs.db  .venv-uat-latest-dev-20261023/bin/python -m uvicorn tldw_Server_API.app.main:app --port 8001
cd apps/tldw-frontend && NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 bun run dev -- -p 8080
TLDW_API_KEY=<key> node scripts/media-uat-driver.mjs   # now reports "results pane height" (F1) and opens an item
node scripts/media-list-probe.mjs && node scripts/media-loop-probe.mjs
```

`media-uat-driver.mjs` was updated in this review. Its old row selector never matched, so it reported `detailFetches=[]` as "ok". It now measures the results pane, collapses Find media when the pane is 0 px, and opens a real row.
