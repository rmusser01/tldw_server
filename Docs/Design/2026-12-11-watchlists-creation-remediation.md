# Watchlists creation changes · TASK-16346

[Original review and acceptance criteria](../Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md) · [API behavior](../API-related/Watchlists_API.md)

## Integration with dev

[ADR-141](../ADR/141-watchlists-cadence-ia-and-ecosystem-boundaries.md) governs the five primary tabs and the optional flat layout. The integrated editors keep the alert inbox, report readiness checks, article deselection, and the Setup & Health subviews. The browser measurements below refer to the original implementation before integration.

## Mobile report scope and alert follow-up · TASK-16349

The paired evaluation of 96 sessions at `5d7382d6c7` included 18 attempts with independent request checks. One mobile path sent the two queued articles after twelve different updates had been checked. The remaining 78 sessions were exploratory. The model's first clicks provide hypotheses for usability testing.

- **F04**. In Updates, **Report from** still targets the current checks. In Reports, **Create report** asks which updates to include when checks exist. Choose the checked set or the queue for the displayed run. The count beside Generate identifies the source. Neither choice edits the queue. Selection stays in memory within this Watchlists session and clears when switching Watchlists or changing pages or filters.
- **F05, F10 and F20**. Create rule precedes refresh and diagnostic shortcuts. The selected match behavior remains visible under the control. Trial, snooze and expiry guidance and report links use the theme foreground. Measure contrast on custom themes separately.
- **F08**. Set the time with 24-hour presets or change the hour and minute manually. Check the time zone and the separate next occurrence before activating.
- **F13**. Run now shows progress while checking delivery settings, confirming and starting the run. Repeated requests for the same monitor or retry operation share the pending request in this client and account. After settlement, a user can try again. Check Activity after an uncertain outcome. Other tabs, reconnects and later attempts require server-side protection for stronger guarantees.

The 390-pixel Chromium replay checked twelve updates, previewed the two queued articles, switched back to the checked set and submitted exactly IDs 1–12. The report link and three alert instructions measured 14.36:1 in the dark fixture. The briefing test checks the 07:00 shortcut, manual hour editing and the next occurrence. All eleven browser cases passed with intercepted requests. Human first-click, screen-reader and live delivery studies remain separate.

ADR required: no. [Proposed ADR-155](../ADR/155-watchlists-creation-boundaries.md) describes existing input ownership. These changes preserve API, persistence and scheduler contracts.

## Follow-up · TASK-16348

The table below records the first implementation. These changes extend it under [proposed ADR-155](../ADR/155-watchlists-creation-boundaries.md). An ADR is warranted because draft ownership and cross-run provenance affect the contract between editors, storage and the API. ADR-069 still governs generated API types.

- **F04, F16 and F18**. In Updates, check articles on the current page from multiple runs in one Watchlist. Review the contributing runs before creating a private text report. The first checked article in display order determines the storage run. Every evidence row retains its own run and monitor. Regeneration revalidates the original IDs. Changing pages clears the checks. The queue still works one run at a time.
- **F10 and F12**. Each new match can show the time and outcome of the local notification attempt. Unknown means no usable record. Logging and digest queueing cannot establish receipt. The optional end time uses UTC with a local preview. Expiry stops future matching and notifications. Snooze suppresses notifications alone. Neither recalls queued work.
- **F14**. Use **Save draft in this tab** to preserve settings for an existing Watchlist. Reopen the same editor under the same account and choose **Resume draft**. Recovery requires the same run or checked articles for reports. Briefings omit new feed URLs, delivery, voices, providers and test results. Check Monitors for previously tested drafts. Alert drafts omit notification state and preserve the current rule’s scope. Verify all settings before submitting. Discarding a snapshot leaves the current form alone.
- **F21**. Choose **Suggest a phrase with AI**, select a configured model, and send a question. The request contains the question and formatting instructions. No collected articles or Watchlist settings are attached. The provider may be external and may charge. Review or edit a literal phrase, apply it, test recent matches and save separately. The assistant cannot change delivery, activate a rule or combine conditions.

Session storage is readable in the browser. Avoid private details in free text. The editor refuses to restore snapshots at least 24 hours old and removes them when accessed. Closing a tab normally clears them, subject to browser session restoration. Storage failure leaves the editor usable. There is no cross-device sync. Translations in the 17 non-English catalogs still need native review.

## First implementation · TASK-16346

- In **Updates**, check articles from one run and create a report directly. To collect items across pages, add them to the report queue. The checked set and queue stay separate. Review the count, expand the list and check the origin links before generating.
- In **Alerts**, start from an article or a phrase, adjust the pattern and test recent items before saving. A trial has no side effects. Snoozing silences new notifications for 24 hours while matches still enter the inbox.
- In **Overview**, choose a manual monitor to control when collection starts. Use **Run now** in Monitors to start a run. For automatic checks, choose a schedule and review delivery. Editing the writing instructions changes how content is presented. Use monitor filters to restrict what is collected.

## Coverage of the review

The last column records the limits of this implementation and the next checks required before closing the broader design goals.

| ID | Change in this release | Boundary or remaining work |
|---|---|---|
| F01 | Drawer, checked selection, queue and regeneration send explicit overrides disabling email, Chatbook, audio and TTS. | Private creation only. No one-off destination picker. Other API clients can still inherit defaults. |
| F02 | A shared loader reads every page of the selected run, rejects inconsistent totals or duplicate rows, and checks membership again before submitting. The API rejects missing or empty explicit selections. | Rechecking is not an atomic queue lock. The API still caps the run rows examined for the exclusion snapshot. |
| F03 | Regeneration requires a complete immutable input snapshot, reuses the original IDs, format and preset, and displays template resolution. Missing snapshots lead back to selection. | This preserves membership. Text, provider output and unpinned templates can change. |
| F04 | Same-run checked articles go straight to review, independently of previously queued items. Mixed runs get guidance. | Checks are page-local. Queue before paging to keep a longer selection. |
| F05 | Rule help explains text matching, regular expressions and severity. Try patterns against actual examples. | Entity and classification remain text matchers. |
| F06 | Include policy has explicit options. The local preview marks inherited uncertainty. Both server paths preserve inheritance when the policy is null. | Exact organization policy is resolved by the server. |
| F07 | Manual completion uses a save action and points to Run now. Clearing a schedule removes its projected next check and disables the linked schedule even after reactivation. | Execution still requires the separate Run now action. |
| F08 | Daily briefing shortcut, searchable feeds, topic guidance and completion links lead back to monitor settings. | Guided setup does not embed the full monitor filter editor. |
| F09 | Review names the requested speech service, model or server default, sample limit and text-only option. It flags possible external processing. | No verified price, capacity or processing-location estimate. |
| F10 | Monitor and Activity shortcuts, match history and copy distinguish inbox matches from delivery. | A complete ledger of evaluations and notification attempts still needs backend events. |
| F11 | Untouched constraints survive editing. Fixed scope is visible. The trial uses the actual matcher on up to 50 recently collected items and returns counts and up to three examples. | A sample can miss rare matches. No grouped condition builder. |
| F12 | Snooze or resume notifications independently of matching. The editor displays the local end time. | Snooze applies when new alerts are evaluated. No recall of queued notifications, rule expiry or digest schedule. |
| F13 | Report errors distinguish unavailable inputs, missing templates and uncertain outcomes. Audio-only recovery links to Activity. | Check Reports before retrying uncertain results. No durable operation tracker or automatic retry. |
| F14 | Switching navigation at narrow widths keeps the editor mounted. Dirty briefing and rule editors and titled reports request browser leave confirmation. Alert save focuses a receipt. Reports opens the newly created output. | Browsers control leave prompts. Internal navigation, forced reload and offline restoration are not fully protected. No browser persistence of private drafts. |
| F15 | Basic checks explain evidence limits, text coverage and missing origins. Expand beyond eight items and follow safe links. | The server snapshot remains the fuller assessment. Claims are unverified. |
| F16 | An article seeds an editable, feed-scoped rule. Checked items seed a report. Changing Watchlists clears the pending rule. | Conversion of reports into recurring briefings, Notes export and cross-run selection remain separate design work. |
| F17 | Monitor copies start paused, clear configured recipients and disable delivery. Review explains named template lookup. | No revision comparison or restore interface. |
| F18 | Setup fetches additional feed pages. Deletion checks include groups and all required tags across Watchlists. Incomplete monitor lookup is visible in confirmation. | Dependency checks stop at 2,000 monitors. Report selection still works within one run. |
| F19 | Select popups opt out of positional transitions for reduced motion. The schedule menu stayed on screen in Chromium at 1440 and 390 pixels. | Test touch and additional browser engines before claiming full accessibility coverage. |
| F20 | Header actions wrap. The active step, filter control and rule validation use clearer states. Required fields reference the error. | Recheck contrast across custom themes and assistive technology. |
| F21 | Editable starter phrases and article titles can be tried before saving. | Deterministic suggestions only. No model calls or automatic activation. |

## Engineering and verification

No new ADR is required. [ADR index](../ADR/README.md) entries 003 and 069 cover existing execution ownership and API type generation. Proposed 109 and 116 concern separate run and feed policies. The change uses existing scheduler links, metadata and the shared React editors. It adds a read-only trial endpoint. No schema migration is needed.

The regression checks cover report scope and overrides, scheduler changes, filter inheritance, alert evaluation and snooze, server-side snapshot validation, responsive editor identity, keyboard focus, feed dependencies and locale placeholders. Browser checks use synthetic data and do not send external messages. The setup strings and selected safety actions have localized copy. Some additional help and report strings use English fallbacks. Translations need native review.

### Recorded checks

- All eight Chromium workflows in `watchlists-demo-readiness.spec.ts` and `watchlists-items.spec.ts` passed together. The reader fixtures covered the unavailable API. Separate Chromium checks confirmed that a typed report title survived a desktop to mobile round trip.
- The report and policy suites passed 12 cases, the scheduler suite passed four and the alert API and pipeline suites passed 15. Bandit reported no findings in production code or tests with the test assertion check excluded.
- Targeted Vitest runs covered editors, selection, regeneration, scope, keyboard focus, shell navigation and locale contracts. TypeScript passed for the Watchlists page and its production imports. Production ESLint reported six warnings and no errors. Ruff reported 28 existing diagnostics and no new ones against the original files.
- The generated API contract includes the trial route and four existing routes previously missing from the committed path list. The export used an isolated copy of the branch with only the Watchlists changes and an in-process Python compatibility shim for `itertools.batched`.
