# Watchlists creation workflows · Independent UX and HCI review

**11 December 2026 · TASK-16345 · WebUI `/watchlists` · Decision document**

Review baseline `23327eb1b5`. Recommendations are proposals. No production change or architecture approval is implied.

[Scenario coverage](#7-workflow-walkthroughs-and-task-analysis) · [Keyboard and accessibility](#13-accessibility-audit) · [Findings](#16-consolidated-findings-register) · [Annotated designs](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Wireframes.md) · [Priorities](#20-prioritized-remediation-roadmap) · [Evidence](#24-evidence-and-references)

## 1. Executive summary

**Keep separate actions for briefings, alerts and reports. Show which articles qualify, when work will start and who will receive it before users commit.** The briefing wizard comes closest to this standard. It shows when it will run, which artifacts it will produce and where they will go. Users lose those assurances when they switch to reports and alerts.

The clearest example is reproducible in one Watchlist. I supplied 500 queued updates from three feeds, all marked as read, in a single run. **Create report sent 200 IDs, said Ready and stated that nothing was left out. Generate report from queue sent 500 distinct IDs.** The drawer displayed eight titles with no indication that this was a sample. This is a coverage defect with consequences for anyone citing or forwarding the report. [Drawer](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/12-500.png) · [Same queue](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/13-queue.png)

Two other problems deserve immediate attention. First, an apparently local report can inherit the monitor's enabled email or Chatbook delivery and audio settings. The drawer does not show this plan. I traced that path in code and did not send anything. Second, Regenerate omits the selected IDs. In a run containing additional ingested items, the new version can cover a different population. Fix these behaviors before asking people to trust a richer preview.

The fourth critical issue affects all three forms. In Chromium with reduced motion enabled, choice menus opened thousands of pixels offscreen. Keyboard users could still change the schedule, but pointer selection failed. Correct and retest shared select controls before adding new ones.

**The two-minute question** depends on what counts as useful. An experienced user with a feed URL can plausibly activate the daily schedule in that time. The application does not establish that a novice will find a suitable source, receive a meaningful synthesis or hear a playable result in two minutes. Saving a rule proves neither collection nor delivery. A pre-filled report can be made in two commands if the queue is already correct. The work is assembling and verifying that queue.

**Decision requested of the owner** — adopt direction B, three intent-specific starts with a common review of inputs and consequences. Deliver the reversible safety corrections in A first. Keep the existing Scheduler, Watchlist, monitor, run and artifact boundaries. Defer a universal workflow editor until real users repeatedly need branching. Protect the inactive test, preview receipts, manual mode, evidence snapshots, accessible retry, template history and expert controls already present.

## 2. Scope, methodology, and evidence limitations

An expert inspection and cognitive walkthrough, with no recruited participants. The units of analysis were goal selection, finding the next action, anticipating its effect, interpreting feedback and recovering. I traced the same operation from the visible control through client state and request to persistence or the worker. For each goal I looked for missing prerequisites, information held in memory across screens, competing controls, false positive completion and a return path. The jobs below are hypotheses based on the brief. In cognitive load terms, the intrinsic work is deciding what matters. Remembering which run owns checked articles and which recipients a monitor carries adds avoidable effort. The proposed designs move that information into the choice itself. No quotes, timings, satisfaction scores or success rates are attributed to users.

| Evidence key | Meaning and boundary |
|---|---|
| **D** Directly tested | Local Next.js WebUI in Chromium 145 via Playwright, dark theme, English, Pacific time, reduced motion. Real rendered controls and client requests, synthetic responses derived from the repository readiness harness. Includes keyboard-only submissions and screenshots. |
| **I** Inspected through implementation | Read routes, components, API handlers, schemas, workers, docs and tests. Code paths establish possible behavior, not frequency or a witnessed incident. |
| **S** Simulated | Task reasoning, capacity arithmetic, or a partial exercise with an unexecuted decisive step. |
| **U** Unsupported | No end-to-end affordance for the stated objective in the reviewed surface. A workaround or lower-level API can still exist. |
| **B** Blocked from evaluation | A live outcome needs unavailable conditions. Applied to substeps separately to avoid hiding evidence for the rest of a task. |

The browser started in a fresh, seeded session with compact navigation and an initially empty or populated synthetic Watchlist. No user collection, paid inference, actual email, speech synthesis or external notification was exercised. A seeded shell can display a sign-in warning. Fixture dates, overdue badges, inbox counts, test stage content and placeholder output metadata are **not** product findings. The first build required a longer navigation timeout. The missing-template injection triggered a Next.js development overlay. Its underlying app message was read through the accessibility tree. The overlay is not evidence of production error presentation. No cold-start or throughput conclusion follows. Other working-tree changes existed, including shared layout work. Browser evidence describes this checkout. No extension runtime, native phone, screen reader, network outage, production queue, API persistence, CPU/GPU exhaustion or true browser zoom was validated. Those are B where applicable. Source IDs below resolve in section 24.

**ADR check.** ADR required: no. This review changes no durable rule. [ADR-003](../ADR/003-jobs-vs-scheduler-default.md) governs execution ownership, [ADR-026](../ADR/026-security-outbound-egress-and-ssrf-policy.md) covers outbound fetches. [ADR-109](../ADR/109-watchlists-partial-runs.md) and [ADR-116](../ADR/116-watchlists-feed-auto-pause.md) are **proposed**. Pipeline code and tests independently support their partial-run and automatic-pause semantics. Reassess before changing retention, scope, worker ownership or delivery defaults across clients.

## 3. Current implementation inventory

| Surface and source key | What actually exists | State and boundary |
|---|---|---|
| Route and shell · UI | Next dynamic page, shared option route, selected Watchlist, health, help, keyboard commands, grouped tabs, optional expanded tabs and mobile navigation | URL aliases translate Feeds, Monitors, Activity, Updates and Reports to internal names. Shared Zustand state holds tab, scope and filters. The URL does not preserve form drafts. Shared components also serve the extension. |
| Create Watchlist · NEW | Custom name, domain and objective, starter pack alternative, Create without a briefing or Continue to feeds. Find Feeds opens discovery from a populated workspace | The custom path can defer persistence. A combined test creates real records in the normal API flow. Choose the Watchlist before scoping a rule. |
| Overview · WIZ | Latest briefing, health, schedule, first setup, run and stage recovery. Guided Feeds → Cadence → Briefing → Delivery → Test | Form edits flow to parent React state. Test persists an inactive monitor, triggers a run and observes that run. Activation updates active state. Separate test-delivery choice. |
| Feeds / Monitors · MON, SRC | RSS, sites and other types, OPML, groups, tags, check, health, pause, delete, scoped schedules, filters, preview, presets, copy, edit and run | A monitor is a saved job. Its scope and output preferences can be copied. Feed membership, enabled state, matching and the last usable fetch are distinct. |
| Updates · ITEMS | Reader, source and smart filters, full/summary, story grouping, saved views, batch read actions, selection, Chat, queue per item, report shortcut by run | Transient checkmarks, persisted item flag `queued_for_briefing`, read status and saved query are different stores. Watchlist-scoped item views and legacy local view migration exist. |
| Alerts · ALERT, MATCH | Inline CRUD, severity, feed tags, inbox filters, read/dismiss, links, snippet, paged rules | Content rules live under `/{watchlist_id}/content-alert-rules`. Matched alerts have their own records. The separate legacy alert-rule module is not evidence of these controls. |
| Reports · DRAW, OUT, API | Run-scoped queue builder, output list, readiness, evidence, filters, preview, download, Chat, regenerate and delivery status | Manual `POST /outputs` takes a run and optional item IDs. Output metadata, versions, expiry, evidence and optional media linkage vary by artifact. Text generation, enrichment, audio and delivery have distinct lifecycles. |
| Templates · TPL | Recipes, visual composition, code, snippets, variables, validation, preview, versions and restore-as-new-version | Rendering instructions and versioned content are reusable. Scheduling comes from a monitor. An output preset is a separate bundle of preferences. |
| Activity · RUN, PIPE | Run details, polling, source outcomes, diagnostics, cancel, retry, briefing stages and delivery recovery | A successful check does not imply successful audio or notification. Some retries resume one stage. A new run can see new content. |

## 4. User personas and Jobs to Be Done

Each row describes a situation. Technical experience and access needs vary within each group. The final column states what a mistake costs and which control is worth exposing.

| Key and job | Existing model and expected words | Skill, use, setup tolerance | Desired automation, risk and proof |
|---|---|---|---|
| N · Casual reader wants morning orientation | Newsletter, news sources, morning summary | Low, daily reading, one short setup | Automatic, avoid silence or surprise sends. Show tomorrow and a sample. |
| P · Busy professional needs exceptions | Calendar, important only, mute | Mixed, daily scans, very low | Interrupt selectively. Show likely volume, quiet hours and last success. |
| R · Academic researcher tracks papers | Search, inclusion criteria, citations | High domain skill, weekly, accepts precision work | Reusable queries with human verification. Missing sources invalidate conclusions. |
| I · Industry analyst produces a client report | Portfolio, period, sections, export | Medium-high, weekly/monthly, moderate | Automate assembly, approve audience. Preserve exact edition and exclusions. |
| D · Developer follows releases | Feed, version, exact term, test | High, daily, high for reusable rules | Fast deterministic matching. Need field, timing and error detail. |
| J · Journalist corroborates breaking stories | Beat, outlets, first seen, independent sources | Mixed, continuous, low under pressure | Prompt signal, manual confirmation. Show origin and missing feeds. |
| C · Competitive researcher detects changes | Companies, exclude opinion, weekly changes | High domain skill, recurring, moderate-high | Combine sources and rules without leaking a client's scope. Show change history. |
| W · Power user maintains many monitors | Groups, reusable presets, clone, bulk pause | High, frequent, high once | Amortize setup. Show inherited recipients, dependencies and safe rollback. |
| L · Local AI operator limits exposure | On device, model, memory, no external sends | Variable, routine, high for privacy | Explicit boundary and resource estimate. Preserve local text if speech fails. |
| K · Keyboard, magnifier or screen-reader user | Named actions, current step, error, return | Any, any frequency, low tolerance for lost context | Independent completion. Announce changes, keep drafts and restore focus. |

## 5. Current information architecture

```mermaid
flowchart TD
  W["Watchlist · selected context"] --> F["Member feeds / groups / tags"]
  W --> M["Monitor · scope + filters + schedule + output preferences"]
  M -->|resolves| F
  M -->|scheduled or manual check| R["Run · Activity"]
  R --> U["Updates with status"]
  V["Saved Updates view"] -. filters .-> U
  W --> A["Content alert rules"]
  U -->|new ingested item| A
  A --> H["Alert inbox record"]
  H -->|notify or batch| N["Notification service"]
  U -->|item flag| Q["Queued updates within a run"]
  Q --> B["Reports drawer or queue shortcut"]
  R -->|ingested selection| P["Briefing occurrence"]
  T["Template"] --> P
  T --> B
  P --> O["Reports · text / audio artifacts"]
  B --> O
  O --> X["Preview / Chat / download"]
  O -->|configured| Y["Email / Chatbook"]
  U --> Z["Read / discuss / review"]
```

This is a relationship map, not a claim that every arrow is a navigation link. The queue is particularly misleading. Its name suggests next scheduled briefing, while scheduled selection reads ingested items for the new run. A user who curates today's queue has no reliable reason to expect those choices in tomorrow's briefing.

| Object | Practical answer to where it lives and what can be reused |
|---|---|
| Watchlist | Named context for membership, monitors, rules and views. Create or edit in the page header and manage through the switcher/catalog. A container alone does not set a schedule. |
| Feed | A fetchable source. Add, test, edit, check, pause or remove under Feeds. Can participate in multiple scopes. |
| Update | Recorded item from a check. Inspect, queue or review under Updates. It may be filtered, duplicate or have only a summary. Read state is not evidence quality. |
| Monitor | Reusable collection configuration under Feeds → Monitors. Edit, copy, enable, run or delete there. Some monitors also produce outputs. |
| Briefing | A recurring or manual outcome configured through setup or monitor settings. Inspect the latest in Overview, history in Activity and artifacts in Reports. No separate peer configuration list equivalent to Alerts. |
| Alert | Both a rule managed in Alerts and a matched record reviewed there. Disabling a rule stops future evaluations. Deleting a rule preserves history per confirmation. Notification is a separate delivery attempt. |
| Report | Generated edition from one run, available under Reports. Generate again, inspect evidence, preview or download there. A scheduled text briefing can appear in this same list. |
| Template | Reusable structure managed under Reports → Templates. Edit, validate, version or delete separately from generated artifacts. |
| Run | A check attempt. Find through Updates → Activity or monitor links. Inspect, cancel when eligible, or retry. A run records history. Edit future collection on the monitor. |
| Output | Persisted artifact of a run or generation request. Use Reports and its retention controls. Keep configuration deletion, history retention and artifact expiry distinct. |

## 6. Conceptual model assessment

Norman’s gulf of execution appears before the first form. A reader wants a briefing, sees Reports, and may find a request for a run before finding setup on Overview. The gulf of evaluation is larger. “Ready” can describe the loaded page, a persisted artifact or one pipeline stage. None answers whether every chosen source contributed or the intended audience received it.

| Easily confused pair | Tell the user at this decision |
|---|---|
| Briefing / report / scheduled report | “Make one report from these updates” versus “Create a briefing that checks for new updates.” A scheduled report reuses a format with a renewable scope. |
| Alert / notification | “Record matches in Alerts. Also notify me …” Show the actual routing policy and check cadence. |
| Monitor / Watchlist | “This Watchlist groups your feeds. This monitor checks these three every hour.” |
| Template / generation instructions | Layout defines fields. Instructions guide a model only on a processing path that uses one. |
| Sources / selected content | Future feed membership is dynamic. Checked articles are fixed IDs. A saved filter is a query. |
| Saved configuration / result | “Edit future checks” near the monitor. “View this edition” near an immutable run reference. |
| AI / filtering | Show which deterministic rules ran before any summary. State which text was sent for generation. |
| Collection / generation time | A check starts at the scheduled time subject to queueing. Ready and delivered are subsequent timestamps. |

The current interface can support expert growth through its deep editors. It demands too much recollection at the transition from reading to creating. Moving every control into a common wizard would also burden simple matching. Section 18 compares the alternatives on identical criteria.

## 7. Workflow walkthroughs and task analysis

The matrix covers all 32 goals. Six were directly tested, 15 traced through implementation, three simulated and eight lacked a complete path. No entire scenario was blocked by the environment. Specific live outcomes remain unverified.

### Hierarchy and service blueprint

1. **Define the population.** Start from a Watchlist, articles, a rule or an edition. Establish source ownership, feed health, time basis and which items may change. If nothing is available, obtain a source or choose a different interval before choosing a format.
2. **Choose an outcome.** For recurring reading choose relevance → timing → format → destinations. For an interruption choose condition → eligible feeds → delivery. For an edition choose fixed inputs → evidence standard → rendering. Repeat a substep only when preview explains a mismatch.
3. **Verify and commit.** Predict one included and one excluded item, side effects and next action. Try a bounded sample where available. Save, enable or generate deliberately.
4. **Close the loop.** Locate the record, check freshness and coverage, inspect the artifact or match, then retry the smallest failed part, revise future behavior or reuse a verified result.

| User action | Visible front stage | Behind the interface (I) | Break and required feedback |
|---|---|---|---|
| Test feed → test briefing | Candidate counts → stage list | Address preflight differs from saving feeds and inactive job, launching a run and polling a particular projection | Show records that will remain. On timeout link the same run. Never equate closing with cancellation. |
| Activate | Receipt → monitor or Overview | Inactive persist then active update. Workflow schedule routes to internal Scheduler. Default jitter setting 90 seconds, then fetch, filter and store | Promise check start, show last check and next expected availability separately. |
| Encounter a match | Inbox entry, optional downstream alert | Ingested record → enabled content rules → deduplicated alert → notifier may batch | Show eligible count, last evaluation and delivery outcome. Zero, skipped and undelivered are different. |
| Generate report | Loading button → success toast and list | Run lookup → item resolution → evidence → template → artifact storage. Optional enrichment, audio and delivery can follow different paths | Produce a stable result link with independent readiness and delivery states. |
| Retry audio | Latest briefing or run detail | Retry a named stage against an occurrence. Text may already exist | Keep useful text open. Distinguish retry of this edition from a new collection. |

### Counting conventions and quantitative comparison

The following conventions were set before the traces. One click, toggle, option choice or uninterrupted field entry is one interaction. Opening a menu and picking an option are two. Scrolling, wait, shell login and optional tour dismissal excluded. Count each tab or wizard-step change once, overlay opening, closing or replacement separately. The first-run replacement counts once. Required fields count user-supplied values after defaults. A decision is a distinct consequential choice including acceptance of scope, format or audience. Terms count concepts needed for the path. Error points count distinct plausible wrong turns, never observed user errors. Repeats count re-entry of the same information. Keyboard traversal is reported separately in section 13.

| Metric | Briefing B1 now → B | Alert A1 now → B | Report R1 now → B |
|---|---|---|---|
| Operations, observed trace → design estimate | 12 → 6 | 4 → 3 | 2 to empty drawer or 2 from prepared queue → 2 from selection |
| Decisions, expert estimate | 7 → 4 | 5 → 3 | 6 → 4 |
| Required user fields | 2 → 1 | 2 → 1 | 0 after queue, run required → 0 after selection |
| Screen changes | 5 → 2 | 0 → 0 | 1 from Updates, 0 prepared → 0 |
| Overlay transitions | 3 → 2 | 0 → 0 | 1 before block, 2 prepared → 2 |
| Terms, estimate | 6 → 3 | 5 → 3 | 6 → 3 |
| Error points, estimate | 5 → 3 | 5 → 2 | 6 → 2 |
| Repeated inputs | 0 → 0 | 1 if name repeats pattern → 0 | Up to 12 queue choices for 12 checked items → 0 |
| First useful feedback, estimate | 70–150 s + fetch/render → 35–80 s + sample | 25–70 s to saved rule, first match unbounded → 15–40 s + historical replay | 1–3 min to rebuild selection, 10–30 s prepared + render → 10–30 s + render |
| Cognitive demand, expert judgment | Moderate/high → moderate | Low entry, high verification → low/moderate | High reconstruction → moderate verification |

**Trace ledger.** B1 opened Create Watchlist, filled name, continued, filled URL, tested feed, continued, changed Hour, advanced three times, generated a test and activated. This included optional checks. With a known URL and working defaults the lower bound for the requested 7 AM setup is **four decisions** — recurring outcome, container identity, feed and time. A meaningful assessment also needs format, destination and whether to test. Skipping the two tests gives ten operations, with no proof of content. A1 began on Alerts and used Create rule, name, pattern, Save rule. R1 began after twelve selections, then Reports → Create report led to zero queued. The separate prepared run used Create report → Generate report. Adding tab entry from Overview costs one for A1 or a prepared R1.

B estimates assume a suggested name and embedded sample. B1 chooses Daily briefing, enters a feed, continues, edits time, reviews and schedules. A1 opens Create alert, enters a phrase and enables after seeing matches. R1 opens Report from 12 and generates after review. The reduction in concepts comes from deferring monitor, cadence, run, preset, rule kind and pattern vocabulary until consequential. Estimates assume familiarity with the topic, one to three seconds per simple action plus reading, verification and navigation. They exclude provider, queue and scheduled wait. No human time study.

### Coverage matrix

Each row begins at the natural entry and follows the task to a result or a barrier. Status refers to the decisive step, including a directly observed block. Arrows separate task steps. D never means a real server delivered an artifact. The final column gives the consolidated finding IDs.

| ID | Status | Walkthrough, outcome and remaining gap | Findings |
|---|---|---|---|
| B1 | D | Empty page → Create Watchlist → News → Continue to feeds → test URL → change 8 to 7 local → concise text → Reports → test → activate. Created one feed and one inactive job, then enabled it. Landed at Monitors. Find the saved edition separately in Reports or Overview. Live usefulness B. | F08 F09 F14 F19 |
| B2 | I | Start in the research Watchlist → choose feeds → Weekly, Friday → save → Feeds / Monitors → edit filters for RAG or full term → preview → inspect Activity and links. Date filters and dedup exist. No guaranteed rolling week, citation style or topical gate in the guided route. | F06 F08 F15 |
| B3 | D | Overview → setup → Morning Wire → Weekdays → Audio → replace 8 with 10 minutes → Reports → 60-second sample. Injected provider timeout blocked activation. Repeated sample with ready projection enabled it on the same job. Actual duration, voice, speed and playback B. | F07 F09 F13 |
| B4 | I | Executive starts with several industry feeds → choose concise/custom → set audience, tone, instructions and template → test → inspect linked sources. No enforced one-page or industry weighting control. A template can structure the result but cannot establish importance. | F08 F09 F15 |
| B5 | I | From noisy edition follow monitor → inspect scope and filter preview → copy inactive → change exclusions → run and compare two reports manually → resume original if worse. Prior output subject to retention. No paired comparison or complete config rollback found. | F06 F14 F17 |
| B6 | I | Feeds → Monitors → copy for tech, markets and interests → replace scope and verify inherited delivery → enable individually. Or split Watchlists for independent inboxes. Overlap requires checking shared sources, names and repeated output settings. | F01 F17 F18 |
| A1 | D | Selected Watchlist → Alerts → Create rule → Cedar releases, Cedar → Save. Enabled medium keyword/contains row appeared. Inbox does not show a retrospective count or a destination receipt. Live match B. | F05 F10 F11 F20 |
| A2 | I | Start in Alerts → look for grouped conditions → find one pattern and tags. Regex can approximate positive and negative tests on joined text. No visual group, semantic opinion classifier or per-clause trial. A monitor filter changes collection for everyone using that monitor. | F05 F11 |
| A3 | I | From software Watchlist choose a critical rule → inspect Feeds / Monitors for polling → inspect notification preferences separately. Matching waits for ingestion. Severity alone provides no immediacy or escalation guarantee. | F10 F12 |
| A4 | I | From repeated matches inspect snippet, rule and original → dismiss or disable → refine tags and phrase. Rule/item dedup and Updates story grouping help in different places. No per-story cooldown, snooze or per-rule digest here. | F10 F12 |
| A5 | I | From silent inbox clear Unread and other filters → check enabled switch → inspect source health, Activity and ingested items → compare manually. Cannot distinguish no evaluation from zero matches or failed delivery at rule level. | F05 F10 F11 F20 |
| A6 | U | Reader, highlighted text, search result or generated report → no direct prefilled content rule found. Copy a phrase and reconstruct Watchlist and feed tags. High-value handoff, with explicit source review. | F16 |
| A7 | U | Event Watchlist → create rule → enable now → remember to disable after two weeks. No start/end fields in rule contract. A calendar reminder is a workaround. | F12 |
| R1 | D | Updates → check 12 → see Chat and read actions → Reports → Create report shows zero. Repeated with 12 queued in one run → generated with 12 IDs → report row. Export and evidence path inspected, live file B. | F02 F04 F15 |
| R2 | I | From Updates choose sources and look for seven days → queue items → select a run. A weekly check is not an arbitrary seven-day retrospective. No unified multi-run date query in builder. Preserve interval, time basis and membership for replay. | F04 F18 |
| R3 | I | Reports → general research → keep evidence and exclusions → preview → evidence snapshot → inspect URLs and download MD/HTML. Snapshot supports auditing inputs. Claim-level citations and full-text sufficiency are separate questions. | F15 |
| R4 | I | Reports → Templates → recipe or new → visual sections/code → insert variables → validate and preview → save version → choose it in report or configure monitor by name. Inspect before restore. No direct monthly recurrence from editor. | F09 F17 |
| R5 | D | Generate three of twelve → Regenerate → title/template/version → submit. Second request omitted IDs. No inline section edit, prompt control or comparison here. Previous artifact remains subject to expiry. | F03 F15 |
| R6 | D | One run with 500 queued → compare drawer and shortcut → 200 versus 500 IDs. Month spread across runs unsupported. Cost, model limits and cancellation of an actual long request B. | F02 F13 F18 |
| R7 | I | Reports → preview → Chat about this or download. Handoff uses loaded content and optional media ID. No equivalent one-click send to Notes or reading list found. Chatbook delivery serves a different purpose. | F16 |
| X1 | U | Open report → follow upstream monitor → manually recreate recurrence. Need a conversion that asks whether future inputs follow feeds or a query. Fixed IDs cannot define fresh coverage. | F16 |
| X2 | U | Latest briefing → inspect formatting → Templates → recreate structure. Offer a layout-only copy with source data stripped. | F16 F17 |
| X3 | I | Alert inbox → Updates / Alert matches → queue individually within run → generate. No exact rule-to-report selection transfer. Preserve rule and matched item IDs. | F04 F16 |
| X4 | U | Morning briefing → look for critical-only section. CTI readiness uses alert evidence but cannot substitute for a severity query. Useful once alert coverage is trustworthy. | F10 F16 |
| X5 | U | Edition → identify an entity → copy to Alerts. Prefer originating article text over an AI-generated assertion when proposing a phrase. | F16 |
| X6 | U | Updates → saved view → no schedule conversion. Transfer supported clauses and identify read-state or run-specific clauses that would change meaning. | F06 F16 |
| X7 | U | Switch between Watchlists → builder resolves one run. Need explicitly authorized combined evidence, not silent scope expansion. | F18 |
| X8 | I | Monitors → clone inactive → edit sources → review copied settings and enable. Strong reuse for jobs, no equivalent general rule cloning flow found. | F17 |
| X9 | S | Directly exercised simulated audio failure, re-test, and separate Overview retry request for `generate_audio`. For a bad provider, inspect run → correct monitor → rerun. Applying changed settings to historical stages needs explicit semantics. | F13 F17 |
| X10 | S | Start with a queued report → verify evidence → find monitor → rebuild ongoing rule, scope and delivery. Useful pieces exist, handoff loses intent. | F04 F16 |
| X11 | S | Create Watchlist and feeds in guided setup → activate → switch to Alerts → create rule. Components exercised separately. To have coverage before first fetch, create without briefing, add sources and rule first, then schedule. | F08 F10 |
| X12 | I | From Feeds inspect active usage confirmation before deletion → pause/remove → inspect monitor scope and next Activity. Direct dependencies visible in some paths. Tag/group membership and rule coverage require reconstruction. | F18 |

## 8. Briefing creation audit

**Preserve the short path.** At zero state the action is Create Watchlist. The next dialog immediately connects a name to feeds, schedule, format and delivery, with an escape for collection only. First use suggests a monitor name. Setup from an existing Watchlist required me to supply one. Test feed accepts a site address or multiple feed URLs, while starter packs and discovery can reduce prior RSS knowledge. Entry copy still assumes that readers know which container to create. On return the editing surface is Feeds → Monitors, not a continuation of the wizard.

**Distinguish the promises.** Daily at 08:00 and local zone, concise briefing, template `briefing_markdown`, Reports on, external delivery and audio off are reasonable starting defaults. Manual, interval, weekdays, weekly and advanced cron are available. Local occurrence projection and server preview for advanced schedules help with time translation. In Manual only I still saw Activate schedule. Submission set active without a schedule expression or immediate run. Offer **Save for manual use** and **Save and run now**. Describe first-run eligibility, the date of the next two checks, the zone, scheduling variation and the difference between checking and finishing.

**Topic and length.** Choosing feeds identifies where to look. Readers still need to decide which articles qualify. Setup did not offer monitor include/exclude controls. Advanced monitor editing includes keyword any/all, author, regex, date, include/exclude/flag, JSON and sample impact. The sample evaluator treats an include as a gate, while runtime can vary by monitor, organization and environment. Relevance requires a server-backed explanation of one included and one rejected article. “Last seven days” must specify publication versus collection and missing dates. Do not imply Friday's new arrivals are an exhaustive search back to last Friday.

**Quality and audio.** Six editorial formats appear before optional advanced settings. Audio starts at eight minutes with one speaker. A user may request one to four speakers, choose a target, and reach voice, persona, model and provider overrides. A ten-minute target is an aim. State actual playback duration afterwards. Retain the short sample requirement before enabling sound and Turn off audio for recovery. The readiness fixture showed a specific provider timeout, then enabled activation after another successful sample using the same job. The tested text-only path allowed skipping test. Sample readiness is distinct from hearing a voice, delivery confirmation and tomorrow's source volume.

**Maintenance.** Test feed does not equal Generate test report. The latter writes records and runs a collection. The separate Send test action matters. Returning to a partially completed form is less robust than returning to a saved monitor. Explicitly show which inputs are temporary, where a tested inactive version is stored, and whether the next action changes a live schedule. An expert needs a copy with visible scope and delivery differences more than another guided tour.

## 9. Alert creation audit

**Entry and defaults.** The Alerts tab has a visible Create rule, then six inline controls. Name and pattern are validated on save. Keyword, Contains and Medium work for an ordinary phrase. The name often duplicates the pattern. Source constraints require recall of comma-separated feed tags. The inbox's Feed filter is a review filter, not part of rule setup. Save closes the editor and invalidates the list. The enabled row is the best confirmation available.

**What matches (MATCH).** The worker constructs a newline-separated string from nonempty title, summary, content, URL and tags. Contains uses lowercase substring search. “Cedar” can match a URL or “Cedars”. Exact compares the **entire assembled string, case-sensitively**. A title of Cedar plus a URL therefore fails Exact even if the capitalization matches. Regex kind or mode selects case-insensitive search with a 50 ms timeout. Timeout or invalid evaluation can produce no match. Entity, classification, descriptor, IOC and CVE labels do not by themselves invoke separate semantic analysis in this matcher. Source constraints are evaluated first, with any normalized source-tag intersection sufficient for the tag test. The API supports additional constraints that the form does not represent.

**Conditional example.** A user expecting “(Cedar OR Spruce) AND release AND NOT opinion” cannot express grouped conditions through the standard fields. A regex is possible for text patterns but opaque for most users. “Opinion” is also a judgment unless a feed supplies a section. Start with explicit “Title or summary contains opinion”, show false positives, and keep the rule editable. Offer natural-language help only as a translation into visible supported clauses.

**Silent rules.** An active rule depends on collection. An enabled monitor must bring in a qualifying item, or an eligible refresh must record it. Automation inserts an alert and attempts notify-or-batch. A notifier issue can leave the inbox record intact. The inbox provides severity, status, snippet, source, rule, IDs and links, plus read/dismiss. It doesn't explain the last non-match. The deduplication key combines Watchlist, rule and item, so it will not merge two outlets' different item IDs into one incident. The costliest ambiguity is whether silence means quiet news, broken collection, failed matching or missed delivery.

## 10. Report creation audit

**Checkmarks do not carry over to Reports.** The reader treats checkmarks as a page-level batch selection, used by read and Chat actions. The right panel's individual queue action writes to the item. Selected IDs are filtered to visible items and cleared on page, source, query or filter changes. In the browser I selected twelve, opened Create report and saw zero. “Choose updates to include” correctly points back to Updates but does not explain the mismatch. A direct same-run handoff should be possible without changing the server's definition of a report. A multi-run handoff needs a separate product decision.

**Two routes to two scopes.** The drawer defaults to the requested or first run, first 100 runs and up to 200 job labels. It loads page one of both queued and all items at size 200. Its readiness count, inferred exclusions and POST IDs derive from these arrays. Eight titles are rendered. The Updates shortcut loops pages of 200 and sends the whole queue without the drawer's template or warning review. The backend rejects cross-run items. Without explicit IDs it selects up to 1,000 ingested items. With IDs it uses found rows and rejects an empty result or a wrong run. A partially missing ID list deserves reconciliation. The excluded population is derived from up to 1,000 run items, with a default excluded detail limit of 200. Total candidates, sampled preview, selected records and documented exclusions need separate counts.

**Readiness and provenance.** Domain determines the initial evidence preset. Title is optional, Markdown is default, HTML an option, evidence and exclusions start checked. The drawer warns on single source, unread queue or missing CTI alert evidence. It submits `allow_weak_evidence=true` and `require_reviewed_items=false`. Server readiness can additionally warn on stale news and missing provenance. “Ready” is not a factuality judgment. Preserve snapshot versus legacy live-only evidence. A source link establishes origin, not support for every sentence. Require visible summary-only, absent body and unavailable link counts before descriptive claims can be trusted.

**Refinement and downstream.** Template editing already offers visual and code paths with validation, variable snippets, preview and version restore. Moving into the builder loses much of that context. Preview a populated sample using the pending selection and mark unsupported variables. Regenerate is a whole new request. I observed `[1,2,3]` in the first request, then only run, type and title. The backend fallback could include the other nine. Separate “Same sources, revise wording” from “Refresh inputs”. Chat and Download exist in output preview. Preserve the edition reference and cite its evidence when handing off to research.

## 11. Cross-workflow integration audit

The X rows in section 7 describe today's paths. The following proposals identify exactly what should travel and what must be resolved again.

| Transition | Carry forward | Reconfirm or stop |
|---|---|---|
| Article → rule, report → alert | Source, selected phrase, article URL, current Watchlist | Confirm fields and feed scope. Never turn generated prose silently into a standing trigger. |
| Alert → report / daily section | Rule ID, severity, matched item IDs, window, originating evidence | Deduplicate stories visibly. Split by run today. Offer cross-run composition only after coverage is reliable. |
| Saved view → briefing | Feed IDs, supported clauses and human-readable query | Re-evaluate time and personal read state. Show dropped clauses and require resolution. |
| Edition → schedule / briefing → template | Structure, template revision, audience intent and selection explanation | Replace fixed IDs with renewable criteria. Omit real recipients, example text and credentials from a shared copy. |
| Feed → monitor → run → result | Stable links in both directions and dates | Show impact of a pause or removal on future checks. Keep a historical snapshot discoverable under retention policy. |
| Updates → later reading, Chat, Notes or Media | Original article links, report edition, citations, chosen excerpts | The existing read/queue state is not a reading list. Keep “Read later” personal, separate from inclusion. Show destination, available body and possible external processing before sending. |

**Edge cases and recovery ledger.** Each line describes current prevention and feedback, work retained, and how far independent recovery goes. Last column gives missing instruction or proposed recovery. I rows identify contract behavior or an absence of guidance, S rows are risks to test. No failure was injected into live services.

| Condition and ID | Prevention and understanding now | Preservation and current recovery | Desired next instruction |
|---|---|---|---|
| D No Watchlist · F08 | Explicit creation button, other goals hidden | No prior work. Name one or use starter pack | “Start a daily briefing” should create the container in context. |
| D No feeds · F08 | Existing choice disabled, URL needed | Keep wizard open and test site | Offer discovery without losing the objective. |
| I Feeds but zero articles · F13 | Preflight can show zero. Empty selection can produce no-material text | Keep check history. Inspect source results | State last successful check and next time. |
| I All automatically paused · F18 | All-paused status set fails the run. Manually inactive-only cases need separate verification | Configuration retained, resume from health | List affected monitors and recheck after resume. |
| I Some sources fail · F13 | Partial possible with usable feeds | Keep good output, inspect failing sources | “2 of 5 unavailable. Read 3 now or retry failed feeds.” |
| I Summary only · F15 | Updates has a text filter. No equivalent readiness block | Open original when possible | Label each limitation, offer omit or proceed. |
| D/I Nothing queued or matched · F04 | Drawer blocks zero. Inbox empty has multiple causes | Adjust report run, queue or filters | Distinguish no match, no eligible items and no completed check. |
| I Contradictory rule · F11 | Only one pattern. Invalid syntax can fail save, logically impossible conditions may save | Edit pattern manually | Show a counterexample and separate syntax from zero matches. |
| I Duplicate configuration · F17 | Copy inactive helps. No general semantic comparison | Disable extra copies | Compare equivalent scopes before enabling. |
| D/I Removed template · F13 | Injected create failure became generic. Real API distinguishes missing name/version | Title remained while open. Change template | “Template unavailable. Choose another or restore v3.” |
| D Provider unavailable · F09 | Simulated audio failure prevented activation | Text fallback and sample retry available | Point to the failing provider and its settings. |
| S Local memory exhausted · F09 | No observed resource preflight | Prior text may survive a later audio failure. No general recovery proven | Offer smaller selection, text only or a different local model. |
| I/S Timeout or delayed work · F13 | Wizard polling bounded. A timeout need not mean remote failure | Inspect same run before repeating | “Still checking. Track progress” with operation ID. |
| D/I Partial generation · F13 | Audio failure separate from saved text | Open text and retry audio stage | Keep ready material actionable throughout. |
| I Notification failed · F10 | Inbox record may exist despite notifier failure | Read inbox. No equivalent per-rule delivery receipt | Show failed destination, test and safe resend. |
| I Navigation away · F14 | In-memory drafts vulnerable | Saved records remain. No reliable resume for unsaved details | Offer scoped draft or discard. |
| D Refresh / breakpoint change · F14 | Rule form gone on reload. Report title lost crossing layout | Reopen and retype | Recover local draft only for same account and Watchlist. |
| S Connectivity lost after submit · F13 | Response could be lost after writes | Verify listings first, uncertain duplicates | Resolve by request ID before retry. |
| S Daylight-saving boundary · F07 | Named zone and preview exist. Gap/fold behavior not tested | Adjust time or zone | Show next two local dates and explain skipped or repeated times. |
| I Removed source after save · F18 | Active explicit references checked on delete | Use undo while offered, inspect remaining scope | List indirect and disabled dependencies too. |
| I No new scheduled information · F13 | Explicit no-material rendering exists | Keep receipt separate from failure | Allow “skip sending empty editions” with visible log. |
| S Edits during execution · F17 | Durable selections exist for stage retry, full edit isolation unverified | Keep prior output where available | Name the revision in progress and effective next change. |
| I/S Repeated submission · F13 | Busy flags, wizard lock and occurrence reuse mitigate some duplicates | Check history. No end-to-end guarantee for manual repeats | Offer one pending operation and idempotent resume. |

## 12. AI interaction and transparency audit

The word “briefing” creates an expectation of synthesis. On the inspected scheduled text path `_render_briefing_text` loads a template and renders context or lists titles, URLs and short summaries. The wizard's categorical LLM test notice does not distinguish this step from other processing. The manual output schema offers opt-in article summarization, custom prompt, model and provider, with own-key quota checks. The drawer omits those fields. Optional spoken-program creation, persona processing and upstream summaries can have different costs. No claim that all processing stays on device or that every report invokes an LLM is warranted.

| Choice | Current boundary | Recommended policy |
|---|---|---|
| Inherit | Account/monitor settings can supply audio model, voice, LLM and template defaults | Resolve at review time. Show “Layout only”, “Text model • local” or a named provider per stage. If unresolved, say unknown. Preserve locale and zone. |
| Default | Concise text, Reports, Markdown and source evidence suit novices | Keep deterministic compilation available. Default one-off delivery to Reports only, audio off. No implicit fallback from on-device to hosted. |
| Advanced | Free-text provider/model overrides, speaker settings, template names, editorial fields, richer API generation options | Offer a searchable compatible catalog, prompt preview with variables, word/section budget, audience, tone, model, voice and sampling controls only where supported. Label which fields affect text versus narration. |
| Explicit confirmation | Monitor inheritance may initiate delivery or extra work | Show named destinations, external processing, fields leaving the device, repeat frequency and conservative volume. Require review on changed audience, boundary or cost cap. Allow local-only creation. |
| Explain in place | Duration is a target, selection has a cap, inference and queue times vary | Report input count, missing text, estimated tokens vs context, batching/omissions, voice minutes, device queue and storage. Use measured local history for ranges, otherwise “No estimate yet”. Price only from configured rates. |
| Verify and reproduce | Evidence snapshots and versions exist for some paths. A regenerate request may change inputs | Save item IDs, source timestamps, extraction status, template revision, instructions, provider/model revision when known, truncation and generated time with each edition. Explain that identical inputs may produce different language. |

**Nontechnical route.** A user can configure useful collection, matching and structured text without knowing inference parameters. They cannot infer a particular provider's availability or data exposure from an empty override. Offer a no-model preview first. For a 500-item synthesis, resolve token length after extraction, reserve output capacity, show how sections will be batched and disclose which items each section used. Block undisclosed sampling. Separate quotations, linked summaries and generated interpretation. Flag unsupported claims for review instead of assigning a fabricated confidence percentage.

**Useful assistance, opt-in only.** Parse “Cedar or Spruce releases except opinion” into proposed editable groups, highlight ambiguous terms and run against a user-chosen historical interval without delivery. Suggest a three-section layout from selected material or a shorter local sample. Assistants cannot silently enable a rule, invent supporting articles or select an external destination. Let the user inspect the change, correct or undo it and complete the same task manually.

## 13. Accessibility audit

Against [WCAG 2.2](https://www.w3.org/TR/WCAG22/), level AA. Expert checks plus axe-core 4.11.1 on three open states. This is a scoped risk assessment, not certification. Evidence covers rendered roles, labels, focus, element bounds and contrast. Spoken announcements, speech input and native assistive technology remain unverified.

### Keyboard-only traces (D)

Started each on its relevant tab at 1440 × 900 with a selected Watchlist, using browser keyboard events only after navigation. No programmatic focus move to the target. Tab counts include the global shell and can vary with onboarding and state.

| Path | Sequence and outcome | Interpretation |
|---|---|---|
| Briefing | 34 Tabs to Set up briefing → Enter focused Close → 7 Tabs to Morning Wire → Space → 5 Tabs to Continue → Enter → 8 Tabs around to Monitor name → type → 7 Tabs to Continue → Enter through default format and delivery → 8 Tabs to Activate → Enter. Active update, focus on Run now. | The persistent Continue button changed meaning in place. Efficient for defaults, easy to skip fields or new help. Announce the step heading and focus first unresolved requirement. |
| Alert | 37 Tabs to Create rule → Enter → Tab to name → type → 4 Tabs to pattern → type → 2 Tabs to Save → Enter. New enabled row, focus on body. | Logical order during entry. Loss of position on completion. Move to named rule or persistent heading with polite confirmation. |
| Report | 40 Tabs to Create report → Enter focused drawer container → Tab Close → Tab Generate → Enter. 12 IDs, list updated, focus on body. | Primary precedes scope and warnings in tab order. Provide review summary before commit and focus new report. The development overlay confounded Escape after the injected error. Retest dismissal on a production build. |

**Observed defects.** With reduced motion, Playwright found Weekdays at x = −14,384 and y = −8,895 after opening Schedule. Pointer selection timed out. ArrowDown and Enter changed Daily to Weekdays. With no motion preference the option was at (380, 513). The same comparison put Exact offscreen versus (1072, 520) in Alerts and HTML offscreen versus (760, 406) in Reports. Controls stayed exposed to accessibility queries. Investigate popup positioning and transition completion with Ant and the global animation override before assigning a root cause. [Reduced](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/24-dropdown.png) · [Default motion](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/26-motion.png). A preference for less motion should not remove pointer access. This is a functional blocker for affected users, not by itself proof of a particular AA motion criterion.

| Concern | Evidence and consequence | Acceptance check |
|---|---|---|
| Text and non-text contrast · 1.4.3, 1.4.11 | Axe reported red required error 3.61:1 on #171a1f, active step 4.30:1 on #293247, dashed More filters label 1.21:1 on white and an empty description 1.10:1 in sampled dark states. Some checks include the surface behind a drawer. | Verify unobscured states in both themes. Normal text ≥4.5:1, large text and meaningful control boundaries ≥3:1. Include focus, error, hover and disabled distinctions. |
| Labels, errors and state · 1.3.1, 3.3.1–3, 4.1.2–3 | Wizard has explicit invalid/described-by links for several conditional fields. Alert form has labels but its combined error is a plain div, without field references. Some select names include value and “down”. Loading icon remained in button names after an audio attempt in the reduced-motion trace. | Associate each error, focus first invalid, expose required before input. Name once. Announce only changes in test, match and delivery state. Verify stale loading text clears. |
| Focus · 2.1.1–2, 2.4.3, 2.4.7, 2.4.11 | Wizard traversal wrapped. Selection and modal footer order need attention. Output preview contains restoration logic and regeneration has a restoration test. That does not cover creation. | Verify Shift+Tab wrap, select → Escape closes only list, next Escape closes overlay safely, final focus visible. Check nested template and confirmation dialogs with a reader. |
| Size and reflow · 1.4.4, 1.4.10, 2.5.8 | Buttons in wizard use a 44 px minimum in places. 22 px measured option text boxes alone cannot establish a target failure. Header clips at narrow widths. | Check actual hit boxes against [24 CSS px minimum or applicable exceptions](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum), prefer 44 for touch. Retain all actions at 320 CSS px. |
| Alternatives and time · 2.5.7, 2.2.1 | No drag required in the three base paths. Visual composer ordering and timed undo were not exhaustively exercised. Transient success messages are weak sole confirmations. | Verify Move up/down for any dragging and restore from history beyond a toast. Keep a readable long-form result, headings, linked evidence and transcript with audio. |
| Language and cognition · 3.1.1–2, 3.2.2 | Localized schedule and zone, tags and numeric IDs coexist with hardcoded English enum labels and readiness warnings. Counts and status words help without color. | Test RTL, long names, translated severity and rule terms, regional dates and screen-reader speech for acronyms. Never use color alone or change scope on focus. |

## 14. Responsive design and scalability audit

Each row was exercised at its own starting size after route initialization, with one feed chosen in the briefing, a two-field rule, and a prequeued 12-item report. Success means observed client submission to the synthetic route. Playwright can auto-scroll elements into view. Success does not establish that a person would notice them.

| CSS viewport | Briefing / alert / report | Layout consequence |
|---|---|---|
| 1920 × 1080 | D / D / D | [Receipt](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/B1920.png) stays bounded. Space exists for an optional input inspector without widening every line. |
| 1440 × 900 | D / D / D | [Drawer](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/report1440.png) has side readiness, eight titles and visible default action. Keyboard traces above. |
| 1280 × 720 | D / D / D | [Inline rule](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/A1280.png) shares space with shell and inbox. Reduce repeated header height before reducing type. |
| 768 × 1024 | D / D / D | [Tablet](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/R768.png) keeps the wide drawer structure. Desktop navigation remains at the breakpoint. |
| 390 × 844 | D / D / D | [Briefing](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/B390.png) step strip 368 px inside 306. [Rule](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/A390.png) stacks, save below fold. [Report](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/R390.png) puts readiness below articles while Generate remains high. [Header](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/report390.png) content 437 px inside 358 clips utility controls. |
| 640 × 360, 320 × 180 | D / D / D at each | Equivalent CSS space to 200% and 400% of 1280 × 720, not browser zoom. At 320 the [briefing](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/B320.png) step strip is 368 inside 236. [Run value](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/R320.png) measured 247 inside 230. Header and footer leave little reading space. |

**Change of size is its own task.** On the populated page, moving from 1440 to 390 closed the open audio wizard. Moving an open report with title “December study” from 1440 to 767 removed the dialog and reopening showed a blank title. An open rule also disappeared during the sweep. The shell renders different navigation trees below 768. Keep the editor mounted independently and change presentation only. The drawer separately stacks at ≤480. Test 767/768, 480/481, orientation, virtual keyboard, pinch magnification and extension sidepanel resizing with unsaved input.

### Load profiles

Simulation uses the requested populations in Watchlists / feeds / articles / alerts / briefings / reports order. Model 25 Updates per page and 50 alerts per page if all were in one eligible scope. Totals below are worst-case navigation sizes, not measured load times. Browser feed fixtures represented the **first page only**, with 5, 50 or 200 named feeds. Larger profiles share the same 200-row response. Other profile dimensions were modeled arithmetically. A million rows were never materialized.

| Profile | Population | Update / inbox pages | Consequence |
|---|---|---|---|
| New | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 | D empty state. Help source discovery before asking for domain terminology. |
| Casual | 1 / 5 / 100 / 2 / 1 / 3 | 4 / 1 | D five checkboxes. A visible list and a single next check suffice. |
| Regular | 5 / 50 / 5,000 / 15 / 5 / 50 | 200 / 1 | D 50 checkboxes, no searchbox in wizard. Add search, select group and visible count. |
| Power | 25 / 500 / 100,000 / 100 / 30 / 500 | 4,000 / 2 | D [200 checkboxes](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/28-feed-scale.png), longest descendant scroll height 1,500 px. S if concentrated in one list, 300 more are beyond this query. |
| Heavy | 100 / 2,000 / 1,000,000 / 500 / 100 / 5,000 | 40,000 / 10 | S 1,800 beyond the wizard page if concentrated. Advanced scope hook also has a 500-source ceiling. With even distribution, only 20 feeds per list, but locating the right scope becomes dominant. |

The live 500-queued fixture is a different stressor from 500 feeds. Preserve paginated rules, list filters, bulk read, source search in Updates and keyboard shortcuts. Add server search with retained off-page selections, explicit “all matching” versus “this page”, stable named scopes, an active/paused filter and last-run sorting. Bound preview work and show immediate counts followed by progressive detail. Virtualize long lists only with focus, position and search equivalents. Measure request count, keystroke delay, stale responses after switching and p95 time to usable controls on modest local hardware before claiming a speed gain.

**Technical review rubric** (expert judgment, 0 absent to 4 strong, no user scores). Accessibility 2, performance design 2, responsive 2, theming 2, implementation integrity 2, total 10/20. There is a coherent product-specific system, but coverage, focus and repeated grouping patterns diverge. The performance grade reflects query and rendering boundaries only. Impeccable's one broken-image warning was the image extraction regex in `ItemsTab/items-utils.ts:488`, not an image element. It is excluded.

## 15. Competitive interaction pattern analysis

Official documentation, vendor help, release notes and product guides consulted 11 December 2026. These are documented patterns, not direct competitor use or independently verified screenshot observations. Product names follow the brief, with current guide names where different. The transfer test is whether a pattern reduces an observed error without requiring cloud indexing, external data sharing or a new runtime.

| Product and basis | Documented interaction | Local application and limit |
|---|---|---|
| [Feedly AI Feeds](https://docs.feedly.com/docs/ai-feeds-1) | Layer Boolean concepts, preview, then follow | F11 show a sample as clauses change. Keep simple matching independent of any hosted model. |
| [Inoreader rules](https://www.inoreader.com/features/rules) and [digests](https://www.inoreader.com/features/email-digests) | Trigger, conditions, actions and a rule log. Running on historical articles can execute real actions. Digests combine sources on a separate cadence. | F10–11 adopt the log and explicit audience. Separate replay from side effects. Do not silently send historical matches. |
| [NewsBlur trainer](https://blog.newsblur.com/2026/02/02/global-and-folder-scoped-intelligence-training/) | Apply a preference at feed, folder or global scope | F16 start from the reader, default to this feed. Make expansion visible, especially with private research. |
| [Google Alerts](https://support.google.com/websearch/answer/4815696) | Topic first, with frequency and other options behind disclosure | F05 start with a phrase. Keep the actual source-check interval visible because local freshness varies. |
| [Talkwalker syntax](https://www.talkwalker.com/syntax-alerts) | Field-specific search and negative Boolean operators | F11 offer explicit fields and a readable advanced expression. Avoid requiring syntax for routine exclusions. |
| [Readwise Reader](https://docs.readwise.io/reader/docs/faqs/filtered-views) | Named views group items dynamically from a query | F04 distinguish a renewable filter from fixed articles. Freeze IDs for one edition. |
| [NotebookLM / Google notebook reports](https://support.google.com/gemininotebook/answer/18323649?hl=en) and [source workflow](https://support.google.com/gemininotebook/answer/16206563?hl=en) | Add sources to a notebook, customize generation and revisit a report in Studio | F15 put chosen inputs beside the artifact and expose generation settings. Keep original evidence accessible without model access. |
| [Perplexity professional workflow guide](https://www.perplexity.ai/en-GB/hub/workshops/perplexity-computer-for-buyside-professionals) | Recurring tasks for monitoring and reports, reusable skills | F16 offer reuse after a useful edition. Ask which inputs refresh before creating a schedule. |
| [Zapier action testing](https://help.zapier.com/hc/en-us/articles/8496257774221-Set-up-your-Classic-Zap-action) | An action test may write a record in the connected app | F01 distinguish preview, saved run and real test send. Show destinations before action. |
| [Make incomplete executions](https://help.make.com/incomplete-executions-retry) | Retry incomplete work and show approximate retry time | F13 expose pending retry timing where the worker actually knows it. |
| [n8n history](https://docs.n8n.io/workflows/executions/all-executions/) | Retry previous data with original or currently saved workflow | F03 F17 label the revision. Only offer exact replay if stored inputs and template are recoverable. |
| [Grafana missing data](https://grafana.com/docs/grafana/latest/alerting/guides/missing-data/) | Explicitly handle absence of data and evaluation errors | F10 F13 distinguish checked-and-quiet, no input and failed. Avoid exposing all policy states in first setup. |
| [Datadog notifications](https://docs.datadoghq.com/monitors/notify/) | Test messages identify the test and initiator | F10 show the receiver, label the message and keep a receipt. Do not imply delivery from a match count. |
| [Notion database templates](https://www.notion.com/help/database-templates) | Repeating templates create new copies on a schedule | F17 place recurrence beside reuse but distinguish structure from the live query. |
| [Obsidian Templates](https://obsidian.md/help/plugins/templates) | Variables expand using note and date context | F17 show sample values next to variables. Undefined Watchlist fields need an explicit fallback. |
| [FreshRSS filtering](https://freshrss.github.io/FreshRSS/en/users/10_filter.html) | Reference named saved searches and combine criteria | F16 reuse a query with a compatibility check. Do not reuse mutable personal state silently. |
| [Miniflux filtering](https://miniflux.app/docs/rules.html) | Global and per-feed rules with meaningful evaluation order | F06 show why an item was stopped and which policy won. Use production semantics for preview. |

## 16. Consolidated findings register

**21 findings** across four remediation horizons. Four S4, twelve S3, four S2 and one S0. S4 critical prevents completion or risks substantial unintended action or loss. S3 major predicts repeated serious error. S2 moderate adds uncertainty or effort. S1 minor is localized. S0 is an opportunity. No separate S1 was warranted after consolidating symptoms. High confidence means observed behavior or a direct contract trace. Medium means consequences depend on context. Confidence does not predict prevalence. Effort estimates include tests and localization, S up to a few days, M roughly one to two engineer weeks, L multiple weeks or layers, XL staged product work. Personas use section 4 keys. Evidence keys and file/line links are in section 24.

The heuristic tags apply Nielsen's ten principles. H1 visibility, H2 real-world match, H3 control and freedom, H4 consistency, H5 prevention, H6 recognition over recall, H7 efficiency, H8 minimalist design, H9 recovery, H10 help. Each entry gives location, reproducible evidence, expected outcome, cause and impact, a preferred change and alternative, dependencies, access needs and acceptance test.

### F01 · A manual report can inherit external delivery

**S4 · High · Implementation defect · I C J L W · R1 R3 R5 R6 X1 X8**

**D + I · Reports / Create report and queue shortcut · DRAW, ITEMS, API.** To reproduce safely, use a test sink and a run whose monitor has an enabled email destination. Generate a manual report. My browser fixture used a monitor without configured email and the measured request omitted delivery overrides. The handler merges defaults, filters enabled channels and can call email with attached content or store a Chatbook. Audio can also default on. No actual send was attempted here.

**Impact.** A private one-off edition can reach an unintended audience. A creation verb conceals inherited side effects, violating H1, H3 and H5.

**Change · M.** Resolve the plan before commit and explicitly disable inherited external delivery and audio for one-off requests unless chosen. Alternative interim guard — block until effective destinations are reviewed. Coordinate server defaults, client versioning and existing scheduled clients.

**Acceptance.** With email, Chatbook and audio enabled upstream, drawer, shortcut and regeneration cause zero unconfirmed external calls. Scheduled delivery still follows its saved plan. Keyboard and speech users can inspect named destinations and choose an explicit send.

### F02 · The drawer omits queued articles while declaring complete coverage

**S4 · High · Implementation defect · R I J C W · R1 R2 R3 R6 X3**

**D + I · Reports / Report readiness · DRAW:175–227, ITEMS:992–1054, API.** Queue 500 from one run. Open the drawer, then generate separately from Updates. Observed 200 and 500 IDs respectively. Page-local counts support a false all-clear.

**Impact.** Users expect identical evidence for identical queues. A polished partial report can drive wrong conclusions. H1, H4, H5.

**Change · M.** Share a selection resolver, reconcile IDs and total before generation, label sample and truncation. Alternative immediate guard — block incomplete pages with an explanation. Depends on stable pagination, concurrent queue changes and missing-ID behavior.

**Acceptance.** Test 0, 8, 9, 199, 200, 201 and 500 plus a removed item. Both paths submit exactly the intended set once or stop. Announce “Showing 8 of 500” and any unresolved difference before Generate.

### F03 · Regeneration changes the evidence population

**S4 · High · Implementation defect · R C I J · R3 R5 X10**

**D + I · Reports / Regenerate Output · OUT:419–450, REGEN:827–855, API:6908–6920.** Queue three of twelve ingested items. Generate and regenerate unchanged. The first POST contained the three IDs. The second sent run, type and title. Without IDs the handler falls back to ingested items.

**Impact.** A wording revision can introduce unreviewed material and invalidate edition comparisons. H3, H4, H5.

**Change · M.** Carry verified snapshot IDs, format, preset and template version by default. Offer a separate refresh with a diff. Alternative for legacy reports — require reselection. Depends on retention and evidence lookup.

**Acceptance.** Later additions never enter same-input revisions. Missing originals stop the action with named choices. Read aloud additions, removals and version. Prior edition remains reachable until expiry.

### F04 · Checked articles and the briefing queue are disconnected

**S3 · High · Information architecture · N R I J K · R1 R2 X3 X6**

**D + I · Updates / Saved views and bulk actions · ITEMS:876–905, 2418–2557, 2949, DRAW.** Check twelve updates, open Reports and create. The drawer says zero when no item was queued. Selection is scoped to the visible page. The queue label also suggests the next briefing, though FUL selects ingested items from its own run.

**Impact.** Users expect to transform what they just chose. They have to reconstruct selections or may curate the wrong output. H2, H6, H7.

**Change · M.** Add “Report from 12” with frozen IDs and rename persistent state “Report queue”. Alternative — bulk queue selected and open that run, disclosing any prior queue. Depends on cross-run validation.

**Acceptance.** Twelve selected plus two prequeued defaults to exactly twelve. Switching filters preserves an explicit tray or warns. Announce count and removals. Explain mixed-run limits before leaving Updates.

### F05 · Alert labels overpromise matching intelligence

**S3 · High · Usability defect · N D C J · A1 A2 A5**

**I · Alerts / Rule kind and Match mode · ALERT:55–96, MATCH:47–93.** Apply Exact to Cedar with title Cedar and a nonempty URL. Equality tests the joined string. Entity and classification share the text matcher.

**Impact.** Expecting a word or entity match can leave the inbox silent. H2, H5, H10.

**Change · S for labels, M for new operators.** Explain fields and case, label existing Exact “Entire combined text, case-sensitive”. Add whole-word and field modes separately. Alternative — expose current expert modes behind Advanced with examples. Preserve existing stored semantics.

**Acceptance.** Examples correctly predict Cedar, cedar, Cedars and URL-only matches. Help is associated with each control and read without hover. Existing rules do not change behavior.

### F06 · Monitor preview and execution can disagree on inclusion

**S3 · High for code divergence, conditional runtime impact · Implementation defect · R D W · B2 B5 X6**

**I · Monitors / Filters · FILTER:132–161, MON:1183, PIPE:786–805.** Use an include rule and a nonmatching sample where effective require-include is off. Client preview gates on the presence of include rules. Runtime consults an override, organization and environment.

**Impact.** Users expect preview to predict the next collection. An apparently filtered newsletter can include irrelevant articles. H1, H4, H5.

**Change · M.** Preview through the same evaluator with effective policy. Alternative — identify simulation limits and show policy before trusting counts. Requires settings resolution and test fixtures.

**Acceptance.** Compare preview and runtime for override true/false/inherit, no includes, multiple include/exclude/flag orders. A textual reason names the decisive rule and policy for every sample.

### F07 · Manual creation ends with a scheduling command

**S2 · High · Interaction design · N P K · B1 B3 X10**

**D · Cadence → Test · WIZ:1202,1539, OV:758–773.** Choose Manual only. Receipt says manual, action says Activate schedule. It set active, omitted schedule expression and did not trigger a run.

**Impact.** Users cannot tell whether anything will arrive. H2, H4.

**Change · S.** Use Save for manual use and separate Run now. Alternative — dynamic single action with a next-step link. Depends on schedule mode.

**Acceptance.** Manual confirmation announces no automatic check, scheduled mode names next local check, explicit Run now creates exactly one attempt. Preserve keyboard position.

### F08 · Briefing setup hides relevance and future editing

**S3 · High · Information architecture · N P R I · B1 B2 B4 B5 X11**

**D + I · Empty state → setup → Monitors · NEW, WIZ, MON.** Start with a topic and no feed address. The first call to action names the container. Setup offers editorial shape but filter editing lives under Monitors. The combined path ends with a Watchlist-created notice.

**Impact.** Readers can mistake a name, objective or premise for a topic filter and miss where to improve results. H2, H6, H8.

**Change · M.** Expose “Daily briefing”, suggest a name, offer discovery and optional topic with counted examples, then link Edit future briefings. Alternative — cross-link the existing monitor filter editor. Depends on F06.

**Acceptance.** From zero, reach source choice with one action. Changing topic changes explained examples. Confirmation includes next check, location and an accessible edit link.

### F09 · Processing mode, provider and resource use are unclear

**S3 · High · Usability defect · L N I · B1 B3 B4 R3 R6**

**D + I · Briefing advanced fields and Test, report drawer · WIZ:1333–1364, FUL:387–443, API:6970–7200.** Compare categorical LLM notice with templated text rendering. Turn audio on to see duration, then find provider overrides. No effective per-stage exposure or budget at commit.

**Impact.** Users cannot predict local feasibility, cost, output shape or what leaves their machine. H1, H5, H10.

**Change · M/L.** Resolve a per-stage processing summary. Alternative — name known defaults, state unknowns and offer text-only. Requires provider capability, pricing and context metadata where available.

**Acceptance.** Template-only, offline local, hosted and unavailable cases have different readable summaries. Switching boundary requires confirmation. Missing estimates are never displayed as free. Audio failure preserves text.

### F10 · A saved rule gives no proof of monitoring or delivery

**S3 · High · Missing functionality · D P J K · A1 A3 A4 A5 X4 X11**

**D + I · Alerts / inbox · ALERT, MATCH:168–240, PIPE:897–918.** Save an enabled rule. Check its row for last evaluation, eligible count, next check and delivery. These are separate from monitor health or absent. A notification attempt follows record creation.

**Impact.** Critical severity may be read as immediate delivery. An empty inbox cannot explain an outage. H1, H9.

**Change · L.** Show last evaluation, match, notification attempt and next eligible check with distinct statuses. Alternative — link relevant monitors and routing settings immediately. Requires scoped evaluation and notifier receipts.

**Acceptance.** No active monitor, checked zero, no match, matched but delivery failed and delivered have distinct accessible text and recovery. A test message is clearly labeled and never counted as a match.

### F11 · Rule editing can lose constraints and cannot demonstrate a condition

**S3 · High · Implementation defect and interaction gap · C D W J · A1 A2 A5 A6**

**D + I · Alerts / Edit · ALERT:234–279, DB:5225–5234.** Seed feed IDs [101] plus tag news. Rename only. The PATCH contained only tags in source constraints. Persistence replaces the object. Only a single pattern is visible and there is no historical preview.

**Impact.** A harmless rename can broaden scope invisibly. There is no easy way to detect that error. H3, H5, H6.

**Change · S then L.** Preserve untouched constraints or omit them on PATCH. Display read-only unsupported scope before enabling. Add read-only historical simulation using the production matcher, then grouped clauses. Alternative — refuse lossy edits with an explicit reason.

**Acceptance.** Rename preserves IDs, types, URL and tag constraints. Simulation creates zero alerts or sends. Keyboard users can add, negate, remove and hear a whole group, including conflicting conditions.

### F12 · Alert fatigue and temporary monitoring lack lifecycle controls

**S2 · High · Missing functionality · P J C W · A3 A4 A7**

**I · Alerts / rule and inbox · ALERT:488–677, MATCH, SCHEMA:140–184.** Dismiss one story and consider another source's copy. Different items can generate records. The switch is indefinite. No per-rule expiration, snooze-until or story cooldown is exposed.

**Impact.** People disable valuable rules to control interruption. H3, H7.

**Change · M/L.** Separate record matches from interrupt me. Offer snooze, digest and an optional end date. Alternative — visible review reminders and a quick mute link. Needs reliable time and routing semantics.

**Acceptance.** A two-week interval names zone and end time, expiry preserves history, snooze suppresses delivery only and grouped coverage still links both sources. Announce muted versus disabled without color.

### F13 · Failures and long operations lack a consistent return point

**S3 · High · Interaction design · N L K W · B3 A5 R4 R6 X9**

**D + I · Test, Latest briefing, Create report · WIZ:588–670, OV, RUN, DRAW:216–234.** Fail an audio sample, then a manual request with a missing template. The wizard identifies a stage and run. The drawer reduces the latter to a generic message. A loading button is not a durable progress record.

**Impact.** Users may repeat slow or externally visible work after timeout. H1, H9.

**Change · M/L.** Map error codes to corrective actions and persist operation links. Alternative — keep the form open with specific error and check-history link. Needs API correlation and cancellation semantics.

**Acceptance.** Missing template links to replacement. Pending, empty, partial, failed and cancelled differ. Retry audio preserves text. After reconnect one action resolves to one visible operation. Status updates are announced once.

### F14 · Creation state and focus disappear across navigation

**S3 · High · Implementation defect · K N W I · B1 B3 A1 R1 R4**

**D + I · Responsive shell and local editors · UI:2079–2104, DRAW:104–133, ALERT:132–146, OV:1038.** Type a report title, cross 768 px downward, reopen. The title was blank. An alert draft disappeared after reload. The audio setup closed on narrow resize. After alert and report submission focus was on body.

**Impact.** Rotation or magnification can discard work or disorient a keyboard user. H3, H5, H9.

**Change · M.** Keep a stable editor and return anchor, preserve scoped drafts with explicit discard. Alternative — guard dirty dismissal and retain state in the route. Decide sensitive storage and expiry first.

**Acceptance.** Resize, back, refresh and offline recovery keep valid input or provide an explicit safe resume. Switching account never restores another user's draft. Escape returns to opener, successful creation focuses result.

### F15 · Visual readiness exceeds evidence actually checked

**S3 · High · Usability defect · R I C J · R1 R3 R5 B4**

**D + I · Create report / readiness · DRAW:53–94,382–454, EVID:286–377.** Compare checks for an old news item or missing origin. The drawer can lack a server warning. Only eight rows are shown. Evidence presence alone cannot verify a generated assertion.

**Impact.** A green label can encourage publication of unsupported interpretations. H1, H5.

**Change · M.** Use the same readiness service, label sample size, show coverage by full text, summary and missing origin, then make claim verification optional and explicit. Alternative — rename local state “Basic checks passed” and link complete evidence.

**Acceptance.** Missing provenance, stale news, unread items and weak coverage yield consistent explanations. All included sources are reachable in a keyboard-readable list. Generated commentary and source excerpts remain distinguishable in export.

### F16 · Useful context does not travel into the next task

**S2 · High · Product opportunity · N R I C J · A6 R7 X1–X6 X10**

**I · Reader, inbox, preview, saved views · ITEMS, OUT, PREVIEW:119–138.** Open a relevant article or edition. Chat exists. Starting a scoped rule or scheduling the query requires reconstruction.

**Impact.** The best moment to capture intent is lost. H6, H7.

**Change · M per handoff.** Start with article → prefilled rule and edition → briefing draft, using named source, window and provenance. Alternative — copy interoperable criteria with review. Requires scope validation.

**Acceptance.** Each handoff identifies retained and unsupported fields, has a cancel-and-return action, and causes no send or activation until confirmed. Announce the source context.

### F17 · Reuse obscures revision and inheritance

**S2 · Medium · Information architecture · W C R I · B5 B6 R4 X2 X8 X9**

**I · Clone, presets and template history · CLONE, MON:1734, TPL:819–842, FUL:406–423.** Copy a monitor and change scope. Copy starts inactive but retains output preferences. Presets have a narrower boundary. Scheduled renderer loads template by name, while manual creation can resolve a version.

**Impact.** Experts cannot easily predict what changes across editions or restores. H3, H4, H6.

**Change · M.** Show inherited versus changed rows, clear recipients by default on copy, name template resolution policy, allow revert by creating a revision. Alternative — inactive copy plus mandatory review checklist. Requires version and reference policy.

**Acceptance.** Copy never alters original. Diff shows scope, cadence, recipient and version changes in text. Pinning is offered only on paths that honor it. Restore leaves prior evidence accessible.

### F18 · Scope boundaries are hard to inspect at scale

**S3 · High · Backend and UI limitation · W R C J · B2 B6 R2 R6 X7 X12**

**D + I · Feed picker, deletion and run choice · OV:224–232, SRC, DRAW:139–190, API:6908–6916.** Search for a feed past the first 200 in guided setup, inspect a tag-only dependency, or combine two runs. The picker maps a single page. Deletion lookup uses direct active source IDs. Manual reporting enforces a single run.

**Impact.** A missing option may be mistaken for an absent source or an apparently safe removal. H1, H6, H7.

**Change · M for lookup, XL for combined scope.** Add paginated search, effective dependency review and visible run limits. Alternative — route to advanced scope with disclosed bounds and split mixed sets into separate reports. Needs membership, permissions and provenance resolution.

**Acceptance.** Find source 201 and 501, retain choices across pages, name indirect impacts and distinguish unknown lookup from none. Show a safe mixed-run alternative. All counts are accessible.

### F19 · Reduced motion leaves choice menus outside the viewport

**S4 · High for this environment, medium portability · Implementation defect · K and reduced-motion users · B1 B2 B3 A1 A2 R1 R4**

**D · Schedule, Match mode, Format · WIZ:1202, ALERT:416–445, DRAW:329–354, CSS:1450.** Enable reduced motion, open a select and inspect option bounds. See section 13 for paired positions. Arrow keys worked while ordinary pointer selection could not reach the list.

**Impact.** A user who needs both reduced motion and a pointer cannot reliably choose non-default values. H3, H4.

**Change · M.** Repair shared popup lifecycle after reproducing against the baseline and shared layout changes. Alternative — a native select for simple choices. Preserve reduced motion.

**Acceptance.** Both preferences place all three menus inside the viewport for mouse, touch and keyboard. Repeated opens and Escape work. Busy indicators and accessible names settle after completion.

### F20 · Contrast and reflow obscure controls and errors

**S3 · High · Visual design and accessibility · K N P · B1 A1 R1**

**D + I · Dark theme, header, form error · UI, ALERT:457–478, OUT, CSS.** Submit a blank rule, inspect the desktop active step and More filters, then constrain the header to 390 px. Measurements in sections 13–14.

**Impact.** Low-vision users can miss correction text or misread a control as disabled. The inline rule error lacks association. H1, H9.

**Change · S/M.** Use tested semantic error and action tokens, connect errors to fields and wrap or consolidate header utilities. Alternative — move secondary actions into a named menu. Coordinate shared theme and translations.

**Acceptance.** Both themes pass contrast checks for normal text and controls. Required errors are announced with fields. Header actions remain reachable at 320 CSS px without page-level horizontal scrolling. Provide a named current step when steps scroll.

### F21 · Repetitive analysis has no reviewable assisted setup

**S0 · Medium · Product strategy · C W P · A2 B4 X10**

**I/S · Discovery, rules and editorial setup · NEW, ALERT, WIZ.** A person can discover feeds and build conditions manually. No reviewed translation from a recurring research question into supported groups was found here.

**Impact.** Translating intent repeatedly costs time, but automatic activation would create greater risk. H3, H7.

**Change · L.** Pilot an opt-in suggestion with editable clauses and examples only after F06 and F11. Alternative — deterministic templates for common phrases. Requires capability discovery and local control.

**Acceptance.** Every suggested clause can be removed by keyboard. Unsupported intent is named. Suggestions neither save nor contact external services without the user's choice. Manual setup remains equally available.

## 17. Proposed information architecture

**Direction B.** Keep Watchlists as a visible context and use three verbs throughout. Preserve Feeds and Updates as primary destinations. Rename the output destination “Reports & briefings” with a secondary Templates view. Add an Automations index over existing monitors and rules, with History reachable there and on each object. Existing aliases and bookmarked run/output URLs should still resolve. A person can reach the same editor from a source, a selection, a prior edition or the creation menu.

```mermaid
flowchart TD
  W["Watchlist · feeds and health"] --> U["Updates · read and select"]
  W --> V["Saved view · live query"]
  U --> S["Selection · fixed articles"]
  U -->|phrase or source| A["Alert me"]
  V --> B["Keep me informed"]
  V -->|freeze now| R["Make a report"]
  S --> R
  W --> A
  W --> B
  T["Templates · structure and revision"] --> B
  T --> R
  B --> BP["Review next check and sample"]
  A --> AP["Review matches and routing"]
  R --> RP["Review exact evidence and audience"]
  BP --> M["Automations · schedules and rules"]
  AP --> M
  M --> H["History · checks, matches, delivery"]
  H --> I["Alerts inbox"]
  H --> O["Reports and briefings · editions"]
  RP --> O
  I -->|choose matches| S
  O -->|reuse with fresh scope| B
  O --> D["Verify / discuss / save / export"]
```

**Shared behavior.** A short, readable summary answers what, why, when, where and how much. Scope retains its type — fixed IDs, live query or source membership. A user can inspect one rejected example, resolve missing inputs, test without external action, review any real send and return to unfinished work. Existing checks remain a monitor. A one-off report remains an artifact. The design needs no new universal persistent workflow type.

## 18. Redesign alternatives and decision matrix

| Dimension | A · Incremental | B · Intent-specific starts with shared review | C · Unified staged workspace |
|---|---|---|---|
| Rationale and IA | Repair current grouped tabs and vocabulary | Users choose an outcome, then see just its consequential choices. Add cross-links and the index in section 17 | A single workspace composes reusable inputs, rules, timing, transformation and routes |
| Primary flows | Wizard with relevance link, inline rule with preview, drawer with exact counts | Briefing from feeds/view → review sample → schedule. Alert from phrase → replay → enable. Report from selection → inspect evidence → generate | Choose starter → edit relevant stages → simulate → save and run or enable. One-off path must skip trigger and ongoing delivery |
| Strength | Small releases, familiar shortcuts | Shared trust controls without teaching every user orchestration | Excellent for branching, reuse and complex analyst pipelines |
| Cost and user tradeoff | Navigation and repeated setup persist. Easy for returning users, weaker novice choice | More entry points can conflict. Experts need direct edit and saved defaults. Novices avoid run IDs but must still learn scope | Long learning curve, more decisions for one keyword, high support burden |
| Backend and migration | High compatibility. Preserve deep links and records. Some guards need server resolution | High for current single-run flows. Add adapters incrementally for previews, evaluation receipts and combined selection. No automatic conversion of old schedules | Low without a versioned execution model, migration map, dual read, rollback and permission review |
| Access and maintenance | Fix existing focus, labels and tokens in several places. Drift risk | One review pattern, headings, keyboard return and responsive behavior. Requires shared ownership across WebUI and extension | Stage ordering, validation across branches and non-drag editing are costly. New graph semantics can outgrow the existing runtime |
| Engineering and wireframe | S–M by correction · [A](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Wireframes.md#direction-a) | M–L by flow · [B](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Wireframes.md#direction-b) | XL across services · [C](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Wireframes.md#direction-c) |

### Weighted choice

Scores are explicit design judgments, 1 weak to 5 strong. Weights reflect consequences of wrong evidence or delivery first, ease of learning next, then access, repeated work and engineering fit. Weighted total = sum of score × weight / 100. Two extra rows isolate the alternatives of shared controls alone and a universal intent wizard.

| Model | Predictability 25 | Novice 20 | Access 15 | Reuse 15 | Backend fit 15 | Maintenance 10 | /5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · independent repaired forms | 3 | 3 | 3 | 2 | 5 | 3 | 3.15 |
| Related forms, shared controls only | 4 | 3 | 4 | 3 | 5 | 4 | 3.80 |
| One common intent wizard | 4 | 4 | 3 | 3 | 3 | 3 | 3.45 |
| C · staged automation workspace | 4 | 2 | 2 | 5 | 2 | 2 | 2.95 |
| B · contextual starts and distinct editors | 5 | 4 | 4 | 4 | 4 | 4 | 4.25 |

**Strongest argument against B.** If most customers run one daily monitor and rarely convert work, the new index duplicates navigation while creating permanently higher translation, state and permission costs. Shared controls alone may then deliver enough benefit. If backend fit had 50% weight with the balance allocated proportionally, shared controls alone would narrowly outrank B. Start with the A corrections, test contextual actions inside existing tabs, and add the index only if users still cannot find their schedules or repair failures.

### Pattern selection

| Pattern | Best use and boundary |
|---|---|
| Single-page / inline | Simple rule beside the article or inbox. Expand only when grouping or testing. Keeps evidence visible. |
| Short wizard | Briefing prerequisites, schedule and consequences. Allow direct return to completed steps. Avoid forcing an experienced edit through the sequence. |
| Drawer | Report on a small selection with persistent count. Promote long reading, many sources and complex rule logic to a page. |
| Modal | Confirm a consequential send or discard. Avoid stacking configuration or preview on another modal. |
| Dedicated page | Large report, template editing or advanced groups with URL and resume. More navigation for a quick keyword. |
| Conversational | Optional translation to checkable clauses. No invisible activation or dependence on available inference. |
| Template-first | Repeatable client structure with a named revision. Offer after scope unless entering from a saved template. |
| Split-pane | Desktop configuration with a small debounced sample, evidence and reasons. Stack with a persistent count and accessible preview jump on narrow screens. |

## 19. Annotated wireframes

[Open the complete annotated wireframe book](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Wireframes.md). W01–05 cover entry, sources and briefing. W06–08 cover rules and historical testing. W09–12 cover reports, templates and outcomes. W13–16 cover editing, empty states, recovery and mobile. The book includes distinct A and C sketches. All sample names, dates, results and counts in the book are illustrative proposals.

The shared preview must answer these questions before activation. For briefings show eligible feeds, why items would be skipped, cap, a clearly dated example, next checks and destination. For rules show matched fields, counterexamples, noisy days, eligible monitors and test routing. For reports show full versus sampled set, exclusions, evidence and an example section. Across all three disclose unknown estimates, what happens on zero results, and where a failure can be repaired.

## 20. Prioritized remediation roadmap

Order uses user harm, task exposure, severity, confidence, engineering effort, prerequisites and reversibility. Exposure estimates reflect task structure, not measured traffic. High-consequence conditional sends outrank frequent cosmetic friction. Independent actions can be released with existing APIs. Coordinated changes need a shared contract or product decision.

| Rank | Horizon and action | Why now | Effort and coordination |
|---|---|---|---|
| 1 | H0 F01 guard inherited delivery | Potential unintended disclosure on manual work | M · coordinated client/API defaults, independently block unknown plans |
| 2 | H0 F02 stop false completeness | Verified omission at scale, incorrect conclusion | S guard then M shared resolution |
| 3 | H0 F03 freeze regeneration inputs | Selected evidence can silently expand | M · coordinate snapshot and retention |
| 4 | H0 F19 restore reduced-motion menus | All three workflows, reproducible pointer block | M · shared component, independent of data changes |
| 5 | H0 F11 preserve rule constraints | Rename can change scope | S · independent PATCH correction |
| 6 | H0 F20 fix contrast and error associations | Common actions, low-risk token and label changes | S/M · theme and form owners |
| 7 | H1 F04 report from selection | Removes repeated work at a frequent decision | M · depends on F01–03 |
| 8 | H1 F06 reconcile preview with filters | Protects every dependent briefing and rule | M · server/client parity |
| 9 | H1 F10 rule health and delivery | Silence otherwise remains ambiguous | S links, L coordinated receipts |
| 10 | H1 F14 preserve drafts and focus | Prevents lost work across device sizes | M · independent stable mounting then storage policy |

- **Horizon 0, immediate.** Also ship manual action copy F07, accurate matching labels F05 and specific template errors F13 independently. Release guards before large editors. Preserve existing stored schedules.
- **Horizon 1, core.** Add a daily starter and relevance link F08, processing summary F09, persistent operation status F13, shared readiness F15, search and dependency warnings F18. Introduce historical read-only simulation F11 before expanding operators.
- **Horizon 2, structural.** Validate the index and contextual actions F16, add grouped rules F11, snooze/expiry F12, revision comparisons F17, durable history F10/F13 and authorized combined reporting F18. Separately review each expansion.
- **Horizon 3, strategic.** Pilot inspectable rule suggestions F21, then optional personalized prioritization from explicit feedback. Only revisit C if observed repeated branching cannot be served by scoped reusable definitions. No automatic changes to live rules.

| Priority within each | Briefing | Alert | Report |
|---|---|---|---|
| 1 | F19 restore scheduling choices | F11 preserve constraints | F01 review audience |
| 2 | F06 trustworthy topic filtering | F19 restore mode choices | F02 reconcile whole queue |
| 3 | F08 start and edit by goal | F05 define matching | F03 preserve inputs |
| 4 | F09 name processors and limits | F10 explain silent rules | F04 generate from checkmarks |
| 5 | F07 manual versus scheduled | F11 historical trial and conditions | F15 evidence before release |

Keep existing grouped navigation as a fallback during testing. Keep links, monitor cloning inactive, advanced cron, per-stage recovery, source health, template versions, article Chat, audio transcripts where available and immutable evidence. Product decisions are in section 22. No implementation work has been started.

## 21. Proposed usability testing plan

**Research question.** Can someone choose a goal, predict scope and destination, produce a useful result and fix a problem without learning the execution model? Separate discovery from speed on familiar tasks and separate “submitted” from “succeeded”.

### Phase 1 · Local AI agent baseline and repeat checks

Use the [reusable runner](../../tools/ux_eval/README.md) and the [frozen baseline report](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline/README.md). Start from the reviewed WebUI revision before changes. Cross all 32 goals in §7 with three relevant persona briefs from §4 per goal. That makes 96 isolated attempts. Keep goal, persona, viewport, fixture, model, action budget and scoring fixed for the paired rerun. A persona is a prompt condition. It does not represent an actual participant or access method.

1. Start each attempt with fresh browser storage, synthetic data and intercepted requests. Use the specified natural entry and disclose any preselected inputs. Include unsupported goals and report missing evidence.
2. Give the model the goal, user context, rendered text, available controls and recent actions. Withhold source code, expected routes, finding IDs and grading criteria. Record the choices offered as well as actions taken so reviewers can spot a control the runner missed.
3. Have the model predict completion from the final screen. Check submissions independently against expected population, configuration or recovery stage where the fixture supports it. Record a mismatch even if the UI appears successful. Keep exploratory outcomes separate. A simulated request cannot prove delivery, comprehension or usefulness.
4. Review the action logs, final screenshots, accessibility scans, browser errors and repeated actions. Reproduce suspected defects manually or with a deterministic test. Classify fixture, policy and control-extraction failures separately from product defects. Keep blocked or invalid runs visible and correct harness defects before comparing builds.
5. Compare matching sessions on verified checkpoints, new mismatches and lost capabilities first. Then inspect changes in actions and recovery for comparable outcomes. Escalate unexpected recipients, omitted inputs and duplicate requests for direct investigation. Reserve human time, confidence, SEQ, SUS and release thresholds for Phase 2.

**Baseline recorded on the pre-change WebUI.** All 96 attempts have traces and final screenshots. Of 18 with a submission check, three requested only the failed audio stage, five submitted conflicting report inputs and ten did not reach a decisive request. The other 78 were exploratory. Both submitted 500-item attempts sent 200 IDs. All three regeneration attempts omitted the original IDs. The agent predicted completion every time, so that answer provides no usable success signal. See the [session index](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline/Index.md) for the evidence and individual denominators.

### Phase 2 · Human usability study

**Recruitment.** Two formative rounds of eight, followed by a larger comparative study if decisions depend on small differences. Recruit four casual/news or time-constrained readers, four researchers/analysts, four journalists/developers/competitive monitors and four automation-heavy or local-only operators across rounds. Include at least six participants using their habitual access methods across those groups, including keyboard only, screen reader and magnification. Include novice and experienced self-hosters, users who avoid AI, mobile users and people who work in a different zone from the server. Screen for actual recurring monitoring, publication or source-triage behavior. Avoid relying on project contributors. Compensate participants, offer breaks, consent to recording separately and use fictional feeds and sink destinations.

**Protocol.** Conduct 60–75 minute sessions. Start with a recent real monitoring need, device and risk boundaries. Show neither a feature tour nor expected labels. Ask participants to think aloud for discovery, then use a silent timed repeat. Before each consequential action ask what information will be included, who will receive it and what will happen next. Let them make recoverable mistakes. Wait 45 seconds after a clear impasse before a neutral prompt, then give a location hint only if needed. Record each intervention. Never rescue a participant by taking their controls unless requested. Debrief perceived trust, terminology and unsupported expectations.

| Task from a natural start | Independent success and trap to seed |
|---|---|
| New account with two candidate sites | Schedule a 07:00 local short briefing, locate proof and name its destination. Seed one paused feed and optional audio. |
| Article about Cedar | Set up a company alert, exclude opinion, explain one hit and one miss. Seed an irrelevant URL-only match. |
| Silent alert or repeated story | Identify no collection versus delivery failure. Silence duplicates for two weeks while retaining history. |
| Twelve checked articles, two older queued | Produce an edition containing exactly twelve, find one summary-only item, export and discuss with citations. Seed inherited email. |
| Weekly 500-item evidence task | Identify omitted material before publishing, change one section with the same inputs and locate both editions. |
| Audio failed after text succeeded | Find text, repair the failing part, avoid a duplicate send and identify the next check. Rotate or zoom during an unfinished edit. |

Use matched but different topics and equal source quality, latency and injected faults. Assign first-use tasks between groups to reduce learning. Counterbalance within-subject repeat tasks AB/BA across the current WebUI and a working prototype of B. Compare equivalent fidelity and split results for existing-only or proposed-only functionality. The text wireframes support comprehension interviews, not timing comparisons. Re-test on the extension after WebUI improvements.

**Measures.** Start when the task is understood and the initial screen is ready. Stop separately at correct saved state and first independently verified result. Record service wait, active time, abandonment, wrong scope, omissions, wrong destination, duplicate submissions and assistance (none, prompt, hint, takeover). Report tasks with ≥1 error / attempted tasks and critical incidents separately. Capture post-task confidence 1–5, a seven-point Single Ease Question from very difficult to very easy, and the standard ten-item SUS after each comparable product condition. Use standard alternating SUS scoring, report the 0–100 score separately from success proportions. Compare medians, ranges, paired differences and observed recovery patterns. Do not claim statistical significance from formative samples.

**Candidate targets, unvalidated.** At least 80% independently reach a correct first setup within 120 seconds with a working source available. At least 90% predict population and audience, at least 85% recover without a hint, median confidence ≥4/5, SEQ ≥5/7 and SUS ≥75. Aim for fewer than 10% of attempts with a recoverable scope error, zero unintended sends, zero undisclosed omissions and no keyboard-only blocker. Treat any critical incident as a reason to investigate before release. Report denominators by scenario and access method. Plan a powered sample from pilot variance if making a quantitative product decision.

Ask “What did you expect to happen when you pressed that?”, “Which sources did not contribute?”, “What would convince you the alert is working?”, “What should change on the next edition?”, “Where did your data go?” and “Which action would you repeat manually instead?”

## 22. Open product decisions

| Owner decision | Recommended starting position | Evidence that would change it |
|---|---|---|
| Is a briefing a separate object or the scheduled outcome of monitoring? | Keep the outcome distinct in language, retain monitor implementation | Repeated demand for several independent publication schedules per collection |
| May manual work inherit external delivery? | Require explicit review per audience and operation. Preserve scheduled contracts | Verified intentional batch workflows with durable, revocable consent |
| What does importance mean? | Explicit criteria, source priority and disclosed recency before personalization | Reliable editorial feedback and evidence that learned ranking improves recall |
| Is cross-run or cross-Watchlist reporting a core promise? | First preserve same-run selections. Combine only authorized snapshots and label gaps | Observed weekly workflows routinely span multiple runs and reject split output |
| How should no-news, failed checks and expiry behave? | Preserve a quiet receipt, distinguish incomplete coverage, allow optional notification suppression and end dates | Users need auditable proof of every scheduled send or regulated retention |
| What belongs in drafts and templates? | Account-scoped, expiring drafts, structure-only reusable templates and explicit revision policy | Deployment requirements demand server synchronization or forbid persistent drafts |
| How much AI assistance is appropriate? | Optional inspection and suggestions, deterministic path remains complete | Demonstrated savings with no loss of control or local privacy |

Engineering can resolve focus order, responsive mounting, error associations, pagination guards and preservation of unedited fields without redefining these product semantics.

## 23. Implementation dependencies and risks

1. **Make current actions safe first.** Compare drawer, shortcut and regeneration request contracts against the real handler using isolated test sinks. Verify that explicit off overrides enabled settings, including compatibility paths. Avoid changing existing scheduled deliveries when changing manual defaults. Disclose a blocked action if the plan is unknowable.
2. **Define input identity before adding handoffs.** Reconcile counts and IDs, report missing records, preserve snapshot and template revision where supported. A paged fetch can race a queue edit. Reject mismatches or require a reviewed refresh. Avoid sweeping changes to storage for a UI-only starter.
3. **Share semantics, not just labels.** Match, filter and readiness previews must use the same policy as execution. Bound replay by permission, item count and timeout. No preview writes, external notifications or model calls unless explicitly selected. Separate evaluation from dispatch receipts and retain only necessary metadata.
4. **Protect continuity.** Scope recovery to user, server and Watchlist. Prove account switching, stale requests, duplicate clicks, expiration, unsupported old templates, partially offline clients, daylight-saving boundaries and cancellation. Do not offer replay, pricing or rollback the system cannot honor.
5. **Release reversibly.** Keep grouped tabs and deep links while testing contextual entries. Compare WebUI and extension, light/dark, reduced motion, RTL and actual zoom. Provide an opt-in local diagnostic trace for development, not new telemetry. Stop rollout on changed recipients, mismatched article sets or lost keyboard access. Review durable changes against ADR-003 and the ADR index before implementation.

## 24. Evidence and references

**Reproduction.** Use the WebUI development route and repository [readiness fixture](../../apps/tldw-frontend/e2e/workflows/watchlists-demo-readiness.spec.ts) with [auth seeding](../../apps/tldw-frontend/e2e/utils/helpers.ts) and [Updates examples](../../apps/tldw-frontend/e2e/workflows/watchlists-items.spec.ts). The temporary browser harness used bundled Playwright and synthetic in-memory routes. It kept compact navigation and did not clear Watchlist keys on refresh. No harness or test-server code is installed by this review.

| Evidence | Fixture recipe and observed client fact |
|---|---|
| First value | Empty arrays → custom News, example.com/news.xml → change hour to 7. No Watchlist write before test. Test made one list, one source, one inactive job and triggered job 303. Activation updates ended true, cron `0 7 * * *`. Manual-only case omitted cron and triggered no run on save. |
| Report differential | Watchlist 42, job 303, run 404, IDs 1…500, source IDs cycle 101–103, ingested, reviewed and queued. Paginate by requested page and size, return full total. Drawer request 200 distinct IDs. Shortcut 500 distinct IDs. |
| Checkmark differential | Repeat with 12 unqueued and check each. Selection count 12, drawer count 0. Separate 12 queued produced 12 IDs. Queue only 1–3, create, then regenerate. Follow-up body contained `run_id:404`, `type:briefing` and title, no IDs. |
| Failure | Simulate missing template on output creation, see generic failure, title retained while open. For audio set stage `generate_audio` failed with `provider_timeout`. Retry sample with ready projection reused one job for two triggers. Separate Latest briefing Retry request sent `stage:generate_audio`. Fixture stage combinations are synthetic. |
| Rule | New keyword Cedar → contains, medium, null constraints. Mock an existing rule with source IDs [101] and tag news, edit name only. PATCH included `source_tags:["news"]`, omitted IDs. No database mutation observed. |
| Accessibility | Inspect accessible role snapshots and active element after Tab/Enter/Space/Escape. Measure option bounding rectangles after opening with reduced motion and again without. Axe WCAG A/AA tags on dark blank-alert error, briefing format and report drawer. Confirm actual contrast and focus on deployment before declaring conformance. |

### Screenshot index

Unaltered local Chromium captures. The links are grouped by question and the adjacent text supplies the interpretation. The fixture intentionally varies data between paths.

- **First visit** — [Empty](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/01-empty.png), [custom or starter](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/02-setup.png), [new feed](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/03-feeds.png), [default cadence](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/04-cadence.png), [editorial options](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/05-format.png), [7 AM receipt](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/06-receipt.png), [activation landing](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/08-activated.png). Inspect the change from naming a Watchlist to managing a monitor.
- **Configuration and access** — [Audio fields](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/14-audio.png), [audio recovery](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/20-audio-recovery.png), [manual contradiction](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/27-manual.png), [reduced-motion menu](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/24-dropdown.png), [visible menu](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/26-motion.png), [long source list](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/28-feed-scale.png). The program title, dates and channel statuses come from the sample projection.
- **Alert** — [Empty-field error](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/09-alert-error.png) and [saved rule](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/10-rule.png). Compare field association and what the enabled row proves.
- **Report** — [12 checked](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/16-selected.png) → [zero queued](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/17-unqueued.png). Compare [12 queued](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/report1440.png) and [500 supplied](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/12-500.png) with [the Updates shortcut](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/13-queue.png). [Generated row](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/11-created.png), [injected failure with Next.js development overlay](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/18-failure.png) and [regeneration choices](WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/19-regenerate.png).
- **Responsive** — section 14 links the other captures, including equivalent zoom viewports. Static pictures cannot show focus sequence or payload differences. Use the traces above.

### Implementation key

The keys below apply throughout the register. Line anchors are starting points in the reviewed checkout. Read the named symbols if lines have moved.

| Key | Source |
|---|---|
| UI | [watchlists.tsx:1](../../apps/tldw-frontend/pages/watchlists.tsx#L1) · [option-watchlists.tsx:23](../../apps/packages/ui/src/routes/option-watchlists.tsx#L23) · [watchlists.tsx:80](../../apps/packages/ui/src/store/watchlists.tsx#L80) · [WatchlistsPlaygroundPage.tsx:1640](../../apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx#L1640) · [useWatchlistsViewport.ts:3](../../apps/packages/ui/src/components/Option/Watchlists/shared/useWatchlistsViewport.ts#L3) |
| CSS | [tailwind-shared.css:1450](../../apps/packages/ui/src/assets/tailwind-shared.css#L1450) |
| NEW | [WatchlistSetupWizard.tsx:183](../../apps/packages/ui/src/components/Option/Watchlists/SetupWizard/WatchlistSetupWizard.tsx#L183) · [StarterListsBrowser.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsBrowser.tsx#L1) · [WatchlistsDiscoveryChatDrawer.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/WatchlistsDiscoveryChatDrawer.tsx#L1) |
| WIZ | [PipelineWizard.tsx:588](../../apps/packages/ui/src/components/Option/Watchlists/OverviewTab/PipelineWizard.tsx#L588) · [pipeline-wizard-state.ts:160](../../apps/packages/ui/src/components/Option/Watchlists/OverviewTab/pipeline-wizard-state.ts#L160) · [pipeline-contract.ts:235](../../apps/packages/ui/src/components/Option/Watchlists/OverviewTab/pipeline-contract.ts#L235) |
| OV | [OverviewTab.tsx:666](../../apps/packages/ui/src/components/Option/Watchlists/OverviewTab/OverviewTab.tsx#L666) |
| MON | [JobFormModal.tsx:1183](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/JobFormModal.tsx#L1183) · [SchedulePicker.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/SchedulePicker.tsx#L1) · [JobsTab.tsx:398](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/JobsTab.tsx#L398) |
| FILTER | [FilterBuilder.tsx:765](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/FilterBuilder.tsx#L765) · [filter-preview.ts:132](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/filter-preview.ts#L132) |
| CLONE | [clone-utils.ts:11](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/clone-utils.ts#L11) · [output-presets.ts:1](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/output-presets.ts#L1) |
| SRC | [SourcesTab.tsx:374](../../apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx#L374) · [source-usage.ts:15](../../apps/packages/ui/src/components/Option/Watchlists/SourcesTab/source-usage.ts#L15) · [useScopeSources.ts:6](../../apps/packages/ui/src/components/Option/Watchlists/JobsTab/useScopeSources.ts#L6) |
| ITEMS | [ItemsTab.tsx:876](../../apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx#L876) · [items-utils.ts:488](../../apps/packages/ui/src/components/Option/Watchlists/ItemsTab/items-utils.ts#L488) · [watchlists.ts:963](../../apps/packages/ui/src/services/watchlists.ts#L963) |
| ALERT | [AlertsTab.tsx:249](../../apps/packages/ui/src/components/Option/Watchlists/AlertsTab/AlertsTab.tsx#L249) · [watchlists.ts:261](../../apps/packages/ui/src/services/watchlists.ts#L261) |
| MATCH | [content_alerts.py:47](../../tldw_Server_API/app/core/Watchlists/content_alerts.py#L47) · [watchlists.py:8495](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L8495) |
| DB | [Watchlists_DB.py:5225](../../tldw_Server_API/app/core/DB_Management/Watchlists_DB.py#L5225) |
| DRAW | [ReportBuilderDrawer.tsx:175](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/ReportBuilderDrawer.tsx#L175) · [watchlists.ts:1120](../../apps/packages/ui/src/services/watchlists.ts#L1120) |
| OUT | [OutputsTab.tsx:419](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/OutputsTab.tsx#L419) · [ReportEvidencePanel.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/ReportEvidencePanel.tsx#L1) |
| REGEN | [outputMetadata.ts:827](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/outputMetadata.ts#L827) |
| PREVIEW | [OutputPreviewDrawer.tsx:119](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/OutputPreviewDrawer.tsx#L119) · [watchlist-chat-handoff.ts:1](../../apps/packages/ui/src/services/tldw/watchlist-chat-handoff.ts#L1) |
| TPL | [TemplatesTab.tsx:261](../../apps/packages/ui/src/components/Option/Watchlists/TemplatesTab/TemplatesTab.tsx#L261) · [TemplateEditor.tsx:675](../../apps/packages/ui/src/components/Option/Watchlists/TemplatesTab/TemplateEditor.tsx#L675) · [VisualComposerPane.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/TemplatesTab/VisualComposerPane.tsx#L1) |
| RUN | [RunDetailDrawer.tsx:1379](../../apps/packages/ui/src/components/Option/Watchlists/RunsTab/RunDetailDrawer.tsx#L1379) · [RunsTab.tsx:1](../../apps/packages/ui/src/components/Option/Watchlists/RunsTab/RunsTab.tsx#L1) |
| PIPE | [pipeline.py:430](../../tldw_Server_API/app/core/Watchlists/pipeline.py#L430) · [workflows_scheduler.py:409](../../tldw_Server_API/app/services/workflows_scheduler.py#L409) · [watchlists.py:1](../../tldw_Server_API/app/core/Scheduler/handlers/watchlists.py#L1) |
| FUL | [briefing_contract.py:87](../../tldw_Server_API/app/core/Watchlists/briefing_contract.py#L87) · [briefing_fulfillment.py:251](../../tldw_Server_API/app/core/Watchlists/briefing_fulfillment.py#L251) · [briefing_fulfillment.py:387](../../tldw_Server_API/app/core/Watchlists/briefing_fulfillment.py#L387) · [briefing_fulfillment.py:1332](../../tldw_Server_API/app/core/Watchlists/briefing_fulfillment.py#L1332) · [briefing_projection.py:1](../../tldw_Server_API/app/core/Watchlists/briefing_projection.py#L1) |
| EVID | [report_evidence.py:286](../../tldw_Server_API/app/core/Watchlists/report_evidence.py#L286) |
| API | [watchlists.py:6852](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L6852) · [watchlists.py:6908](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L6908) · [watchlists.py:7000](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L7000) · [watchlists.py:7117](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L7117) · [watchlists.py:7332](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L7332) · [watchlists.py:7674](../../tldw_Server_API/app/api/v1/endpoints/watchlists.py#L7674) |
| SCHEMA | [watchlists_schemas.py:61](../../tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py#L61) · [watchlists_schemas.py:140](../../tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py#L140) · [watchlists_schemas.py:1197](../../tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py#L1197) |

### Prior decisions and regression evidence

- [Architecture overview](../Architecture/watchlists.md), [module guide](../../tldw_Server_API/app/core/Watchlists/README.md) and [ADR index](../ADR/README.md). The ADR index is more current for proposed partial and paused behavior. Use the mounted content rules and pipeline as evidence of execution.
- [April first-time experience review](../Plans/2026-04-04-ftue-chat-monitoring-watchlists-review.md), [February output UX plan](../Plans/IMPLEMENTATION_PLAN_watchlists_ux_review_07_output_generation_audio_briefing_2026_02_23.md) and [May cross-product review](WEBUI_EXTENSION_UX_HCI_AUDIT_2026_05_17.md). Older discovery concerns are not automatically current. The browser showed a tour offer and the current reader and preview include Chat handoffs.
- [First-class Watchlists](../superpowers/specs/2026-05-15-first-class-watchlists-design.md), [July briefing contract](../superpowers/specs/2026-07-09-watchlists-briefing-contract-ux-hardening-design.md), [starter lists](../superpowers/specs/2026-12-07-watchlists-starter-lists-design.md) and [feed discovery](../superpowers/specs/2026-12-07-watchlists-discovery-chat-design.md). Preserve the separation between collection, artifact and delivery, and the improving first-use path.
- Existing tests inspected, not run as part of this documentation review — [wizard receipt and gating](../../apps/packages/ui/src/components/Option/Watchlists/OverviewTab/__tests__/PipelineWizard.test.tsx#L158), [rules and stale scope](../../apps/packages/ui/src/components/Option/Watchlists/AlertsTab/__tests__/AlertsTab.test.tsx#L224), [builder defaults and warnings](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/__tests__/ReportBuilderDrawer.test.tsx#L208), [regeneration and focus](../../apps/packages/ui/src/components/Option/Watchlists/OutputsTab/__tests__/OutputsTab.regenerate-modal.test.tsx#L218), [evidence warnings](../../tldw_Server_API/tests/Watchlists/test_watchlist_reports_evidence.py#L150), [fulfillment retries](../../tldw_Server_API/tests/Watchlists/test_briefing_fulfillment.py#L626). Passing isolated examples would not settle cross-path parity. Reproduce the differential fixtures above before changing any production contract.

**Validation priority.** Start the moderated study in section 21 with the twelve selected articles and the silent alert. Ask participants to predict the exact source set and recipients before any action. If a participant cannot tell what will be included or where it will go, treat successful submission as incomplete evidence of usability.
