# Watchlists · Annotated wireframes

[Return to the review](../WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md) · TASK-16345 · 11 December 2026

**Proposals only.** These are structured text wireframes. Values, counts, names and timings are illustrative. Use the existing typography, semantic colors, tabs, status text, buttons, form controls and drawer components. Square brackets are actions or values, (●) is selected, [x] checked. The final bold action in each annotation identifies the commitment. Circled numbers connect a screen element to its design rationale. Dates use Pacific time for this example.

## Direction A

```text
News   Overview   Feeds   Alerts   Updates   Reports   Settings
       Latest briefing                       [Set up briefing]
       Checks daily at 07:00 Pacific         [Edit monitor]
       1 missing feed                         [Review feed]     ①

Alerts / Create rule                 Reports / Create report
Phrase [Cedar             ]          Run [Morning · Dec 11    ▾]
Contains · ignores case              12 of 12 queued · [View all]
[Explain matching]                   Reports only · [Review sharing]
[Cancel] [Save rule]                 [Cancel] [Generate report] ②
```

① Keep the current locations, expose the buried edit link. ② Correct the verbs, totals and consequences before shipping another entry point. The two panels represent separate existing tabs.

## Direction B

### W01 · Watchlists landing and entry points

```text
Watchlists / [Research desk ▾]                   [+ Watchlist]
Overview    Feeds    Updates    Automations    Reports & briefings
5 feeds · 4 checked · 1 paused                     [Fix feed]  ①

[Create briefing]       [Create alert]       [Create report]    ②
Read on a schedule      Find new matches     Use collected items

Latest   Morning research   Text ready · Audio failed   [Open]
Next     Daily 07:00 Pacific   [Edit future checks] [History]
Alerts   2 new matches                              [Review]
```

① Scope and availability precede action. ② These are peer choices, with the contextual primary action emphasized on entry from a selection. **Create briefing** starts W02. Preserve direct access to advanced monitors through Automations.

### W02 · Briefing start

```text
Overview / Create briefing                        [Save draft]
1 Content    2 Timing and delivery    3 Review
Briefing name [Morning research                ]    Suggested
From [Research desk · 5 feeds ▾]           [Change feeds]      ①
Topic [All new updates                         ]    Optional
Format (●) Short text  ( ) Spoken + text  ( ) Custom layout
        Five highlights with source links, when available
▸ Advanced · instructions, audience, structure
[Cancel]                                      [Choose timing]
```

① From zero, replace From with “Paste a site or feed” and “Browse starter packs”. Suggest a container name from the title. Offer **Choose timing** only after a source exists. The five highlights are a proposed explicit limit.

### W03 · Briefing source and topic selection

```text
Content / Choose feeds                             [Back]
[Search all 500 feeds                         ] [Add site]
[x] Lab journal   Full articles         [x] Systems weekly
[ ] City bulletin                      [ ] Local news · paused
2 selected across all pages                  [View selected]
Include (●) any ( ) all  [RAG] [retrieval-augmented generation]
Exclude [sponsored]   Search [Title + summary ▾]               ①
Window [Since previous successful check ▾]  [Change]
Group repeated stories [x] Keep links to every source

Last 7 days · sample                     [Explain exclusions]
14 eligible · 3 excluded · 2 related stories
✓ New retrieval study — “RAG” in title
− Sponsored benchmark — excluded phrase in summary
[Cancel changes]                               [Use 2 feeds]
```

① The same evaluator must produce preview and runtime. For an unsupported live query, show “Read status cannot be reused in a scheduled check. Remove it to continue.” **Use 2 feeds** returns to W02 with the query visible.

### W04 · Scheduling and delivery

```text
1 Content    2 Timing and delivery    3 Review
Check [Daily ▾] at [07:00 AM] [America/Los_Angeles ▾]           ①
Next checks   Sat Dec 12, 07:00 PST · Sun Dec 13, 07:00 PST
Retrieval begins then. Completion time varies.
[x] Save in Reports (required)      [ ] Email    [ ] Chatbook

[ ] Add audio    When selected ↓
    Target [10] minutes · approximate     [Voice ▾] [Listen]
    Speech [Local · available ▾]          [Test 60 seconds]
    ▸ Advanced · cast, provider, language and speed
[Back]                                         [Review plan]
```

① Choices include Weekdays, Weekly, Interval, Manual only and Advanced. Manual hides next dates and substitutes Save for manual use / Save and run now on W05. **Review plan** shows exact effective routing. Never infer an external recipient from a previous experiment.

### W05 · Preview and confirmation

```text
1 Content    2 Timing and delivery    3 Review
Daily at 07:00 Pacific · 2 feeds · Reports only     [Edit]
Text · template only · no model call · no external send        ①
Preview of last check · 14 eligible · 5 shown      [All 14]
  Morning research                        [Why these 5?]
  1  Retrieval evaluation released         [Lab journal ↗]
  2  New benchmark                        [Systems weekly ↗]
  … 3 more
If empty, record “No new updates”. Failures appear in History.
[Back]    [Run once and save test report]      [Schedule daily]

✓ Scheduled · first check Sat Dec 12 at 07:00 PST              ②
[Open schedule]   [Run now]   [See reports]
```

① Distinguish a read-only sample from a run that persists a report. Only show “no model call” after resolving every applicable stage. ② Replace the form with a focusable receipt after **Schedule daily**. For external tests name the actual audience and require a deliberate send.

### W06 · Simple alert

```text
Alerts / New alert                       Research desk
Tell me when a new update contains [Cedar            ]          ①
In [Title or summary ▾] · ignores case · [Whole word only ☐]
Feeds [All 4 active ▾]        Importance [Medium ▾]
Record matches in Alerts [x]     Also notify me [ ]            ②
Checks hourly · next check 14:00 PST            [Edit frequency]
Suggested name [Cedar mentions]   [Advanced conditions]
[Cancel]     [Test on recent articles]          [Enable alert]
```

① A proposed field-specific operator. Old combined-text rules keep their meaning. ② If routing is managed elsewhere, show the inherited channel and link it instead of presenting a switch that cannot be honored. **Enable alert** confirms rule name, first eligible check and destination.

### W07 · Advanced conditional alert

```text
Cedar or Spruce releases                    [Simple] [Advanced]
Match ALL of these                                       ①
  ┌ Match ANY in title or summary
  │ [contains ▾] [Cedar ]        [Move down] [Remove]
  │ [contains ▾] [Spruce]        [Move up]   [Remove]
  └ [+ Condition]
  AND [Title or summary ▾] [contains ▾] [release]
  NOT [Section ▾] [equals ▾] [Opinion] [If missing ▾ Exclude]
[+ Group]   [+ Condition]          [Show expression]
(Cedar OR Spruce) AND release AND NOT section=Opinion
3 feeds lack section data. [Use title instead]            ②
[Back]                         [Test conditions] [Save draft]
```

① Nested groups have named headings and keyboard reorder. ② Require a missing-field policy. A phrase is no substitute for a reliable editorial label. **Test conditions** opens W08. If expression and builder cannot round-trip, keep the original expression read-only.

### W08 · Historical alert test

```text
Preview only · no records or notifications will be created
[Last 14 days ▾]   240 eligible · 11 matches · 4 grouped stories
Peak 5 on Dec 9 · two feeds not checked        [See gaps]      ①
[Matches 11]  [Excluded 229]    [Search articles]
✓ Cedar releases index       title “Cedar” + “releases”
− Spruce release review      section Opinion
− Cedar opens lab            missing release
[Edit conditions] [Send marked test to me…]   [Enable alert]
```

① Never extrapolate across unavailable articles. **Enable alert** applies prospectively. A marked delivery test names its recipient and never runs as a side effect of preview.

### W09 · Report from selected Updates

```text
Updates / Research desk           [All feeds ▾] [Last 7 days ▾]
12 checked · 3 sources · 1 collection           [Inspect 12]   ①
[Report from 12]   [Chat]   [Read later]    [Clear]
[x] Cedar launches index      Morning Wire   Full text
[x] Retrieval study           City Desk      Summary only

Create report / Inputs
(●) Exactly these 12   ( ) Saved queue, 14    [Review difference]
A checked article is retained even if you change filters.
[Return to Updates]                              [Use these 12]
```

① The tray is persistent across pages in the proposed design. The input review is inline in the drawer, preselected and skippable for a valid set. **Report from 12** opens W11 directly. For mixed runs offer review by run before generation.

### W10 · Report template selection

```text
Report / Layout                               [New template]
[Search templates             ]  [Recent] [Mine] [Built in]
(●) Research digest v3   3 sections   [Preview with 12]
( ) Competitor brief v2  4 sections   [Edit a copy]
( ) Plain source list    Links only   No model required
Version [Use v3 for this report ▾]                            ①
Preview  Findings → Supporting sources → Open questions
Field missing in 2 records · Author       [Fallback: Unknown]
[Back]                                      [Apply layout]
```

① **Apply layout** records the effective revision. Scheduled “follow latest” needs explicit opt-in. If pinning is unsupported, say so. Template authoring remains a dedicated editor.

### W11 · Configuration and live preview

```text
Create report · 12 articles · 3 sources             [Save draft]
Title [Research digest        ] │ Example · 3 of 12   [Refresh]
Layout [Research digest v3 ▾]   │ Findings
Format [Markdown ▾]             │ 1. Cedar launches an index [1]
[x] Source table                │ Evidence
[x] Exclusions appendix         │ [1] Morning Wire · Dec 10
[ ] Generate interpretation     │ [Open original] [Why included?]
▸ Advanced · model, length      │ 2 summaries only   [Review]  ①
Reports only · audio off        │ No external send
[Back]   [Review all 12]                     [Generate report]
```

① The preview defaults to deterministic rendering. A model sample is a separately priced action if applicable. **Generate report** is available directly on a valid default set. An unresolved discrepancy blocks it. A changed audience requires a separately labeled confirmation.

### W12 · Progress and completed results

```text
Reports / Research digest                         [History]
✓ Verified 12 of 12     ✓ Saved text      … Creating audio
[Open text now]      [Stop audio…]       [Leave and track]    ①

Research digest · Edition 2              Text ready · Audio ready
12 included · 2 summary-only · 0 unavailable     [Evidence]
[Read] [Play 09:42] [Transcript] [Export ▾] [Discuss in Chat]
[Save to Notes…] [Link Media…] [Revise same 12] [Schedule…]    ②
Delivery · Reports saved · No external messages
```

① Only offer cancellation where supported. Otherwise say “Close and keep running”. ② **Revise same 12** preserves evidence. Schedule requires replacing fixed IDs with future criteria. Identify the exact destination and retained citations before transfer.

### W13 · Edit a live configuration

```text
Automations / Morning research   Active v4    [Pause] [Copy]
Editing draft v5                              [Discard changes]
Currently                   Proposed
5 feeds                     3 feeds   [Inspect 2 removed]
All topics                  RAG or retrieval   [Test filter]
Daily at 07:00              Fridays at 07:00 Pacific
Reports only                Unchanged
This check uses v4. Next check would use v5.                  ①
[Compare samples] [Restore a version…]   [Save future changes]
```

① **Save future changes** applies after the current occurrence. Keep the previous edition and the tested draft separate. If another editor saved first, show the revision difference before overwriting.

### W14 · Empty states

```text
No Watchlist yet           Start with news, a topic or a site.
[Daily briefing]   [Browse starter packs]   [Create empty list]

No active feeds            2 paused · last checked yesterday.
[Review paused feeds]      [Add feed]                         ①

Nothing selected           Check articles in Updates to begin.
[Choose updates]           [Use a saved view]

No matches in 7 days       82 articles checked from 3 feeds.
[See excluded examples]    [Change conditions] [Keep rule]
```

① Different prerequisites require different primary actions. For a failed load substitute “Couldn't check feeds” and **Retry**. Never infer an empty set from an error.

### W15 · Validation and recovery

```text
New alert · 1 error                         [Jump to phrase]
Phrase [                  ]  Required
Enter a word or phrase, for example Cedar.          [Try again]

Report coverage incomplete
Loaded 200 of 500 selected articles. Nothing has been sent.
[Retry remaining 300]  [Review loaded articles]  [Cancel]      ①

Morning research · Text saved · Audio unavailable
Voice service timed out. Delivery is waiting for audio.
[Read text] [Check voice settings] [Retry audio only]          ②

Template v3 unavailable · your title and 12 inputs are saved
[Choose another template]  [Restore v3…] [Return later]
```

① Do not show Generate until the discrepancy is resolved or the user explicitly creates a revised selection. ② **Retry audio only** targets the failed stage, with its own progress announcement. Never send text instead without reviewing destination policy.

### W16 · Mobile creation, three independent views

```text
‹ Briefing   Step 2 of 3        ‹ Alert       Draft
2 feeds · Reports only          Cedar mentions
[Weekdays            ▾]         [Cedar                ]
[07:00 AM] [Pacific  ▾]         [Title or summary    ▾]
Next Mon Dec 14                 4 feeds · hourly
[ ] Add audio                   [Test on 14 days]
[Back]       [Review]           [Cancel]        [Enable]

‹ Report       12 articles
3 feeds · 2 summaries only
[Inspect all 12]                                    ①
[Layout: Digest v3   ▾]
[Preview sample      ▾]
Reports only · no send
[Back]        [Generate]
```

① On narrow displays keep counts above the primary action. **Review**, **Enable** and **Generate** follow input order. Sticky actions become ordinary in-flow buttons if the keyboard or zoom leaves too little content space. Announce step number, keep focus in view, wrap long zone names and expose a labeled More menu for secondary actions.

## Direction C

```text
Automations / New workflow           [Starter: Daily digest ▾]
1 Sources        Research desk · 5 feeds               [Edit]
2 Relevance      Any RAG term · skip duplicates        [Edit]
3 Trigger        Daily 07:00 Pacific                   [Edit]
4 Transform      Research digest v3 · no AI            [Edit]
5 Destination    Reports only                          [Edit]
6 Simulation     14 matches · 2 missing bodies         [Run]
7 Activate       Next Sat Dec 12 at 07:00        [Enable]   ①
[Save as inactive copy] [Cancel]
```

① A keyboard-ordered stage list avoids drag dependence. A one-off starter should collapse trigger and delivery. An alert starter skips transformation. **Enable** requires a valid simulation and resolved audience. If simple users repeatedly have to decide which stages to ignore, retire this concept.
