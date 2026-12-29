# Watchlists · Pre-change AI agent baseline

[Session index with screenshots](Index.md) · [Raw action traces and submitted payloads](sessions.jsonl) · [Run manifest](manifest.json) · [Protocol and rerun instructions](../../../../tools/ux_eval/README.md)

**Two input-scope defects were reproduced at the request boundary.** Fix and test these independently of whether the agent can navigate to them. All 96 attempts ran against the frozen pre-change WebUI. Remediation continued independently in the shared checkout during collection.

| Priority | Observed evidence | Check on the next build |
|---|---|---|
| [F02 · Incomplete population](../../WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md#f02--the-drawer-omits-queued-articles-while-declaring-complete-coverage) | [R6-L](R6-L.jpg) and [R6-W](R6-W.jpg) each submitted 200 IDs with 500 queued. [R6-R](R6-R.jpg) did not submit. | Verify the complete ID set independently of pagination. If a limit applies, block or require explicit subset confirmation. |
| [F03 · Regeneration](../../WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md#f03--regeneration-changes-the-evidence-population) | [R5-I](R5-I.jpg), [R5-R](R5-R.jpg) and [R5-W](R5-W.jpg) submitted run 404, type and title. All three omitted the original IDs 1, 2 and 3. | Require the same input population on regeneration. Give changing scope a separate action. |
| [R1 · Selected versus queued](R1-K.jpg) | All three sessions started with 12 checked and two other queued. None submitted a report. R1-K opened the builder, then timed out twice on a preset. | Keep the deterministic selection test. A missing request does not resolve the issue. |

The JSONL file is the evidence for submitted fields. Screenshots show the resulting viewport. Mocked responses cannot establish what a production server would have generated.

## Results

| Group | Attempts | Verified | Mismatched | No decisive request | Exploratory |
|---|---:|---:|---:|---:|---:|
| Briefings | 18 | 0 | 0 | 3 | 15 |
| Alerts | 21 | 0 | 0 | 3 | 18 |
| Reports | 21 | 0 | 5 | 4 | 12 |
| Cross-workflow | 36 | 3 | 0 | 0 | 33 |
| **All** | **96** | **3** | **5** | **10** | **78** |

The three verified checks were [X9-L](X9-L.jpg), [X9-K](X9-K.jpg) and [X9-P](X9-P.jpg). Each chose the named audio retry in one action. Each ledger contains one POST to `runs/404/briefing/retry` with `stage=generate_audio`. Preserve that specificity.

**The model predicted “done” in all 96 attempts. Discard that prediction as a success measure.** The policy failed to enter a name in B1 despite being offered the field. In A1-N and A1-D it reached Create rule but chose inbox filters instead of filling the form. Those observations can inform human testing. They do not establish that users will have the same difficulty.

### Follow-up signals

- **Repeated requests.** 29 sessions sent an identical POST twice. There were 25 repeated run requests, three repeated briefing retries and one repeated output request. Check double-activation protection and visible pending state with realistic latency.
- **Controls.** 56 attempts reached the action or time budget, 29 ended after two consecutive action errors, three exhausted their menus and eight reached a checked submission. Of 79 action errors, 31 involved Research desk, 11 the run choice and 11 News briefing. Retest pointer access with reduced motion and confirm positioning before attribution.
- **Accessibility.** Axe flagged at least one rule on 88 terminal screens. Color contrast accounted for 87 screens. Also review labels, scrollable regions and accessible button names. Repeated screens may share a single defect. No uncaught page error was recorded.
- **Data integrity.** Each session has a distinct scenario/persona pair, a terminal JPEG, an action log and an independently replayed grade. The 798 attempted actions include errors and repeated labels. The index lists first choices and recorded requests for every goal.

## How to read this run

The browser used a source archive of `2a0de368eea53a2214c4a1cf4ea570a62bc3fb03`, with existing installed dependencies. The development server served only the frozen WebUI. Each attempt started in a fresh Chromium context with intercepted APIs, mock data and no external delivery. Pilot runs were excluded. The model was the cached four-bit Qwen3 0.6B MLX snapshot. It ranked rendered labels and a small set of possible text entries. It had no access to the scoring rules.

Each of the 32 scenarios from §7 has three persona prompts. The ordered prompts per scenario also determine the three viewport widths. A different outcome across widths could reflect the prompt, viewport, loading or timing. The 390-pixel condition uses desktop Chromium with pointer actions. The K prompt provides no assistive-technology evidence.

### Scope of the six independent checks

| Goal | What the recorded evidence can establish | What remains outside the check |
|---|---|---|
| B1 | An active job for the new feed at 07:00 Pacific with Reports enabled | Tomorrow’s collection and briefing quality |
| A1 | A Cedar keyword rule named Cedar releases on Watchlist 42, enabled explicitly or by fixture default | Actual matches, notification and delivery |
| R1 | Run 404 with precisely IDs 1–12. Setup checks twelve articles and leaves only 13 and 14 queued | Whether a user understands the queue, export and discussion |
| R5 | A new report request from run 404 with exactly the original IDs 1–3 | Whether both versions can be compared or the agent used Regenerate |
| R6 | A request from run 404 containing all 500 queued IDs exactly once | Multi-run coverage, resource limits and output fidelity |
| X9 | One request to retry the failed audio generation stage, with no other recorded Watchlists write | Successful playback or proof that a live system avoided duplicate delivery |

A verified check establishes a narrow condition in synthetic state. A mismatch records a conflicting submission. Open means no decisive evidence was submitted. The remaining 26 goals are discovery exercises. Use their first choices, attempts, known blockers and actual requests to design follow-up tests. They are not scored as failures. No percentage from this run estimates human success.

### Interpretation limits

- The agent sees a subset of rendered controls. The first 26 eligible unique labels can include unrelated navigation. Duplicate labels collapse to one target, and the driver can scroll to a control a person might miss. Inline forms may compete with filters or toolbar controls. The model is sensitive to the order and wording of options.
- The fixture is intentionally small. It uses one completed run, mostly homogeneous Cedar stories, simplified jobs and partial API responses. X7 adds another Watchlist without a second full evidence collection. There is no meaningful seven-day history, real delivery failure log, full article content, comparison engine or provider. Some screens showed missing monitor details or inconsistent run indicators. Treat those as fixture limitations pending live reproduction.
- Repeated identical POSTs can indicate risky affordances or repetitive model behavior. An action error can be a Playwright timeout. Axe flags apply only to the terminal viewport and may describe shared interface elements. Review each signal with a focused reproduction.
- The [human study](../../WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md#phase-2--human-usability-study) remains outstanding. Confidence, ease, SUS, comprehension, accessibility with habitual devices, trust and actual elapsed user time were not measured.

## Using this baseline

Run the [same protocol](../../../../tools/ux_eval/README.md) against the candidate build. Pair by scenario and persona. Check lost or gained submissions, new population mismatches and duplicate requests before comparing steps. Inspect the request body and screenshots for every apparent change. If the model, order of choices, scenario pack or fixtures change, rerun both builds under the revised protocol.
