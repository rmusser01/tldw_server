# PDF answer reliability and generation budgets

## Why repeat the trial

The [preceding run](PDF_QA_SCOPE_REVIEW.md) recovered three cases but lost three others. I classified the remaining six Luna failures before collecting the next answers.

| Failure | Evidence from the previous run | Change under test |
|---|---|---|
| R02 | An unrequested limitation contradicted a contributor heading. | Group compact heading and byline pairs by exact text. Distinguish the writer from the people discussed and omit unnecessary attribution commentary. |
| R03 | The answer shortened a change in ability to support an outcome into a change in the outcome itself. | Preserve the full object and point out source passages describing capacity. |
| R04 | Two positions were present without a conclusion about their relationship. | Ask for a cited conclusion and the basis for comparison. |
| H03 | The answer transferred work from an excluded actor to a different actor named for another task. | Preserve each assignment separately. A restriction establishes no replacement. |
| H06 | Input moderation missed its deadline and the API returned 503. | Run serially and warm local retrieval with an unrelated query. Keep the moderation policy, deadline and failure handling unchanged. |
| S01 | The 1,000-character split detached the last list item. The sentence cited only the preceding span. | Move the list introduction and items together where they fit. If a list is split, point to a neighbor only at exactly adjacent offsets on the same verified source version. |

The focused JSON example now asks for the claim and its passage IDs without inviting extra interpretations. The response is still model-written. No generated answer is corrected, spliced together or selected from multiple candidates. The verifier sees both the answer and the evidence rows. Tests use unrelated lending, optics, weather, water sampling and museum examples. No question IDs, panel answers or expected labels are used to decide which generation rules apply.

## Measuring variability

The application defaults the bundled Luna endpoint to no reasoning. All 14 returned answers from the preceding Luna run reported zero reasoning tokens. In the older six-question repeat that accompanied the 12/15 run, six summaries changed and four changed their inline citation sequence under identical inputs. Five verifier pairs were complete and two decisions changed. This establishes variation in the output. It cannot identify a particular source of provider randomness.

The offline comparison now separates changes to the exact summary (including citations), the sequence of inline references and the full draft submitted for verification. Different wording or citation order alone does not establish a change in usability. Compare these observations only with matching requests, source digest, returned model and verifier configuration. An unfinished verification can still have a complete answer. A truncated or malformed answer cannot count as a complete generation pair.

Follow the [pilot guide](MANDATE_15_REVIEW.md) with one fresh output directory per generator and a common verifier. Use the same question set, owned index, retrieval settings and prompt. For these runs each configuration has exactly one entry in `models`.

```json
[{"key":"openai-gpt-6-luna","provider":"openai","model":"gpt-6-luna","max_tokens":16384,"reasoning_effort":"medium"}]
```

```json
[{"key":"deepseek-flash","provider":"deepseek","model":"deepseek-flash","max_tokens":32768}]
```

For the separate Luna repeat, copy its configuration and set `case_ids` to `["R02","R03","H01","H06","X01","S01"]`. Leave generation and verifier settings intact. This subset predates the fixes. Run it in a third directory. Never use a repeat to replace a first answer.

```sh
python -m Helper_Scripts.Evals.qa_stability luna repeat
```

A nonzero exit indicates a verification disagreement, missing decision or unmatched inputs. Read `same_input_summaries`, `changed_summaries` and `changed_inline_citations` separately. Compare the cited passages before interpreting any difference.

ADR required: no. [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) continue to govern source fidelity and separate verification. Provider defaults, evidence ownership and saved findings are unchanged.

## Fresh first attempts

On 17 December 2026 both models produced **14 usable first answers out of 15**, passing the same questions. The previous paired trial had 9 for Luna and 10 for DeepSeek. The [earlier high for Luna](MANDATE_15_SCORECARD.md) was 12. NotebookLM retains its frozen grades. Each column has 15 opportunities.

| Trial | Correct | Complete | Material claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|
| Frozen NotebookLM | 13 | 15 | 9 | 10 | 8 |
| Previous Luna | 11 | 13 | 11 | 10 | 9 |
| Previous DeepSeek | 11 | 10 | 11 | 11 | 10 |
| Luna with medium reasoning | 14 | 15 | 14 | 14 | 14 |
| DeepSeek with 32,768 tokens | 14 | 15 | 14 | 14 | 14 |

Luna recovered R02, R03, R04, H03 and H06. DeepSeek recovered R03, H03, H05, H06 and X01 and lost S01. Both gained R01, R03, H03, H04, H06 and X01 over frozen NotebookLM without losing a case.

**S01 remains difficult.** Keeping the list together fixed the missing support for its last item. Compression introduced other errors. Luna blurred the boundary between contacts outside a particular office and contacts outside government. DeepSeek generalized a warning about specific legal careers to attorneys or judges more broadly. Neither summary was accepted.

### Conditions and limits

- A fresh database, upload of the 922-page source, workspace and local MiniLM index produced 2,595 vectors. Indexing started at `450783c1fac`. After restart at `00039fe740a`, the runner confirmed readiness for citation, text and hybrid retrieval. One neutral query warmed retrieval. Both generators used that fresh index in serial passes with separate ledgers. The same Luna verifier checked both.
- All reference pages were retrieved on all 30 requests. The per-question application messages and ordered passages matched across models. Only S01 had different passage text or segmentation from the previous paired run. The two generation configurations above differ in provider, model, reasoning setting and output cap.
- All 30 first attempts returned complete structured answers. DeepSeek had exhausted its previous 16,384-token budget four times. With 32,768 available it used 18,109 completion tokens on H03 and 29,307 on X01, including 17,545 and 28,151 reasoning tokens respectively. Those exact completions would have exceeded the old cap. Other recoveries cannot be attributed to the cap alone.
- One assistant reviewed the first answers against the passages with model names hidden and order randomized per question. The scores below include every attempt. No repeats were substituted. This familiar panel and a single reviewer cannot establish superiority or a stable success rate. The source handling, instructions, Luna reasoning effort and request scheduling changed together.

### Repeat and transfer checks

The original drop from 12 to 9 occurred with identical generation request bodies for all 15 questions. Fourteen summaries and six inline reference sequences differed. The next 9/15 came from a different mix of failures, including a timeout. A matching total can hide changes in both directions.

On the new six-question repeat, all six Luna summaries changed on matched inputs. H01, R03 and S01 changed their citation sequence. Passage review went from **5/6 to 4/6** on these cases. H06 changed the party electing a board member from an employee involvement organization to workers directly. S01 still relied on unexplained initials for a general audience. R02, R03, H01 and X01 remained usable. For X01 the review read implementation as the chief's assigned role. Claims flagged the stronger implication of success where P2 describes an effort. Only three original verifier pairs were complete and X01 was the one approval change among them. The generation and verification denominators differ.

A separate workspace contained a new single-page workshop newsletter. Five questions and expected facts were recorded before generation. Luna answered all five with support on first attempt. It separated the author from unnamed dissenters, distinguished loss of capacity from an unmeasured outcome, avoided inventing a replacement inspector, compared competing proposals and named every instrument in a list. This small synthetic check exercises transfer to another topic. It leaves the separate multi-document panel untouched.

### Checking citation projection

The two pilot commands exited nonzero. Claims initially approved 7/15 for each generator. The verifier input included the summary and an evidence list. The runner appended a second label when a model already ended an evidence claim with the same label it supplied in the ID array. This left 28 labels without a claim in 13 first answers. The underlying summaries did not contain these extra labels.

The runner now binds the IDs from the validated array and removes a terminal echo only when the entire ordered sequence matches. It preserves punctuation, interior references, mismatches and the original summary. The fix does not approve any claim. A separate replay sent only changed verification requests using the saved answers, identical evidence locators and the original verifier settings. The original journals and grades remain intact.

Eight Luna and six DeepSeek verification requests changed. Combining the replay with untouched checks, all 28 orphan labels disappeared. Claims approved 14/15 Luna and 12/15 DeepSeek answers. Fresh verifier calls can vary, so the change in missing labels is stronger evidence about the fix than the change in approvals. Neither support count is the usability score.

- For Luna, Claims approved S01 despite the scope and audience issues. It rejected H08 because P6 and P8 alone cannot prove an absence across the entire PDF. I accepted the answer as a limit on what this dated proposal establishes. A text search of all 922 pages found no occurrence of the target date and no page mentioning both the agency and 2026.
- For DeepSeek, Claims also rejected S01. On R02 I read P9's opening reference to “this idea” with P8, which immediately precedes it. The answer does not transfer P9's subsequent majority judgment to the P8 proposal. On H06 I read “main diagnosis” within the question's topic of worker voice. P4 does not establish priority across the whole chapter. A stricter reading of either disputed answer would cost a point.

### Passage review by question

Each five-digit grade follows the five columns above, with 1 for pass. Page numbers are physical pages in the PDF. Passage IDs are local to each question. The [grading guide](MANDATE_15_REVIEW.md#review-and-compare) covers fingerprints, incomplete generations and independent review.

| Case | Reference pages | Luna | DeepSeek Flash |
|---|---|---|---|
| R01 | 906 | `11111` P6 and its heading separate Khan’s no-loophole testimony from Candeub’s task force. The answer limits the negative finding to the excerpt. | `11111` P6 supports both senators’ questions and Khan’s replies. P6–P7 and the heading separate Candeub’s recommendations from the testimony. |
| R02 | 909 | `11111` P8 and P9 together support the agency, author and reservations about the preceding proposal. No claim that restoration breaks with the majority. | `11111` P8 supplies the antecedent for P9’s first sentence. The chapter records less support without transferring the next sentence’s judgment about adding offices. |
| R03 | 753, 759 | `11111` P3 preserves the business metric and the effect on EXIM’s ability to support exporters. P5 supports the 2018 program goals and Hazelton’s argument. | `11111` P3 correctly credits EXIM leadership with the quorum claim and keeps the comparison metric. P5 supports the separate 2018 argument and program aims. |
| R04 | 752, 759 | `11111` The conclusion follows from P5’s time-bounded access example and P9’s additionality rule. P8 supports the specific post-crisis example. | `11111` P4 supports the claim about most deals. P5 supports the past observation about regular big-ticket beneficiaries, though the period would help. P9 and P8 give the competing rule and crisis example. |
| R05 | 751 | `11111` P1 and the byline support the speaker, three years, values and directions. | `11111` P1 supports each amount and the increase followed by a decrease. |
| H01 | 707, 708 | `11111` P4–P5 support downsizing and the data versus forecasting distinction. P5–P6 together support commercial partnerships of different sizes. | `11111` P4–P5 give the NOAA breakup and the NWS data and forecast roles. P7–P8 support the extra research and reassignment detail. |
| H02 | 709 | `11111` P6 supports both recipients and the conditional wording. No unrelated transfer is implied. | `11111` P6 immediately follows both survey recipients and the proposed efficiency rationale. |
| H03 | 485, 486 | `11111` P2–P3 establish the functions, firewall and publication duty. P5 assigns only policy calls to accountable parties. P6–P7 support both additional data systems proposals. | `11111` P1–P3 establish the two agencies, restricted advice, firewall and publication duties. The answer states the limits on CDC without assigning a replacement. |
| H04 | 487 | `11111` P5 covers the three vaccine-safety functions and funding together and names FDA. | `11111` P5 identifies the original agency, FDA and the associated funding for each program. |
| H05 | 872 | `11111` P7 assigns abolition and reversal to Congress and names both recipients. P8 and its heading establish the conditioned presidential proposal. | `11111` P7–P8 separate the two actors and court condition. P9–P10 support the additional interim safeguards, including the split list. |
| H06 | 632 | `11111` P5 and P6 establish the main proposal, election, eligibility and non-voting role. P7 gives the alternative diagnosis and scope of representation. | `11111` P4–P6 support the main diagnosis and TEAM Act mechanics. P7 supports the competing interpretation and right-to-work qualification. |
| H07 | 707 | `11111` P4 and the Gilman heading support the attributed amounts, staffing comparison and time limits. | `11111` Both P4 citations retain the 2021 date. The non-decadal limitation remains on the personnel share. |
| H08 | 872 | `11111` P6 and P8 support the recommendation and interim steps, with no invented current outcome. | `11111` P6 and its heading establish the recommendation and Bowes attribution. The answer leaves enactment unresolved on the requested date. |
| X01 | 57, 79 | `11111` P1–P2 distinguish the two staffs, chart and priorities. P8–P11 support the budget, Director’s responsibilities, conditional influence and unified position. | `11111` P1–P2 and P8–P11 establish both roles. The answer confines enforcement to the budget and information policy. Long, but the comparison is recoverable. |
| S01 | 56, 57 | `01000` 150 words. P5 now covers all three councils. P4 describes government entities outside the White House. The phrase external-government contacts obscures that boundary. The opening also shares a trailing citation and leaves acronyms unexplained. | `01000` 151 words. P1, P2, P4 and P9 support the structure and proposals. P6 concerns elite legal careers and prospective federal judges who self-censor for career reasons. The answer broadens this to attorneys or judges who limit opinions, losing those conditions. |
