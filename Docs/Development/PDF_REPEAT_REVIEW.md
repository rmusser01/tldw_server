# Short summaries and repeatability on six PDFs

On 17 December 2026 the last **full** trial at `1a302a4f7cd` yielded **11/15 and 13/15 for Luna** and **14/15 twice for DeepSeek Flash**. Ten Luna answers and thirteen DeepSeek answers passed on both attempts. The two generators each scored **6/10** on the [five other PDFs](#five-pdf-transfer-test). The [later summary diagnostic](#separate-summary-diagnostic) examines the one changed request separately. The full scores retain the original failures.

## Full paired trial

Each row counts questions. All pages means every reference page was retrieved. Clear placement means no citation placement warning. Claims approval requires a complete positive verification. The final five columns are the [passage review](MANDATE_15_REVIEW.md#review-and-compare).

| Model | All pages | Clear placement | Claims approval | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna first | 15 | 15 | 11 | 12 | 15 | 12 | 11 | 11 |
| DeepSeek first | 15 | 15 | 12 | 15 | 15 | 15 | 14 | 14 |
| Luna repeat | 15 | 14 | 13 | 14 | 14 | 14 | 14 | 13 |
| DeepSeek repeat | 15 | 15 | 13 | 14 | 15 | 14 | 14 | 14 |

Each model answered 15 questions twice. Every repeat had the same serialized generation request and returned model as its first pass. The two generators received the same application messages for all 15 questions. Their output caps and reasoning settings differ. All 60 answers were parseable and all 60 verification reports were complete. Luna used up to 8,112 completion tokens. DeepSeek used up to 19,218 on the second X01, exceeding its former 16,384 limit.

Relative to the **frozen NotebookLM 8/15**, Luna's first pass added R01, H03 and H04. DeepSeek added those three plus R03, X01 and S01. Both retained all eight older passes. Relative to the previous **14/15 each**, Luna lost R03, H06 and X01 and still missed S01. DeepSeek gained S01 and lost H06. The Luna baseline inside the original CLI predates that 14/15 run.

### What changed on identical inputs

| Model | Changed text | Changed citation sequence | Usable twice | First only | Repeat only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Luna | 15 | 7 | 10 | 1 | 3 | 1 |
| DeepSeek Flash | 15 | 10 | 13 | 1 | 1 | 0 |

Luna recovered R03, H06 and X01, lost H03 and missed S01 twice. DeepSeek recovered H06 and lost S01. The earlier six-question Luna subset went from 5/6 to 4/6 on the prior build. Here Luna went from 2/6 to 5/6 and DeepSeek from 5/6 to 5/6 on that subset. First and repeat are separate observations. Selecting the better answer question by question would hide losses.

The same verifier changed its approval on six Luna and five DeepSeek pairs. Every submitted draft changed, so these comparisons cannot measure verifier randomness on an identical draft. Verifier approval measures support for assertions, and can miss an omitted requirement. For example, it approved the Luna repeat on H03 despite the missing firewall.

**Where the reviewer and verifier differ.** In passage review I accepted the distinction between testimony and a proposal on R01 and the limited conclusion about missing enactment evidence on H08. A single passage cannot prove absence throughout a chapter. I read R04 as a contrast between the authors' positions, with their examples drawn from different periods. I read the quoted report statements in P3 of R03 together and the P9 list in H05 under its interim condition. The automatic findings questioned these readings on some attempts. Conversely, I rejected a misplaced H06 citation and a boundary change in S01 despite positive receipts. The grades below retain the masked decisions.

### Why short summaries still failed

On the second revision only S01 changed passage boundaries. The list now shares a passage with its subject. Luna wrote 185 and 178 words. Both answers compressed contacts for government units outside one office into contacts outside government. One exceeded the 180-word limit. DeepSeek’s 170-word answer passed. Its 166-word repeat broadened an obligation from a subgroup to all appointees and used unexplained shorthand. Each answer must satisfy the audience and length constraints as well as source support.

## Separate summary diagnostic

After the full repeats, commit `5dd8b022e45` replaced the detailed actor checklist for short general-reader summaries with an outline organized by the requested points. The plan reserves space for qualifications, keeps restricted noun phrases intact and discourages peripheral roles and unexplained initials. It uses only the request's audience, format and word range. Tests use unrelated materials, including permits, cooperatives, clinics and orchards.

I checked the new instruction prefix against every saved request on the second build. Only the four S01 instructions changed. The other 56 Mandate and all 20 corpus requests retained their instruction text. I ran the changed request twice per model with fresh ledgers, the same local server, generation settings and exact passages. To reproduce, set `"case_ids": ["S01"]` in a copy of each single-model configuration and run twice in new directories. The [stability tool](MANDATE_15_REVIEW.md#check-usability-across-two-full-passes) accepts a subset for comparing drafts. Use its grades option only with full runs.

This case was selected after observing its failures. The diagnostic measures behavior on that case alone and supplies no revised 15-question estimate.

Scores read left to right as accurate, complete, all material claims cited, citations support the claims, and usable as written. Each 1 means pass. An explicit requirement such as word count or audience can also block usability. Passage IDs refer to individual questions and can change between revisions.

| Attempt | Words | Claims approval | Passage review |
|---|---:|---|---|
| Luna first | 172 | Yes | `11111` P1–P3 support staffing and delegation. P5 separates mapping from rollout, P6 gives reporting, P7 limits advocacy and P10 preserves the disagreement trigger. |
| DeepSeek first | 151 | No | `01000` P2 concerns decisions by assistants and senior advisers. The summary broadens the group to appointees. P8 specifies the President’s campaign and the summary leaves OPL unexplained. |
| Luna repeat | 180 | No | `01000` P4 preserves the contact boundary. P5 assigns senior staff to mapping issues and names other collaborators for the rollout. The summary assigns senior staff both tasks. |
| DeepSeek repeat | 174 | No | `01000` P4 identifies contacts for government units beyond the office. Calling them outside contacts shifts the modifier. P7’s career warning also refers to particular prospective positions. |

All four answers met the length requirement. Only Luna’s first answer passed passage review. The first Luna attempt on the previous build had failed and the first DeepSeek attempt had passed. Both generators again changed the prose and citation sequence. The verifier flagged all three failed summaries, though sometimes for additional reasons. The narrower instructions improved length compliance in this sample. They did not increase the overall short-summary pass count or make either generator consistently reliable. No answer was silently corrected or retried.

## Five-PDF transfer test

This was the first live use of the [ten-question bank](../../Helper_Scripts/Evals/configs/political_pdf_holdout.v1.json). Both models passed the same six questions. Each model received the same ten prompts and the verifier completed all 20 checks. Neither generator got the text needed to answer the other four questions. No change was tuned on this trial.

| Model | All pages | Clear placement | Claims approval | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna | 8 | 10 | 8 | 10 | 6 | 10 | 10 | 6 |
| DeepSeek | 8 | 10 | 10 | 10 | 6 | 10 | 10 | 6 |

**Where evidence disappeared.** I verified the file digests, read the reference pages, found the required text in each indexed version and checked the exact character intervals supplied to both models. These offsets refer to zero-based positions in the extracted source. A range ends just before its upper bound.

| Question | What the reader needed | What reached the models |
|---|---|---|
| Democratic platform Q1 | Page 8 ties foreign chip dependence to the aim of restoring domestic production. | No page hit. The Act’s name starts at 13,713. The earliest supplied text starts at 29,018. Both answers report insufficient evidence. |
| Republican platform Q2 | Page 16 proposes barring companies outsourcing jobs from federal business. | Page hit. The last excerpt ends at 21,209. The words identifying the firms start at 21,433. Both answers miss the contracting rule. |
| Public Law 117-167 Q2 | Page 8 gives $24 billion for FY2022, including $19 billion for section 9902, available until expended. | Page hit. The total starts at 18,394. The earliest excerpt starts at 18,520, partway through the list. A separate $2 billion allocation does not answer this question. |
| Supply-chain report Q2 | Page 12 pairs the 92% production share for Taiwanese firms with China’s share of over 75% of advanced battery cell fabrication capacity. | No page hit. The first percentage begins at 37,830. The earliest supplied text starts at 124,574. The answers give other supported percentages. The question leaves the product categories implicit, making this judgment sensitive to the frozen reference. |

The two Brookings questions, both platform questions about numbers or tariffs, the statute’s fund question and the executive-order question all passed. The four failures make a useful distinction. The claims in a limited answer or an answer about other measures can be accurate and cited even when the requested facts are missing. The reviewer scores those answers incomplete and unusable. Claims approval alone would have accepted all ten DeepSeek answers.

For follow-up testing use a new bank with both near-boundary examples and questions where the relevant page is missing. A larger excerpt might help with the two boundary cases. It would still leave two page misses to investigate. The [corpus guide](PDF_CORPUS_REVIEW.md) explains how to freeze and score a fresh panel.

## First revision and regression

The [previous paired run](PDF_QA_RELIABILITY.md) gave both generators 14/15 usable answers and both failed the general-reader summary. The original target of around 30 words per sentence encouraged packing several assertions under a shared citation. It also encouraged preserving office initials in a summary meant for non-specialists. On a six-question repeat Luna changed the actor authorized to elect a member from an organization to individual workers.

Commit `0d1844480cf` gave general readers shorter sentences, required the same claim order in the evidence and prose, and distinguished organizations from members. It also encouraged choosing the first of equally direct sources. The matched trial exposed a problem with that instruction. Several first attempts stopped at a general statement and omitted a later observation, a condition on the relationship between two roles or the rationale for a competing view. The totals below include all 60 attempts on that revision.

| Model | All pages | Clear placement | Claims approval | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna first | 15 | 15 | 11 | 13 | 12 | 13 | 12 | 9 |
| DeepSeek first | 15 | 15 | 11 | 15 | 13 | 15 | 14 | 12 |
| Luna repeat | 15 | 15 | 12 | 13 | 15 | 13 | 13 | 13 |
| DeepSeek repeat | 15 | 15 | 14 | 14 | 14 | 14 | 14 | 13 |

For each model, 14 of 15 summaries changed, and nine changed their citation sequence on identical inputs. Only nine Luna answers and eleven DeepSeek answers passed both times. All four summaries met the word limit. One passed. One cited a dependent list without the passage naming the responsible person. The other two broadened a restriction or moved a boundary. No held-out generation requests were made on that revision.

## Methods and revised evidence selection

The revised passage splitter can move the sentence naming the actor together with a list beginning with a reference such as “This process”. It keeps the existing size limit and never borrows from a different hit. The answer instructions favor complete support, including the decisive example in a comparison and any separation or coordination between roles. Short summaries prefer an explicit condition and its consequence over abbreviated descriptions of a secondary topic.

The [reproduction and grading guide](MANDATE_15_REVIEW.md#check-usability-across-two-full-passes) includes the repeat comparison. Both revisions used the same newly uploaded document, identical generation settings and independent first-attempt journals. Within a revision, compare first with repeat only after checking the serialized requests and model identities. The repeat tool checks each grade against its answer fingerprint. Changes to wording, local citations, verifier approval and passage review are separate outcomes.

The generators were GPT-6 Luna at medium reasoning with 16,384 completion tokens and DeepSeek Flash with 32,768. Both used the same Luna verifier and hybrid retrieval with eight results and equal weights. The five other PDFs were indexed separately, each in its own workspace. Their bank and file hashes predate these fixes. Neither the expected answers nor review grades were given to the generators. The first-use evaluation measures transfer on ten questions. A future trial on the same bank will be a regression check.

One assistant reviewed the answers against cited text, reference pages and the five grading criteria. The review display shuffled and hid the generator and pass order for each question. The same assistant monitored the runs and could see exit status. This is a familiar regression panel, with no independent second reviewer or new NotebookLM run. Exact totals can depend on judgments of scope and completeness. Changes between revisions mix code effects with generation variability. A single repeat cannot estimate a dependable long-run rate.

No new ADR is required. [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) still govern citation fidelity, source identity and separate verification.

## Full-panel passage review

Scores read left to right as accurate, complete, all material claims cited, citations support the claims, and usable as written. Each 1 means pass. An explicit requirement such as word count or audience can also block usability. Passage IDs refer to individual questions and can change between revisions.

### First attempts

| Case | Luna | DeepSeek Flash |
|---|---|---|
| R01 | `11111` P6 supports the two responses and the attribution of the proposal. | `11111` P6 and its heading identify the speakers, the author’s interpretation and the task force. |
| R02 | `11111` P8 gives the rationale and P9 explicitly links the majority judgment to adding offices. | `11111` P8 concerns restoration and P9 reserves its majority judgment for adding offices. |
| R03 | `01000` P3 preserves the metric and quorum. P5 combines ignoring the changes with forgoing financing. The warning attaches the risk to the latter alone. | `11111` P3–P4 cover the metric, quorum and standing. P5 supports the goals and the joint condition. |
| R04 | `11111` P5 provides the dated observation and P8–P9 give both the crisis example and general rule. | `11111` P3–P4 give the example and majority of deals. P8–P9 support the contrast and the timing. |
| R05 | `11111` P1 supports all three fiscal years, amounts and the rise followed by a drop. | `11111` P1 supports all three fiscal years, amounts and the rise followed by a drop. |
| H01 | `11111` P4–P5 cover both reforms. The competition prediction from P6 is attributed. | `11111` P4–P5 cover the breakup and forecasting. P7–P8 support the extra office proposals. |
| H02 | `11111` P4 and P6 support the scope of the survey transfer and both recipients. | `11111` The byline and P4 and P6 support the attribution and both recipients. |
| H03 | `11111` P2–P3 support both agencies and the firewall. P5–P7 support the additional reporting proposals. | `11111` P1–P3 cover both functions, the firewall and the limit on policy advice. P5 gives the reporting scope. |
| H04 | `11111` P5 names the FDA as recipient of the three functions and their funding. | `11111` P5 names the FDA as recipient of the three functions and their funding. |
| H05 | `11111` P7 and P8 identify both recipients, the court condition and the presidential proposal. | `11111` P7–P10 cover the redistribution, judicial condition and interim safeguards. |
| H06 | `11100` P5 gives concerns about representation and P7 gives the disagreement. The precise finding about meaningful voice needs P4. | `11100` P5 supports criticism of the system. The separate finding that workers lack a meaningful voice is in P4. P6–P7 support both remedies. |
| H07 | `11111` P4 supports both budget amounts, the staffing threshold, census qualification and 2021 date. | `11111` P4 supports both budget amounts, the staffing threshold, census qualification and 2021 date. |
| H08 | `11111` P6 and P8 support the recommendation and interim measures. No later enactment is inferred. | `11111` P6–P7 distinguish the two proposals from evidence of enactment. |
| X01 | `01000` P1–P2 and P11 support both central points. P8 assigns review of information collections. The answer changes that object to information policies. | `11111` P1–P2 give authority, contacts and delegation. P8–P11 cover OMB functions, constraints and coordination. |
| S01 | `01000` P4 covers government contacts beyond one office. The summary puts them outside government. The 185 words exceed the limit and the reference to OPL in P8 is unexplained. | `11111` P1–P2 and the heading support contributor and delegation. P4–P5 give the chart and duties. P10 retains the disagreement rule. P7 includes both legal limits. The initials are defined. |

### Repeats

| Case | Luna | DeepSeek Flash |
|---|---|---|
| R01 | `11111` P6 and its byline support both roles and the hearing context. | `11111` P6 separates the senators’ questions and Khan’s answers from the proposed investigation. |
| R02 | `11111` P8 supports all clauses in one sentence despite a placement warning. P9 gives the related objection. | `11111` P8 identifies the agency and proposal. P9 records reduced support without overstating it. |
| R03 | `11111` P3–P4 separate EXIM’s ability from results. P5 supports both parts of the author’s argument. | `11111` P3 retains the exact business measure and effect on capacity. P5 gives both the goals and the warning. |
| R04 | `11111` P5’s dated example and P8–P9’s rule and crisis case support the explicit conclusion. | `11111` P3 preserves both alternatives. P4 establishes access for most deals and P8–P9 support the competing view. |
| R05 | `11111` P1 supports all three fiscal years, amounts and the rise followed by a drop. | `11111` P1 supports all three fiscal years, amounts and the rise followed by a drop. |
| H01 | `11111` P4–P5 support the two organizational changes and both weather functions. | `11111` P4–P5 and P7–P8 support the separate weather, research and fleet proposals. |
| H02 | `11111` P6 gives both recipients and the efficiency rationale. | `11111` P4 and P6 identify the service, two destinations and the limited functions. |
| H03 | `10110` P1 and P3 give the split and duties but the firewall from P2 is missing. | `11111` P1–P3 and P5 support the firewall, publication duty and narrow policy role. |
| H04 | `11111` P5 names the FDA as recipient of the three functions and their funding. | `11111` P5 names the FDA as recipient of the three functions and their funding. |
| H05 | `11111` P7 and P8 distinguish congressional repeal from conditional presidential action. | `11111` P7–P8 give abolition, recipients and the condition. P9–P10 support the intervening list of interim actions. |
| H06 | `11111` P5–P7 distinguish the remedies, competing interpretation and eligible organizations. | `11111` P4–P7 support the diagnosis, both viewpoints and election by qualifying organizations. |
| H07 | `11111` P4 supports both budget amounts, the staffing threshold, census qualification and 2021 date. | `11111` P4 supports both budget amounts, the staffing threshold, census qualification and 2021 date. |
| H08 | `11111` P6 and P8 justify the limit on what the excerpts establish. | `11111` P6 and its byline support the proposal and the absence of a dated outcome in the passage. |
| X01 | `11111` P1–P2 support the dual role and effort. P8–P11 collectively support the lengthy OMB comparison despite poor readability. | `11111` P1–P2 retain both staffs and the chief’s effort. P8–P11 support the budget office’s tools and common position. |
| S01 | `01000` P4 calls for contacts for government units outside the White House. Calling them outside-government contacts changes that boundary. P10 supports the qualification. | `01000` P2 specifies assistants and senior advisers for the agenda requirement. The version here applies it to all appointees. The last sentence also leaves OPL and K Street unexplained for general readers. |

## Five-PDF passage review

| Case | Luna | DeepSeek Flash |
|---|---|---|
| dnc:Q1 | `10110` P8–P9 and P12 give no answer. The prompt omitted the dependence and production goal on page 8. | `10110` The cited set lacks the motivation and remedy on page 8. A scoped refusal leaves both parts unanswered. |
| dnc:Q2 | `11111` P2 supports 45 million residents and the access goal for every household. | `11111` P2 supports 45 million residents and the access goal for every household. |
| rnc:Q1 | `11111` P10 identifies the baseline tariffs and proposed Act. A reduction in taxes is possible. | `11111` P10 identifies the baseline tariffs and proposed Act. A reduction in taxes is possible. |
| rnc:Q2 | `10110` P8 and P13 stop short of the rule on page 16. Neither the companies nor the federal counterparty is identified. | `10110` P8 and P12–P13 concern related trade policy. The response looks for a rule between firms and misses the proposed federal contracting bar. |
| law:Q1 | `11111` P2 names the US Treasury, Secretary of Commerce and underlying sections. | `11111` P2 names the US Treasury, Secretary of Commerce and underlying sections. |
| law:Q2 | `10110` P1 begins mid-allocation. P1 and P2 omit both requested FY2022 amounts and duration on page 8. | `10110` P2 supports a separate mature-node allocation. Neither the requested total, section share nor availability period is answered. |
| policy:Q1 | `11111` P1 supplies Christopher A. Thomas and October 2022. | `11111` P1 supplies Christopher A. Thomas and October 2022. |
| policy:Q2 | `11111` P2 supports industry-wide policy and the roles of fundamental research and commercialization. | `11111` P2 supports industry-wide policy and the roles of fundamental research and commercialization. |
| report:Q1 | `11111` P6 identifies the directive, signing date, supply chains, risks, vulnerabilities and resilience. | `11111` P6 identifies the directive, signing date, supply chains, risks, vulnerabilities and resilience. |
| report:Q2 | `10110` P1 and P10 support installed capacity and incentives. These omit the production and battery capacity shares on page 12. | `10110` P1, P7 and P10 support other figures on capacity, construction and subsidies. Neither requested measure on page 12 appears. |
