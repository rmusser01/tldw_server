# Claim preservation and completeness across six PDFs

**18 December 2026 · [Evaluated commit 755dcbfcace](https://github.com/rmusser01/tldw_server/commit/755dcbfcacef35f74ec5e2fcd2914af11a1efd00) · TASK-15505.46**

DeepSeek delivered **42/45** usable first answers on Mandate and **23/30** on five fresh PDFs. Luna delivered **36/45** and **20/30**. The Mandate summary passed four of six times, up from zero in the [previous fixed-outline trial](PDF_FIXED_BRIEF_REVIEW.md). Two answers preserved the claims but exceeded the limit. On new material, a missing table row and a missing footnote each caused six failures.

## First answers

Each cell counts questions. Pages requires all target pages in the first search. Placed counts answers with no citation-placement warning. Checked counts complete automated claim checks and Approved counts positive verifier verdicts. The last five columns are independent passage-review judgments. Usability requires all four preceding judgments plus scope, audience and length compliance. An accurate explanation of missing evidence can still leave a question unanswered.

### Mandate, 15 questions per pass

| Run | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 15 | 14 | 15 | 12 | 15 | 15 | 15 | 14 | 13 |
| Luna 2 | 15 | 15 | 15 | 11 | 14 | 12 | 15 | 13 | 10 |
| Luna 3 | 15 | 14 | 12 | 11 | 13 | 15 | 15 | 13 | 13 |
| DeepSeek 1 | 15 | 15 | 12 | 12 | 15 | 14 | 15 | 15 | 14 |
| DeepSeek 2 | 15 | 15 | 11 | 8 | 15 | 14 | 15 | 15 | 14 |
| DeepSeek 3 | 15 | 15 | 14 | 13 | 14 | 14 | 15 | 14 | 14 |

Compared with the previous three passes, Luna stayed at 36/45 and DeepSeek rose from 37 to 42. The [frozen NotebookLM score](MANDATE_15_SCORECARD.md) remains 8/15. All passes retained those eight except Luna’s third, which missed R04. NotebookLM was not rerun.

- **H06** failed five times. Four answers left out the competing remedy and its right-to-work scope even though the next passage supplied it. One denied that the alternative proposed an action. Two answers cited the surrounding argument instead of the passage with the diagnosis or percentage. These errors overlap.
- **R03 and R04** failed when a two-part condition lost one prerequisite or a claim about foreign beneficiaries became a claim about all beneficiaries. **H03** lost the firewall once. **X01** lost the dual staffing role and unified position once.
- **S01** kept the delegation rationale, the narrower group of decision makers and the disagreement process. Luna wrote 193, 205 and 168 words against 120–180. DeepSeek wrote 173, 167 and 167. One of the two overlong drafts met the limit after revision.

### Five fresh PDFs, ten questions per pass

| Run | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Luna 1 | 10 | 10 | 6 | 4 | 8 | 8 | 9 | 8 | 6 |
| Luna 2 | 10 | 10 | 10 | 6 | 9 | 9 | 10 | 8 | 7 |
| Luna 3 | 10 | 10 | 9 | 6 | 10 | 9 | 10 | 9 | 7 |
| DeepSeek 1 | 10 | 10 | 9 | 6 | 10 | 8 | 10 | 10 | 8 |
| DeepSeek 2 | 10 | 10 | 9 | 7 | 10 | 9 | 10 | 9 | 8 |
| DeepSeek 3 | 10 | 10 | 10 | 6 | 10 | 9 | 10 | 8 | 7 |

All six passes found all ten target pages. Only seven questions had every literal anchor in the retrieved text and in the writer evidence, **39/46** anchors in each pass. A page hit can miss a particular row or footnote. Formatting also matters. The water report separated the number 89 from “percent” with markup, yet the evidence supported that share.

- **USDA prices** — the citable table ended just before the aggregate row. The attribution-only heading excerpt contained the row, which cannot support price claims. Four answers gave the right prices without supporting citations. One mixed up the channels and one reported the missing row. This table has a title without a table number.
- **Teacher victimization** — the passages gave the rates and population but omitted PDF page 16, note 23 on how remote or hybrid schooling may have limited contact. All six identified the gap. None supplied the caveat.
- **Other misses** — two honey summaries presented a section headline as the publication title. One water summary used an unexplained “Bgal/d” throughout for a general audience and another was one word short. One wind answer attached the Act’s date to the passage with the credit conditions instead of the passage with the date.

These sources differ from the previous fresh panel. A direct before-and-after comparison of their totals would confound changes in document difficulty with changes in the system.

## Fixed evidence and variability

For each summary a single outline and the same writer messages were reused across six independent answers. I verified the full message hashes, identical within-model request fingerprints, and grade bindings to answer text, passages and request identity. The table shows shortened SHA-256 values. Each writer produced three distinct versions of every summary.

| Case | Initial passages | Outline claims | Writer passages | Message hash | Luna usable | Luna versions | DeepSeek usable | DeepSeek versions |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| S01 | 13 | 6 | 5 | fa5bd2c52618 | 1 | 3 | 3 | 3 |
| honey:Q2 | 6 | 6 | 2 | b316dcdc297d | 1 | 3 | 3 | 3 |
| health:Q2 | 11 | 7 | 3 | 5e51898afb4b | 3 | 3 | 3 | 3 |
| wind:Q2 | 8 | 4 | 4 | 0509d9f1914e | 3 | 3 | 2 | 3 |
| water:Q2 | 9 | 4 | 2 | 9c0e54ce2e2e | 1 | 3 | 3 | 3 |
| schools:Q2 | 7 | 4 | 2 | 72fc02a05c04 | 0 | 3 | 0 | 3 |

Luna passed **9/18** summaries and DeepSeek **14/18**, including S01. Across all 25 questions, 14 passed on every attempt, nine varied and two failed every time. The recorded writer inputs matched within each question after excluding provider settings. Because the evidence was fixed, the variation arose after selection. It cannot show how often another planning run would choose a better outline.

The verifier completed 132 of 150 initial reviews and approved 102. Fourteen approved answers failed passage review or the user’s constraints. The lexical warnings flagged 21 of 36 summaries, including 15 usable drafts. They caught six of 13 misses and are too noisy for automatic rejection. A missing claim can evade warnings when the underlying passage is missing too.

All 150 first attempts were parseable. Six planning calls, 150 initial answers, 150 initial verification requests, 22 optional revisions and 22 revision checks were recorded. Of 22 revisions, four rescued a failure and none spoiled a usable answer. Two revision checks were incomplete. Fifteen revisions passed both automated gates, of which three rescued a failure and one still failed passage review. No revision contributes to the first-answer scores.

## Per-question review

Digits in order mean factual accuracy, completeness, citation coverage, citation support and usability. A 1 means pass. The five short Q2 prompts requested 110–160 words. S01 requested 120–180.

| Case | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
|---|---|---|---|---|---|---|
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R04 | 11111 | 11111 | 01100 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 10110 | 11111 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11100 | 10100 | 11111 | 10110 | 10110 | 00100 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 10110 | 11111 | 11111 | 11111 | 11111 |
| S01 | 11110 | 11110 | 11111 | 11111 | 11111 | 11111 |
| honey:Q1 | 00100 | 11100 | 11100 | 10110 | 11100 | 11100 |
| honey:Q2 | 01000 | 01100 | 11111 | 11111 | 11111 | 11111 |
| health:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| health:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| wind:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| wind:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11100 |
| water:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| water:Q2 | 11110 | 11111 | 11110 | 11111 | 11111 | 11111 |
| schools:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| schools:Q2 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |

## Live checks on previously seen PDFs

I ran these diagnostic checks separately from the scored questions. The previous pilot missed both tables on every run, then added a numbered-table locator. I tested that change through the live API on `d76faa2e54d` and again on `755dcbfcace`. Each query returned eight hits. The first was the requested table in both builds. I checked the owning media ID, physical page, exact content at the returned offsets and the cells in the requested rows. The text of each table was unchanged between builds.

| Source | PDF page | First hit, character range | Result from each writer |
|---|---:|---|---|
| [Housing, Table 1a](https://www.census.gov/construction/nrc/pdf/newresconst_202412.pdf) | 3 | 7189–9572 | 2–4 unit permits at seasonally adjusted annual rates of 53,000 in November 2024 (revised) and 54,000 in December (preliminary) |
| [GDP advance estimate, Table 1](https://www.bea.gov/sites/default/files/2025-01/gdp4q24-adv.pdf) | 7 | 8248–11161 | Real spending, annualized quarter-to-quarter changes in 2024 Q3 and Q4. Durables 7.6% and 12.1%, nondurables 4.6% and 3.8% |

One live answer per model and table gave the correct figures in **4/4** cases. The strict verifier approved **0/4**. Three checks completed. One GDP check had a judge error. Housing units, month flags and cells span passages. The GDP quarter header is fragmented. DeepSeek’s nondurables sentence omitted the header passage from its own citations. This confirms retrieval and numeric recovery on these examples. It leaves column alignment and verification unresolved.

On a separate oil forecast question the earlier search found two of five literal anchors. The new search found four. Its last result recovered a paragraph on page 3 (2107–2823) containing the January 10 sanctions and export effects. This was a search check only.

## Reproduction and scope

Use the [Mandate guide](MANDATE_15_REVIEW.md) and [multi-PDF guide](PDF_CORPUS_REVIEW.md) with the [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_coverage_10.v1.json). Before search I froze its questions, page fingerprints and expected facts at SHA-256 `22820322ed170cdffb675d0b81d476770e01e2d236faa8356d879b302d58dec3`. The five sources cover honey production, emergency departments, wind energy, water use and school safety. They were held out for this evaluation and are now regression fixtures. Select new sources before another generalization test.

I started with new databases, workspaces, ingests, vectors, outlines and answer histories. The runs shared this new index. Search used local all-MiniLM-L6-v2 embeddings and hybrid top eight at 0.5 with caching disabled. Writers were `gpt-6-luna` (medium effort, 16,384 tokens) and `deepseek-flash` (32,768 tokens, provider defaults). Luna prepared one outline per summary before drafting and handled strict verification. Using Luna for both planning and verification may favor Luna’s own answers. I shuffled the answers within each question and hid model and pass labels for passage review. A single assistant made these judgments. Prior exposure to Mandate, recognizable writing styles and correlated repeats limit what these counts can establish.

## What changed

- For a multi-part question on one verified PDF, recover at most one whole paragraph when a missing distinctive term occurs once with another query term. Preserve the leading hit and any terms unique to the last hit. This cannot recover every paraphrase.
- Check that the outlined action shares a sentence with its actor and explicit trigger. Keep up to two extra passages that uniquely match requested wording omitted by the outline. Ask the writer to state evidence before drafting and keep each subject, action and condition together.
- Flag possible omissions and lost qualifiers for review. The checks rely on wording. They can miss a changed meaning and flag a valid paraphrase. Keep the first answer and grade any separately verified suggestion on its own.
- The regression cases exercise unrelated topics, cross-sentence attribution, shortened conditions, abbreviations, lost question parts, page boundaries, ambiguity and preservation of other search hits. The application has no bank-specific routing.

ADR assessment for TASK-15505.46 — no new decision. [ADR-053](../ADR/053-rag-cross-source-fusion.md), [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) cover the existing retrieval, citation ownership and support boundaries.
