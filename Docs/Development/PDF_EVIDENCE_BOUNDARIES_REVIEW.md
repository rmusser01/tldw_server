# Table evidence, citation checks and complete comparisons

**18 December 2026 · [Evaluated commit 3e08d03b1e8](https://github.com/rmusser01/tldw_server/commit/3e08d03b1e8cfcf6fdd18dc416d8f03f57f1d8b2) · TASK-15505.47**

On Mandate, Luna produced **37/45** usable first answers and DeepSeek produced **44/45**. Both writers captured both sides of the worker representation comparison in every pass. On five new PDFs, Luna scored **15/30** and DeepSeek **13/30**. Four questions failed in every pass despite perfect page retrieval. The cited passages lacked specific rows, definitions or qualifications.

## First attempts

Each row counts questions in a single pass. Pages counts retrievals covering every expected page. Placed counts structured answers with no citation placement warnings. Checked counts complete automated claim checks and Approved counts positive verdicts. The last five columns record a separate review of the answer against its cited passages and the PDF. Usability requires all four preceding judgments plus compliance with scope, audience and length.

### Mandate, 15 questions per pass

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 15 | 15 | 14 | 12 | 14 | 15 | 15 | 14 | 14 |
| Luna 2 | 15 | 15 | 13 | 10 | 13 | 15 | 15 | 13 | 13 |
| Luna 3 | 15 | 15 | 15 | 10 | 12 | 14 | 15 | 11 | 10 |
| DeepSeek 1 | 15 | 14 | 13 | 12 | 14 | 15 | 15 | 14 | 14 |
| DeepSeek 2 | 15 | 15 | 11 | 10 | 15 | 15 | 15 | 15 | 15 |
| DeepSeek 3 | 15 | 15 | 10 | 8 | 15 | 15 | 15 | 15 | 15 |

In the [previous trial](PDF_CLAIM_PRESERVATION_REVIEW.md), Luna scored 36/45 and DeepSeek 42/45. The [frozen NotebookLM baseline](MANDATE_15_SCORECARD.md) remains 8/15. All three DeepSeek passes and the first Luna pass retained all eight of those answers. Luna missed R04 on its second and third passes and H05 on its third. NotebookLM was not rerun.

- **H06 rose from 1/6 to 6/6.** P6–7 included the main proposal, voluntary cooperation and the limited nonvoting board role. P8 kept the alternative interpretation with the Worker’s Choice remedy and its right-to-work qualification. Both writers described the competing action each time.
- **S01 fell from 4/6 to 2/6.** The shared outline used “Their agenda” without naming the people it referred to. Four drafts extended a duty of assistants and senior advisers to all appointees. P2 contained the distinction. One of those drafts also exceeded 180 words. The same input yielded two correct DeepSeek answers.
- **Other misses** included one dropped prerequisite in R03, two overgeneralizations about large firms in R04 and one missing citation to the passage introducing interim measures in H05. X01 omitted the dual staff role and clear lines of authority once.

### Five new PDFs, ten questions per pass

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 10 | 10 | 10 | 5 | 10 | 8 | 10 | 8 | 5 |
| Luna 2 | 10 | 10 | 8 | 3 | 9 | 8 | 10 | 6 | 5 |
| Luna 3 | 10 | 9 | 9 | 6 | 9 | 8 | 10 | 7 | 5 |
| DeepSeek 1 | 10 | 9 | 8 | 5 | 9 | 6 | 9 | 8 | 5 |
| DeepSeek 2 | 10 | 9 | 7 | 4 | 9 | 7 | 9 | 6 | 4 |
| DeepSeek 3 | 10 | 7 | 6 | 4 | 7 | 5 | 8 | 6 | 4 |

The first search found all target pages every time. Across the ten questions, **35/41** literal anchors appeared in retrieved passages and **34/41** reached the writer in each pass. Six questions had every anchor at both stages. Literal matches help locate gaps. A number alone cannot establish the correct cell and an attribution excerpt cannot support a factual claim.

| Source | Q1 usable | Q2 usable | Passage review |
| --- | ---: | ---: | --- |
| USDA milk production | 0/6 | 0/6 | The table excerpt ended in May, before the annual row and note definitions. Two answers applied another table’s note 2. The summary had national results and revisions but lacked the January comparison for the 24 states. |
| NCHS survey | 0/6 | 6/6 | The unadjusted percentages appeared in attribution context only. P2 supported the adjusted values. The separate summary had the needed evidence. |
| DOE lighting | 5/6 | 0/6 | P9 and P10 supplied the table and definition of Other. One answer introduced a cumulative interpretation without citing the relevant note there. The summary passage ended mid-condition. The full-adoption dollar savings appeared only in attribution context. |
| NHC storm report | 6/6 | 4/6 | One summary exceeded the 160-word limit by two words. One request hit the generation limit. |
| USDA food projections | 6/6 | 1/6 | P13 supplied the threshold note. One summary repeated the baseline with only the projection citation and one ran to 162 words. Three requests hit the generation limit. |

The new documents differ from those used previously. Differences in difficulty preclude a direct comparison of panel totals. These results establish specific remaining gaps in table continuation, note ownership and preservation of scope. No changes were tuned on these five documents after review.

## Variation with identical inputs

Both writers used hybrid retrieval with eight results and equal lexical and vector weights. For each question the initial passages and model-independent writer inputs were identical across the six trials. For each short summary the same Luna outline and exact writer messages were reused. The table gives the first 12 characters of the writer message SHA-256. Versions count distinct nonempty drafts.

| Case | Initial passages | Outline claims | Writer passages | Message hash | Luna usable | Luna versions | DeepSeek usable | DeepSeek versions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 13 | 8 | 6 | 7fb012c300d1 | 0 | 3 | 2 | 3 |
| milk:Q2 | 15 | 2 | 2 | 8352c841a699 | 0 | 3 | 0 | 3 |
| survey:Q2 | 12 | 6 | 4 | 68de051305e5 | 3 | 3 | 3 | 3 |
| lighting:Q2 | 11 | 6 | 7 | 49375b5d5f29 | 0 | 3 | 0 | 3 |
| storm:Q2 | 12 | 7 | 3 | e3ac51e7fdec | 2 | 3 | 2 | 2 |
| food:Q2 | 14 | 7 | 4 | 26d79badc87b | 1 | 3 | 0 | 0 |

Luna passed 6/18 short summaries and DeepSeek passed 7/18. Across all 25 questions, 13 passed six times, eight had mixed results and four failed six times. Fixed evidence removes one source of variation. It can also repeat a bad outline. This design measures variation in writing and service outcomes with a single planner sample per question.

## Generation and verification

- The writers were `gpt-6-luna` with medium reasoning and a 16,384-token budget and `deepseek-flash` with 32,768 tokens. Of 150 first attempts, 146 produced structured answers. DeepSeek returned no final text for all three food summaries and the third storm summary. Each request ended with HTTP 502 at the output token limit. These four attempts scored zero and were never replaced.
- Luna verified both writers. Of 146 first answers sent for verification, 124 received complete checks. The other 22 had 23 unresolved claim checks, including 16 judge provider failures and seven unconfirmed completions. **89** first answers received approval, including **11** that failed passage review. Ten of these 11 were summaries. Approval alone cannot establish completeness, length or a correct interpretation of scope.
- I graded 14 separate revision suggestions. One turned a failure into a pass and two lost usability. Eleven passed both the revision and verification checks. Those eleven included the gain and neither loss. None changed the original scores.
- One assistant graded the attempts using shuffled writer labels, with some service failures already known. This was not a fully blind or independent human assessment. The same model planned the summaries, wrote half the answers and checked both writers. The results are descriptive.

## Per-question grades

Each digit is 1 for pass and 0 for fail. Read left to right for factual accuracy, completeness, citation coverage, support in the cited text and overall usability. A true claim can have a citation that fails to support it. A response can also accurately acknowledge an evidence gap while leaving the question incomplete. Here `00000` denotes an empty generation at the token limit.

| Question | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 11111 | 01100 | 11111 | 11111 | 11111 |
| R04 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11100 | 11111 | 11111 | 11111 |
| H06 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 11111 | 10110 | 11111 | 11111 | 11111 |
| S01 | 01100 | 01100 | 01100 | 01100 | 11111 | 11111 |
| milk:Q1 | 10110 | 00100 | 00100 | 10110 | 10110 | 10110 |
| milk:Q2 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |
| survey:Q1 | 11100 | 11100 | 11100 | 11100 | 11100 | 11100 |
| survey:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| lighting:Q1 | 11111 | 11111 | 11111 | 11111 | 11100 | 11111 |
| lighting:Q2 | 11100 | 11100 | 11100 | 10110 | 11100 | 00100 |
| storm:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| storm:Q2 | 11111 | 11111 | 11110 | 11111 | 11111 | 00000 |
| food:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| food:Q2 | 11110 | 11100 | 11111 | 00000 | 00000 | 00000 |

## What changed

- A unique multiword title adjacent to a pipe table can locate the table by name. A heading immediately above the scale can identify the measure. The locator keeps complete rows on the same physical page, within the existing retrieval budget.
- A superscript in a retrieved passage can lead to a same-page note, including a definition joined to the previous note. The resolver checks the referring pages in retrieval order, rejects ambiguous definitions and prefers to replace a result already covered by another excerpt. A matching word on a different page no longer stands in for the note.
- Focused extraction keeps compact tables, captions and units together within 3,200 characters. A short Markdown heading can begin a new passage so that the second position stays with its proposed action. The writer checks each side for its mechanism and limits.
- The numeric check reads decimal quantities and their multipliers together. For explicit scaled unit tables it expands amounts in a private numeric copy. The semantic judge sees the original cited text and checks rows, nested column labels, scale and period. A matching number by itself cannot establish cell alignment. Protocol v37 rechecks older table and decimal findings.

The change uses source structure and question terms. The production code has no question IDs, expected values, benchmark names or document-specific exceptions. Dense figures, unmarked footnotes, very long tables and broken column layout remain review risks.

## Live diagnostic checks

These four older documents were used for diagnosis and excluded from both scorecards. With the full local hybrid search API, I checked each returned excerpt against the owning canonical media text and offsets. Each query returned eight results. All 19 literal anchors were present across the four result sets.

| Earlier document | Physical page | Rank | Exact half-open range | Evidence recovered |
| --- | ---: | ---: | --- | --- |
| Residential construction | 3 | 1 | 7110–9572 | Authorizations heading, thousands scale, month rows and building-size column |
| GDP | 7 | 1 | 8248–11161 | Both goods rows and the quarter header |
| Honey prices | 4 | 1 | 9063–9861 | The final aggregate row for both requested channels |
| School safety | 16 | 7 | 49075–49325 | Note 23 on changes to instruction and possible limits on in-person interactions |

I also obtained one answer per writer for housing and GDP. Both writers got both pairs of housing figures and both series of quarterly changes right. Both cited P5 with the housing measure, scale and rows and P10 with the revision markers. Both cited P8 for GDP, including the fragmented header and both rows. The verifier approved **3 of 4** answers, compared with **0 of 4** [previously](PDF_CLAIM_PRESERVATION_REVIEW.md). One check of the DeepSeek GDP answer returned a judge error. It remains unresolved. These four cases cannot establish general verification accuracy, and the honey and school checks tested retrieval only.

## Reproduction

Use the [Mandate procedure](MANDATE_15_REVIEW.md) and the [multi-PDF procedure](PDF_CORPUS_REVIEW.md) with the [frozen question bank](../../Helper_Scripts/Evals/configs/pdf_boundaries_10.v1.json). The five files are milk.pdf, survey.pdf, lighting.pdf, storm.pdf and food.pdf. Publisher URLs, expected facts, physical pages and hashes are in the bank. Its SHA-256 is `4b42f61b2e4abe954262267a7bcd2fcbfdf0837b7d509d2d44a0c100ccc34f6d`. Treat it as a regression panel after this run. Choose new sources for a fresh test.

I used a fresh database, isolated workspaces, media and embeddings. The local embedding model was all-MiniLM-L6-v2. The six Luna outlines were generated on `a0b91251811` before the change to rank competing reference pages. The answer and verification server ran `3e08d03b1e8`. The runner checks source, question, locator, heading and writer-message fingerprints before using a frozen outline. No model saw reference grades or the answer key.

ADR assessment for TASK-15505.47 — no new decision. [ADR-053](../ADR/053-rag-cross-source-fusion.md), [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) cover unchanged fusion, citation ownership and verification boundaries.
