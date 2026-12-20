# Short summaries, comparisons and separated table notes

**19 December 2026 · TASK-15505.51 · [Scored revision bcbe3cb3244](https://github.com/rmusser01/tldw_server/commit/bcbe3cb324493b688285dae373510fec0726106e)**

On Mandate, **Luna produced 42 usable first answers out of 45** and **DeepSeek produced 43**. In the [previous trial](PDF_STRUCTURE_AND_COMPLETENESS_REVIEW.md) they scored 37 and 43 respectively. Both writers scored **17/30 on five previously unseen PDFs**. The new documents exposed four questions that neither writer answered successfully in any pass.

All 34 returned first summaries met their word limits. Two other summary requests failed before generation. The longest Mandate comparison became shorter while retaining all six usable answers, though it still ran to several hundred words. An additional retrieval fix came after scoring. The replay below measures which passages that fix recovered. It leaves every answer and grade intact.

## Mandate

Each pass has 15 questions. Pages counts retrievals covering every target page. Placed counts answers passing citation placement checks. Checked counts complete automated verdicts and Approved counts positive verdicts. The last five columns report passage review. The [frozen NotebookLM reference](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) scored 8/15 on one earlier pass. We did not rerun NotebookLM.

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 15 | 15 | 8 | 6 | 13 | 15 | 15 | 13 | 13 |
| Luna 2 | 15 | 15 | 7 | 7 | 15 | 15 | 15 | 15 | 15 |
| Luna 3 | 15 | 14 | 8 | 7 | 15 | 14 | 15 | 15 | 14 |
| DeepSeek 1 | 15 | 15 | 6 | 5 | 15 | 15 | 15 | 15 | 15 |
| DeepSeek 2 | 15 | 15 | 7 | 7 | 14 | 15 | 15 | 14 | 14 |
| DeepSeek 3 | 15 | 15 | 6 | 6 | 14 | 15 | 15 | 14 | 14 |

All 15 initial passage sets matched the previous trial. Across both models, 89/90 answers were complete in both trials. Ten questions passed all six times. Luna passed 12 questions three times each and DeepSeek passed 13. The five misses each occurred just once.

| Question and pass | Finding from the cited passage |
| --- | --- |
| R02 · Luna 1 | P10 ties majority opposition to adding regional offices. The answer attached it to restoring those offices’ authority. |
| R04 · Luna 1 | P3 restricts the financing claim to foreign beneficiaries. The answer removed that condition. |
| R03 · Luna 3 | The answer omitted de Rugy’s quorum argument while covering the years and the supply chain. |
| H03 · DeepSeek 2 | P3 proposes a publication duty. The answer treated it as current law. |
| S01 · DeepSeek 3 | P8 describes the policy councils’ role. The answer presented it as a proposed change. |

## Length and completeness

Writers now plan the prose budget before expanding an outline and check the result against the requested range. Revision instructions allow supported wording to be shortened. For comparisons without explicit length or detail instructions, the writer checks each actor’s necessary actions privately, gives shared context once and groups actions only when their evidence and conditions agree.

| Question | Previous median words | New median and range | Usable before | Usable now |
| --- | ---: | ---: | ---: | ---: |
| S01 · White House Office | 182 | 157.5 (154–174) | 2/6 | 5/6 |
| R03 · Competitiveness reports | 197.5 | 148.5 (74–283) | 5/6 | 5/6 |
| H06 · Worker representation | 322.5 | 259 (207–311) | 6/6 | 6/6 |
| X01 · Staff responsibilities | 604 | 376.5 (329–531) | 6/6 | 6/6 |

S01 asks for 120–180 words. The three previous Luna answers ran to 193, 195 and 191. The new Luna drafts used 155, 165 and 174 words. DeepSeek used 160, 154 and 155. Across the 84 Mandate answers outside S01 the median fell from 75 to 73 words.

X01 has no explicit word cap. The median fell by 38% while keeping both staffs’ responsibilities and the unified OMB role. Every answer still exceeded the writer’s suggested 150 words. The instruction allows more space for required facts. The improvement leaves room to reduce repetition, and one R03 answer lost a necessary argument. A hard cutoff could lose a qualification or its citation.

## Five new PDFs

Each pass has ten questions. The [bank](../../Helper_Scripts/Evals/configs/pdf_concise_10.v1.json) covers USDA acreage, CDC urbanization and chronic conditions, USGS groundwater, NTSB intersection takeoffs and NOAA’s Hurricane Helene report. Different documents and questions prevent a direct comparison to the previous held-out scores.

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 10 | 10 | 8 | 5 | 9 | 7 | 10 | 9 | 6 |
| Luna 2 | 10 | 10 | 8 | 4 | 9 | 7 | 10 | 8 | 5 |
| Luna 3 | 10 | 10 | 10 | 5 | 9 | 7 | 10 | 9 | 6 |
| DeepSeek 1 | 10 | 8 | 4 | 4 | 7 | 6 | 8 | 7 | 5 |
| DeepSeek 2 | 10 | 10 | 8 | 6 | 9 | 7 | 10 | 9 | 6 |
| DeepSeek 3 | 10 | 10 | 10 | 5 | 9 | 7 | 10 | 9 | 6 |

All 150 searches across the two panels reached their target pages. On the new PDFs, 44/54 literal evidence anchors appeared, with every anchor present on seven questions. Page hits and matching words alone could not establish whether the writer received the correct definition.

- **Acreage Q1** failed six times. The table exceeded the 3,200-character allowance. Its first rows displaced the national totals, legend and qualifying notes. All six anchors were missing.
- **Brief Q1** failed six times despite a full anchor match. Extraction fused multiple raised note markers with a numeric cell. The writer received definitions for the preceding table and used them to explain notes 2 and 3 for the cancer estimates.
- **Brief Q2** lacked the required heart disease and cancer findings. Five drafts were incomplete and one request failed before generation.
- **Storm Q2** omitted the 27-knot forward speed at landfall in all six answers. The necessary detail was missing from the writer evidence.
- **Science Q1** failed once. Luna 2 gave the correct counts but omitted P4, which supported 733 and 533 wells. **Science Q2** lost one attempt to a service error.
- The acreage summary, both flight questions and the storm comparison passed on every attempt.

Two DeepSeek pass 1 requests returned HTTP 503 during input moderation. Both count as failed first attempts. We later repeated those exact requests with moderation enabled. Both returned answers. The 118-word groundwater summary covered the requested details in P3. The 142-word health summary still lacked two conditions. These diagnostics are separate from all tables. All 148 initial answers that returned finished normally. DeepSeek used at most 28,224 completion tokens on a first answer.

## Summary variability with fixed evidence

Each row used one frozen plan and the same writer messages across models and passes. The hash prefix identifies those messages. Distinct counts refer to different returned texts within the three passes per writer. Each summary on the new PDFs requested 110–160 words. All 28 that returned met that limit. Of the 34 returned summaries, 22 also passed the full usability review. A separately scored revision of the health brief reached 163 words.

| Question | Planner passages | Outline claims | Writer passages | Writer hash prefix | Luna usable | Luna distinct | DeepSeek usable | DeepSeek distinct |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 13 | 5 | 5 | c39c4420abe5 | 3 | 3 | 2 | 3 |
| acreage:Q2 | 11 | 5 | 3 | b523a5329d8d | 3 | 3 | 3 | 3 |
| brief:Q2 | 10 | 4 | 4 | f213fac26bd7 | 0 | 3 | 0 | 2 |
| science:Q2 | 5 | 5 | 1 | 33c81a5a83d2 | 3 | 3 | 2 | 2 |
| flight:Q2 | 9 | 6 | 4 | e21f624be2bb | 3 | 3 | 3 | 2 |
| storm:Q2 | 10 | 5 | 3 | 77ff0cf3ee29 | 0 | 3 | 0 | 3 |

The automatic verifier completed 90/150 first-attempt checks and approved 67. Passage review rejected 11 of the 67 approvals. Of 12 suggested revisions, six were usable. No revision changed a usability decision. Count incomplete verification separately and check the original passages before accepting a draft.

## Retrieval replay

The previous [cherry-table failure](PDF_STRUCTURE_AND_COMPLETENESS_REVIEW.md) exposed a gap between a table and a numbered definition. The scored revision allows up to three short parenthesized legend lines before a complete matching note. On page 28 the live result now includes both the availability key and the statement that estimates began in 2024. The exact span is [60115, 62520) in extracted text. It previously stopped at 62471. This earlier PDF was a separate control.

After freezing the grades we added unrelated traffic and mileage fixtures for the two new table failures. The [follow-up 4a0ac8450fa](https://github.com/rmusser01/tldw_server/commit/4a0ac8450fa7b0d78d32e47a816b691b02691c50) reserves two result slots for a long, uniquely located table when the reader requests a numbered note and the tail contains it. The header and tail must fit the same 3,200-character allowance. They retain separate offsets. For flattened markers, it can follow consecutive, quoted local definitions when another raised reference confirms the table has notes. It stops at unrelated text or a break in the sequence.

We replayed retrieval with generation and caching disabled. All 200 results matched the stored source at their recorded offsets. **Only the two affected questions changed** across 25 sets of passages. The five-PDF anchor count rose from 44 to 50 of 54, and eight questions contained every anchor.

| Replay | Observed evidence |
| --- | --- |
| Acreage Q1 · page 7 | P6 keeps years, units and the first note marker. P8 contains all four national totals and the three definitions. The retrieved ranges leave the missing middle rows out of the evidence. |
| Brief Q1 · page 9 | P11 immediately follows the Figure 2 table in P10. Notes 2 and 3 refer to medium and small metropolitan areas and to nonmetropolitan areas respectively. P9 still contains the previous table’s key, and the numeric cell still starts with flattened markers. |
| Cherry control · page 28 | Both revisions returned the same complete table and definition. |

No model generated new answers in this replay. Whether writers select the correct local key when both are visible remains unmeasured. The missing health and storm summary evidence also remains unresolved.

## Per-question grades

The five digits give accuracy, completeness, citation coverage, citation support and usability in order. A zero marks a failed criterion. A missing answer scores zero throughout.

| Question | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 01100 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 11111 | 10110 | 11111 | 11111 | 11111 |
| R04 | 01100 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 11111 | 11111 | 11111 | 11111 | 01100 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| S01 | 11111 | 11111 | 11111 | 11111 | 11111 | 01100 |
| acreage:Q1 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |
| acreage:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| brief:Q1 | 01100 | 01100 | 01100 | 01100 | 01100 | 01100 |
| brief:Q2 | 10110 | 10110 | 10110 | 00000 | 10110 | 10110 |
| science:Q1 | 11111 | 11100 | 11111 | 11111 | 11111 | 11111 |
| science:Q2 | 11111 | 11111 | 11111 | 00000 | 11111 | 11111 |
| flight:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| flight:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| storm:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| storm:Q2 | 10110 | 10110 | 10110 | 10110 | 10110 | 10110 |


## Reproduce the comparison

Follow the [Mandate guide](MANDATE_15_REVIEW.md) and [multi-PDF guide](PDF_CORPUS_REVIEW.md). Use the [ten frozen questions](../../Helper_Scripts/Evals/configs/pdf_concise_10.v1.json) with the source URLs, PDF hashes and page fingerprints in that file. The bank SHA-256 is `8759d37aaf23640ffe1a18c5ae8b806e1aa2d14cd22cbdf9a4d03c884eab40fa`. Freeze a different bank to measure transfer again. The documents in this bank are now regression material.

- Start with fresh databases, original PDFs, workspaces, text, embeddings and responses. Only local model weights may be reused. Each question searches a single PDF, with eight hybrid results at alpha 0.5. Disable generation and caching during retrieval. Verify content against the stored character intervals. We checked all 200 hits and the resulting passages before planning.
- Require text, full-text search, vector and citation readiness. The acreage upload saved its text but initially could not access the provider configuration during indexing. We ran the same ingestion indexing function in a separate process with a fresh configuration load, confirmed all 356 MiniLM vectors and navigation in the API, and canceled the pending retry before any model evaluation. This recovery used no previous index or answers.
- Generate one outline per short summary with Luna, freeze it, then use the same outline for both writers across all three passes. All six planning requests succeeded on the first attempt. GPT-6 Luna used medium reasoning with 16,384 output tokens and DeepSeek Flash used 128,000. Luna also verified both writers. These are requested caps. The generation budgets differ.
- Count prose with the runner’s counter, excluding standalone citation markers and list numbers. Keep the complete first response even when outside the requested range. Score any suggested revision separately. No trimming or selection among repeats.
- Review the exact local passages cited in each answer. Check speaker, action, affected group, time, units, comparisons, exceptions and qualifications. The five digits in the per-question table mean **accuracy, completeness, citation coverage, citation support and usability**, in that order. A one means pass. Usability requires all four previous checks plus the requested format and length. A faithful admission that a requested fact is missing still fails completeness.

One assistant reviewed the answers with model and pass labels shuffled per question. Previous scores, preflight results and some service outcomes were known. These are repeated generations on the same questions, with a shared planner and verifier. They cannot isolate the effect of a single prompt change, estimate independent reviewer agreement or establish a general ranking of the models.

ADR assessment — No new ADR. [ADR-053](../ADR/053-rag-cross-source-fusion.md) and [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) remain unchanged. The [proposed citation verification ADR](../ADR/152-research-citation-bound-claims-verification.md) describes the relevant verification boundary. The changes affect local evidence selection and writing instructions.
