# PDF evidence, summary scope and DeepSeek output limits

**18 December 2026 · [Evaluated commit 6f71ff54cde](https://github.com/rmusser01/tldw_server/commit/6f71ff54cde594dfbd2469970a7c743b637a866d) · TASK-15505.48**

The earlier retrieval misses were recovered in a separate live check. The specific error that assigned one subgroup’s duties to all appointees did not recur. **Overall Mandate usability fell** from 37 to 33 of 45 first attempts for Luna and from 44 to 41 for DeepSeek. The largest loss was a comparison for which both writers had the evidence.

On five previously unseen PDFs, Luna scored **15/30** and DeepSeek **22/30**. All 48 expected text markers reached the writers. Two table questions still failed on every attempt. The national row lost its label in one case and the extraction joined a note number to a percentage in the other.

All 75 DeepSeek first answers and 11 separate revisions finished within the requested **128,000-token** ceiling. Two revisions used more than the former allowance. No revision replaced a first attempt.

## First attempts

Each row is one pass. Pages counts questions whose retrieval covered all target pages. Placed counts structured answers free of citation placement warnings. Checked counts complete automated checks, and Approved counts positive automated verdicts. The last five columns are separate reviewer judgments against the PDF and the cited passages. Usability requires the other four judgments and compliance with explicit instructions, including word limits.

### Mandate, 15 questions per pass

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 15 | 15 | 13 | 9 | 15 | 13 | 15 | 15 | 12 |
| Luna 2 | 15 | 15 | 14 | 13 | 13 | 14 | 15 | 13 | 11 |
| Luna 3 | 15 | 15 | 14 | 10 | 12 | 13 | 15 | 12 | 10 |
| DeepSeek 1 | 15 | 15 | 11 | 10 | 15 | 14 | 15 | 15 | 14 |
| DeepSeek 2 | 15 | 15 | 11 | 8 | 14 | 15 | 15 | 13 | 13 |
| DeepSeek 3 | 15 | 15 | 13 | 11 | 14 | 15 | 15 | 14 | 14 |

The [frozen NotebookLM result](../../Helper_Scripts/Evals/configs/mandate_15.v1.json) is 8/15 from one earlier evaluation. Both writers exceeded that count in every pass. The runner’s stored Luna baseline predates the [immediately preceding comparison](PDF_EVIDENCE_BOUNDARIES_REVIEW.md), which scored Luna 14, 13 and 10 and DeepSeek 14, 15 and 15.

For all 14 questions outside the short summary, the passage and request hashes matched across the preceding and current experiments after excluding provider, model, output limit and model options. For the summary, initial passages matched but planning instructions, selected evidence and the writer prompt changed. These are new generations, with a larger DeepSeek allowance. The differences alone cannot identify a causal effect.

| Question | Previous usable | Current usable | Review of the change |
| --- | ---: | ---: | --- |
| X01 · Chief of staff and OMB | 5/6 | 1/6 | Four drafts omitted clear lines of authority, sometimes also the two staffing responsibilities or the unified OMB position. One cited P8 for a communications role in P9. |
| R04 · Financing gap | 4/6 | 2/6 | Three answers broadened a statement about foreign beneficiaries. One removed the alternative of state subsidies. |
| H03 · CDC | 6/6 | 4/6 | Two explained the split but omitted the required firewall in P2. |
| R03 · Competitiveness reports | 5/6 | 4/6 | One omitted a condition. Another expressed a joint condition as a consequence. |
| S01 · White House Office | 2/6 | 3/6 | Four earlier drafts extended a decision-making duty to all appointees. None did here. Two Luna drafts exceeded 180 words at 201 and 202. The other dropped a restriction on the type of law firm and inferred an absence of rules. All three DeepSeek drafts passed. |
| H05 · Interim measures | 5/6 | 6/6 | The earlier citation omission did not recur. |

The other nine questions, including H06 on worker representation, passed in all six drafts in both evaluations.

### Five new PDFs, ten questions per pass

| Pass | Pages | Placed | Checked | Approved | Correct | Complete | Claims cited | Citations support claims | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luna 1 | 10 | 10 | 9 | 6 | 9 | 9 | 10 | 8 | 5 |
| Luna 2 | 10 | 10 | 9 | 7 | 9 | 9 | 10 | 7 | 5 |
| Luna 3 | 10 | 10 | 9 | 5 | 10 | 9 | 10 | 9 | 5 |
| DeepSeek 1 | 10 | 10 | 9 | 7 | 9 | 9 | 10 | 8 | 7 |
| DeepSeek 2 | 10 | 10 | 10 | 7 | 10 | 9 | 10 | 8 | 8 |
| DeepSeek 3 | 10 | 10 | 10 | 7 | 8 | 9 | 10 | 8 | 7 |

Retrieval covered all 12 reference pages across the ten questions in every pass. All 48 literal markers were present at initial retrieval and after evidence selection. For example, the health table question matched the phrase “linear trend” in a note for the preceding table. A marker alone cannot establish which row, group or note it belongs to.

| Source | Q1 usable | Q2 usable | What the cited material showed |
| --- | ---: | ---: | --- |
| USGS · Invasive carp | 6/6 | 6/6 | The species and locations were paired correctly. The summaries distinguished sterile grass carp from reproducing populations. |
| USDA · Citrus | 0/6 | 6/6 | On PDF page 7, P3 stops at California and P4 resumes beneath the US label. The gap from offset 8407 to 9212 disconnects the correct figures from their national scope. The notes are present. One answer also cites the preceding page number. |
| NCHS · Usual care | 0/6 | 3/6 | P12 renders note 1 and 2.6% as 12.6. P6 corroborates the rate. Neither requested Figure 4 definition is present in the evidence. P11 belongs to a different table. All three Luna summaries exceeded 160 words. |
| NTSB · Pilot distraction | 5/6 | 1/6 | One comparison inferred causation from a sequence of events. Three summaries expanded PED as personal instead of portable. Two exceeded 160 words, including one of those three. One other summary never defined or illustrated the central acronym for the requested general audience. |
| Census · Retail sales | 6/6 | 4/6 | P5 and P6 preserved both adjusted and unadjusted rows and the status definitions. The summaries gave the changes and the revision notice, but two exceeded 160 words. |

The audience judgment on the third Luna aviation summary affects one result. Accepting the unexplained acronym would bring Luna to 16/30 on this panel. Changes to extraction should be tested against unrelated tables with group labels, flattened superscripts and adjacent figures with different definitions.

## Shared evidence and generation variability

One newly generated outline per short question supplied the same writer messages to both models in all three passes. Hashes below show the first 12 hex characters of the SHA-256 digest. Each usable count is out of three. Versions counts distinct first-answer texts per writer.

| Case | Initial passages | Outline claims | Writer passages | Message hash | Luna usable | Luna versions | DeepSeek usable | DeepSeek versions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 13 | 5 | 4 | f27601ed986a | 0 | 3 | 3 | 3 |
| lakes:Q2 | 13 | 5 | 4 | b5956268c14c | 3 | 3 | 3 | 3 |
| citrus:Q2 | 11 | 7 | 3 | 27be6c2232ea | 3 | 3 | 3 | 3 |
| health:Q2 | 15 | 6 | 3 | 92605be81af1 | 0 | 3 | 3 | 3 |
| pilots:Q2 | 11 | 8 | 3 | 44f266ad6280 | 0 | 3 | 1 | 3 |
| retail:Q2 | 5 | 7 | 3 | be3e52c89001 | 1 | 3 | 3 | 3 |

The writers received matching passages and prompts on all 25 questions. For each writer, the answer text varied on every question. Luna passed all three times on 10 of 15 Mandate questions and four of ten new ones. DeepSeek did so on 13 and seven. With fixed summary inputs, Luna produced **7/18** usable first drafts and DeepSeek **16/18**. The difference includes drafts that preserved the facts and failed only the word limit.

The verifier completed 132 of 150 first-answer checks. All requests returned, but some claim assessments reported errors. The verifier approved 100 answers, including **18** that failed the separate review. The runs recorded 27 proposed summary revisions. Of the 19 that passed automatic checks, 16 were usable. Three rescued failed drafts and one changed a supported answer into an inaccurate one by treating the observation year as the publication year. Review the original alongside any proposed revision.

## DeepSeek and the evaluator

The previous evaluator rejected any explicit allowance above 32,768. The new preflight accepts positive integers up to the existing server limit of 128,000 and rejects booleans, strings and fractional values. The trial set `max_tokens` to **128000** for `deepseek-flash` and **16384** for `gpt-6-luna` with medium reasoning. Client timeout was 1,500 seconds. This changes the output allowance for explicitly configured requests. It leaves the word limits for the actual summaries unchanged.

The request audit found the specified ceilings on all 150 first answers and 27 revisions. Every response had valid structure and a stop reason. DeepSeek’s largest first answer consumed 31,900 completion tokens. Its retail and health summary revisions used 32,909 and 40,268 respectively, exceeding the former allowance. The larger budget did not ensure that a revised draft was usable.

Two additional diagnostic calls reused the exact prior writer inputs for the food and storm summaries that previously exhausted their budgets. Only the allowance changed. Both returned complete JSON with a stop reason, consuming 25,530 and 9,572 completion tokens respectively. Both totals are under the old cap, so sampling variation could also explain these recoveries. They are excluded from the scored passes.

## Per-question grades

The five digits represent accuracy, completeness, citation coverage, citation support and usability. A 1 means pass. For example, `11110` is an otherwise supported draft that failed an explicit constraint. Only `11111` counts as usable.

| Question | Luna 1 | Luna 2 | Luna 3 | DeepSeek 1 | DeepSeek 2 | DeepSeek 3 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| R03 | 11111 | 01100 | 01100 | 11111 | 11111 | 11111 |
| R04 | 11111 | 01100 | 01100 | 11111 | 01100 | 01100 |
| R05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H01 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H02 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H03 | 10110 | 11111 | 10110 | 11111 | 11111 | 11111 |
| H04 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H05 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H06 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H07 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| H08 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| X01 | 10110 | 10110 | 10110 | 10110 | 11100 | 11111 |
| S01 | 11110 | 11110 | 01100 | 11111 | 11111 | 11111 |
| lakes:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| lakes:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| citrus:Q1 | 11100 | 11100 | 11100 | 11100 | 11100 | 01100 |
| citrus:Q2 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| health:Q1 | 10110 | 10100 | 10110 | 10110 | 10100 | 10110 |
| health:Q2 | 11110 | 11110 | 11110 | 11111 | 11111 | 11111 |
| pilots:Q1 | 11111 | 01100 | 11111 | 11111 | 11111 | 11111 |
| pilots:Q2 | 01100 | 11110 | 11110 | 01100 | 11111 | 01100 |
| retail:Q1 | 11111 | 11111 | 11111 | 11111 | 11111 | 11111 |
| retail:Q2 | 11110 | 11111 | 11110 | 11111 | 11111 | 11111 |


## Why the old page hits could still fail

The [preceding run](PDF_EVIDENCE_BOUNDARIES_REVIEW.md) found every target page yet missed six of the 41 expected text markers. The follow-up used those five reports for diagnosis and reserved five different PDFs for evaluation.

- A caption could be a table tied to a figure, or an exact descriptive title separated from the header by a bracketed display note. The locator now handles both and keeps immediately following definitions whose numbers occur in the table. It stops at the page or character limit, an unreferenced definition, intervening prose or another table.
- A condition cut off by a vector hit continued after a blank line. Sentence completion now permits one lowercase continuation within the same verified page and section. A heading, an uppercase paragraph or another break stops it.
- Ranking sometimes retained only the last measure of a short comparison section. For matching titles and leads, a verified text hit ending at the section boundary can recover its lead within the shared budget. If a comparison instead lacks a whole short section, one fully covered hit can make room for an unambiguous match.
- The evidence planner could retain a possessive pronoun while losing the group it referred to. The planner now prefers complete named subjects. Selection rejects a pronoun-led sentence or subject and checks for abbreviated subjects in simple restricted clauses. The writer must check the subgroup responsible for the duty. This is a conservative English-language check. It can omit a valid context-dependent claim and cannot resolve all coreferences.

These changes use source structure and the query. No production rule looks for a benchmark document, question ID or expected answer. Regression tests cover unrelated transit, club and licensing cases and guard against duplicate captions, crossed page boundaries, truncated notes, accidental topic changes and mismatched groups.

### Live retrieval controls on earlier documents

With the same hybrid configuration, the live API returned eight hits for each of ten previous questions. Each of the 80 excerpts matched the owning media text at its recorded half-open character range. **41/41** expected markers were present, up from **35/41**. Below are the four previously incomplete cases. The measurements assess retrieval alone.

| Earlier case | Physical PDF page | Rank and canonical range | What became citable |
| --- | ---: | --- | --- |
| Milk table | 4 | 1 · [6524, 7751) | Annual row, January row and both referenced definitions |
| Milk comparison | 1 | 1 · [840, 1706) and 5 · [214, 838) | National annual and selected-state January sections, including the per-cow comparison |
| Survey | 8 | 1 · [18579, 19680) | The two raw percentages under the correct groups in the figure table |
| Lighting | 2 | 8 · [5078, 6320) | The full condition for projected adoption and both savings amounts |

## Reproduce the paired trials

Follow the [Mandate guide](MANDATE_15_REVIEW.md) and [multi-PDF guide](PDF_CORPUS_REVIEW.md) with the [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_scope_10.v1.json). Its SHA-256 is `7a435bc8daf075a97294d65ea4fcf0d2c0f8b94df35aae8921490dd3999b8b37`. The bank includes publisher URLs, PDF and page hashes, reference facts and literal markers. The documents were frozen before running retrieval on this panel. No application changes were made in response to these held-out results. Use them for regressions from here on. Choose different sources for another held-out assessment.

A new local database, workspaces, uploads and vector index were created for this experiment. Ingestion used the existing extraction code with local all-MiniLM-L6-v2 weights. The planning and answer stages ran on `6f71ff54cde`. The three passes shared the new index. Hybrid search used eight hits, equal lexical and vector weights, source restrictions and no answer cache. The previous panel was isolated from the scored PDF sources.

For each of six summary questions, one new Luna outline was fixed before drafting. The runner checked passage identity, offsets, source version, attribution context and writer message hashes. Each writer received its own fresh run directory per pass. A separate review bound each grade to the answer, its passages and request identity. A failed verification or a separate revision could not replace a first attempt.

One assistant graded the answers against the cited passages, using shuffled writer labels within each question. Some service outcomes and the familiar Mandate cases were known. Luna prepared the outlines, verified both writers and wrote half the attempts. These are descriptive results with correlated repeats and a single reviewer. Changes in the difficulty of new panels preclude direct comparisons of their totals.

ADR assessment for TASK-15505.48 — no new decision. [ADR-053](../ADR/053-rag-cross-source-fusion.md), [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md) cover the unchanged retrieval ranking, citation ownership and verification boundaries. The evaluator uses the existing chat allowance.
