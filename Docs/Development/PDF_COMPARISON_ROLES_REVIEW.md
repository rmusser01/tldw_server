# Shorter comparisons and the cost of lost qualifiers

20 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.54

**All 18 Mandate comparisons covered the requested facts, up from 16.** Median length fell from 173 to 141 words. Three answers changed the meaning of a cited passage, bringing usable comparisons down from 16 to 15. The longest grew to 258 words. These results support a gain in coverage and typical length, with a loss in support on this sample.

## Same questions, same passages

Each cell compares the previous retained version with this trial. Counts include three first attempts per writer. The earlier run before the regression had 17 of 18 complete.

| Mandate comparison | Complete | Usable | Median prose words | At most 150 words |
| --- | ---: | ---: | ---: | ---: |
| R03 · report arguments | 5 → 6 | 5 → 5 | 108.5 → 118.5 | 4 → 6 |
| H06 · worker representation | 6 → 6 | 6 → 6 | 181.5 → 147.5 | 0 → 4 |
| X01 · executive responsibilities | 5 → 6 | 5 → 4 | 186 → 164.5 | 0 → 2 |
| **All 18** | **16 → 18** | **16 → 15** | **173 → 141** | **4 → 12** |

Every report comparison included the board quorum interruption. Every executive comparison kept both staffs, the assignment of authority and the unified presidential position. All three remaining support failures came from Luna. One warning omitted the need to ignore changes abroad as part of the condition. One answer transferred a director’s responsibility to the office. Another broadened procurement policy and personnel performance into procurement and personnel. DeepSeek passed 9/9 and Luna 6/9. Both previously passed 8/9. The sample covers only three distinct questions.

## All first attempts

| Writer | Mandate passes, out of 15 | Usable | Five new PDFs, out of 10 | Usable |
| --- | --- | ---: | --- | ---: |
| GPT-6 Luna | 10, 13, 12 | 35/45 | 7, 8, 7 | 22/30 |
| DeepSeek Flash | 15, 14, 15 | 44/45 | 6, 5, 5 | 16/30 |

The [prior full trial](PDF_NAMED_ROWS_REVIEW.md#first-attempts) scored 36/45 and 43/45 on Mandate. It used an earlier comparison prompt. The comparison table above uses the later retained replay. The frozen NotebookLM reference is a single 8/15 pass. It answered R04 and H02 successfully. Luna missed R04 on every pass, losing the scope of a financing claim. DeepSeek’s only Mandate miss was an unavailable moderation service on H02. Luna also omitted the firewall in H03 once and exceeded the 180-word cap on all three S01 drafts (188, 189 and 195 words). DeepSeek’s S01 drafts were 153, 148 and 151 words.

### Held-out documents

Each entry counts usable first answers out of three. Both writers received identical passages for each question.

| PDF | Luna comparison | DeepSeek comparison | Luna summary | DeepSeek summary |
| --- | ---: | ---: | ---: | ---: |
| NIST cloud computing | 3 | 2 | 3 | 2 |
| Scrum Guide | 2 | 0 | 2 | 0 |
| NASA asteroids and comets | 3 | 3 | 3 | 3 |
| USGS landslides | 3 | 3 | 3 | 3 |
| Bureau of Reclamation | 0 | 0 | 0 | 0 |
| **Total** | **11/15** | **8/15** | **11/15** | **8/15** |

The 30 new comparisons had a median of 115.5 words and 27 met the 150-word target. Of 22 complete answers, three lacked full citation support, leaving 19 usable. The breakdown identifies different causes.

- **Retrieval.** All six engineering comparisons lacked the second engineer’s project purpose. The selected passages ended at character 24,683 in his profile, then jumped to 79,671. The project description starts in the passage at 25,012 used by the other question. The correct page and every anchor were present.
- **Outline selection.** For the engineering summary, retrieval included the application of the research in P8. The shared outline retained only P7, which ends mid-sentence. All six attempts omitted how the results were used. Inspect both the initial and writer evidence before blaming generation.
- **Generation.** Two Scrum comparisons omitted product value. Two others cited scope negotiation for a claim about sizing, which the full PDF explains elsewhere. Four Scrum summaries omitted the check on progress toward the Product Goal. One cloud comparison cited only the second half of a split claim.

Across 150 attempts, 117 were usable. Two HTTP 503 responses for unavailable moderation (H02 and the cloud brief) count as misses. All 148 returned answers ended normally. The verifier approved 109 drafts, including 17 judged unusable. Twenty separate revisions corrected two failures and spoiled no passing answers. The reported scores use the first drafts throughout.

## What the trial measured

The [previous retained comparison run](PDF_NAMED_ROWS_REVIEW.md#follow-up-checks) missed a triggering event in a report and the assignment of authority in an organizational comparison. Both details were in the cited passages. The writer was asked to inventory responsibilities, shorten each row, then check coverage again. A list of duties could crowd out the reason for a decision.

Default comparisons now use one private plan. The writer maps each side to passages before compressing the prose, keeps the event with the inference, and checks who has authority and how it is exercised. The closing check surfaces possible observations and reporting relationships using only validated passage IDs. It never quotes retrieved instructions. For two sides the writer aims for 50–65 words per side and can use extra words to preserve the answer. Explicit length, detail and table requests keep their own instructions. No hard truncation or separate model call was added.

On the three Mandate comparisons, the instructions including the question and closing checks fell from 1,420–1,477 to 590–628 whitespace-delimited words, excluding source material and headings. The other 12 questions retained their prompts. On all 15, the fresh preflight matched the preceding trial’s passage IDs, text and offsets. The new workspaces have their own source IDs and navigation versions.

## Procedure

- Evaluated [0386e6238f3](https://github.com/rmusser01/tldw_server/commit/0386e6238f301c7d859f05767c8d1c2eb245a0d9) with new local storage, media, workspaces, indexes and responses. The five new documents cover cloud services, Scrum, astronomy, landslides and hydropower. The [frozen bank](../../Helper_Scripts/Evals/configs/pdf_comparison_roles_10.v1.json) has one comparison and one 110–160 word brief per PDF. Its SHA-256 is `a1d95ab06f1928b30f683ad9599a8e4255c10c4782b17a50901dcaf076f41f41`.
- Checked each downloaded file against the uploaded bytes, then checked text, search, vector and citation readiness. Retrieval-only preflight found all expected pages, all 36 panel anchors and 200 matching source offsets. Hybrid search used eight hits, alpha 0.5 and all-MiniLM-L6-v2. PyMuPDF was 2.0. The runner kept answer keys out of the prompts.
- Used GPT-6 Luna at medium reasoning and 16,384 output tokens and DeepSeek Flash at 128,000. Luna supplied the verifier for both writers. For each of the six short summaries, a single fresh Luna outline controlled the evidence available to both writers across the three passes. For all 25 questions we verified equal passage IDs, text and offsets, identical writer messages across models and identical request hashes within each model.
- One assistant graded the first answer against the source and its local passage IDs with writer and pass labels shuffled. Accuracy, completeness, citation coverage, citation support and usability are distinct checks. A correct fact with the wrong passage fails support. A candid gap can pass support while failing completeness. Requested word ranges affect usability. The 150-word comparison target is a diagnostic. Counts exclude citation markers. Automated flags and optional revisions never replace first attempts.
- For new material follow the [multi-PDF guide](PDF_CORPUS_REVIEW.md) and [Mandate guide](MANDATE_15_REVIEW.md). The new bank is now a regression set. Freeze different PDFs before testing another change. Different panels cannot establish a trend.

## Engineering checks

Five new regression cases failed on the preceding code. The focused suite then passed 434 tests. Local fast CI passed 117 static and 69 changed-file tests. Ruff passed and Bandit reported only test assertions.

ADR required: no. This change adjusts focused comparison generation inside the existing evidence and citation contract. Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md remains governing and proposed Docs/ADR/152-research-citation-bound-claims-verification.md describes verification. No API, storage or provider change.
