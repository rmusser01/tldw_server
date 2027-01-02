# Follow-up evidence, PDF reading order and citation support

21 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.56

**Mandate fell from 86 to 77 usable first answers out of 90. On five fresh PDFs, 42 of 60 were usable.** Both prior evidence losses were resolved in retrieval and writer-selection checks. Those checks did not test the quality of a new answer on either old document.

## First attempts

| Writer | Mandate passes /15 | Mandate total | [Previous Mandate](PDF_CONTIGUOUS_EVIDENCE_REVIEW.md) | Fresh panel passes /10 | Fresh panel total |
| --- | --- | ---: | ---: | --- | ---: |
| GPT-6 Luna | 10, 12, 12 | 34/45 | 41/45 | 10, 6, 8 | 24/30 |
| DeepSeek Flash | 15, 13, 15 | 43/45 | 45/45 | 6, 6, 6 | 18/30 |

The frozen NotebookLM result is 8/15 for a single historical Mandate pass. No new NotebookLM run was made. Different held-out banks do not establish a trend. All 150 first responses were parseable. No draft was replaced or dropped.

| Corpus and writer | Accurate | Complete | Citation coverage | Citation support | Usable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandate · Luna /45 | 37 | 41 | 45 | 37 | 34 |
| Mandate · DeepSeek /45 | 45 | 45 | 45 | 43 | 43 |
| Fresh · Luna /30 | 28 | 27 | 30 | 28 | 24 |
| Fresh · DeepSeek /30 | 30 | 19 | 30 | 29 | 18 |

### What went wrong on Mandate

All three repeats per writer used identical requests for each question. Across writers, the only request differences were the provider, model, options and token budget. Comparing initial passages with the prior run, all 15 questions had the same text after stripping edge whitespace. Four had boundary differences. S01 had a new shared outline and writer selection. The three comparison questions had identical passages even across trials. The sample cannot isolate the effect of changed instructions, outline choice, writer variability or review judgment.

Each entry below lists the failed pass numbers. The remaining seven questions passed all six times.

| Question | Luna | DeepSeek | Why it failed |
| --- | --- | --- | --- |
| R01 · hearing testimony | 3 | — | Identified the speaker but left out the substance of the response. |
| R03 · report arguments | 1, 3 | 2 | An aim became an outcome. A warning lost one premise. A promise in P6 needed P5 to identify the report year. |
| R04 · access to financing | 1 | — | Dropped the foreign scope of P3’s two alternatives. |
| H01 · forecasting | 3 | — | Attached the explicit rationale for commercialization to a different recommendation. |
| H03 · data and policy | — | 2 | P2 starts after “collecting, synthesizing” in P1. The answer cited P2 alone. |
| H06 · representation | 1, 2 | — | One changed who elects the board member and omitted the alternative bill’s name. Another skipped the contrasting interpretation of worker control. |
| X01 · White House roles | 1, 2 | — | Both expanded procurement policy into procurement itself. One also omitted clear lines of authority. |
| S01 · short summary | 1, 2 | — | One used 188 words against a 180-word ceiling. One treated contacts on a chart as a separate later step. |

R03, H06 and X01 were shorter overall. Median length fell from 146.5 to 133.5 words and the longest fell from 260 to 202. The number at or below 150 words remained 13/18. Completeness fell from 18/18 to 15/18 and usability from 16/18 to 11/18.

### Five previously unseen PDFs

Each cell counts usable first attempts out of three. All 31 search anchors were found in initial and writer evidence in every pass. The writers saw the requested evidence for the missing summary details. Anchor matching does not measure whether an answer retained those details.

| PDF | Luna comparison | DeepSeek comparison | Luna summary | DeepSeek summary |
| --- | ---: | ---: | ---: | ---: |
| EPA compost guide | 3 | 3 | 1 | 0 |
| Hubble discoveries | 3 | 3 | 3 | 0 |
| Missouri monarchs | 2 | 3 | 2 | 0 |
| USGS volcanic hazards | 3 | 3 | 2 | 3 |
| Ground-source heat pumps | 3 | 3 | 2 | 0 |
| **Total** | **14/15** | **15/15** | **10/15** | **3/15** |

- All six answers distinguished the two compost troubleshooting rows. Five summaries omitted the readiness exception for woody pieces. They gave the main test and the houseplant warning. The frozen facts include the exception, so each was scored incomplete.
- Two Hubble summaries omitted the expansion-rate link. Another cited P6 alone where the age statement continues in P7.
- One milkweed comparison made a possible difference in host use categorical. Three life-cycle summaries omitted wing expansion, one of them also missing hatching and feeding. Another reached 162 words against a 160-word limit.
- One volcanic-hazard summary treated possible large-scale erosion as certain. Four heat-pump summaries omitted building use. Two also omitted reference checks and multiple written estimates.

## What citation verification caught

The verifier approved 113 first answers. All 113 passed manual citation support, but 13 lacked required content and two exceeded their word limits. Of the 28 fully assessed rejections, 12 had a citation-support problem and 16 were usable on review. Several rejections involved carefully limited answers about what the document establishes or author attributions. A shared trailing citation produced one placement warning on DeepSeek’s third R03 answer. The cited passages supported the text.

Nine first-answer checks and two revision checks were incomplete. All 17 logged judge-provider failures followed moderation execution errors. The recorded reason does not identify the underlying service failure. These checks stayed unresolved. One of the nine first answers missed support for a report year. No incomplete assessment counts as a successful rejection or approval.

Nine separate revisions were generated. Five cleared the automated checks, of which three recovered an unusable first draft. No recovery is included in the scores above.

Initial review used shuffled writer and pass labels. After unmasking, a second review of disagreements downgraded three Mandate responses for a goal stated as a result, a missing report-year citation and the misplaced causal link. This was one reviewer, with no independent adjudication. For comparison, the initial masked count was 80/90.

## What changed

**A second sentence can carry the requested fact.** When a selected excerpt ends in a complete sentence, the writer can also receive the immediately adjacent passage if it begins with a dependent pronoun and its first sentence contains at least two requested terms. The source, navigation version, available media and heading information, text and offsets must agree. Selection keeps the existing two-partner limit and does not follow a chain. The writer sees separate IDs and is asked to cite both when needed.

**Column order matters before indexing.** On mapped native pages the extractor checks whether two adjacent prose boxes were emitted right to left. A swap requires compatible widths, aligned tops, substantial vertical overlap and an interrupted sentence that reads left to right. Ambiguous geometry, table markup, lists, headings and right-to-left text leave the original order intact. The step precedes canonical text offsets, indexing and citation checks. Existing indexes need fresh ingestion to benefit.

**Search can trim the break itself.** In retrieved QA the runner restores up to two whitespace characters between consecutive hits only when they exactly match the canonical content, both edges are on one physical page and there is room in the extraction budget. The original search receipt remains unchanged. Citations keep separate IDs and use exact source slices. No omitted words are filled in.

**A citation can support a narrower claim.** The support checker looks for copied alternatives that have lost their group qualifier and for claims that turn oversight of policy or standards into control of the activity. It also asks the verifier to retain both premises of a conditional warning. That reminder is a model check. The deterministic checks are narrow, and older findings need rechecking when their evidence matches an affected pattern.

### Separate controls on earlier PDFs

The two [prior documents](../../Helper_Scripts/Evals/configs/pdf_contiguous_evidence_10.v1.json) were reingested in their own workspaces. Four retrievals verified 32 raw hits. Replaying the original outline selections on the new passages showed both corrections.

- In the water-cycle PDF, the middle column now follows the lead-in before the river text. P2 previously stopped at 1,474. Its canonical end now includes two line breaks through offset 1,476, exactly where P3 starts. The writer gets P1–P4, including the subject and the density statement.
- In the biography, P4 ends with a complete sentence at 10,813. P5 starts there and describes work on the Scout Project. The original outline pointed to P4. The writer now gets P2, P4 and P5.

These checks establish what reached the writer. They contribute no generated answers to the score. A separate replay of the two new deterministic scope checks over 1,872 claims in 450 prior first answers flagged nine previously failed claims and no previously usable answers. This retrospective check uses known examples.

## Reproduction

- Use the [Mandate guide](MANDATE_15_REVIEW.md) and the [multi-PDF guide](PDF_CORPUS_REVIEW.md). The [ten-question bank](../../Helper_Scripts/Evals/configs/pdf_followup_evidence_10.v1.json) was frozen before retrieval. Its SHA-256 is `06381253590caffd0dfc0ca3051378c47a183e3a9414b2f7fa6f3cd8e1143b31`. It is now a regression set. Use different documents for a new held-out trial.
- The local server and fresh indexes used `693896e30b5`. Generation and preflight used the runner at `ec55356adda`. The only server source change in between was two type annotations with identical executable instructions. The offline bundle includes a patch against `ca9a0e02c2ec689067b4756eed094d6d3d38f8d3` that reconstructs tree `595330f2e7bb03515664deb8a03ab1733f51be24`.
- GPT-6 Luna used medium reasoning with a 16,384-token limit. DeepSeek Flash used 128,000. Luna made one shared outline for each of six summaries and verified claims for both writers. Repeats measure variation given the same evidence and outline. They do not measure variation in planning.
- One assistant reviewed answers against the cited text with writer and pass labels shuffled per question. Each answer must pass accuracy, completeness against frozen facts, citation coverage, citation support and usability. A correct acknowledgement of missing information can still fail completeness. Keep later revisions separate from first answers.

ADR assessment — No new decision is needed. Source identity, page geometry and the claim-verification interface follow [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md), [ADR-146](../ADR/146-document-workspace-reader-ia-pdf-geometry-and-study-boundaries.md) and [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md). No storage, API or provider contract changed.

### Pilot and publication versions

The pilot’s local protocol label was `propositions-v41`. While the pilot ran, [7c9101b1174](https://github.com/rmusser01/tldw_server/commit/7c9101b1174) and [86aff1c87b4](https://github.com/rmusser01/tldw_server/commit/86aff1c87b4266326d87401dcdedc1f10ce50cc4) added audit and representation checks, extraction retry handling and a relative-clause check for program purposes. Their published protocols use v41 and v42. The [combined code](https://github.com/rmusser01/tldw_server/commit/193f87a61ddaf165e0428d32b1817c0499e83159) uses v43, with tests for reuse and invalidation of the earlier published versions. Keep the private pilot’s receipts isolated from production caches.

The numbers above describe the pinned pilot. On the combined code, an offline replay of the deterministic scope checks on 602 claim units across the same 150 answers flagged four unsupported claims, including three caught by the new qualifier and duty checks. This replay did not regenerate answers or call the judge again.

## Engineering checks

The pinned pilot passed 1,151 focused tests and local fast CI with 117 static and 684 changed-file tests. On the combined code, fast CI passed 117 static and 780 changed-file tests. Ruff and the mypy change checks passed. Bandit on the touched files found only test assertions.

With both suites running, one existing Unicode splitter case took 264 ms against a 200 ms deadline. Hypothesis replayed it in 0.05 ms. The full combined suite then passed 1,206 tests running alone with the same seed (492742664), unchanged deadline and unchanged assertions. The offline patch was applied to a temporary index and reproduced the recorded tree hash.
