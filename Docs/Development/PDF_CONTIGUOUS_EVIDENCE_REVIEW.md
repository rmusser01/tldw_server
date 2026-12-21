# PDF evidence across passage boundaries

21 December 2026 · [PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.55

**86 of 90 Mandate first answers were usable, up from 79. Both writers scored 19/30 on five new PDFs.** Two earlier engineering gaps were fixed in live evidence checks. The new panel exposed a separate loss after a complete sentence and a reading-order problem inside a page.

## First attempts

| Writer | Mandate out of 15 | Usable | [Prior trial](PDF_COMPARISON_ROLES_REVIEW.md) | Fresh panel out of 10 | Usable |
| --- | --- | ---: | ---: | --- | ---: |
| GPT-6 Luna | 14, 13, 14 | 41/45 | 35/45 | 7, 6, 6 | 19/30 |
| DeepSeek Flash | 15, 15, 15 | 45/45 | 44/45 | 7, 6, 6 | 19/30 |

The frozen NotebookLM reference scored 8/15 in a single pass. R04 was the only NotebookLM success either writer missed here, twice for Luna. Luna passed 12 of 15 questions on all three attempts and DeepSeek passed all 15 consistently. Every Mandate summary met the 120–180 word limit, compared with three overlength drafts last time. The earlier trial also had one unavailable request on Mandate.

Initial Mandate passages matched the previous trial on all 15 questions, including text and offsets. The new experiment used a fresh outline for the summary and includes the intervening [comparison safeguards](https://github.com/rmusser01/tldw_server/commit/4f2006083e938f346aad25e0394f15a8c1bf7705). Variation between generations, initial plans and changes to prompts all limit causal conclusions.

### Citation support and length

| Mandate comparison | Complete out of six | Supported and usable, prior → current | Median prose words, prior → current |
| --- | ---: | ---: | ---: |
| R03 · report arguments | 6 | 5 → 5 | 118.5 → 133 |
| H06 · worker representation | 6 | 6 → 6 | 147.5 → 145.5 |
| X01 · executive responsibilities | 6 | 4 → 5 | 164.5 → 150 |
| **All 18** | **18** | **15 → 16** | **141 → 146.5** |

Thirteen comparisons stayed within the 150-word target, up from twelve. The longest was 260 words. Every required point was covered. One R03 warning still dropped one of two joint conditions in P7. One X01 answer turned procurement policy in P8 into responsibility for procurement itself. The other two misses were on R04, where P3 limits alternative explanations for subsidized financing to a foreign group. All four were Luna drafts.

The writing instructions ask the model to check each sentence against the cited text, retain the group named in a lead-in, identify the actor and preserve all premises of a prediction. These instructions cannot guarantee that the citation supports each claim.

## Held-out PDFs

Each cell counts usable first attempts out of three. Each PDF has a comparison and a 110–160 word brief. The [bank](../../Helper_Scripts/Evals/configs/pdf_contiguous_evidence_10.v1.json) contains the original links, page numbers, hashes, anchors and expected facts. It was frozen before retrieval. These documents now serve as regression cases. Different panels cannot establish a trend.

| PDF | Luna comparison | DeepSeek comparison | Luna brief | DeepSeek brief |
| --- | ---: | ---: | ---: | ---: |
| USGS water cycle | 3 | 3 | 1 | 1 |
| Energy infobook | 1 | 3 | 2 | 2 |
| Earth observation and SDGs | 3 | 1 | 3 | 2 |
| NOAA tides | 3 | 3 | 3 | 3 |
| NASA pioneers | 0 | 1 | 0 | 0 |
| **Total** | **10/15** | **11/15** | **9/15** | **8/15** |

All 30 comparisons were within 150 words, with a median of 88. All 30 briefs met their word limits. Of the 60 drafts, 42 were complete, 55 had full citation support and 38 satisfied both. All six table answers matched the ocean percentage, freshwater subtotal and four components. Both writers passed all the tides questions.

The misses show why page coverage alone overstates retrieval quality.

- **Layout and selection.** The water-density lead-in ends in P2 at character 1,474. P3 starts at 1,476 with unrelated river text and turnover before the rest of the density sentence. Only P1, P3 and P4 reached the writer. Three drafts left the survival link unresolved. One named the subject without the passage that supplies it. Two qualified the fragment and preserved the link.
- **Selection after a complete sentence.** For the Vaughan summary, P4 ends with her computing specialty and P5 starts with a new sentence about her work and Scout Project tests. Only P2 and P4 reached the writer. All six correctly acknowledged missing detail but failed completeness. The corresponding comparison retrieved both biographies, yet five drafts omitted Jackson’s initial profession. One cited the later passage for an earlier transfer.
- **Generation.** The wind answers sometimes omitted the relation between wind strength and rotation speed or the multiyear site measurements. One converted recommended sites into a claim about common locations. One satellite summary claimed image composites remedied erratic power supply when they address measurement bias. A comparison missed repeated monitoring and another assigned a spatial qualifier to a damaged excerpt.

## What changed and what the controls show

A clipped text hit can now extend within a verified page and section when the question matches a heading phrase and a local paragraph repeats both a subject term and a requested topic. The search stops at structural breaks and observes a shared budget. It examines at most four nearby paragraphs and 1,600 additional characters per hit. It does not depend on document names, page numbers or benchmark terms.

The passage splitter avoids cutting an interrupted sentence at a soft wrap. With reliable spans, outline selection can also keep up to two immediate partners of selected passages. This requires matching source, navigation version, media and heading, exact touching offsets, matching text and an unambiguous boundary. Both IDs remain visible for citation. This rule deliberately stops at a finished sentence and never skips intervening content.

We indexed the [previous engineering PDF](../../Helper_Scripts/Evals/configs/pdf_comparison_roles_10.v1.json) in its own workspace. The two retrieval-only controls checked 16 source offsets outside the scored panel.

- The profile comparison now reaches character 25,427 instead of 24,683. P11–12 include the second engineer’s research on worker exposure during accidental reenergization.
- On fresh retrieval, the old outline selected P7. The new writer prompt included both P7 and P8 at their common offset 26,011. It retained the measurement, explanation and use in IEEE Standard 1246. This verifies evidence availability. No new answer was generated for either control.

## How to reproduce and interpret the scores

- Pilot build `9ac462bb37b` · [Mandate guide](MANDATE_15_REVIEW.md) · [multi-PDF guide](PDF_CORPUS_REVIEW.md). Bank SHA-256 `8fe6a585138b825773591ed8a429b2ea2f1179b0b9b3ebd14830bec7bc147214`.
- New local databases, workspaces, uploads, indexes, embeddings and responses. The uploaded bytes matched the PDFs. We checked search, text, vector and citation readiness. Uncached hybrid retrieval matched all 200 hit offsets to the sources. It reached every expected page and all 29 panel anchors. The writer retained 28, losing Scout Project.
- GPT-6 Luna used medium reasoning and a 16,384 token limit. DeepSeek Flash used 128,000. Luna generated one shared outline per short summary and served as the verifier for both writers. All six attempts per question used the same passage text, offsets and normalized writer inputs. Request hashes also matched across repeats within each model. The repeats measure writer variation conditional on a single outline.
- One assistant graded answers with shuffled pass and model labels. The five axes were accuracy, completeness against frozen facts, citation coverage, support in the cited passages and usability. A missing detail can be acknowledged accurately and still fail completeness. A true claim citing the wrong passage fails support. Word counts exclude citations. Only explicit word ranges affect usability.
- All 150 first drafts stopped normally. Although all verification requests returned HTTP 200, only 131 completed every claim check. The remaining 19 had provider failures or unconfirmed judge completions. The verifier approved 108 drafts, including 15 judged unusable. Sixteen separate revisions corrected one miss and spoiled no usable draft. No revision replaced a first score.

## Version boundary

The live trial used a local commit on [4f2006083e9](https://github.com/rmusser01/tldw_server/commit/4f2006083e938f346aad25e0394f15a8c1bf7705). While it ran, [26d5acc2206](https://github.com/rmusser01/tldw_server/commit/26d5acc2206ad3c17f7bb80ab6ab0ed8fd8390bb) added separate comparison guidance and retry logic to the PR branch. The published branch preserves both changes. The numbers above describe the pilot before integration. The offline review bundle includes `pilot.patch` against the linked base. The resulting Git tree is `283f87194c04d12e6c6b7880c7c07d4747d063f9`.

## Engineering checks

The focused suite passed 1,009 tests. All 38 brief tests passed again after adding the ambiguous-pair prompt assertion. Local fast CI passed 117 static and 346 changed-file tests. Ruff passed. Bandit reported only test assertions.

ADR required: no. The changes stay within the existing owned-source citation contract in [ADR-138](../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and the separate verification approach in [proposed ADR-152](../ADR/152-research-citation-bound-claims-verification.md). No API, storage or provider rule changed.
