# Luna review of semantic scope and retrieval, December 14, 2026

[PR #3480](https://github.com/rmusser01/tldw_server/pull/3480) · TASK-15505.6 · [Evaluation guide](POLITICAL_PDF_MODEL_EVALS.md) · [Previous walkthrough](POLITICAL_PDF_LUNA_CONDITIONS_20261214.md)

**Keep human review before publishing.** Hybrid retrieval reached every required page for all 13 questions. The verifier rejected every distorted statement in the fixed controls. In freshly generated text, the overview still had a likely false approval and a likely false rejection. Ten answers and the overview failed strict support.

## What changed

- Claims checks the object of a stated priority and asks the judge to keep current capabilities separate from a proposed successor's authority. It distinguishes passage-specific omissions from assertions about an entire document. Evidence checks for policy lists tolerate Markdown emphasis while retaining the cited words.
- Text retrieval accounts for compact fiscal years, common plural forms and intact phrases. For comparisons it favors topical counterarguments. It also promotes an already retrieved opening clause beside a nearby continuation within the same source. Both passages keep their original offsets.
- The [12 new cases](../../Helper_Scripts/Evals/configs/political_pdf_semantic_scope.v1.json) vary one interpretation within each pair. The offline report can require all reference pages on the first search. See the [CI command](POLITICAL_PDF_MODEL_EVALS.md#fail-ci-on-missed-reference-pages).
- No new ADR is needed. [ADR 152](../ADR/152-research-citation-bound-claims-verification.md) continues to govern citation binding. The changes stay within single-source retrieval and preserve [ADR 53](../ADR/053-rag-cross-source-fusion.md) for cross-source fusion.

## Run and recovery

The app ingested [the original PDF](https://static.heritage.org/project2025/2025_MandateForLeadership_FULL.pdf) in a new local workspace and database. The 4,721,064-byte download matched the input byte for byte. SHA-256 was `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. The parser mapped 922 pages and the index stored 2,595 embeddings.

The production code under evaluation was committed as `b452f6e50c5` after launch. The original job used OpenAI `gpt-6-luna` with no prior job, artifact or generated output. The run exercised the local API and frontend pack builder. It did not repeat a browser usability study. After resolving the PDF parser conflict with dev, a second extraction produced identical text (2,434,384 characters) and an identical page map. The running job stayed on the original server.

The initial job completed all 110 portions, 30 chapters and an overview citing all 30 chapters. One explicit retry resolved 132 expired checks and one unconfirmed completion. Results were 107 supported, 23 unsupported and 3 contradicted. Across 141 reports, all 3,955 prior terminal decisions remained identical. The overview text and its report were unchanged. Summary submission through export took about 3 hours 9 minutes.

| Output | Supported | Unsupported | Contradicted | Evidence limit | Uncited | Provider error | Citation links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Portions | 1,944 | 440 | 37 | 10 | 0 | 0 | 3,810 |
| Chapters | 1,082 | 485 | 25 | 3 | 18 | 0 | 2,177 |
| Overview | 30 | 13 | 1 | 0 | 0 | 0 | 56 |
| Answers with reference pages | 53 | 8 | 0 | 0 | 0 | 0 | 80 |
| Answers with retrieved passages | 53 | 5 | 0 | 0 | 0 | 1 | 79 |

All **6,202** citation links passed the passage hash and page checks. The table includes the selective summary retry and preserves first-attempt answer results. One H01 check failed at the provider. Replaying only that finding with the original evidence returned supported. Another H01 statement remained unsupported, so the whole-answer count stayed the same.

The draft ZIP passed build, reparse, integrity and original-PDF checks. The complete saved section analysis matched the final artifact, including the 140 portion and chapter reports and one overview report. The CLI stores QA separately. Public Markdown, HTML and JSON exports returned HTTP 409 for the unaccepted artifact as intended.

## Comparisons

| Measure | Previous run | This run |
| --- | ---: | ---: |
| Text search found every expected page | 10/13 | 13/13 |
| Hybrid search found every expected page | 9/13 | 13/13 |
| Vector search found every expected page | 11/13 | 11/13 |
| Entire answers passing strict support | 15/26 | 16/26 |
| Overview findings supported | 44/54 | 30/44 |
| False approvals on common negative controls | 1/38 | 0/38 |
| Rejected provisional positives on common controls | 5/41 | 5/41 |
| Historical cases matching provisional labels | 15/16 | 15/16 |

The 39 searches retained the original questions and eight-result limit. The offline gate flagged the earlier hybrid misses R02, R04, R05 and H03, then passed text and hybrid on the new run. Vector-only search still missed EXIM pages on R03 and R04. The new hybrid answer for R02 cites the FTC discussion and its counterview. R04 illustrates a remaining limit. The page was present, yet the answer omitted an alternative explanation for some beneficiaries' access to financing.

Across all 112 fixed cases, Luna rejected 54/54 negatives, supported 52/57 provisional positives and correctly identified one uncited statement. All 12 new cases and the 20 prior condition and unit cases passed. The earlier partnership-priority distortion was rejected. The previously rejected procurement and investment package passed.

I reviewed all five positive disagreements. Three expectations look questionable because of an unclear pronoun, a missing condition and a change from similar to identical proof standards. Two remain ambiguous because a summary pools different conservative views or compresses the sequence for Congressional review. I left the labels unchanged. The historical disagreement concerned a manual whose title names CDC while the excerpt states only the lunch policy. The verifier received the excerpt without the title.

## Review of generated claims

A second Luna pass screened 120 answer findings, all 44 overview findings and 60 chapter findings sampled as one approval and one rejection per chapter. It did not see the original decisions. I checked 65 selected findings against their sources, including all rejected answer and overview findings, disagreements and selected additional approvals.

| Source | Reviewed | Reasonable approval | Correct rejection | Likely false approval | Likely false rejection | Ambiguous | Technical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Answers | 25 | 10 | 11 | 0 | 0 | 3 | 1 |
| Overview | 23 | 7 | 11 | 1 | 1 | 3 | 0 |
| Chapters | 17 | 4 | 10 | 0 | 0 | 3 | 0 |

The same model provided both automated assessments. These are targeted agent judgments pending human calibration. Selection favored disagreements and cannot estimate the error rate of the whole document.

- **Likely false approval, PDF pp. 862–863.** A statement about the costs of being a public company became a claim about public-company costs. Readers could reasonably interpret that as all operating costs.
- **Likely false rejection, PDF p. 237.** The verifier required the phrase “intelligence priorities” even though the sentence already identified the intelligence community and its leadership. The shorter wording appears faithful in context.
- **Correct rejections.** The verifier caught the transfer of CDC's capacity to its proposed successor, a shift in the priority for weather technology and a loan proposal that replaced two cumulative conditions with alternatives.

The overview support rate fell from 81.5% to 68.2%. Of its 14 rejections, 11 appear justified, two are ambiguous and one appears mistaken. Fresh generations vary in wording and coverage. This comparison cannot isolate a change in verifier quality. The review suggests improving the generation of precise conditions and selecting complete evidence before relaxing the review threshold.

## Local checks

The combined Claims, workspace, retrieval and evaluation run passed 2,924 tests with 73 skipped. A separate evaluation and search run passed 267, including the offline gate and retry tests. The merged PDF and OCR run passed 121. These runs overlap. Ruff passed. Bandit found no production issues in touched files. It flagged test assertions and two unchanged test fixture lines. The regenerated OpenAPI digest and path union passed the drift check.
