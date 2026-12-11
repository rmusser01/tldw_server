# Claims verification on frozen policy passages

On 11 December 2026, GPT-6 Luna rejected all four Project 2025 statements flagged by the prior AI review and accepted all four revised statements. It also rejected four overview statements previously considered supported. A rejection should route a claim to review. It does not establish that the claim is false.

## Method

I checked all three PDF hashes against the frozen calibration fixtures and replayed the 40 Job 65 overview units and the 16 separate policy probes. The Project 2025 SHA-256 was `7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c`. Each run also included four corrected statements from [v6](../../Helper_Scripts/Evals/configs/political_pdf_verification_regressions.v6.json). The original statements retained their E IDs and heading context. The four additional repairs used P IDs and the corresponding passage text alone. The checked-in v6 fixture uses identical P references on both sides for future runner comparisons.

The local replay called production `verify_cited_text` with frozen excerpts and a direct OpenAI chat completions adapter, the negotiated response format and a 4,096 token output cap. Each variant ran once per item. All 180 calls yielded a verdict. This measures verifier behavior on fixed inputs. It excludes ingestion, generation, API enrollment and workspace transport. Prior Job 65 verdicts came from the saved workflow, so transport and model variability may also affect comparisons.

## Outcomes

The reference labels are provisional AI judgments. The pilot documents are separate from development and their verdicts were excluded from prompt design. These small samples cannot establish human agreement or general accuracy. Rejection combines insufficient evidence and contradiction.

| Version | Overview concerns caught / 4 | Overview supported retained / 36 | Pilot concerns caught / 9 | Pilot supported retained / 7 | Repairs accepted / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved Job 65 | 1 | 34 | — | — | — |
| Strict checklist | 4 | 18 | 9 | 3 | 3 |
| Allow contextual paraphrase | 3 | 31 | 9 | 6 | 4 |
| Compare the stated target of each measure | 4 | 32 | 9 | 5 | 4 |

The first prompt often demanded background details. The second permitted ordinary summarization but silently filled in activities omitted from the claim about parental consent. The last version asks for both the claimed and evidenced targets when a specific measure applies. A positive overall label now requires explicit actor, condition and scope confirmation. An invalid positive response is a verification error.

## Remaining disagreements

- Overview 9, 15, 31 and 38 now trigger review for bilateral aid, regulatory and housing program limits, the President’s legislative role and the activities subject to possible consent. On 31 Luna chose contradiction where the reviewer chose insufficient evidence.
- Overview 6, 17, 25 and 34 now trigger additional review over risk to American lives, major active investigations, consideration of the SBA report and the FTC’s appropriate-situations qualifier. The last two saved rejections, 30 and 39, were accepted.
- The manual’s lunch excerpt does not name the organization. The template excerpt does not identify its section heading. Both missing context clues caused rejections. The manual’s notification recipient was judged a contradiction instead of insufficient evidence.
- Agreement on the support decision was 36/40 for the overview and 14/16 for the pilot. Exact three-way agreement was 35/40 and 13/16. The overview’s exact agreement is unchanged from the saved run. The benefit was fewer unsupported approvals at the cost of more review work.

See the [runner instructions](../Development/POLITICAL_PDF_MODEL_EVALS.md#check-actor-condition-and-scope-preservation). Human review remains pending. ADR required: no. ADR-015 and the branch’s proposed research citation verification ADR govern this internal change.
