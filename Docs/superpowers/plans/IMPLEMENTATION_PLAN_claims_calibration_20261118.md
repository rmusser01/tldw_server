# Claims verifier calibration and repeatable checks

TASK-15505.6. ADR required: no. [ADR-015](../../ADR/015-evaluations-existing-evaluator-integration.md) and [proposed ADR-152](../../ADR/152-research-citation-bound-claims-verification.md) cover the existing verifier and citation authority. The new commands work with local files and the existing verification API.

## Stage 1: Fixed claims replay (verified)

Accept frozen samples without expected verdicts through the existing PDF eval runner. Replay one exact claim and its owned source evidence per case. Check request and receipt bindings with offline tests.

## Stage 2: Human review and scoring (verified)

Prepare review text and blank labels. Keep the tuning and held-out documents in separate sheets. Bind any returned label to the original case. Score valid saved receipts with support rates, disagreement counts and explicit coverage. Verify stale evidence, missing data and cross-split leakage in tests.

## Stage 3: Starter pack and qualification (human review pending)

Prepare a private tuning batch from the existing Project 2025 results and a held-out pilot set from two distinct policy PDFs. Qualify the pack and use the saved baseline to verify receipt matching. Document the local and CI commands. Human calibration remains pending until a reviewer supplies decisions.

The packet contains 40 observed Project 2025 findings and 16 authored checks across two policy PDFs. All 40 saved Luna receipts match the tuning cases. The blank sheets return no rates. The three replay templates pass offline source and fixture preflight using local test IDs. The extra PDFs still require source enrollment and a live verification run. The combined offline suite passed 350 tests, with clean Ruff, Bandit and CI shard coverage.

## Stage 4: Strict support regression pass (local verifier checks complete)

TASK-15505.6. Require explicit actor, condition and scope judgments for positive strict verdicts. Test missing, invalid and inconsistent decisions and pair Job 65 errors with repairs on identical evidence. Replay 40 frozen overview units and 16 held-out units through the verifier. Preserve separate AI and human decisions. Check the reported backend failures and rerun CI. ADR required: no. ADR-015 and proposed ADR-152 still apply because the changes are internal to citation verification and its evaluation fixtures.

[Replay report](../../Reviews/POLITICAL_PDF_CLAIMS_SCOPE_2026_12_11.md). The final candidate flagged four overview and nine pilot concerns, accepted all four repairs and flagged six additional claims. PR CI requires separate resolution of branch conflicts with dev.

## Stage 5: Integrate dev and verify compatibility (local checks complete, hosted checks pending)

Resolve the 54 conflicts in the PR branch, preserving the workspace store, request accounting, document navigation, source protection and CI coverage. Regenerate the API contract. Run focused Python and UI tests and check hosted PR gates. ADR required: no. The branch proposal moves to ADR-152 because dev already allocated ADR-096. The existing proposed research verification decision is unchanged.

## Stage 6: Evaluate excessive rejections (paired replay complete)

Review the six disagreements, test ordinary summary compression separately from actor, scope and trigger changes, and compare the frozen positive and negative controls before retaining a change. Keep the pilot out of prompt tuning. Report both improvements and regressions.

The dev merge in 16ec95880b restored PR check scheduling. Local CI contracts passed after sharing the identical platform matrix without changing parsed YAML. The [follow-up comparison](../../Reviews/POLITICAL_PDF_CLAIMS_SCOPE_2026_12_11.md#follow-up-after-integrating-dev) records the discarded verifier experiment, the writer change and the limits of the paired replay. See TASK-15505.6 for verification.

## Stage 7: Reproduce review errors (complete)

TASK-15505.6. Check the Job 8 actor error and heading-only findings against the retained PDF. Add paired bad and corrected statements on the same citations. ADR required: no. The proposed ADR-152 contract remains unchanged.

## Stage 8: Check propositions and headings (complete)

Require an explicit comparison for each assertion. Keep heading text and source offsets in the next verification unit without attaching unrelated prose or silently discarding assertions. Invalidate old cached checks on resume.

## Stage 9: Compare and publish (local checks complete, CI pending)

Replay the frozen document and regression cases through Luna. Report false approvals, rejected positives and unchecked items separately. Run local tests, static checks and PR checks.

[Replay results](../../Reviews/POLITICAL_PDF_PROPOSITIONS_2026_12_11.md). The 419 targeted tests and Ruff passed. Bandit found no production issues.

## Stage 10: Reproduce false rejections (complete)

TASK-15505.6. Check the four rejected controls against their exact passages. ADR required: no. The existing proposed [ADR-152](../../ADR/152-research-citation-bound-claims-verification.md) citation boundary remains unchanged.

## Stage 11: Repair binding and test near misses (complete)

Accept unique literal superscript backlinks. Preserve ambiguity and source offsets. Compare qualified summaries against explicit overreach and retain all original labels.

## Stage 12: Verify the fixed inputs (local checks complete, CI pending)

Replay Luna on the same source, check all 18 original negatives and report changes in rejected positives. Run targeted tests, lint, Bandit and PR gates.

501 tests passed with the Hypothesis plugin. Ruff passed. Bandit flagged only test assertions. [Comparison and remaining disagreements](../../Reviews/POLITICAL_PDF_PROPOSITIONS_2026_12_11.md#follow-up-on-rejected-positives).
