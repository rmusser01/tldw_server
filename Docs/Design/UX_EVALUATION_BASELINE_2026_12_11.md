# Local agent UX evaluation · TASK-16347

ADR required: no. Standalone local test harness only, no production persistence, authority, API or scheduler changes. ADR-015 concerns API evaluators. ADR-109 and ADR-116 are proposed Watchlists context.

**Goal.** Run a repeatable pre-change assessment without allowing the evaluator to affect live accounts or infer outcomes from clicks. Separate automated evidence from human usability measures. See [review section 21](../Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md#21-proposed-usability-testing-plan).

Use a local model as a stateless multiple-choice policy over currently rendered affordances. A scripted happy path would leak the answer. An unrestricted browser agent could access real data or issue side effects. Give the policy a persona, plain goal, visible state and short history. No code, test IDs, expected path, grading rules or arbitrary commands. Bound time, actions and repetition. Keep coverage of difficult or unsupported flows in the denominator. The browser runner owns all tools. Each session has fresh context, synthetic routes and a separate request ledger. Deterministic observers check actions, layout, accessibility and session evidence. Report outcomes conservatively. Preserve run identity and compare like-for-like across builds.

| Stage | Goal | Gate | Status |
|---|---|---|---|
| 1 | Freeze baseline, plan | Commit, synthetic boundaries and model verified | Complete |
| 2 | Build reusable runner and scenario pack | Tests for isolation, coverage, scoring and comparison | Complete |
| 3 | Run 96 sessions | Three unique personas per scenario, terminal traces and screenshots | Complete |
| 4 | Publish evidence and hybrid protocol | Validate report, artifacts, lint and scope | Complete |

The agent baseline is a discovery probe. Absence of a successful action cannot establish a missing product feature. A shorter path counts only if the semantic outcome also holds. A distinct human phase covers assistive technology, usefulness, confidence and trust.

[Run evidence and limitations](../Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11/Baseline/README.md) · [Reusable runner](../../tools/ux_eval/README.md)
