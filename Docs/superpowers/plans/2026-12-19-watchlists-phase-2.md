# Watchlists phase two implementation plan

> Use the subagent-driven development or executing-plans skill to work through this plan task by task.

**Goal** — Resolve the nine follow-ups in TASK-16896 in order. Attach evidence and limitations to each result.

**Architecture** — Use the existing FastAPI endpoints, owner-bound Watchlists database, Scheduler and shared React services. Retain the current navigation and optional draft behavior.

**Tech stack** — Python, SQLite and PostgreSQL, pytest, React, Vitest, Playwright and axe.

**Spec** — [Phase two design](../../Design/2026-12-19-watchlists-phase-2.md)

## Global constraints

Keep external recipients and production accounts out of test runs. Record test doubles. Use the repository virtual environment. Run regression tests before and after production changes, run Bandit on touched Python, and commit each verified change with its task. ADR assessment follows the design. A new proposed ADR is required for durable request or evaluation history.

## Stage 1 · Establish evidence

- [x] 1. Repeat the 96 original cases on dev at 5c79c5e4dd4. Validate sessions.jsonl and manifest.json with tools.ux_eval.report from the frozen protocol. Require identical protocol and unique session IDs. Compare submitted requests, action failures, duplicate writes and axe nodes against 394d76138b.
- [x] 2. Exercise core/Scheduler/handlers/watchlists.py and core/Watchlists/briefing_fulfillment.py in a temporary owner store. Check persisted run status, downloaded report, playable speech and captured delivery. Run the scheduler, pipeline and delivery suites in tldw_Server_API/tests/Watchlists. Record every simulated boundary.

## Stage 2 · Protect writes and expose results

- [x] 3. Reproduce lost acknowledgements in the trigger and retry routes of api/v1/endpoints/watchlists.py. Assert equal keys produce one operation, a conflicting payload is refused, and a deliberate repeat succeeds. Add atomic owner-scoped storage in core/DB_Management, carry the intent through apps/packages/ui/src/services/watchlists.ts and repeat across browser reloads. Cover concurrent admissions, interrupted and completed states.
- [x] 4. Exercise the zero-match, matching, snoozed and failed notification paths in core/Watchlists/content_alerts.py and test_watchlist_content_alerts_pipeline.py. Record outcomes in the owner store and show counts and observation time independently of filters in AlertsTab. Verify unknown history and cross-owner isolation.

## Stage 3 · Validate workflows

- [x] 5. Reuse watchlists-items.spec.ts and watchlists-demo-readiness.spec.ts to check keyboard navigation, dialogs, viewport changes and accessible names in Chromium and WebKit. Track physical keyboard and screen reader checks explicitly.
- [x] 6. Compare preview_content_alert_rule against evaluate_content_alert_rules_for_item with positive, excluded and mixed source examples. Inspect AlertsTab/RuleAssistant.tsx for unsupported clauses. Test that suggestions require explicit review.
- [ ] 7. In test_watchlist_reports_evidence.py and the report API suite verify rendered citations, excluded items, snapshot membership and changed source material. Record reproducibility limits.

## Stage 4 · Explain tradeoffs

- [ ] 8. In OverviewTab/PipelineWizard.tsx show processing, capacity and price information beside audio selection. Test explicit providers and unknown defaults in PipelineWizard.test.tsx.
- [ ] 9. Compare OutputsTab, monitor delivery and ItemsTab saved views against the requested revision, digest and scheduling workflows. Document candidate decisions, user impact and validation needs in the design. Check the final diff, tests and outstanding items.
