# Research Radar ranking pilot

**Decision pending** · TASK-17023 · [RR-08 and A11](../Product/Research_Radar_PRD.md#relevance-in-updates-5d)

**ADR check.** [Proposed ADR-356](../ADR/356-research-radar-ranking.md) governs the persistent judgments and the request-only ranking. No further architecture change is needed to perform this manual evaluation.

## Question

Does the optional relevance view help readers find useful papers earlier than discovery order? A single passing in-product comparison allows one ranking request. It cannot establish the benefit of broader rollout.

## Before starting

Recruit consenting readers across at least two disciplines. Choose the Watchlists, a 30-day window, a fixed local model revision and a cost budget in advance. Record the algorithm version and whether Workspace titles are in use. Review [the signal definitions](../Architecture/research.md#relevance-in-updates-phase-5d) and [operator controls](../Runbooks/research_radar.md#ranking-in-updates).

Keep labels, examples and evaluation notes local to the owner. Collect no automatic telemetry. Prefer summary counts. Leave provider scores out of this comparison.

## Daily procedure

1. In date order, deliberately judge a mix of papers. Include papers outside the recommendations. Opened papers, missed reviews and unknown labels never become negative examples.
2. Request relevance once with the chosen context. Record the bounded training, held-out, candidate and Workspace counts and any fallback. The newest 20 judged papers by discovery time form the comparison pool. Only the older judgments train the scorer. Record both precision measurements, including regressions that returned no suggestions.
3. For a prospective check, record the ten most recent unrated papers and the ten suggested papers before judging either list. Judge their union in a neutral order without showing the source list or score. Count a shared work once in the judgment pool and once for each order in which it appeared.
4. Report incomplete days separately, with missing counts and reasons. On fully judged days, calculate each order's relevant count divided by ten. Pair results within reader, Watchlist and day. Record latency and local resource cost. Do not repeatedly count the same comparison as new evidence.

## Decision record

Report the number of readers, disciplines, independent paired days, insufficient samples, failures, missed judgments, mean precision for each order and mean paired difference by discipline. Check the PRD's proposed 70% target separately from improvement over date order. Inspect examples of misleading novelty and overrepresented topics. The optional view can only surface papers within the candidate window. It cannot repair missing provider coverage.

Keep the feature off outside the pilot until the owner reviews evidence, sample sufficiency and costs. Stop for permission leaks, stale results, unacceptable cost or regressed precision. Verify that switching back to date order restores the same page and that a reset removes the selected Watchlist's judgments without changing another list.
