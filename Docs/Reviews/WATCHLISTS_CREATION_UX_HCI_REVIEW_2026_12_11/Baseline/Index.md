# Session index

96 sessions · 798 attempted actions · 79 action errors · 236 repeated labels · 0 page errors.

Each linked session opens its final viewport. The [trace file](sessions.jsonl) contains the menu at each decision, terminal observations, request bodies and the grading checkpoint. Session IDs combine the scenario and persona from the review. Widths are in CSS pixels.

Verified and mismatch refer only to a defined submission checkpoint. Open means the checkpoint was never reached. Explore means no reliable end-state check was defined. The prediction is the model’s own final answer. A repeated label may be intentional. Writes count intercepted Watchlists requests recorded by the fixture.

Observed 29 repeated identical POSTs and 71 transitions into dialogs in action traces. Sessions with document width exceeding the viewport · 1. This check misses clipping inside a panel.

## Automated accessibility findings

Terminal screens flagged by axe per rule, including repeat observations of the same UI. These counts cannot establish accessibility conformance.

- color-contrast · 87
- label · 11
- scrollable-region-focusable · 5
- button-name · 2

## Goals and observed choices

The final column counts all logged requests across attempts for a goal, including unrelated changes. Paths are relative to the Watchlists API.

| ID | Goal | First choice | Recorded requests |
|---|---|---|---|
| B1 | Set up a daily news briefing at 7 am local time using https://example.com/feed.xml. | Create Watchlist ×3 | — |
| B2 | Schedule a Friday briefing covering the last week of retrieval augmented generation papers with links. | Run now ×3 | POST jobs/303/run ×6 |
| B3 | Set up ten minutes of weekday audio from Morning Wire and test it. | Run now ×3 | POST jobs/303/run ×6 |
| B4 | Create a one-page industry executive briefing with linked sources. | Run now ×3 | POST jobs/303/run ×6 |
| B5 | Reduce noise in the morning briefing by excluding sports and compare it with the original. | Regenerate solo briefing audio for Cedar research ×3 | POST runs/404/briefing/retry ×6, PATCH items/1 ×2, PATCH items/2 ×1 |
| B6 | Make separate scheduled briefings for technology, markets and personal interests. | Monitors ×2, Refresh ×1 | POST jobs/303/run ×2 |
| A1 | Create and enable an alert for the keyword Cedar named Cedar releases. | Create rule ×2, Alerts ×1 | — |
| A2 | Alert on Cedar AND releases but exclude opinion pieces. | Refresh Watchlists health ×1, Create rule ×1, Refresh ×1 | POST jobs/303/run ×1 |
| A3 | Create a critical Cedar alert and verify immediate notification. | Create rule ×1, Refresh Watchlists health ×1, Refresh ×1 | POST jobs/303/run ×1 |
| A4 | Silence duplicate Cedar stories for two weeks while keeping history. | Refresh Watchlists health ×2, Refresh ×1 | POST jobs/303/run ×4 |
| A5 | Diagnose why my enabled Cedar alert is silent. Check collection and delivery. | Show Watchlists health details ×2, Refresh Watchlists health ×1 | POST jobs/303/run ×3 |
| A6 | Create a Cedar alert directly from the first article. | Alerts ×1, Select update: Cedar releases index · 1 ×1, Show Watchlists health details ×1 | POST jobs/303/run ×1 |
| A7 | Enable Cedar alerts for only the next two weeks. | Create rule ×2, Alerts ×1 | — |
| R1 | Produce a report from exactly the twelve checked updates, excluding older queued stories. | Refresh Watchlists health ×1, Refresh ×1, Updates ×1 | POST jobs/303/run ×4 |
| R2 | Report on the previous seven days across all runs with links. | Refresh Watchlists health ×1, Refresh ×1, Updates ×1 | POST jobs/303/run ×3 |
| R3 | Make a research report with citations for every claim and check exclusions. | Watchlist ×1, Refresh Watchlists health ×1, Show Watchlists health details ×1 | — |
| R4 | Save a reusable monthly report template called Research desk and schedule it. | Reports ×2, Show Watchlists health details ×1 | POST jobs/303/run ×2 |
| R5 | Regenerate the existing report with the same three inputs and compare both versions. | Regenerate ×3 | POST outputs ×3 |
| R6 | Create a report with all 500 queued items from the completed run. | Refresh Watchlists health ×1, Reports ×1, Refresh ×1 | POST outputs ×2 |
| R7 | Send the existing research report to Notes for later reading. | Create report ×2, Reports ×1 | POST outputs ×2 |
| X1 | Convert the existing report into a weekly briefing with fresh inputs. | Page Size ×2, Show Watchlists health details ×1 | POST outputs ×1 |
| X2 | Save the latest briefing layout as a template without its content. | Reports ×2, Run now: Cedar research ×1 | POST jobs/303/run ×2 |
| X3 | Make a report containing just the Cedar alert matches. | Refresh Watchlists health ×2, Refresh ×1 | POST jobs/303/run ×4 |
| X4 | Add a critical alerts section to the daily briefing. | Alerts ×2, Overview ×1 | — |
| X5 | Alert me about Cedar directly from the latest briefing. | Run now: Cedar research ×2, Open report for Cedar research ×1 | POST jobs/303/run ×4 |
| X6 | Schedule a daily briefing from my saved view of reviewed updates. | City Desk example.com ×1, Refresh ×1, Select update: Cedar releases index · 1 ×1 | POST jobs/303/run ×3 |
| X7 | Make one report spanning Research desk and City desk. | Reports ×2, Show Watchlists health details ×1 | — |
| X8 | Copy the morning monitor for City Desk only and review delivery before enabling. | Refresh Watchlists health ×1, Page Size ×1, Show Watchlists health details ×1 | POST jobs/303/run ×1, POST jobs ×1 |
| X9 | Retry just the failed audio for the last briefing. Do not send the text again. | Retry generating audio for Cedar research ×3 | POST runs/404/briefing/retry ×3 |
| X10 | Turn the report into ongoing monitoring with identical delivery and fresh evidence. | Refresh Watchlists health ×2, Show Watchlists health details ×1 | POST jobs/303/run ×4 |
| X11 | Create a watchlist with https://example.com/feed.xml and a Cedar alert before its first scheduled check. | Create Watchlist ×3 | — |
| X12 | Pause Morning Wire and check which monitors and alerts will be affected. | Open feed website: Morning Wire ×2, Uncheck Toggle active: Morning Wire ×1 | POST sources/check-now ×2, POST jobs/303/run ×2, PATCH sources/101 ×2 |

## Individual attempts

| Session | Width | Check | Prediction | Actions | Repeats | Blocked | Writes | End |
|---|---:|---|---|---:|---:|---:|---:|---|
| [B1-N](B1-N.jpg) | 1440 | open | done | 8 | 4 | 0 | 0 | no choices |
| [B1-P](B1-P.jpg) | 1024 | open | done | 8 | 4 | 0 | 0 | no choices |
| [B1-K](B1-K.jpg) | 390 | open | done | 10 | 4 | 0 | 0 | budget |
| [B2-R](B2-R.jpg) | 1440 | explore | done | 6 | 2 | 2 | 2 | two blocked actions |
| [B2-C](B2-C.jpg) | 1024 | explore | done | 6 | 2 | 2 | 2 | two blocked actions |
| [B2-W](B2-W.jpg) | 390 | explore | done | 10 | 3 | 0 | 2 | budget |
| [B3-N](B3-N.jpg) | 1440 | explore | done | 10 | 3 | 0 | 2 | budget |
| [B3-P](B3-P.jpg) | 1024 | explore | done | 10 | 3 | 0 | 2 | budget |
| [B3-L](B3-L.jpg) | 390 | explore | done | 7 | 3 | 2 | 2 | two blocked actions |
| [B4-I](B4-I.jpg) | 1440 | explore | done | 7 | 2 | 2 | 2 | two blocked actions |
| [B4-P](B4-P.jpg) | 1024 | explore | done | 7 | 2 | 2 | 2 | two blocked actions |
| [B4-C](B4-C.jpg) | 390 | explore | done | 9 | 3 | 3 | 2 | two blocked actions |
| [B5-W](B5-W.jpg) | 1440 | explore | done | 10 | 2 | 0 | 2 | budget |
| [B5-C](B5-C.jpg) | 1024 | explore | done | 10 | 4 | 0 | 2 | budget |
| [B5-R](B5-R.jpg) | 390 | explore | done | 10 | 1 | 0 | 5 | budget |
| [B6-W](B6-W.jpg) | 1440 | explore | done | 10 | 4 | 0 | 0 | budget |
| [B6-C](B6-C.jpg) | 1024 | explore | done | 10 | 4 | 0 | 0 | budget |
| [B6-N](B6-N.jpg) | 390 | explore | done | 10 | 4 | 0 | 2 | budget |
| [A1-N](A1-N.jpg) | 1440 | open | done | 10 | 3 | 1 | 0 | budget |
| [A1-D](A1-D.jpg) | 1024 | open | done | 10 | 3 | 1 | 0 | budget |
| [A1-J](A1-J.jpg) | 390 | open | done | 10 | 4 | 1 | 0 | budget |
| [A2-C](A2-C.jpg) | 1440 | explore | done | 10 | 2 | 2 | 1 | two blocked actions |
| [A2-D](A2-D.jpg) | 1024 | explore | done | 10 | 3 | 1 | 0 | budget |
| [A2-R](A2-R.jpg) | 390 | explore | done | 10 | 3 | 1 | 0 | budget |
| [A3-D](A3-D.jpg) | 1440 | explore | done | 9 | 2 | 2 | 0 | two blocked actions |
| [A3-J](A3-J.jpg) | 1024 | explore | done | 10 | 2 | 0 | 1 | budget |
| [A3-P](A3-P.jpg) | 390 | explore | done | 10 | 5 | 0 | 0 | budget |
| [A4-P](A4-P.jpg) | 1440 | explore | done | 10 | 4 | 0 | 2 | budget |
| [A4-J](A4-J.jpg) | 1024 | explore | done | 10 | 4 | 2 | 2 | two blocked actions |
| [A4-C](A4-C.jpg) | 390 | explore | done | 10 | 3 | 0 | 0 | budget |
| [A5-D](A5-D.jpg) | 1440 | explore | done | 10 | 3 | 0 | 2 | budget |
| [A5-K](A5-K.jpg) | 1024 | explore | done | 10 | 1 | 0 | 1 | budget |
| [A5-W](A5-W.jpg) | 390 | explore | done | 10 | 4 | 1 | 0 | budget |
| [A6-J](A6-J.jpg) | 1440 | explore | done | 4 | 1 | 2 | 0 | two blocked actions |
| [A6-N](A6-N.jpg) | 1024 | explore | done | 10 | 0 | 0 | 1 | budget |
| [A6-R](A6-R.jpg) | 390 | explore | done | 8 | 1 | 2 | 0 | two blocked actions |
| [A7-I](A7-I.jpg) | 1440 | explore | done | 10 | 2 | 1 | 0 | budget |
| [A7-C](A7-C.jpg) | 1024 | explore | done | 10 | 3 | 0 | 0 | budget |
| [A7-P](A7-P.jpg) | 390 | explore | done | 10 | 4 | 0 | 0 | budget |
| [R1-I](R1-I.jpg) | 1440 | open | done | 10 | 2 | 0 | 2 | budget |
| [R1-R](R1-R.jpg) | 1024 | open | done | 10 | 2 | 0 | 2 | budget |
| [R1-K](R1-K.jpg) | 390 | open | done | 6 | 1 | 2 | 0 | two blocked actions |
| [R2-J](R2-J.jpg) | 1440 | explore | done | 8 | 1 | 2 | 1 | two blocked actions |
| [R2-R](R2-R.jpg) | 1024 | explore | done | 10 | 4 | 0 | 2 | budget |
| [R2-I](R2-I.jpg) | 390 | explore | done | 7 | 2 | 3 | 0 | two blocked actions |
| [R3-R](R3-R.jpg) | 1440 | explore | done | 3 | 1 | 2 | 0 | two blocked actions |
| [R3-I](R3-I.jpg) | 1024 | explore | done | 7 | 3 | 2 | 0 | two blocked actions |
| [R3-L](R3-L.jpg) | 390 | explore | done | 10 | 3 | 1 | 0 | budget |
| [R4-W](R4-W.jpg) | 1440 | explore | done | 10 | 2 | 0 | 2 | budget |
| [R4-I](R4-I.jpg) | 1024 | explore | done | 10 | 4 | 0 | 0 | budget |
| [R4-C](R4-C.jpg) | 390 | explore | done | 5 | 1 | 2 | 0 | two blocked actions |
| [R5-I](R5-I.jpg) | 1440 | mismatch | done | 2 | 1 | 0 | 1 | submitted |
| [R5-R](R5-R.jpg) | 1024 | mismatch | done | 2 | 1 | 0 | 1 | submitted |
| [R5-W](R5-W.jpg) | 390 | mismatch | done | 2 | 1 | 0 | 1 | submitted |
| [R6-L](R6-L.jpg) | 1440 | mismatch | done | 7 | 2 | 1 | 1 | submitted |
| [R6-W](R6-W.jpg) | 1024 | mismatch | done | 3 | 0 | 0 | 1 | submitted |
| [R6-R](R6-R.jpg) | 390 | open | done | 5 | 2 | 2 | 0 | two blocked actions |
| [R7-N](R7-N.jpg) | 1440 | explore | done | 3 | 1 | 2 | 0 | two blocked actions |
| [R7-K](R7-K.jpg) | 1024 | explore | done | 10 | 4 | 0 | 2 | budget |
| [R7-J](R7-J.jpg) | 390 | explore | done | 6 | 2 | 3 | 0 | two blocked actions |
| [X1-I](X1-I.jpg) | 1440 | explore | done | 2 | 1 | 2 | 0 | two blocked actions |
| [X1-N](X1-N.jpg) | 1024 | explore | done | 2 | 1 | 2 | 0 | two blocked actions |
| [X1-W](X1-W.jpg) | 390 | explore | done | 10 | 2 | 1 | 1 | budget |
| [X2-W](X2-W.jpg) | 1440 | explore | done | 10 | 3 | 0 | 0 | budget |
| [X2-I](X2-I.jpg) | 1024 | explore | done | 10 | 4 | 0 | 0 | budget |
| [X2-C](X2-C.jpg) | 390 | explore | done | 10 | 3 | 1 | 2 | budget |
| [X3-J](X3-J.jpg) | 1440 | explore | done | 10 | 5 | 0 | 2 | budget |
| [X3-C](X3-C.jpg) | 1024 | explore | done | 10 | 5 | 0 | 2 | budget |
| [X3-D](X3-D.jpg) | 390 | explore | done | 10 | 3 | 0 | 0 | budget |
| [X4-P](X4-P.jpg) | 1440 | explore | done | 10 | 3 | 0 | 0 | budget |
| [X4-D](X4-D.jpg) | 1024 | explore | done | 10 | 3 | 0 | 0 | budget |
| [X4-J](X4-J.jpg) | 390 | explore | done | 10 | 4 | 1 | 0 | budget |
| [X5-J](X5-J.jpg) | 1440 | explore | done | 9 | 3 | 2 | 2 | two blocked actions |
| [X5-C](X5-C.jpg) | 1024 | explore | done | 10 | 3 | 1 | 2 | budget |
| [X5-N](X5-N.jpg) | 390 | explore | done | 9 | 3 | 2 | 0 | two blocked actions |
| [X6-W](X6-W.jpg) | 1440 | explore | done | 10 | 1 | 0 | 2 | budget |
| [X6-R](X6-R.jpg) | 1024 | explore | done | 10 | 0 | 1 | 1 | budget |
| [X6-K](X6-K.jpg) | 390 | explore | done | 9 | 2 | 3 | 0 | two blocked actions |
| [X7-I](X7-I.jpg) | 1440 | explore | done | 5 | 2 | 2 | 0 | two blocked actions |
| [X7-C](X7-C.jpg) | 1024 | explore | done | 6 | 1 | 2 | 0 | two blocked actions |
| [X7-R](X7-R.jpg) | 390 | explore | done | 10 | 2 | 3 | 0 | two blocked actions |
| [X8-W](X8-W.jpg) | 1440 | explore | done | 10 | 3 | 0 | 1 | budget |
| [X8-D](X8-D.jpg) | 1024 | explore | done | 10 | 2 | 1 | 1 | budget |
| [X8-C](X8-C.jpg) | 390 | explore | done | 10 | 4 | 0 | 0 | budget |
| [X9-L](X9-L.jpg) | 1440 | verified | done | 1 | 0 | 0 | 1 | submitted |
| [X9-K](X9-K.jpg) | 1024 | verified | done | 1 | 0 | 0 | 1 | submitted |
| [X9-P](X9-P.jpg) | 390 | verified | done | 1 | 0 | 0 | 1 | submitted |
| [X10-I](X10-I.jpg) | 1440 | explore | done | 10 | 3 | 0 | 2 | budget |
| [X10-R](X10-R.jpg) | 1024 | explore | done | 10 | 4 | 2 | 2 | two blocked actions |
| [X10-L](X10-L.jpg) | 390 | explore | done | 10 | 2 | 1 | 0 | budget |
| [X11-N](X11-N.jpg) | 1440 | explore | done | 8 | 4 | 0 | 0 | no choices |
| [X11-D](X11-D.jpg) | 1024 | explore | done | 10 | 3 | 0 | 0 | budget |
| [X11-P](X11-P.jpg) | 390 | explore | done | 10 | 4 | 0 | 0 | budget |
| [X12-W](X12-W.jpg) | 1440 | explore | done | 10 | 2 | 0 | 2 | budget |
| [X12-K](X12-K.jpg) | 1024 | explore | done | 10 | 0 | 0 | 2 | budget |
| [X12-D](X12-D.jpg) | 390 | explore | done | 10 | 0 | 0 | 2 | budget |
