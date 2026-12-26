---
id: TASK-17915
title: 'Remediate retro Important findings for Go tldw-agent, macOS VZ Swift Helper,
  and Watchlists Frontend (#5095 #5094 #5093 #5092 #5091 #5116)'
status: Done
labels:
- retro-review
- bug
- go
- swift
- frontend
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Domain-batched remediation of live Important findings from retroactive /requesting-code-review across PRs #5095, #5094, #5093, #5092, #5091, and #5116. ADR required: no — targeted concurrency/result-box hardening in Swift VSockSession, Go ACP transport/cancel/shutdown/terminal/grep/vsock lifecycle fixes, and React Watchlists recovery/drawer/banner reconciliation within existing module architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR #5095: VSockSession stores per-waiter Result boxes so concurrent attach(channel:) never loses published readiness results; VSockReadinessTests covers timeout-vs-publication and concurrent attach
- [x] #2 PR #5094: Go ACP Conn.Run/callWithStop leave healthy transports open on local pre-write rejections, prevent session/cancel racing ahead of prompt registration, guard nil r.upstream, wait for bootstrapWg in shutdown, and interrupt stalled writeMu in handleSessionClose
- [x] #3 PR #5093: GrepMatch.Preview caps end relative to start preserving UTF-8; FSTools.Read stops immediately after end_line without scanning line end_line+1
- [x] #4 PR #5092: VSockClient.Run uses unified ctxExitErr across all exit paths and vz-failure-drill readiness profile overrides defaultHandshakeTimeout
- [x] #5 PR #5091: ACP TerminalManager sets cmd.WaitDelay=time.Second and guards cmd.ProcessState != nil
- [x] #6 PR #5116: OverviewTab clears uncertain on confirmed stage status, isolates pre-check GET errors, reconciles/dismisses operation banner; AlertsTab cleans up onDirtyChange(false) and gates AlertRuleDrawer on activeTab
- [x] #7 Go tests, Swift tests, Frontend lint/tsc/Vitest, and pre-push code review pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all live retro Important findings across PRs #5095, #5094, #5093, #5092, #5091, and #5116 with Go/Swift/Python/Watchlists frontend verification passing.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
