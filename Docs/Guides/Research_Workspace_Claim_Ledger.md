# Inspect and review claims in a Studio data table

Open **Research Workspace → Studio → Saved outputs**, choose **View** on a data table, and expand **Claims verification, review state & provenance**. On a phone, select the **Studio** tab first.

## Read the Claim Ledger

- Compare the number of rows checked with the total. One row is one assertion, even if it contains several numbers. A checked row may still be contradicted. The original verdict describes generation. A later check and your review are shown separately.
- Search the wording or filter by result, issue or source. Filtering keeps the original row numbers and coverage totals. Choose **Row** to clear the table filter and sort and focus the original row. Ambiguous matches have no link.
- In the original report, choose a source to request a workspace preview. The drawer shows the checked passage when the current preview matches. A missing passage does not establish that the claim is false.

## Review a saved table

The native owner of a saved Studio table with Media read access can use **Owner review**. Opening the table reads the ledger without creating a job. An older report, a restored version or a new save needs a fresh check. Select the sources you want to check against before opening the output.

1. Choose **Recheck table**, then **Start recheck**. This may use a paid provider. The server checks the saved rows against all selected sources. Wait for installation before reviewing the results.
2. Compare the latest machine result with the passages under each row. **Approve** requires a supported row and a current, uniquely located passage. **Reject** and **Flag** are also available for unsupported rows. Flagging requires a reason. Reasons are private to the owner.
3. Use **Review history** to see recorded actions. Choose **Reopen** before replacing a decision. Row reviews leave the whole-output review state unchanged and grant no publication rights.
4. To check one row again, choose **Recheck row** and confirm. A successful check resets that row. Unchanged rows on the same saved version can keep earlier decisions with an **Earlier history** link. A full recheck resets every current decision.

5. A contested row can also offer **Compare evidence**. It opens a private comparison of what your sources say about that row. See [Compare what your sources say](Research_Workspace_Compare_Evidence.md).

**When something changes.** Choose **Refresh ledger** to check freshness. Studio also checks when the window regains focus or workspace sources change. It does this in the background, so a reason you are typing stays. If evidence is stale or unavailable, Studio hides passages and decisions. Check source access and run a full recheck. If the table itself cannot be checked, for example because it has more than 120 rows or two selected sources are the same document, the ledger names the reason. If another tab changed the ledger, read the latest result before deciding again. Reopen a changed saved version or switch back to the owner account if needed.

**If a request is interrupted.** Use **Retry request** in the open ledger to reuse the same operation. After admission, Studio checks the existing job. A long check keeps running with the ledger on screen. Closing the viewer stops local polling. The worker can still finish. Reopen the saved table to see installed results. A failed, cancelled or superseded recheck cannot replace the current run.

## Download a private worksheet

Under **Owner review**, choose **JSON**, **CSV** or **Markdown** beside **Private worksheet**. This downloads every row of the current saved run, including rows hidden by search or filters. A download does not start a recheck. If the controls are missing, refresh the ledger and check your source access. A saved table without a current run needs a full recheck.

- Choose **JSON** for exact identifiers and structured source ranges. **CSV** repeats the version and coverage on each row. It prefixes potentially executable cells with an apostrophe. **Markdown** groups the results by original row number.
- Each file contains the saved claim wording, verification result, effective owner decision and source references. Source ranges use character offsets, starting at zero and ending just before the end offset. Excerpts and private review reasons stay on the server.
- The sheet says **draft** until every row is checked, supported and approved without outstanding issues. **Reviewed** describes the rows only. Whole-output acceptance and publication remain separate.

The server checks access and freshness again before releasing the file. If the run changes, refresh and choose the format again. Keep downloaded copies private. Later changes to permissions cannot revoke files already on your device.

## Availability

Local tables and generation diagnostics remain read-only. Literature templates, the separate Data Tables product and shared recipient views have different evidence contracts. Studio does not save private ledger responses in the workspace cache or portable history. The server keeps the review history.

An administrator can switch the ledger off for the whole server with `RESEARCH_WORKSPACE_CLAIM_LEDGER_ENABLED=false` and a restart. Saved runs and decisions stay in each owner's database and come back when it is on again.

The Studio host can pass `claimLedgerEnabled={false}` to `StudioPane` to return to the previous detail layout. This changes no stored data or verifier settings. See [backend configuration and limits](../Design/research-workspace-claim-review.md#operating-the-phase-2b-backend) for the required Jobs worker.

## Maintainer verification

TASK-17810 covers the original report viewer. TASK-17815 connects the owner controls to the API from TASK-17814 under the Phase 2 plan in TASK-16534. TASK-17816 adds private worksheets.

The [Studio ledger](../../apps/packages/ui/src/components/Option/ResearchWorkspace/StudioPane/ClaimLedger.tsx) reads original reports from `claim_verification.report.claims` and joins `claim_id` to `unitResults[].claim_ids`. It also reads flat legacy reports. The [owner client](../../apps/packages/ui/src/services/workspace-claim-ledger.ts) independently checks the native version, coverage and occurrence mapping. It uses the server's authorized evidence and never falls back to global Media.

### Run the desktop and mobile browser checks

Start from the repository root with Node 24, Bun and Playwright Chromium available. Install dependencies inside this checkout so Next.js can resolve them under its configured Turbopack root. Use the default `dev` command and choose an unused loopback port so Playwright starts this checkout.

```sh
cd apps
bun install --frozen-lockfile
cd tldw-frontend
TLDW_WEB_URL=http://localhost:18139 \
TLDW_WEB_CMD='bun run dev -- -H 127.0.0.1 -p 18139' \
bun run e2e:research-workspace:ledger
```

This command sets `TLDW_WEB_READY_CHECK=research-workspace`. Playwright requests `/research-workspace` during server startup, giving Next.js up to six minutes to compile it before the first browser test starts. Each test retains its three-minute limit. Other suites keep the default two-minute startup check on the home page.

Each viewport (1440 × 900 and 360 × 800) runs two cases. The read-only case seeds a local table, filters both views and focuses row 12 on page two. The owner case opens `/research-workspace?workspace=ledger-e2e` through native workspace activation, confirms a full recheck, waits for installation, approves a row, checks all three downloaded files, reads history and verifies that stale evidence hides the passage, history and download controls. Playwright uses the real Next.js route and intercepted API responses. Server persistence and provider execution are outside these browser tests.

ADR check — ADR required: no new ADR. [ADR-359](../ADR/359-workspace-claim-review-authority.md) governs private review authority. [ADR-145](../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md), [ADR-165](../ADR/165-studio-artifact-history.md) and [ADR-166](../ADR/166-studio-text-history.md) govern workspace state and portable history.
