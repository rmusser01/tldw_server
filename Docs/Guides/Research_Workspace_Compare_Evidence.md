# Compare what your sources say

**Compare evidence** shows where the sources in a Research Workspace agree, conflict or cannot be compared. The result is private to you. A suggestion is never an approval of a finding.

The feature is off until the server's administrator turns it on. See [Turn it on](#turn-it-on). While it is off, Studio does not show it.

## Start a comparison

1. Select the sources in the workspace, then open **Research Workspace → Studio → Create output** and choose **Compare evidence**. In a saved table's Claim Ledger, a contested row has the same button and fills in the question for you. On a phone, select the **Studio** tab first.
2. Write the question. **Limit the question** is optional. Use it when only one group, period or measure matters.
3. Choose **Check sources**. This does not call a model. It shows how many sources can be compared, which are skipped and why, and how many model calls the comparison makes at most. Your provider may charge for them.
4. Choose **Start comparison**. You can close the screen while it runs. **Stop comparison** ends it without saving a result.

You can also compare by hand. **Open** shows a source beside the question, and works without a model.

## Read the result

- **All selected sources** stay listed: those with findings, those with **No position found**, those searched only in part and those skipped. Filters change what is shown below, never these counts.
- **Findings** quote the source and say where the quote is. **Unknown** means that the source does not say it, or that it could not be confirmed. It never counts as a match.
- **Compared pairs** get one of these labels:

| Label | Meaning |
| --- | --- |
| Direct conflict | Comparable findings point in opposite directions. |
| Different context | The findings differ in population, period, measure or another detail, so both can be true. |
| Agreement | Comparable findings point the same way. Their size may still differ. |
| Not settled | One source leaves out a detail that the other gives, both may or may not mean the same, or something could not be confirmed. |

A conflict or an agreement can carry a warning such as **Neither source states: period**. Both sources leave that detail out, so nothing shows that they differ, but nothing shows that they match either. Read both quotes before you rely on the label.

Sources often use different words for the same thing. The model then decides whether two details mean the same, and that decision can be wrong. The pair names these details after **Worded differently, but the model took it to mean the same**. Compare both findings before you rely on such a label.

In a source of more than about 24,000 characters, details are looked for only near the finding. One that is missing there shows as **not checked**, and the pair stays **Not settled**.

Whether two sources are independent of each other is unknown. Two reports can rest on the same study, so do not count sources as votes.

## Correct it

- **Change label**, **Split group**, **Merge groups** and **Dismiss group** each need a reason. The original suggestion stays visible beside your label. **Undo last change** takes back the latest one, and **Show history** lists the changes since the last run.
- **What would settle this?** holds your own note.
- **Compare again** runs a new comparison. It replaces the groups and labels. Your note stays if the question is the same.
- If a source changes or you lose access to it, its findings are hidden until you compare again. If something changed in another tab, check the latest version and decide again.
- **Delete comparison** erases the comparison, its changes and your note.

## Look for more evidence

**Preview research** drafts a question from what is still open. Nothing is sent until you choose **Start research**. Edit the text first, because all of it goes to your research provider. The comparison stays as it is. When the run is done, import what you want to keep and start a new comparison.

## Turn it on

For administrators. Set this, then restart:

```sh
RESEARCH_WORKSPACE_COMPARISONS_ENABLED=true
```

- The Research Workspace output worker runs the comparisons. The server starts it unless you set `RESEARCH_WORKSPACE_OUTPUT_JOBS_WORKER_ENABLED=false`. If you run workers separately (`TLDW_WORKERS_SIDECAR_MODE=true`), set that variable to `true` on one server. Without it, a comparison stays queued and the screen says so before the start.
- Comparisons use the provider and model set for Claims (`CLAIMS_VERIFICATION_PROVIDER` and `CLAIMS_VERIFICATION_MODEL`, or else `CLAIMS_LLM_PROVIDER`).
- **To turn it off**, unset it and restart. Saved comparisons stay in each owner's database and come back when it is on again.

**Release status.** The release rule is at least 9 of 10 true conflicts found and no conflict label on 20 other pairs. A local 30B model found 8 of 10 and gave no false conflict label, so it did not pass. Until a model passes, treat every label as a prompt to read the quotes. The [plan](../superpowers/plans/2026-12-17-disagreement-explorer.md#evaluation-and-release-record) has the details.
