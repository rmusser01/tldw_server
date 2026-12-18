# Inspect claims in a Studio data table

Open your Research Workspace, choose **Studio → Saved outputs**, and select **View** on a generated data table. Expand **Claims verification, review state & provenance** to see the **Claim Ledger**.

1. Check the number of rows checked against the total. Each row is one verification unit, even if it contains multiple numbers. A checked row may still be contradicted. The ledger shows the original verdict separately.
2. Search the checked wording or filter by result, issue or source. The coverage total stays fixed. Two occurrences of the same wording keep their own row numbers.
3. Select **Row** to reset the table filter and sort and focus that original row. If the Markdown is ambiguous or the text has changed, the ledger withholds the link. An unchecked row may still have a link to its displayed content.
4. Select a source to request the current workspace preview. When the excerpt matches, the drawer shows the passage and context. Close the drawer to return to the source button. A missing passage or denied preview does not establish that the claim is false.

The ledger is read-only. The existing artifact review controls apply to the entire output. They do not approve individual claims. Review dates describe a saved check and do not guarantee current sources. Generation failures can show diagnostic rows. Review the source selection and retry generation. Failed checks do not create a completed table.

## Availability

The ledger is for the owner's standard Studio table path. Literature templates, the separate Data Tables product and shared recipient pages have different evidence contracts. Saved native report details can be reopened. Older outputs or restored versions may lack details. Sync history does not carry private verification reports.

The Studio host can pass `claimLedgerEnabled={false}` to `StudioPane` to use the previous detail layout and disable the diagnostic ledger. This changes no stored data or verifier settings.

## Maintainer verification

See TASK-16535 and the Phase 1 plan in TASK-16534 at commit `af3b9e67d06`. The UI consumes `claim_verification.report.claims` and joins `claim_id` to `unitResults[].claim_ids`. It also reads flat legacy reports. The workspace source preview is the only source-content request the ledger makes. There is no global Media fallback.

ADR check — ADR required: no. [ADR-145](../ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md), [ADR-165](../ADR/165-studio-artifact-history.md) and [ADR-166](../ADR/166-studio-text-history.md) govern the existing shell, verification integrity and portable history. This view adds no review authority, server API or storage contract.
