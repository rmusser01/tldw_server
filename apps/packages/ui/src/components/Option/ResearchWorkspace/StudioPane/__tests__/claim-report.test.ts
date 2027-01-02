import { describe, expect, it } from "vitest"
import { normalizeClaimReport, tableClaimUnits, verificationFailure } from "../claim-report"

const id = "data_table:row:1"
const claim = { claim_id: id + ":c1", claim_text: "Output: 13%", status: "verified" }
const unit = { unit_id: id, claim_ids: [claim.claim_id], statuses: ["verified"] }
const input = { report: { claims: [claim] }, unitResults: [unit], verdict: "grounded" }

describe("claim report", () => {
  it("keeps omitted rows visible independently of the verdict", () => {
    const view = normalizeClaimReport(input, [id, "data_table:row:2"])
    expect(view.unmappedUnits).toEqual(["data_table:row:2"])
    expect(view.checked).toBe(1)
    expect(view.complete).toBe(false)
    expect(view.rows[0]).toMatchObject({ unitId: id, text: "Output: 13%", evidence: [] })
  })

  it.each(["verified", "refuted", "unverified", "numerical_error", "citation_not_found",
    "misleading", "misquoted", "hallucination", "contested"])("preserves %s without guessing coverage", status => {
    const view = normalizeClaimReport({ claims: [{ text: "Text", status }] }, null)
    expect(view.rows[0].status).toBe(status)
    expect(view.coverageKnown).toBe(false)
  })

  it.each([
    { ...input, metadata: { cap_hit: ["units"] } },
    { ...input, unitResults: [{ ...unit, metadata: { text_truncated: true } }] },
    { ...input, unitResults: [{ ...unit, metadata: { claims_truncated: true } }] },
    { ...input, unitResults: [unit, unit] },
    { ...input, unitResults: [{ ...unit, skipped: true }] },
    { ...input, unitResults: [{ ...unit, extraction_failed: true }] },
    { ...input, report: { claims: [claim, claim] } },
    { ...input, report: { claims: [{ ...claim, status: "future" }] } },
    { ...input, report: { claims: [null, {}] } },
    { ...input, unitResults: [{ ...unit, claim_ids: [claim.claim_id, "missing"] }] },
    { ...input, report: { claims: [] } },
    { verdict: "grounded" }
  ])("never treats incomplete data as fully checked", value => {
    expect(normalizeClaimReport(value, [id]).complete).toBe(false)
  })

  it("explains skipped checks, failed extraction and truncation separately", () => {
    const report = normalizeClaimReport({
      ...input,
      unitResults: [
        { ...unit, metadata: { text_truncated: true } },
        { unit_id: "two", claim_ids: [], metadata: { skipped: true } },
        { unit_id: "three", metadata: { extraction_failed: true } }
      ]
    }, [id, "two", "three"])
    expect(report.rows[0].issues).toContain("truncated")
    expect(report.unitIssues.get("two")).toBe("skipped")
    expect(report.unitIssues.get("three")).toBe("extraction_failed")
  })

  it("joins by ID and preserves time, not report ordering", () => {
    const other = { ...claim, claim_id: "other" }
    const view = normalizeClaimReport({
      report: { claims: [other, claim], generated_at: "2026-10-10T00:00:00Z" },
      unitResults: [unit, { unit_id: "second", claim_ids: ["other"] }]
    }, [id, "second"])
    expect(view.rows.map(row => row.unitId)).toEqual(["second", id])
    expect(view.complete).toBe(true)
    expect(view.generatedAt).toBe("2026-10-10T00:00:00Z")
  })

  it("refuses ambiguous Markdown row numbering", () => {
    const header = "| Output |\n| --- |\n"
    expect(tableClaimUnits(header + "| 13% |")).toEqual([{ id, text: claim.claim_text }])
    expect(tableClaimUnits(header + "| |\n| 13% |")).toBeNull()
    expect(tableClaimUnits(header + "| a\\|b |")).toBeNull()
    expect(tableClaimUnits("unparsed")).toBeNull()
  })

  it("recognizes only the verification rejection response", () => {
    expect(verificationFailure({ details: { detail: {
      code: "claim_verification_failed", claimVerification: input
    } } })).toEqual(input)
    expect(verificationFailure({ details: { detail: { claimVerification: input } } })).toBeNull()
  })
})
