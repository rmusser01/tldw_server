// A producer verdict, coverage of the displayed output and human review are independent.
type RecordValue = Record<string, unknown>
const record = (value: unknown): RecordValue =>
  value && typeof value === "object" && !Array.isArray(value) ? value as RecordValue : {}
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : []
const text = (value: unknown) => typeof value === "string" && value.trim() ? value.trim() : null
const count = (value: unknown) =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined

export const claimLabels = {
  verified: "Supported", refuted: "Contradicted", unverified: "Insufficient evidence",
  contested: "Contested", numerical_error: "Numerical error", misleading: "Misleading",
  citation_not_found: "Citation not found", misquoted: "Misquoted", hallucination: "Unsupported",
  unchecked: "Unchecked"
}
export const issueLabels = {
  incomplete: "Incomplete", unmapped: "Mapping unavailable", mismatch: "Row text differs",
  missing: "Missing check", skipped: "Skipped", extraction_failed: "Extraction failed",
  truncated: "Truncated"
}
type ClaimIssue = keyof typeof issueLabels

export type ClaimStatus = keyof typeof claimLabels
function statusOf(value: unknown): ClaimStatus {
  const status = text(value)?.toLowerCase()
  if (status === "supported") return "verified"
  if (status === "nei") return "unverified"
  return status && Object.hasOwn(claimLabels, status) ? status as ClaimStatus : "unchecked"
}

export function verificationFailure(error: unknown): RecordValue | null {
  const detail = record(record(record(error).details).detail)
  return detail.code === "claim_verification_failed" ? record(detail.claimVerification) : null
}

// The verifier numbers physical pipe rows. The viewer drops empty rows and pads
// ragged cells. Only offer exact navigation for the intersection of their grammars.
export function tableClaimUnits(content: string) {
  const lines = content.split("\n").map(line => line.trim()).filter(line => line.startsWith("|"))
  if (lines.length < 3 || !/^\|(?:\s*:?-{3,}:?\s*\|)+\s*$/.test(lines[1]) ||
      lines.some(line => line.includes("\\|") || line.startsWith("||") || line.endsWith("||"))) return null
  const cells = lines.map(line => line.replace(/^\||\|$/g, "").split("|").map(cell => cell.trim()))
  const headers = cells[0]
  if (headers.some(h => !h) || cells.some(row => row.length !== headers.length || !row.some(Boolean))) return null
  return cells.slice(2).map((row, index) => ({
    id: "data_table:row:" + (index + 1),
    text: row.flatMap((cell, i) => cell ? [headers[i] + ": " + cell] : []).join("; ")
  }))
}

function duplicates(ids: (string | null)[]) {
  const seen = new Set<string>()
  const repeated = new Set<string>()
  for (const id of ids) {
    if (!id) continue
    if (seen.has(id)) repeated.add(id)
    seen.add(id)
  }
  return repeated
}

export function normalizeClaimReport(value: unknown, expected: readonly string[] | null) {
  const envelope = record(value)
  const report = "report" in envelope ? record(envelope.report) : envelope
  const summary = record(report.summary)
  const claims = list(report.claims).map(record)
  const units = list(envelope.unitResults ?? envelope.unit_results).map(record)
  const ids = claims.map(c => text(c.claim_id) ?? text(c.id))
  const ambiguous = duplicates(ids)
  const duplicateUnits = duplicates(units.map(u => text(u.unit_id)))
  const bindings = new Map<string, string>()
  const expectedIds = new Set(expected)
  const incomplete = new Set<string>()
  const unitIssues = new Map<string, ClaimIssue>()
  const byId = new Map(ids.map((id, index) => [id, claims[index]]))
  let malformed = false
  for (const unit of units) {
    const unitId = text(unit.unit_id)
    const refs = list(unit.claim_ids)
    const meta = record(unit.metadata)
    if (!unitId) { malformed = true; continue }
    if (expected && !expectedIds.has(unitId)) malformed = true
    if (meta.extraction_failed || unit.extraction_failed) unitIssues.set(unitId, "extraction_failed")
    else if (meta.skipped || unit.skipped) unitIssues.set(unitId, "skipped")
    else if (meta.text_truncated || meta.claims_truncated) unitIssues.set(unitId, "truncated")
    if (!refs.length || duplicateUnits.has(unitId) || unitIssues.has(unitId)) incomplete.add(unitId)
    refs.forEach((ref, index) => {
      const id = text(ref)
      const claim = byId.get(id)
      if (!id || !claim) { incomplete.add(unitId); return }
      const previous = bindings.get(id)
      if (previous) { ambiguous.add(id); incomplete.add(previous) }
      const status = statusOf(claim.status ?? claim.label)
      if (ambiguous.has(id) || status === "unchecked" ||
          (unit.statuses !== undefined && statusOf(list(unit.statuses)[index]) !== status)) {
        incomplete.add(unitId)
      }
      bindings.set(id, unitId)
    })
  }

  const rows = claims.flatMap((claim, index) => {
    const claimId = ids[index]
    const unitId = claimId && !ambiguous.has(claimId) ? bindings.get(claimId) ?? null : null
    const body = text(claim.claim_text) ?? text(claim.text) ?? text(claim.claim)
    if (!body) {
      if (unitId) incomplete.add(unitId)
      malformed = true
      return []
    }
    const evidence = list(claim.evidence).map(record).flatMap(item => {
      const docId = text(item.doc_id)
      const snippet = text(item.snippet)
      return docId || snippet ? [{ docId, snippet }] : []
    })
    return [{ claimId, unitId, text: body, status: statusOf(claim.status ?? claim.label),
      rationale: text(claim.rationale), evidence }]
  })
  const mapped = new Set(rows.map(row => row.unitId))
  const missing = expected?.filter(id => !mapped.has(id)) ?? []
  const coverageKnown = Boolean(expected?.length)
  const checked = expected?.filter(id => mapped.has(id) && !incomplete.has(id)).length ?? 0
  const capped = [envelope.metadata, report.metadata].some(meta => {
    const hit = record(meta).cap_hit
    return Array.isArray(hit) ? hit.length > 0 : Boolean(hit)
  })
  const generatedAt = text(report.generated_at)
  const complete = coverageKnown && !capped && !malformed && incomplete.size === 0 &&
    checked === expected?.length && mapped.size === checked && !mapped.has(null) &&
    (report.total_claims === undefined || report.total_claims === rows.length)

  return {
    verdict: text(envelope.verdict), coverageKnown, checked, complete, capped,
    generatedAt: generatedAt && Number.isFinite(Date.parse(generatedAt)) ? generatedAt : null,
    summary: {
      supported: count(summary.supported ?? report.verified_count ?? report.supported),
      refuted: count(summary.refuted ?? report.refuted_count ?? report.refuted),
      nei: count(summary.nei ?? report.unverified_count ?? report.nei)
    },
    unmappedUnits: missing,
    unitIssues,
    rows: rows.map(row => {
      const issues: ClaimIssue[] = []
      if (!row.unitId) issues.push("unmapped")
      else if (incomplete.has(row.unitId)) issues.push(unitIssues.get(row.unitId) ?? "incomplete")
      return { ...row, issues }
    })
  }
}
export type ClaimView = ReturnType<typeof normalizeClaimReport>
