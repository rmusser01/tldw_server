import { z } from "zod"
import { bgRequest } from "@/services/background-proxy"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import { withWorkspaceFileAccess } from "@/services/workspace-artifact-audio"
import { isSavedStudioArtifact, hasWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact } from "@/types/workspace"

/** Fixed words from the server for a table that a recheck cannot take. */
export const CANNOT_CHECK = [
  "no_sources",
  "too_many_sources",
  "duplicate_document",
  "source_unavailable",
  "empty_source",
  "sources_too_large",
  "too_many_rows",
  "row_too_long"
] as const
export type CannotCheck = (typeof CANNOT_CHECK)[number]

const id = z.string().regex(/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/)
const count = z.int().nonnegative()
const head = z.object({
  artifact_version_id: z.string().min(1),
  ledger_id: id,
  run_id: id.nullable(),
  revision: count
})
const action = z.enum(["approve", "flag", "reject", "reopen"])
const event = z.object({
  event_id: id,
  review_version: count,
  action,
  decided_at: z.string(),
  reason: z.string().nullish()
})
const occurrence = z
  .object({
    occurrence_id: id,
    unit_key: z.string(),
    unit_ordinal: z.int().positive(),
    machine_status: z.enum([
      "verified",
      "refuted",
      "unverified",
      "contested",
      "numerical_error",
      "misleading",
      "citation_not_found",
      "misquoted",
      "hallucination"
    ]),
    checked_at: z.string(),
    review_version: count,
    action: z.enum(["pending", "approve", "flag", "reject"]),
    origin_run_id: id.nullish(),
    origin_occurrence_id: id.nullish(),
    reason: z.string().nullish(),
    issues: z.array(z.string()),
    evidence: z
      .array(
        z
          .object({
            source_id: z.string().min(1),
            snippet: z.string().refine((text) => !!text.trim()),
            start: count,
            end: count
          })
          .refine((p) => p.end - p.start === Array.from(p.snippet).length)
      )
      .max(16)
  })
  .refine(
    (row) =>
      !!row.origin_run_id === !!row.origin_occurrence_id &&
      (row.action === "pending" || row.review_version > 0 || !!row.origin_run_id)
  )

const empty = z.array(z.never()).max(0)
const snapshot = z.discriminatedUnion("state", [
  z.object({ state: z.literal("uninitialized"), artifact_version_id: z.string(), occurrences: empty }),
  head.extend({ state: z.literal("pending"), run_id: z.null(), occurrences: empty }),
  head.extend({
    state: z.literal("stale"),
    run_id: id,
    occurrences: empty,
    // A newer server may know more reasons. An unknown one must not take the ledger away.
    reason: z.enum(CANNOT_CHECK).nullish().catch(null)
  }),
  head.extend({
    state: z.literal("current"),
    run_id: id,
    expected_units: count,
    checked_units: count,
    occurrences: z.array(occurrence).min(1).max(120)
  })
])
const status = z.object({
  operation_id: id,
  state: z.string(),
  run_id: id.nullable(),
  job_uuid: id.nullable()
})
export type WorksheetFormat = "json" | "csv" | "md"
export type LedgerSnapshot = z.infer<typeof snapshot>
export type LedgerRow = z.infer<typeof occurrence>
export type ReviewAction = z.infer<typeof action>
export type ReviewEvent = z.infer<typeof event>
type Head = z.infer<typeof head>

export function reviewableTable(artifact: GeneratedArtifact, workspaceId: string, scopeKey?: string) {
  return (
    !!scopeKey &&
    !!artifact.artifactVersionId &&
    artifact.type === "data_table" &&
    !artifact.templateId &&
    !artifact.versionMetadata?.studioFile &&
    artifact.redaction?.supportSafe !== false &&
    isSavedStudioArtifact(artifact) &&
    hasWorkspaceArtifactOrigin(artifact, scopeKey, workspaceId)
  )
}

/** Scope every request independently, including retries and status polls after a long job. */
export function claimLedgerClient(
  artifact: GeneratedArtifact,
  workspaceId: string,
  scopeKey: string,
  units: readonly { id: string }[]
) {
  const version = artifact.artifactVersionId!
  const encoded = encodeURIComponent(version)
  const path =
    `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/artifacts/${encodeURIComponent(artifact.workspaceArtifactId!)}/ledger` as const
  const isCurrent = () =>
    reviewableTable(artifact, workspaceId, scopeKey) && artifact.artifactVersionId === version
  function request(suffix: string, signal: AbortSignal, body?: object, responseType?: "text") {
    return withWorkspaceFileAccess(
      artifact,
      { workspaceId, signal, isCurrent },
      30_000,
      async ({ scope, signal, timeoutMs, assertCurrent }) => {
        const user = scope.requestScope.userId
        if (
          scope.scopeKey !== scopeKey ||
          (user != null && artifact.ownerId && String(user) !== artifact.ownerId)
        )
          throw new Error("Workspace account changed.")
        const result = await bgRequest<unknown>({
          path: `${path}${suffix}`,
          method: body ? "POST" : "GET",
          body,
          responseType,
          abortSignal: signal,
          ...requestScopeFields(scope.requestScope),
          timeoutMs: timeoutMs()
        })
        assertCurrent()
        return result
      }
    )
  }

  const command = (base: Head, operation: string) => ({
    artifact_version_id: version,
    ledger_id: base.ledger_id,
    run_id: base.run_id,
    expected_ledger_revision: base.revision,
    operation_id: operation
  })
  const readStatus = (data: unknown, operation: string) => {
    const result = status.parse(data)
    if (result.operation_id !== operation || (result.state === "installed" && !result.run_id))
      throw new Error("Unexpected recheck result.")
    return result
  }
  return {
    async read(signal: AbortSignal) {
      const view = snapshot.parse(await request("?artifact_version_id=" + encoded, signal))
      if (view.artifact_version_id !== version) throw new Error("Different saved version.")
      if (view.state === "current") {
        const rows = view.occurrences
        if (
          rows.length !== units.length ||
          view.expected_units !== units.length ||
          view.checked_units !== rows.filter((row) => !row.issues.length).length ||
          new Set(rows.map((row) => row.occurrence_id)).size !== rows.length ||
          rows.some((row, i) => row.unit_key !== units[i].id || row.unit_ordinal !== i + 1)
        )
          throw new Error("Invalid occurrence mapping.")
      }
      return view
    },
    async worksheet(
      base: Extract<LedgerSnapshot, { state: "current" }>,
      format: WorksheetFormat,
      signal: AbortSignal
    ) {
      const params = new URLSearchParams({
        format,
        artifact_version_id: version,
        ledger_id: base.ledger_id,
        run_id: base.run_id,
        expected_ledger_revision: String(base.revision)
      })
      const text = await request("/worksheet?" + params, signal, undefined, "text")
      if (typeof text !== "string" || !text.length) throw new Error("Worksheet unavailable.")
      const mime = { json: "application/json", csv: "text/csv", md: "text/markdown" }
      return new Blob([text], { type: mime[format] + ";charset=utf-8" })
    },
    async enroll(signal: AbortSignal) {
      const result = head.parse(await request("", signal, { artifact_version_id: version }))
      if (result.artifact_version_id !== version || result.run_id) throw new Error("Refresh the ledger.")
      return result
    },
    async decide(
      base: Head,
      row: LedgerRow,
      choice: ReviewAction,
      reason: string,
      operation: string,
      signal: AbortSignal
    ) {
      const receipt = head.extend({ event_id: id }).parse(
        await request("/" + row.occurrence_id + "/decisions", signal, {
          ...command(base, operation),
          expected_review_version: row.review_version,
          action: choice,
          ...(reason.trim() ? { reason: reason.trim() } : {})
        })
      )
      if (receipt.artifact_version_id !== version || receipt.ledger_id !== base.ledger_id)
        throw new Error("Different ledger.")
    },
    async recheck(base: Head, target: string | null, operation: string, signal: AbortSignal) {
      return readStatus(
        await request("/rechecks", signal, {
          ...command(base, operation),
          ...(target ? { scope: "targeted", occurrence_ids: [target] } : { scope: "full" })
        }),
        operation
      )
    },
    async poll(ledger: string, operation: string, signal: AbortSignal) {
      return readStatus(await request("/rechecks/" + operation + "?ledger_id=" + ledger, signal), operation)
    },
    async history(ledger: string, run: string, occurrence: string, after: number, signal: AbortSignal) {
      const response = await request(
        `/${occurrence}/history?ledger_id=${ledger}&run_id=${run}&artifact_version_id=${encoded}&after=${after}`,
        signal
      )
      return z.object({ events: z.array(event).max(100) }).parse(response).events
    }
  }
}
