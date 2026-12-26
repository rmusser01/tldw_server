import { z } from "zod"
import { bgRequest } from "@/services/background-proxy"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import { withWorkspaceFileAccess } from "@/services/workspace-artifact-audio"
import { useWorkspaceStore } from "@/store/workspace"

export const DIMENSIONS = [
  "population",
  "setting",
  "period",
  "comparator",
  "measure",
  "unit",
  "denominator",
  "definition",
  "method"
] as const
export const LABELS = ["direct_conflict", "context_difference", "unresolved", "agreement"] as const
export const MAX_SOURCES = 100

const id = z.string().regex(/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/)
const count = z.int().nonnegative()
const sourceId = z.string().min(1)
const dimension = z.enum(DIMENSIONS)
const label = z.enum(LABELS)
const coverage = z.object({
  source_id: sourceId,
  state: z.enum(["usable", "duplicate", "empty", "unavailable", "unsupported", "over_budget"])
})
const quote = z
  .object({
    source_id: sourceId,
    snippet: z.string().refine((text) => !!text.trim()),
    start: count,
    end: count
  })
  .refine((q) => q.end - q.start === Array.from(q.snippet).length)
const scopeOf = <T extends z.ZodType>(value: T) =>
  z.object(Object.fromEntries(DIMENSIONS.map((name) => [name, value])) as Record<Dimension, T>)
const position = z
  .object({
    id,
    source_id: sourceId,
    assertion: z.string().min(1),
    direction: z.enum(["increase", "decrease", "no_change", "yes", "no", "unknown"]),
    magnitude: z.string().nullable(),
    limitations: z.string().nullable(),
    status: z.string(),
    passages: z.array(quote),
    scope: scopeOf(
      z.object({
        value: z.string().nullable(),
        unknown_because: z.enum(["not_stated", "not_confirmed", "not_checked"]).nullable(),
        passages: z.array(quote)
      })
    )
  })
  .refine((p) =>
    [...p.passages, ...DIMENSIONS.flatMap((name) => p.scope[name].passages)].every(
      (q) => q.source_id === p.source_id
    )
  )
// Without strict mode a tuple is inferred as [string?, string?, ...unknown[]].
const pair = z.tuple([id, id]) as unknown as z.ZodType<[string, string]>
const outline = z.object({
  comparison_id: id,
  revision: count,
  question: z.string().min(1),
  scope: scopeOf(z.string().nullable()),
  source_ids: z.array(sourceId).min(1).max(MAX_SOURCES)
})
const result = outline
  .extend({
    state: z.enum(["current", "outdated"]),
    run_id: id,
    coverage: z.array(coverage),
    searches: z.array(
      z.object({ source_id: sourceId, state: z.enum(["found", "no_position", "incomplete"]), omitted: count })
    ),
    positions: z.array(position).max(120),
    relations: z
      .array(
        z.object({
          position_ids: pair,
          label,
          machine_label: label,
          explanation: z.string(),
          tags: z.array(dimension),
          unknown: z.array(dimension),
          settled: z.array(dimension)
        })
      )
      .max(500),
    skipped_pairs: count,
    groups: z.array(z.object({ id, position_ids: z.array(id).min(1), dismissed: z.boolean() })),
    note: z.object({ text: z.string(), actor: z.string() }).nullable(),
    undo_event_id: id.nullable()
  })
  .refine((view) => {
    const same = (left: string[], right: string[]) =>
      left.length === right.length && new Set(left).size === left.length && right.every((x) => left.includes(x))
    const usable = view.coverage.filter((c) => c.state === "usable").map((c) => c.source_id)
    const positions = view.positions.map((p) => p.id)
    return (
      same(view.source_ids, view.coverage.map((c) => c.source_id)) &&
      same(usable, view.searches.map((s) => s.source_id)) &&
      view.positions.every((p) => usable.includes(p.source_id)) &&
      same(positions, view.groups.flatMap((g) => g.position_ids)) &&
      view.relations.every((r) => r.position_ids.every((p) => positions.includes(p)))
    )
  })
const snapshot = z.union([result, outline.extend({ state: z.enum(["stale", "pending", "ended", "closed"]) })])
const run = z.object({ comparison_id: id, operation_id: id, job_uuid: id.nullable(), state: z.string() })
const preflight = z.object({
  coverage: z.array(coverage.extend({ truncated: z.boolean() })),
  can_run: z.boolean(),
  model_calls: z.object({ reading: count, checking_at_most: count }),
  selection_fingerprint: z.string().regex(/^[0-9a-f]{64}$/)
})
const summary = z.object({
  comparison_id: id,
  revision: count,
  state: z.enum(["ready", "pending", "ended", "closed"]),
  question: z.string(),
  source_count: count,
  pending_operation_id: id.nullable()
})
const event = z.object({
  event_id: id,
  revision: count,
  kind: z.string(),
  target_event_id: id.nullable(),
  created_at: z.string(),
  reason: z.string().nullish()
})

export type Dimension = (typeof DIMENSIONS)[number]
export type Label = (typeof LABELS)[number]
export type ComparisonSnapshot = z.infer<typeof snapshot>
export type ComparisonResult = z.infer<typeof result>
export type ComparisonPosition = z.infer<typeof position>
export type ComparisonSummary = z.infer<typeof summary>
export type ComparisonEvent = z.infer<typeof event>
export type ComparisonPreflight = z.infer<typeof preflight>
export type ComparisonRun = z.infer<typeof run>
export type Target = { comparison_id: string; expected_revision: number }
export type Draft = {
  question: string
  scope: Partial<Record<Dimension, string>>
  sourceIds: string[]
  target: Target | null
}
export type Edit =
  | { kind: "split"; group_id: string; parts: string[][]; reason: string }
  | { kind: "merge"; group_ids: string[]; reason: string }
  | { kind: "relabel"; position_ids: [string, string]; label: Label; reason: string }
  | { kind: "dismiss"; group_id: string; reason: string }
  | { kind: "undo"; event_id: string; reason: string }
  | { kind: "settlement_note"; text: string }
export type Launch = { id: string; query: string; createdAt: string }

export const isResult = (view?: ComparisonSnapshot): view is ComparisonResult => !!view && "positions" in view

const changed = () => Object.assign(new Error("The selected sources changed."), { status: 409 })

/** Scope every request to the account and workspace that were open when the owner acted. */
export function comparisonClient(workspaceId: string, scopeKey: string) {
  const workspace = `/api/v1/workspaces/${encodeURIComponent(workspaceId)}` as const
  const isCurrent = () => useWorkspaceStore.getState().serverWorkspace?.scopeKey === scopeKey

  function request(path: string, signal: AbortSignal, method: "GET" | "POST" | "DELETE" = "GET", body?: object) {
    return withWorkspaceFileAccess(
      null,
      { workspaceId, signal, isCurrent },
      30_000,
      async ({ scope, signal, timeoutMs, assertCurrent }) => {
        if (scope.scopeKey !== scopeKey) throw new Error("Workspace account changed.")
        const reply = await bgRequest<unknown>({
          path: `${workspace}${path}` as `/${string}`,
          method,
          body,
          abortSignal: signal,
          ...requestScopeFields(scope.requestScope),
          timeoutMs: timeoutMs()
        })
        assertCurrent()
        return reply
      }
    )
  }
  const readRun = (reply: unknown, operation: string) => {
    const seen = run.parse(reply)
    if (seen.operation_id !== operation) throw new Error("Different comparison run.")
    return seen
  }

  return {
    async list(offset: number, signal: AbortSignal) {
      return z
        .object({ comparisons: z.array(summary), has_more: z.boolean() })
        .parse(await request("/comparisons?offset=" + offset, signal))
    },
    async open(comparison: string, signal: AbortSignal) {
      const view = snapshot.parse(await request("/comparisons/" + comparison, signal))
      if (view.comparison_id !== comparison) throw new Error("Different comparison.")
      return view
    },
    async preflight(sourceIds: string[], signal: AbortSignal) {
      const seen = preflight.parse(
        await request("/comparisons/preflight", signal, "POST", { source_ids: sourceIds })
      )
      if (seen.coverage.map((c) => c.source_id).join("\n") !== sourceIds.join("\n"))
        throw new Error("Different sources.")
      return seen
    },
    async submit(draft: Draft, fingerprint: string, operation: string, signal: AbortSignal) {
      const stated = Object.entries(draft.scope).map(([name, value]) => [name, value.trim()])
      return readRun(
        await request("/comparisons", signal, "POST", {
          question: draft.question.trim(),
          scope: Object.fromEntries(stated.filter(([, value]) => value)),
          source_ids: draft.sourceIds,
          selection_fingerprint: fingerprint,
          operation_id: operation,
          ...(draft.target ? { target: draft.target } : {})
        }),
        operation
      )
    },
    async status(operation: string, signal: AbortSignal) {
      return readRun(await request("/comparisons/operations/" + operation, signal), operation)
    },
    async cancel(operation: string, signal: AbortSignal) {
      return readRun(await request("/comparisons/operations/" + operation, signal, "DELETE"), operation)
    },
    async edit(base: ComparisonResult, edit: Edit, operation: string, signal: AbortSignal) {
      const receipt = z.object({ event_id: id, revision: count, run_id: id }).parse(
        await request(`/comparisons/${base.comparison_id}/edits`, signal, "POST", {
          expected_revision: base.revision,
          edit: { ...edit, operation_id: operation }
        })
      )
      if (receipt.run_id !== base.run_id) throw new Error("Different comparison run.")
    },
    async history(comparison: string, after: number, signal: AbortSignal) {
      return z
        .object({ events: z.array(event), has_more: z.boolean() })
        .parse(await request(`/comparisons/${comparison}/history?after=${after}`, signal))
    },
    async remove(base: Target, operation: string, signal: AbortSignal) {
      const query = `expected_revision=${base.expected_revision}&operation_id=${operation}`
      await request(`/comparisons/${base.comparison_id}?${query}`, signal, "DELETE")
    },
    /** Read the associations again right before the launch. Only references go along, never quotes or notes. */
    async research(sourceIds: string[], launch: Launch, signal: AbortSignal) {
      // Readiness goes out as a normal request, as on the workspace page. The associations and the launch are scoped.
      const [links, status] = await Promise.all([
        request("/sources", signal),
        bgRequest<unknown>({ path: `${workspace}/sources/status`, method: "GET", abortSignal: signal })
      ])
      const rows = z
        .array(
          z.object({
            id: sourceId,
            media_id: z.int(),
            source_type: z.string().min(1),
            version: count,
            selected: z.boolean()
          })
        )
        .parse(links)
      const ready = z
        .object({
          sources: z.array(
            z.object({ id: sourceId, readiness: z.object({ fts_ready: z.boolean(), vector_ready: z.boolean() }) })
          )
        })
        .parse(status).sources
      const source_snapshot = sourceIds.map((key) => {
        const link = rows.find((row) => row.id === key)
        const { fts_ready, vector_ready } = ready.find((row) => row.id === key)?.readiness ?? {}
        if (!link?.selected) throw changed()
        return {
          source_id: key,
          catalog_item_id: String(link.media_id),
          source_type: link.source_type,
          association_version: link.version,
          ready_modes: [
            ...(fts_ready ? ["fts"] : []),
            ...(vector_ready ? ["semantic"] : []),
            ...(fts_ready && vector_ready ? ["hybrid"] : [])
          ]
        }
      })
      if (!source_snapshot.some((source) => source.ready_modes.length)) throw changed()
      return z.object({ id: z.string().min(1) }).parse(
        await request("/research-runs", signal, "POST", {
          launch_id: launch.id,
          query: launch.query.trim(),
          created_at: launch.createdAt,
          source_snapshot
        })
      ).id
    }
  }
}
