import { deleteWatchlistSource, testWatchlistSourceDraft } from "@/services/watchlists"
import type {
  JobPreviewResult,
  WatchlistSource,
  WatchlistSourceCreate,
  WatchlistSourceUpdate
} from "@/types/watchlists"
import {
  getPipelineWizardSourceSignature,
  parseSourceUrls,
  type PipelineWizardDraft,
  type PipelineWizardSourceBinding
} from "./pipeline-wizard-state"

export { parseSourceUrls }

export interface PipelineWizardSourceTest {
  name: string
  url: string
  result?: JobPreviewResult
  error?: string
}

type TestableSource = Pick<WatchlistSource, "id" | "name" | "url" | "source_type">

const siteName = (url: string): string => new URL(url).hostname.replace(/^www\./, "")

/** The sources a "new" draft describes; empty when it reuses existing ones. */
export const toPipelineWizardSourcePayloads = (
  draft: PipelineWizardDraft,
  watchlistId?: number | null
): WatchlistSourceCreate[] => {
  if (draft.sourceMode !== "new") return []
  const { urls } = parseSourceUrls(draft.sourceUrl)
  const givenName = draft.sourceName.trim()
  const used = new Map<string, number>()
  return urls.map((url) => {
    const base = urls.length === 1 && givenName ? givenName : siteName(url)
    const count = (used.get(base) ?? 0) + 1
    used.set(base, count)
    return {
      name: count === 1 ? base : `${base} ${count}`,
      url,
      source_type: draft.sourceType || "rss",
      active: true,
      ...(watchlistId != null && watchlistId > 0 ? { watchlist_id: watchlistId } : {})
    }
  })
}

export const testPipelineWizardSources = async (
  draft: PipelineWizardDraft,
  sources: TestableSource[]
): Promise<{ status: "ready"; sourceTests: PipelineWizardSourceTest[] }> => {
  const targets = draft.sourceMode === "new"
    ? toPipelineWizardSourcePayloads(draft)
    : sources.filter((source) => draft.sourceIds.includes(source.id))
  const sourceTests = await Promise.all(targets.map(async ({ name, url, source_type }) => {
    try {
      return { name, url, result: await testWatchlistSourceDraft({ url, source_type }, { limit: 6 }) }
    } catch (error) {
      return { name, url, error: error instanceof Error ? error.message : String(error) }
    }
  }))
  return { status: "ready", sourceTests }
}

export type RecordCreatedSource = (index: number, id: number) => void

interface SyncPipelineWizardSourcesInput {
  draft: PipelineWizardDraft
  watchlistId: number | null | undefined
  sessionKey: PipelineWizardSourceBinding["sessionKey"]
  binding: PipelineWizardSourceBinding | null
  create: (payloads: WatchlistSourceCreate[], recordCreated: RecordCreatedSource) => Promise<number[]>
  update: (sourceId: number, payload: WatchlistSourceUpdate) => Promise<unknown>
  savePartial?: (binding: PipelineWizardSourceBinding) => void
}

/** Make the saved sources match the draft, touching only sources this wizard session created. */
export const syncPipelineWizardSources = async ({
  draft,
  watchlistId,
  sessionKey,
  binding,
  create,
  update,
  savePartial
}: SyncPipelineWizardSourcesInput): Promise<PipelineWizardSourceBinding> => {
  const signature = getPipelineWizardSourceSignature(draft)
  if (draft.sourceMode !== "new") {
    return { mode: "existing", signature, ids: draft.sourceIds, createdByWizard: false, sessionKey }
  }

  const payloads = toPipelineWizardSourcePayloads(draft, watchlistId)
  if (payloads.length === 0) throw new Error("Source details are incomplete.")
  const owned = binding?.mode === "new" && binding.createdByWizard && binding.sessionKey === sessionKey
    ? binding
    : null
  if (owned?.signature === signature && !owned.partialIdsByUrl) return owned

  const idsByPosition = payloads.map(({ url }, index) =>
    owned?.partialIdsByUrl ? owned.partialIdsByUrl.get(url) : owned?.ids[index]
  )
  const bindingContext = { mode: "new" as const, signature, createdByWizard: true, sessionKey }
  const missing: number[] = []
  for (const [index, payload] of payloads.entries()) {
    const id = idsByPosition[index]
    if (id === undefined) {
      missing.push(index)
      continue
    }
    const { watchlist_id: _watchlistId, ...changes } = payload
    await update(id, changes)
  }

  if (missing.length > 0) {
    const recordCreated: RecordCreatedSource = (index, id) => {
      idsByPosition[missing[index]] = id
    }
    try {
      const added = await create(missing.map((index) => payloads[index]), recordCreated)
      added.forEach((id, index) => recordCreated(index, id))
    } catch (error) {
      const partialIdsByUrl = new Map(owned?.partialIdsByUrl)
      idsByPosition.forEach((id, index) => {
        if (id !== undefined) partialIdsByUrl.set(payloads[index].url, id)
      })
      if (partialIdsByUrl.size > 0) {
        const ids = [...new Set([...(owned?.ids ?? []), ...partialIdsByUrl.values()])]
        savePartial?.({ ...bindingContext, ids, partialIdsByUrl })
      }
      throw error
    }
  }

  const ids = idsByPosition.filter((id): id is number => id !== undefined)
  const retained = new Set(ids)
  for (const id of owned?.ids ?? []) {
    if (!retained.has(id)) await deleteWatchlistSource(id)
  }
  return { ...bindingContext, ids }
}
