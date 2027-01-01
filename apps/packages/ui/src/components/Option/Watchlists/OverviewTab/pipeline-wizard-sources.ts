import { deleteWatchlistSource, detachWatchlistSource, testWatchlistSourceDraft } from "@/services/watchlists"
import type {
  JobPreviewResult,
  WatchlistSource,
  WatchlistSourceCreate,
  WatchlistSourceUpdate,
  WatchlistSourceWriteResult
} from "@/types/watchlists"
import {
  getPipelineWizardSourceSignature,
  parseSourceUrls,
  type PipelineWizardDraft,
  type PipelineWizardSourceBinding,
  type PipelineWizardSourceLink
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

export type RecordCreatedSource = (index: number, id: number, link?: PipelineWizardSourceLink) => void

export const getWizardSourceLink = (source: WatchlistSourceWriteResult): PipelineWizardSourceLink => {
  if (source.was_created) return "created"
  return source.was_attached ? "attached" : "existing"
}

interface SyncPipelineWizardSourcesInput {
  draft: PipelineWizardDraft
  watchlistId: number | null | undefined
  sessionKey: PipelineWizardSourceBinding["sessionKey"]
  binding: PipelineWizardSourceBinding | null
  create: (payloads: WatchlistSourceCreate[], recordCreated: RecordCreatedSource) => Promise<number[]>
  update: (sourceId: number, payload: WatchlistSourceUpdate) => Promise<unknown>
  savePartial?: (binding: PipelineWizardSourceBinding) => void
}

/** Reconcile the source records and memberships created by this wizard session. */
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
  const previousBinding = binding?.sessionKey === sessionKey ? binding : null
  const owned = previousBinding?.mode === "new" && previousBinding.createdByWizard ? previousBinding : null
  const sourceIdsByKey = new Map(previousBinding?.sourceIdsByKey)
  const sourceLinks = new Map(previousBinding?.sourceLinks)
  const forgetKeys = (id: number) => {
    for (const [key, boundId] of sourceIdsByKey) {
      if (boundId === id) sourceIdsByKey.delete(key)
    }
  }

  if (draft.sourceMode !== "new") {
    const selected = new Set(draft.sourceIds)
    try {
      for (const [id, link] of sourceLinks) {
        if (link === "attached" && selected.has(id)) continue
        if (link === "attached" && watchlistId != null) await detachWatchlistSource(watchlistId, id)
        sourceLinks.delete(id)
        forgetKeys(id)
      }
    } catch (error) {
      if (previousBinding) savePartial?.({ ...previousBinding, sourceLinks, sourceIdsByKey, incomplete: true })
      throw error
    }
    return {
      mode: "existing", signature, ids: draft.sourceIds, createdByWizard: false, sessionKey, sourceLinks, sourceIdsByKey
    }
  }

  const payloads = toPipelineWizardSourcePayloads(draft, watchlistId)
  if (payloads.length === 0) throw new Error("Source details are incomplete.")
  if (owned?.signature === signature && !owned.incomplete) return owned

  const keys = payloads.map(({ source_type, url }) => JSON.stringify([source_type, url]))
  const idsByPosition = keys.map((key) => sourceIdsByKey.get(key))
  const reserved = new Set(idsByPosition)
  const bindingContext = { mode: "new" as const, signature, createdByWizard: true, sessionKey }
  const missing: number[] = []

  try {
    for (const [index, payload] of payloads.entries()) {
      let id = idsByPosition[index]
      const previous = owned?.ids[index]
      if (id === undefined && !owned?.incomplete && previous !== undefined &&
          sourceLinks.get(previous) === "created" && !reserved.has(previous)) {
        id = previous
        reserved.add(id)
      }
      if (id === undefined) {
        missing.push(index)
        continue
      }
      if (sourceLinks.get(id) === "created") {
        const { watchlist_id: _watchlistId, ...changes } = payload
        await update(id, changes)
        if (sourceIdsByKey.get(keys[index]) !== id) forgetKeys(id)
      }
      idsByPosition[index] = id
      sourceIdsByKey.set(keys[index], id)
    }

    if (missing.length > 0) {
      const recordCreated: RecordCreatedSource = (index, id, link = "created") => {
        const position = missing[index]
        idsByPosition[position] = id
        sourceIdsByKey.set(keys[position], id)
        const previous = sourceLinks.get(id)
        if (previous === undefined || previous === "existing") sourceLinks.set(id, link)
      }
      const added = await create(missing.map((index) => payloads[index]), recordCreated)
      added.forEach((id, index) => {
        if (idsByPosition[missing[index]] === undefined) recordCreated(index, id)
      })
    }

    const ids = idsByPosition.filter((id): id is number => id !== undefined)
    const retained = new Set(ids)
    for (const [id, link] of sourceLinks) {
      if (retained.has(id)) continue
      if (link === "created") await deleteWatchlistSource(id)
      if (link === "attached" && watchlistId != null) await detachWatchlistSource(watchlistId, id)
      sourceLinks.delete(id)
      forgetKeys(id)
    }
    const currentSourceIds = new Map<string, number>()
    idsByPosition.forEach((id, index) => {
      if (id !== undefined) currentSourceIds.set(keys[index], id)
    })
    return {
      ...bindingContext,
      ids,
      sourceIdsByKey: currentSourceIds,
      sourceLinks
    }
  } catch (error) {
    if (previousBinding || sourceLinks.size > 0) {
      savePartial?.({ ...bindingContext, ids: [...sourceLinks.keys()], sourceIdsByKey, sourceLinks, incomplete: true })
    }
    throw error
  }
}
