import { useEffect, useMemo, useState } from "react"

import type { CommandPaletteSearchFailure } from "@/utils/server-error-message"

import type { CommandItem } from "./CommandPalette"

/** How long the palette waits after a keystroke before searching content (XP-06). */
export const COMMAND_PALETTE_CONTENT_DEBOUNCE_MS = 200
/** The most results the palette shows from each content provider. */
export const COMMAND_PALETTE_CONTENT_LIMIT = 5

/**
 * An async source of palette results, such as saved chats or notes. `search`
 * receives the trimmed query and a signal that aborts when the query changes
 * or the palette closes.
 */
export type CommandPaletteContentProvider = {
  id: string
  search: (query: string, signal: AbortSignal) => Promise<CommandItem[]>
}

type ContentSearch = { query: string; providers: CommandPaletteContentProvider[] }
type ContentResults = { request: ContentSearch; items: CommandItem[]; failures: CommandPaletteSearchFailure[] }

const NO_ITEMS: CommandItem[] = []
const NO_FAILURES: CommandPaletteSearchFailure[] = []

/**
 * Search the content providers for `query`: 200 ms after the last keystroke,
 * one AbortController per query, at most five results per provider, in
 * provider order. A failing provider records its error alongside any results
 * from the other providers.
 * `pending` is true from the keystroke until the results for that query arrive.
 */
export const useCommandPaletteContentResults = (
  query: string,
  providers: CommandPaletteContentProvider[] | undefined,
  enabled: boolean
): { items: CommandItem[]; pending: boolean; failures: CommandPaletteSearchFailure[] } => {
  const trimmed = query.trim()
  const request = useMemo<ContentSearch | null>(
    () => enabled && trimmed && providers?.length ? { query: trimmed, providers } : null,
    [enabled, providers, trimmed]
  )
  const [results, setResults] = useState<ContentResults | null>(null)

  useEffect(() => {
    if (!request) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      void Promise.allSettled(
        request.providers.map(async (provider) =>
          (await provider.search(request.query, controller.signal)).slice(0, COMMAND_PALETTE_CONTENT_LIMIT)
        )
      ).then((settled) => {
        if (controller.signal.aborted) return
        const items: CommandItem[] = []
        const failures: CommandPaletteSearchFailure[] = []
        settled.forEach((result, index) => {
          if (result.status === "fulfilled") items.push(...result.value)
          else failures.push({ providerId: request.providers[index].id, error: result.reason })
        })
        setResults({ request, items, failures })
      })
    }, COMMAND_PALETTE_CONTENT_DEBOUNCE_MS)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [request])

  // A later search for the same query must wait for its own results.
  const current = request && results?.request === request ? results : null
  return {
    items: current?.items ?? NO_ITEMS,
    pending: request !== null && !current,
    failures: current?.failures ?? NO_FAILURES
  }
}
