import type { ScopedRequestOptions, TldwApiClient } from "@/services/tldw/TldwApiClient"
import type { Highlight, ReadingItemSummary } from "@/types/collections"

type Article = Pick<ReadingItemSummary, "id" | "title">
type ArticleResult = { article: Article; highlights: Highlight[] | null }
type LegacyOptions = ScopedRequestOptions & { signal: AbortSignal }

/** Older servers expose highlights only as children of individual reading items. */
export async function loadLegacyHighlights(
  api: Pick<TldwApiClient, "getReadingList" | "getHighlights">,
  options: LegacyOptions,
  previous?: ArticleResult[]
): Promise<ArticleResult[]> {
  const results = previous ? previous.slice() : []
  if (!previous) {
    const size = 200
    for (let page = 1; ; page++) {
      options.signal.throwIfAborted()
      const response = await api.getReadingList({ page, size }, options)
      const items: Article[] = response.items
      results.push(...items.map((article) => ({ article, highlights: null })))
      if (items.length < size || results.length >= response.total) break
    }
  }

  const pending = results.flatMap((result, i) => (result.highlights === null ? [i] : []))
  const concurrency = 8
  for (let start = 0; start < pending.length; start += concurrency) {
    options.signal.throwIfAborted()
    await Promise.all(
      pending.slice(start, start + concurrency).map(async (index) => {
        const { article } = results[index]
        try {
          const rows = await api.getHighlights(article.id, options)
          results[index] = {
            article,
            highlights: rows.map((row) => ({ ...row, item_title: row.item_title || article.title }))
          }
        } catch {
          options.signal.throwIfAborted()
          // Keep this article as a retry target and preserve successes in article order.
        }
      })
    )
  }
  return results
}
