import { useMemo } from 'react'
import { useTimelineStore } from '@/store/timeline'
import { toPhraseHighlightQuery } from '@/utils/text-highlight'

/** Use the literal matches, including phrases and regex results, in rendered Markdown. */
export function useTimelineHighlights() {
  const results = useTimelineStore(state => state.searchResults)
  return useMemo(() => {
    const highlights = new Map<string, string>()
    for (const { node, matchedFragments } of results) {
      const terms = new Set<string>()
      // A regex can return every word in a long message. Bound the display pattern.
      let remaining = 2048
      for (const match of matchedFragments) {
        if (match.length > remaining) break
        const term = toPhraseHighlightQuery(match)
        if (!term || terms.has(term)) continue
        terms.add(term)
        remaining -= term.length + 1
      }
      highlights.set(node.id, [...terms].join(' '))
    }
    return highlights
  }, [results])
}
