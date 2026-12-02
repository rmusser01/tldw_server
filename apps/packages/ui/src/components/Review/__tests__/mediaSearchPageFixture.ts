import type { MediaResultItem } from '@/components/Media/types'

/** A complete search response for page tests that stub the query observer. */
export function mediaSearchPageFixture(results: MediaResultItem[]) {
  const notesTotal = results.filter(item => item.kind === 'note').length
  return { results, mediaTotal: results.length - notesTotal, notesTotal }
}
