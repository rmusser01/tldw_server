import { type RefObject, useCallback, useLayoutEffect, useRef, useState } from "react"
import type { Book, Rendition } from "epubjs"

export interface EpubSearchResult {
  cfi: string
  excerpt: string
  chapter?: string
}

export interface UseEpubSearchReturn {
  results: EpubSearchResult[]
  isSearching: boolean
  search: (query: string) => Promise<void>
  clearResults: () => void
  navigateToResult: (cfi: string) => void
}

// A superseded scan may still be awaiting an epub.js read that cannot be aborted.
const pendingScans = new WeakMap<Book, Promise<void>>()
const noResults: EpubSearchResult[] = []

type ReaderResource<T> = T | RefObject<T | null> | null

function currentResource<T extends object>(source: ReaderResource<T>): T | null {
  if (!source) return null
  return "current" in source ? source.current : source
}

async function findInBook(book: Book, query: string, isCurrent: () => boolean) {
  const matches: EpubSearchResult[] = []
  await book.ready
  const request = book.load.bind(book)
  for (let index = 0; isCurrent() && index < book.spine.length; index++) {
    const section = book.spine.get(index)
    if (!section) continue
    // Inherit the spine metadata, CFI methods and content hooks, but keep the
    // loaded document on a separate object. The rendition can acquire the live
    // section at any point while our read is pending.
    const searchable: typeof section = section.document ? section : Object.create(section)
    try {
      if (searchable !== section) await searchable.load(request)
      if (!isCurrent()) break
      for (const match of searchable.find(query)) matches.push(match)
    } finally {
      if (searchable !== section) searchable.unload()
    }
  }
  return matches
}

/** Search the current book in spine order, keeping at most one chapter read in flight per book. */
export function useEpubSearch(
  bookSource: ReaderResource<Book>,
  renditionSource: ReaderResource<Rendition>
): UseEpubSearchReturn {
  const book = currentResource(bookSource)
  const activeBook = useRef(book)
  const [completed, setCompleted] = useState<{ book: Book; matches: EpubSearchResult[] } | null>(
    null
  )
  const [isSearching, setIsSearching] = useState(false)
  const generation = useRef(0)

  const clearResults = useCallback(() => {
    generation.current++
    setCompleted(null)
    setIsSearching(false)
  }, [])

  useLayoutEffect(() => {
    activeBook.current = book
    clearResults()
    return () => {
      activeBook.current = null
    }
  }, [book, clearResults])

  const ownsBook = useCallback(
    () => activeBook.current === book && currentResource(bookSource) === book,
    [book, bookSource]
  )

  const search = useCallback(
    async (input: string) => {
      if (!ownsBook()) return
      const query = input.trim()
      const token = ++generation.current
      const isCurrent = () => generation.current === token && ownsBook()
      setCompleted(null)
      if (!book || query.length < 2) {
        setIsSearching(false)
        return
      }
      setIsSearching(true)
      const previous = pendingScans.get(book)
      const scan = (async () => {
        try {
          await previous
          if (!isCurrent()) return
          const matches = await findInBook(book, query, isCurrent)
          if (isCurrent()) setCompleted({ book, matches })
        } catch (error) {
          if (isCurrent()) console.error("EPUB search error:", error)
        } finally {
          if (activeBook.current === book && generation.current === token) setIsSearching(false)
        }
      })()
      pendingScans.set(book, scan)
      try {
        await scan
      } finally {
        if (pendingScans.get(book) === scan) pendingScans.delete(book)
      }
    },
    [book, ownsBook]
  )

  const navigateToResult = useCallback(
    (cfi: string) => {
      if (book && ownsBook()) currentResource(renditionSource)?.display(cfi)
    },
    [book, ownsBook, renditionSource]
  )

  const results = completed && completed.book === book ? completed.matches : noResults
  return { results, isSearching, search, clearResults, navigateToResult }
}
