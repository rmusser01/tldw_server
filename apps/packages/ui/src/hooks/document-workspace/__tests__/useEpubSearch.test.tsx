import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import ePub, { type Book, type Rendition } from "epubjs"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { EpubSearch } from "@/components/DocumentWorkspace/DocumentViewer/EpubViewer/EpubSearch"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { useEpubSearch } from "../useEpubSearch"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback: string) => fallback || key })
}))

const fixture = resolve(
  import.meta.dirname,
  "../../../../../../../tldw_Server_API/tests/Media_Ingestion_Modification/test_media/sample.epub"
)

async function sampleBook() {
  const book = ePub()
  await book.open(Uint8Array.from(readFileSync(fixture)).buffer, "binary")
  await book.ready
  await book.opened
  return book
}

function chapterDocument() {
  return new DOMParser().parseFromString("<html><body>text</body></html>", "application/xhtml+xml")
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((done, fail) => {
    resolve = done
    reject = fail
  })
  return { promise, resolve, reject }
}

function controlledBook(name: string, size = 2) {
  const load = vi.fn(async (_url: string) => chapterDocument())
  const unload = vi.fn<(href: string) => void>()
  const sections = Array.from({ length: size }, (_, index) => ({
    index,
    href: `${name}-${index}`,
    url: `${name}/${index}`,
    document: undefined as Document | undefined,
    async load(request: (url: string) => Promise<Document>) {
      this.document = await request(this.url)
      return this.document.documentElement
    },
    find(query: string) {
      if (!this.document) throw new Error("Section must be loaded")
      return [{ cfi: `${this.href}:${query}`, excerpt: query }]
    },
    unload() {
      this.document = undefined
      unload(this.href)
    }
  }))
  const book = {
    ready: Promise.resolve(),
    load,
    spine: { length: size, get: (index: number) => sections[index] }
  } as unknown as Book
  return { book, load, unload, sections }
}

function openSearch(book: Book) {
  const display = vi.fn()
  const bookRef = { current: book }
  const renditionRef = { current: { book, display } as unknown as Rendition }
  useDocumentWorkspaceStore.getState().setSearchOpen(true)
  const view = render(<EpubSearch bookRef={bookRef} renditionRef={renditionRef} />)
  const input = screen.getByPlaceholderText("Search in document...")
  function type(query: string) {
    fireEvent.change(input, { target: { value: query } })
  }
  return { view, bookRef, renditionRef, display, input, type }
}

async function tick(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

describe("EPUB chapter search", () => {
  beforeEach(() => {
    useDocumentWorkspaceStore.getState().setSearchOpen(false)
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it("returns live section CFIs and excerpts from the sample while preserving the displayed chapter", async () => {
    const book = await sampleBook()
    try {
      const chapter = book.spine.get("chapter01.xhtml")!
      await chapter.load(book.load.bind(book))
      const displayed = chapter.document
      const expected = chapter.find("Rabbit")
      expect(expected.length).toBeGreaterThan(1)
      const load = vi.spyOn(book, "load")
      const { result } = renderHook(() => useEpubSearch(book, null))
      await act(async () => {
        await result.current.search("Rabbit")
      })
      const hits = result.current.results
      expect(hits.slice(0, expected.length).map((hit) => hit.cfi)).toEqual(
        expected.map((hit) => hit.cfi)
      )
      expect(hits).toHaveLength(53)
      expect(new Set(hits.map((hit) => hit.cfi)).size).toBe(53)
      expect(hits[0].excerpt).toMatch(/rabbit/i)
      expect(load).not.toHaveBeenCalledWith(chapter.url)
      expect(chapter.document).toBe(displayed)
      for (let i = 0; i < book.spine.length; i++) {
        const section = book.spine.get(i)!
        if (section !== chapter) expect(section.document).toBeUndefined()
      }
      await act(async () => {
        await result.current.search("no-such-rabbit-4938201")
      })
      expect(result.current.results).toEqual([])
      for (const hit of [hits[0], hits[hits.length - 1]]) {
        const range = await book.getRange(hit.cfi)
        expect(range.toString().toLowerCase()).toBe("rabbit")
      }
    } finally {
      book.destroy()
    }
  })

  it("opens the first real match and wraps keyboard and button navigation between range CFIs", async () => {
    const book = await sampleBook()
    try {
      const chapter = book.spine.get("chapter01.xhtml")!
      await chapter.load(book.load.bind(book))
      const expected = chapter.find("Rabbit")
      const { display, input, type } = openSearch(book)
      type("Rabbit")
      await waitFor(() => expect(display).toHaveBeenCalledWith(expected[0].cfi), { timeout: 3000 })
      const count = Number(screen.getByText(/^1 \/ \d+$/).textContent!.split("/")[1])
      expect(count).toBeGreaterThan(1)
      expect(input).toHaveFocus()
      fireEvent.keyDown(input, { key: "Enter" })
      expect(display).toHaveBeenLastCalledWith(expected[1].cfi)
      fireEvent.keyDown(input, { key: "Enter", shiftKey: true })
      expect(display).toHaveBeenLastCalledWith(expected[0].cfi)
      fireEvent.click(screen.getByTitle("Previous (Shift+Enter)"))
      expect(screen.getByText(`${count} / ${count}`)).toBeInTheDocument()
      fireEvent.click(screen.getByTitle("Next (Enter)"))
      expect(display).toHaveBeenLastCalledWith(expected[0].cfi)
      const lastChapter = book.spine.get(book.spine.length - 1)!
      const lastFind = vi.spyOn(lastChapter, "find")
      type("no-such-rabbit-4938201")
      await waitFor(() => expect(lastFind).toHaveBeenCalledWith("no-such-rabbit-4938201"))
      expect(screen.getByText("0 / 0")).toBeInTheDocument()
      expect(screen.getByTitle("Next (Enter)")).toBeDisabled()
      fireEvent.keyDown(input, { key: "Escape" })
      expect(screen.queryByPlaceholderText("Search in document...")).toBeNull()
    } finally {
      book.destroy()
    }
  })

  it("debounces for 300 ms and requires two trimmed characters", async () => {
    vi.useFakeTimers()
    const { book, load } = controlledBook("A")
    const { type, display } = openSearch(book)
    type(" A ")
    await tick(300)
    expect(load).not.toHaveBeenCalled()
    type("Ra")
    await tick(299)
    expect(load).not.toHaveBeenCalled()
    type("Rab")
    await tick(299)
    expect(load).not.toHaveBeenCalled()
    await tick(1)
    expect(display.mock.calls).toEqual([["A-0:Rab"]])
    expect(load).toHaveBeenCalledTimes(2)
  })

  it.each(["replace", "clear", "Escape", "external close", "unmount", "change book"])(
    "invalidates a pending chapter on %s",
    async (action) => {
      vi.useFakeTimers()
      const first = controlledBook("first")
      const pending = deferred<Document>()
      first.load.mockReturnValueOnce(pending.promise)
      const { type, display, input, view, bookRef, renditionRef } = openSearch(first.book)
      type("old")
      await tick(300)
      expect(first.load).toHaveBeenCalledTimes(1)
      const second = controlledBook("second")
      const otherDisplay = vi.fn()
      if (action === "replace") type("new")
      if (action === "clear") type("")
      if (action === "Escape") fireEvent.keyDown(input, { key: "Escape" })
      if (action === "external close")
        act(() => useDocumentWorkspaceStore.getState().setSearchOpen(false))
      if (action === "unmount") view.unmount()
      if (action === "change book") {
        bookRef.current = second.book
        renditionRef.current = { book: second.book, display: otherDisplay } as unknown as Rendition
        view.rerender(<EpubSearch bookRef={bookRef} renditionRef={renditionRef} />)
      }
      await tick(300)
      if (action === "replace") expect(first.load).toHaveBeenCalledTimes(1)
      if (action === "change book") expect(otherDisplay).toHaveBeenCalledWith("second-0:old")
      await act(async () => {
        pending.resolve(chapterDocument())
      })
      expect(display.mock.calls).toEqual(action === "replace" ? [["first-0:new"]] : [])
      if (action !== "replace") expect(first.load).toHaveBeenCalledTimes(1)
      expect(otherDisplay.mock.calls).toEqual(action === "change book" ? [["second-0:old"]] : [])
    }
  )

  it("releases temporary content without unloading a section acquired by the reader during a search", async () => {
    const { book, load, unload, sections } = controlledBook("book", 8)
    const pending = deferred<Document>()
    const readerDoc = chapterDocument()
    load.mockReturnValueOnce(pending.promise)
    const { result } = renderHook(() => useEpubSearch(book, null))
    let search!: Promise<void>
    await act(async () => {
      search = result.current.search("text")
    })
    expect(load).toHaveBeenCalledTimes(1)
    await sections[0].load(async () => readerDoc)
    await act(async () => {
      pending.resolve(chapterDocument())
      await search
    })
    expect(result.current.results).toHaveLength(8)
    expect(sections[0].document).toBe(readerDoc)
    expect(sections.slice(1).every((section) => section.document === undefined)).toBe(true)
    expect(unload.mock.calls.map(([href]) => href)).toEqual(sections.map((section) => section.href))
  })

  it("reopens the same book with an empty input and serializes its new search behind an outstanding read", async () => {
    vi.useFakeTimers()
    const { book, load } = controlledBook("book")
    const pending = deferred<Document>()
    load.mockReturnValueOnce(pending.promise)
    const { type, display } = openSearch(book)
    type("old")
    await tick(300)
    act(() => useDocumentWorkspaceStore.getState().setSearchOpen(false))
    act(() => useDocumentWorkspaceStore.getState().setSearchOpen(true))
    const nextInput = screen.getByPlaceholderText("Search in document...")
    expect(nextInput).toHaveValue("")
    fireEvent.change(nextInput, { target: { value: "new" } })
    await tick(300)
    expect(load).toHaveBeenCalledTimes(1)
    await act(async () => {
      pending.resolve(chapterDocument())
    })
    expect(display.mock.calls).toEqual([["book-0:new"]])
  })

  it("navigates with the active rendition if the reader changes layout while a search is running", async () => {
    vi.useFakeTimers()
    const { book, load } = controlledBook("book")
    const pending = deferred<Document>()
    load.mockReturnValueOnce(pending.promise)
    const { type, display, renditionRef } = openSearch(book)
    type("text")
    await tick(300)
    const activeDisplay = vi.fn()
    renditionRef.current = { book, display: activeDisplay } as unknown as Rendition
    await act(async () => {
      pending.resolve(chapterDocument())
    })
    expect(display).not.toHaveBeenCalled()
    expect(activeDisplay.mock.calls).toEqual([["book-0:text"]])
  })

  it("invalidates results while replacement input is still debouncing", async () => {
    vi.useFakeTimers()
    const first = controlledBook("first")
    const pending = deferred<Document>()
    first.load.mockReturnValueOnce(pending.promise)
    const { type, display } = openSearch(first.book)
    type("old")
    await tick(300)
    type("new")
    await tick(299)
    await act(async () => {
      pending.resolve(chapterDocument())
    })
    expect(display).not.toHaveBeenCalled()
    expect(first.load).toHaveBeenCalledTimes(1)
    await tick(1)
    expect(display.mock.calls).toEqual([["first-0:new"]])
  })

  it("stops reading when the viewer replaces its live book before React renders the replacement", async () => {
    vi.useFakeTimers()
    const first = controlledBook("first")
    const pending = deferred<Document>()
    first.load.mockReturnValueOnce(pending.promise)
    const { type, display, bookRef } = openSearch(first.book)
    type("old")
    await tick(300)
    bookRef.current = controlledBook("second").book
    await act(async () => {
      pending.resolve(chapterDocument())
    })
    expect(first.load).toHaveBeenCalledTimes(1)
    expect(display).not.toHaveBeenCalled()
  })

  it("keeps a new book's search pending when the former book rejects and preserves current retry", async () => {
    const first = controlledBook("first")
    const second = controlledBook("second")
    const oldRequest = deferred<Document>()
    const newRequest = deferred<Document>()
    first.load.mockReturnValueOnce(oldRequest.promise)
    second.load.mockReturnValueOnce(newRequest.promise)
    const log = vi.spyOn(console, "error").mockImplementation(() => {})
    try {
      const { result, rerender } = renderHook(({ book }) => useEpubSearch(book, null), {
        initialProps: { book: first.book }
      })
      let oldSearch!: Promise<void>
      await act(async () => {
        oldSearch = result.current.search("old")
      })
      rerender({ book: second.book })
      let newSearch!: Promise<void>
      await act(async () => {
        newSearch = result.current.search("new")
      })
      await act(async () => {
        oldRequest.reject(new Error("old chapter"))
        await oldSearch
      })
      expect(result.current.isSearching).toBe(true)
      expect(log).not.toHaveBeenCalled()
      await act(async () => {
        newRequest.reject(new Error("current chapter"))
        await newSearch
      })
      expect(result.current.isSearching).toBe(false)
      expect(log).toHaveBeenCalledWith("EPUB search error:", expect.any(Error))
      await act(async () => {
        await result.current.search("retry")
      })
      expect(result.current.results.map((match) => match.cfi)).toEqual([
        "second-0:retry",
        "second-1:retry"
      ])
    } finally {
      log.mockRestore()
    }
  })
})
