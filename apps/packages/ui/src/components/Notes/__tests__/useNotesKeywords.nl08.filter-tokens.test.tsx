import { QueryClient } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { bgRequest } from "@/services/background-proxy"
import { useNotesKeywords, type UseNotesKeywordsDeps } from "../hooks/useNotesKeywords"

// NL-08: a filter token that is not a real tag never shows up in Browse tags
// or its "Recently used" list.

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => [
    { keyword: "thesis", noteCount: 1 },
    { keyword: "reading", noteCount: 2 }
  ]),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: vi.fn(async () => ({}))
}))

const renderKeywords = (notebookKeywordTokens: string[] = []) => {
  const deps: UseNotesKeywordsDeps = {
    isOnline: true,
    listMode: "active",
    message: {
      success: vi.fn(),
      error: vi.fn(),
      warning: vi.fn(),
      info: vi.fn()
    } as unknown as UseNotesKeywordsDeps["message"],
    confirmDanger: vi.fn(async () => true),
    restoreFocusAfterOverlayClose: vi.fn(),
    notebookKeywordTokens,
    queryClient: new QueryClient(),
    t: (key, options) => (options?.defaultValue as string | undefined) ?? key,
    setPage: vi.fn(),
    setIsDirty: vi.fn(),
    setSaveIndicator: vi.fn(),
    setMonitoringNotice: vi.fn(),
    markGeneratedEdit: vi.fn()
  }
  return { ...renderHook(() => useNotesKeywords(deps)), message: deps.message }
}

describe("useNotesKeywords NL-08 filter tokens", () => {
  it("keeps a filter token that is not a tag out of Browse tags and Recently used", async () => {
    const { result } = renderKeywords()
    await waitFor(() => {
      expect(result.current.availableKeywords).toEqual(["thesis", "reading"])
    })

    act(() => {
      result.current.handleKeywordFilterChange(["thes", "thesis"])
    })

    expect(result.current.keywordTokens).toEqual(["thes", "thesis"])
    expect(result.current.availableKeywords).not.toContain("thes")
    expect(result.current.recentKeywordPickerOptions).toEqual(["thesis"])
  })

  it("still lists a notebook's tags", async () => {
    const { result } = renderKeywords(["chapter-1"])
    await waitFor(() => {
      expect(result.current.availableKeywords).toEqual(["thesis", "reading", "chapter-1"])
    })
  })

  it("gives recovery guidance when loading the tag manager is denied", async () => {
    const { result, message } = renderKeywords()
    vi.mocked(bgRequest).mockRejectedValueOnce(
      Object.assign(new Error("Forbidden (GET /api/v1/notes/keywords/)"), { status: 403 })
    )

    await act(async () => { await result.current.loadKeywordManagementItems() })

    expect(message.error).toHaveBeenCalledWith(
      "Could not load tags. Your account does not have permission for this action."
    )
    expect(result.current.keywordManagerLoading).toBe(false)
  })

  it("keeps a rate-limited tag delete distinct from a tag conflict", async () => {
    const { result, message } = renderKeywords()
    vi.mocked(bgRequest).mockRejectedValueOnce(
      Object.assign(new Error("Too many requests (DELETE /api/v1/notes/keywords/1)"), { status: 429 })
    )

    await act(async () => {
      await result.current.handleKeywordManagerDelete({ id: 1, keyword: "thesis", version: 2, noteCount: 1 })
    })

    expect(message.error).toHaveBeenCalledWith("Could not delete the tag. Wait a moment and try again.")
    expect(message.warning).not.toHaveBeenCalled()
    expect(result.current.keywordManagerActionLoading).toBe(false)
  })
})
