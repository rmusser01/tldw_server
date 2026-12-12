import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useNotesListManagement } from "../useNotesListManagement"

/**
 * W7-4 (decision 40, #3101): the server refuses a notes search with more than
 * 20 tag tokens (a 400). The list merges the Inbox tag, the picked tags and
 * the saved filter's tags into one list, so 15 saved tags and 6 picked ones
 * failed even though each list was under 20. The list now sends at most 20,
 * keeping the Inbox and saved-filter tags first.
 */
const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  getSetting: vi.fn(),
  setSetting: vi.fn(),
  confirmDanger: vi.fn(),
  setKeywordTokens: vi.fn(),
  promptModal: vi.fn(),
  message: { success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() }
}))

vi.mock("../../notes-manager-utils", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../notes-manager-utils")>()
  return { ...actual, promptModal: mocks.promptModal }
})

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mocks.bgRequest
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return { ...actual, getSetting: mocks.getSetting, setSetting: mocks.setSetting }
})

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <QueryClientProvider
    client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
    {children}
  </QueryClientProvider>
)

const tags = (count: number, prefix: string) =>
  Array.from({ length: count }, (_value, index) => `${prefix}${index + 1}`)

const renderList = (keywordTokens: string[], notebookKeywordTokens: string[]) =>
  renderHook(
    () =>
      useNotesListManagement({
        isOnline: true,
        message: mocks.message as any,
        confirmDanger: mocks.confirmDanger,
        queryClient: new QueryClient(),
        t: (key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? key,
        keywordTokens,
        setKeywordTokens: mocks.setKeywordTokens,
        notebookKeywordTokens
      }),
    { wrapper }
  )

const searchTokenCounts = (): number[] =>
  mocks.bgRequest.mock.calls
    .map(([request]) => String(request?.path || ""))
    .filter((path) => path.startsWith("/api/v1/notes/search/?"))
    .map((path) => {
      const params = new URLSearchParams(path.split("?")[1])
      return params.getAll("tokens").length + params.getAll("required_tokens").length
    })

describe("useNotesListManagement filter token cap (W7-4)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.getSetting.mockResolvedValue(null)
    mocks.setSetting.mockResolvedValue(undefined)
    mocks.bgRequest.mockResolvedValue({ items: [], total: 0, pagination: { total: 0 } })
  })

  it("sends at most 20 tags for 15 saved and 6 picked, keeping the saved ones", async () => {
    const saved = tags(15, "s")
    const picked = tags(6, "p")
    const { result } = renderList(picked, saved)

    expect(result.current.effectiveKeywordTokens).toEqual([...saved, ...picked.slice(0, 5)])
    await waitFor(() => expect(searchTokenCounts().length).toBeGreaterThan(0))
    expect(Math.max(...searchTokenCounts())).toBe(20)
  })

  it("sends 20 tags for Inbox and a 20-tag saved filter, Inbox first", async () => {
    const { result } = renderList([], tags(20, "s"))
    act(() => result.current.setListViewMode("inbox"))

    expect(result.current.effectiveKeywordTokens).toEqual(["captured", ...tags(19, "s")])
    await waitFor(() => expect(searchTokenCounts().length).toBeGreaterThan(0))
    expect(Math.max(...searchTokenCounts())).toBeLessThanOrEqual(20)
  })

  it("clears a trimmed filter's notice when it is saved again with new tags", async () => {
    mocks.promptModal.mockResolvedValue("Old")
    const { result } = renderList(["a", "b"], [])
    // Let the saved filters load first, so they do not replace the one set here.
    await waitFor(() =>
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({ path: expect.stringContaining("/api/v1/notes/collections?") })
      )
    )
    await act(async () => {})
    act(() => {
      result.current.setNotebookOptions([
        { id: 7, name: "Old", keywords: tags(20, "s"), droppedKeywords: ["s21", "s22", "s23"] }
      ])
    })

    await act(async () => {
      await result.current.createNotebookFromCurrentKeywords()
    })

    expect(result.current.selectedNotebook).toEqual({ id: 7, name: "Old", keywords: ["a", "b"] })
  })
})
