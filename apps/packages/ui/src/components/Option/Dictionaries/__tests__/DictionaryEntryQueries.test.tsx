import React from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useDictionaryEntryRowOperations } from "../components/useDictionaryEntryRowOperations"
import { useDictionaryEntryData } from "../components/useDictionaryEntryData"

const { listEntries, deleteEntry, addEntry } = vi.hoisted(() => ({
  listEntries: vi.fn(), deleteEntry: vi.fn(), addEntry: vi.fn(),
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(), listDictionaryEntries: listEntries,
    deleteDictionaryEntry: deleteEntry, addDictionaryEntry: addEntry,
  },
}))

const rows = Array.from({ length: 1000 }, (_, index) => ({
  id: index + 1,
  pattern: `word ${index + 1}`,
  group: index % 2 === 0 ? "__all__" : "Clinical",
}))

function renderEntries() {
  const undo = vi.fn()
  const notification = { warning: vi.fn(), success: vi.fn(), error: vi.fn() }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: React.PropsWithChildren) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const hook = renderHook(
    ({ group, search }: { group?: string; search: string }) => {
      const data = useDictionaryEntryData({ dictionaryId: 17, entryGroupFilter: group, entrySearch: search })
      const actions = useDictionaryEntryRowOperations({
        ...data, dictionaryId: 17, queryClient: client, showUndoNotification: undo,
        confirmDanger: async () => true, notification, t: (key) => key,
      })
      return { ...data, ...actions }
    },
    { initialProps: { group: undefined as string | undefined, search: "" }, wrapper }
  )
  return { client, undo, notification, ...hook }
}

describe("dictionary entry queries", () => {
  beforeEach(() => {
    listEntries.mockReset().mockImplementation(async (_id: number, group?: string) => ({
      entries: group ? rows.filter((row) => row.group === group) : rows.map((row) => ({ ...row })),
    }))
  })

  it("loads and refreshes 1,000 entries once apiece and stores one full list", async () => {
    const { client, result } = renderEntries()
    await waitFor(() => expect(result.current.filteredEntries).toHaveLength(1000))
    expect(listEntries).toHaveBeenCalledTimes(1)
    expect(client.getQueryCache().getAll().filter((query) => query.state.data)).toHaveLength(1)
    await act(async () => { await result.current.refetchEntries() })
    expect(listEntries).toHaveBeenCalledTimes(2)
    expect(result.current.canReorderEntries).toBe(true)
  })

  it("retains server group filtering and refreshes every active view once after a mutation", async () => {
    const { client, result, rerender } = renderEntries()
    await waitFor(() => expect(result.current.allEntries).toHaveLength(1000))
    rerender({ group: "__all__", search: "" })
    await waitFor(() => expect(result.current.filteredEntries).toHaveLength(500))
    expect(listEntries.mock.calls.map(([, group]) => group)).toEqual([undefined, "__all__"])
    expect(result.current.entryGroupOptions.map((option) => option.value)).toContain("Clinical")
    expect(result.current.canReorderEntries).toBe(false)
    rerender({ group: "__all__", search: "word 999" })
    await waitFor(() => expect(result.current.filteredEntryIds).toEqual([999]))
    listEntries.mockClear()
    await act(async () => { await client.invalidateQueries({ queryKey: result.current.allEntriesQueryKey }) })
    expect(listEntries.mock.calls.map(([, group]) => group)).toEqual([undefined, "__all__"])
    expect(result.current.allEntries).toHaveLength(1000)
  })
  it("rolls back only the rejected row in both active views after concurrent edits", async () => {
    const { client, result, rerender, notification } = renderEntries()
    await waitFor(() => expect(result.current.filteredEntries).toHaveLength(1000))
    rerender({ group: "Clinical", search: "" })
    await waitFor(() => expect(result.current.filteredEntries).toHaveLength(500))
    let rejectDelete: (reason: Error) => void
    deleteEntry.mockImplementationOnce(() => new Promise((_, reject) => { rejectDelete = reject }))
    let operation: Promise<void>
    act(() => { operation = result.current.handleDeleteEntryWithUndo(rows[1]) })
    await waitFor(() => expect(result.current.filteredEntryIds).not.toContain(2))
    const keys = [result.current.entriesQueryKey, result.current.allEntriesQueryKey]
    act(() => {
      for (const key of keys) {
        client.setQueryData(key, (current: typeof rows) =>
          current.filter((row) => row.id !== 4)
        )
      }
    })
    await act(async () => { rejectDelete(new Error("rejected")); await operation })
    expect(notification.error).toHaveBeenCalledTimes(1)
    for (const key of keys) {
      const ids = client.getQueryData<typeof rows>(key)?.map((row) => row.id)
      expect(ids?.filter((id) => id === 2)).toEqual([2])
      expect(ids).not.toContain(4)
    }
  })

  it("keeps an acknowledged undo visible when the subsequent refresh fails", async () => {
    const { result, undo, client } = renderEntries()
    await waitFor(() => expect(result.current.filteredEntries).toHaveLength(1000))
    deleteEntry.mockResolvedValueOnce(undefined)
    await act(async () => { await result.current.handleDeleteEntryWithUndo(rows[1]) })
    const restored = { ...rows[1], id: 1100 }
    addEntry.mockResolvedValueOnce(restored)
    listEntries.mockRejectedValueOnce(new Error("refresh unavailable"))
    await act(async () => { await undo.mock.calls[0][0].onUndo() })
    const cached = client.getQueryData<typeof rows>(result.current.allEntriesQueryKey)
    expect(cached?.filter((row) => row.id === 1100)).toEqual([restored])
    expect(addEntry).toHaveBeenCalledTimes(1)
  })

})
