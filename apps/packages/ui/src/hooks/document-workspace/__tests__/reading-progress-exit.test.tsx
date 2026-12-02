// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import type { ReactNode } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useConnectionStore } from "@/store/connection"
import { useDocumentWorkspaceStore as workspace } from "@/store/document-workspace"
import {
  useReadingProgress,
  useReadingProgressAutoSave,
  useReadingProgressSaveOnClose
} from "../useReadingProgress"
import type { QuickIngestOperation } from "@/services/tldw/quick-ingest-authority"
import type { TldwApiClient } from "@/services/tldw/TldwApiClient"

const api = vi.hoisted(() => ({
  get: vi.fn<TldwApiClient["getReadingProgress"]>(),
  put: vi.fn<TldwApiClient["updateReadingProgress"]>(),
  owner: null as QuickIngestOperation | null
}))
vi.mock("@/services/tldw", () => ({
  tldwClient: { getReadingProgress: api.get, updateReadingProgress: api.put },
  tldwModels: { subscribeInvalidation: vi.fn() }
}))
vi.mock("../useDocumentOperation", () => ({ useDocumentOperation: () => api.owner }))

const originalConnection = useConnectionStore.getState()
const doc = { id: 42, title: "A real tab", type: "pdf" as const, url: "blob:reader" }
type Saved = Awaited<ReturnType<TldwApiClient["updateReadingProgress"]>>
const position = (page: number): Saved => ({
  media_id: 42,
  current_page: page,
  total_pages: 12,
  zoom_level: 125,
  view_mode: "single",
  percent_complete: (page / 12) * 100,
  last_read_at: "2026-05-25T00:00:00Z"
})
function useReader() {
  const read = useReadingProgress(42)
  const save = useReadingProgressAutoSave(42, 60000, read.isSuccess)
  useReadingProgressSaveOnClose(42, save.forceSave)
  return { read, save }
}
function mount(cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={cache}>{children}</QueryClientProvider>
  )
  return renderHook(useReader, { wrapper })
}
const stored = () =>
  Array.from(
    { length: localStorage.length },
    (_, i) => localStorage.getItem(localStorage.key(i)!) || ""
  ).join("\n")
function changeOwner(name: string) {
  const operation: QuickIngestOperation = {
    authorityKey: name,
    authorityRevision: 1,
    requestScope: {
      config: { serverUrl: "https://document.test", authMode: "multi-user" },
      userId: name
    },
    isCurrent: () => api.owner === operation,
    assertCurrent: () => {
      if (!operation.isCurrent()) throw Error("Retired owner")
    },
    signal: new AbortController().signal
  }
  api.owner = operation
}
function open() {
  workspace.getState().reset()
  workspace.getState().openDocument(doc)
}
beforeEach(() => {
  localStorage.clear()
  api.get.mockReset().mockResolvedValue(position(2))
  api.put.mockReset().mockImplementation(async (_id, value) => position(value.current_page))
  useConnectionStore.setState({
    state: { ...originalConnection.state, isConnected: true, mode: "normal" }
  })
  changeOwner("alice")
  open()
})
afterEach(() => {
  cleanup()
  workspace.getState().reset()
  useConnectionStore.setState(originalConnection, true)
  localStorage.clear()
})
it.each(["beforeunload", "pagehide"])(
  "captures the last unsaved position synchronously on %s and recovers after a 405",
  async (event) => {
    api.put.mockRejectedValue({ status: 405 })
    const reader = mount()
    await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
    act(() => workspace.setState({ currentPage: 7, totalPages: 12 }))
    act(() => window.dispatchEvent(new Event(event)))
    expect(stored()).toContain('"current_page":7')
    await waitFor(() => expect(api.put).toHaveBeenCalled())
    expect(stored()).toContain('"current_page":7')
    reader.unmount()
    open()
    const recovery = mount()
    await waitFor(() => expect(workspace.getState().currentPage).toBe(7))
    expect(workspace.getState().progressHealth).toBe("error")
    expect(stored()).toContain('"current_page":7')
    api.put.mockResolvedValue(position(7))
    await act(async () => {
      await recovery.result.current.read.refetch()
    })
    expect(stored()).not.toContain('"current_page":7')
    await waitFor(() => expect(workspace.getState().progressHealth).toBe("ok"))
  }
)
it("retains a newer exit position while an older server write is in flight", async () => {
  let acknowledge!: (p: Saved) => void
  api.put.mockReturnValueOnce(
    new Promise((resolve) => {
      acknowledge = resolve
    })
  )
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  act(() => workspace.setState({ currentPage: 4, totalPages: 12 }))
  act(() => {
    void reader.result.current.save.forceSave()
  })
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(1))
  act(() => workspace.getState().setCurrentPage(9))
  act(() => window.dispatchEvent(new Event("pagehide")))
  expect(stored()).toContain('"current_page":9')
  api.put.mockRejectedValue({ status: 503 })
  await act(async () => {
    acknowledge(position(4))
  })
  await waitFor(() =>
    expect(api.put.mock.calls.map(([, value]) => value.current_page)).toEqual([4, 9])
  )
  expect(stored()).toContain('"current_page":9')
})
it("isolates a pending position across accounts and an incomplete acknowledgement", async () => {
  api.put.mockResolvedValue(position(3))
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  act(() => workspace.setState({ currentPage: 8, totalPages: 12 }))
  reader.unmount()
  await waitFor(() => expect(api.put).toHaveBeenCalled())
  expect(stored()).toContain('"current_page":8')
  changeOwner("bob")
  open()
  const bob = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  expect(api.put.mock.calls.some(([, , options]) => options?.requestScope?.userId === "bob")).toBe(
    false
  )
  expect(stored()).toContain('"current_page":8')
  bob.unmount()
})

it("replaces a failed exit position with a later normal save", async () => {
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  api.put.mockRejectedValueOnce({ status: 503 })
  act(() => {
    workspace.setState({ currentPage: 6, totalPages: 12 })
    window.dispatchEvent(new Event("beforeunload"))
  })
  await waitFor(() => expect(workspace.getState().progressHealth).toBe("error"))
  expect(stored()).toContain('"current_page":6')
  act(() => workspace.getState().setCurrentPage(10))
  await act(async () => {
    await reader.result.current.save.forceSave()
  })
  expect(api.put.mock.calls.map(([, p]) => p.current_page)).toEqual([6, 10])
  expect(stored()).not.toContain('"current_page"')
})

it("keeps the restored page when URL synchronization reselects the open tab", async () => {
  api.get.mockResolvedValue(position(7))
  mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(7))
  act(() => workspace.getState().setActiveDocument(42))
  expect(workspace.getState().currentPage).toBe(7)
  expect(workspace.getState().zoomLevel).toBe(125)
})

it("replays an in-app exit when the query cache still contains the old server page", async () => {
  const cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const reader = mount(cache)
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  api.put.mockRejectedValue({ status: 503 })
  act(() => workspace.setState({ currentPage: 8, totalPages: 12 }))
  reader.unmount()
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(1))
  open()
  mount(cache)
  await waitFor(() => expect(workspace.getState().currentPage).toBe(8))
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(2))
  expect(workspace.getState().progressHealth).toBe("error")
})

it("opens the saved position while its verified connection is temporarily unavailable", async () => {
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  api.put.mockRejectedValue({ status: 503 })
  act(() => workspace.setState({ currentPage: 6, totalPages: 12 }))
  reader.unmount()
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(1))
  useConnectionStore.setState({
    state: { ...useConnectionStore.getState().state, isConnected: false }
  })
  open()
  mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(6))
  expect(stored()).toContain('"current_page":6')
  expect(api.put).toHaveBeenCalledTimes(1)
})

it("checkpoints an explicitly changed position while the initial read is pending", async () => {
  api.get.mockReturnValue(new Promise(() => {}))
  api.put.mockRejectedValue({ status: 503 })
  mount()
  await waitFor(() => expect(api.get).toHaveBeenCalledOnce())
  act(() => {
    workspace.getState().setTotalPages(12)
    window.dispatchEvent(new Event("pagehide"))
  })
  expect(stored()).not.toContain('"current_page"')
  act(() => {
    workspace.getState().setCurrentPage(6)
    window.dispatchEvent(new Event("pagehide"))
  })
  expect(stored()).toContain('"current_page":6')
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(1))
})

it("orders a new page after an unfinished recovery write so the server finishes on the new page", async () => {
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  api.put.mockRejectedValue({ status: 503 })
  act(() => workspace.setState({ currentPage: 5, totalPages: 12 }))
  reader.unmount()
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(1))
  let acknowledge!: () => void
  const completed: number[] = []
  api.put
    .mockImplementationOnce(
      () =>
        new Promise<Saved>((resolve) => {
          acknowledge = () => {
            completed.push(5)
            resolve(position(5))
          }
        })
    )
    .mockImplementation(async (_id, value) => {
      completed.push(value.current_page)
      return position(value.current_page)
    })
  open()
  mount()
  await waitFor(() => expect(api.put).toHaveBeenCalledTimes(2))
  await act(async () => {
    workspace.setState({ currentPage: 9, totalPages: 12, zoomLevel: 125 })
    window.dispatchEvent(new Event("pagehide"))
  })
  const waitingJournal = stored()
  await act(async () => {
    acknowledge()
  })
  await waitFor(() => expect(completed).toHaveLength(2))
  expect(completed).toEqual([5, 9])
  expect(waitingJournal).toContain('"current_page":9')
  expect(stored()).not.toContain('"current_page"')
})

it("restores a large EPUB location and keeps it until the server confirms its percentage", async () => {
  const cfi = "epubcfi(/6/2!/" + "1/".repeat(32000) + "1:0)"
  const reader = mount()
  await waitFor(() => expect(workspace.getState().currentPage).toBe(2))
  api.put.mockRejectedValue({ status: 503 })
  act(() => {
    workspace.setState({
      currentPage: 5,
      totalPages: 12,
      currentCfi: cfi,
      currentPercentage: 45.22
    })
    window.dispatchEvent(new Event("pagehide"))
  })
  expect(stored()).toContain(cfi)
  reader.unmount()
  open()
  const reopened = mount()
  await waitFor(() => expect(workspace.getState().currentCfi).toBe(cfi))
  expect(workspace.getState().currentPercentage).toBe(45.22)
  api.put.mockResolvedValue({ ...position(5), cfi, percent_complete: 49 })
  await act(async () => {
    await reopened.result.current.read.refetch()
  })
  expect(stored()).toContain(cfi)
  api.put.mockResolvedValue({ ...position(5), cfi, percent_complete: 45.2 })
  await act(async () => {
    await reopened.result.current.read.refetch()
  })
  expect(stored()).not.toContain(cfi)
})
