import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useDataTablesStore } from "@/store/data-tables"
import { SourceSelector } from "../SourceSelector"

const api = vi.hoisted(() => ({ listChats: vi.fn(), listMedia: vi.fn(), searchMedia: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))

function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } })
  return render(<QueryClientProvider client={client}><SourceSelector /></QueryClientProvider>)
}

const tick = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
const enter = (value: string) => fireEvent.change(screen.getByPlaceholderText("Search..."), { target: { value } })

describe("Data Tables source search", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    useDataTablesStore.getState().resetStore()
    api.listChats.mockReset().mockResolvedValue([])
    api.listMedia.mockReset().mockResolvedValue({ items: [] })
    api.searchMedia.mockReset().mockResolvedValue({ items: [] })
  })
  afterEach(() => vi.useRealTimers())

  it("shows typed text immediately and sends only the settled chat query", async () => {
    mount()
    for (const prefix of ["o", "or", "orc", "orch", "orchi", "orchid"]) enter(prefix)
    expect(screen.getByPlaceholderText("Search...")).toHaveValue("orchid")
    await tick(299)
    expect(api.listChats.mock.calls.map(([params]) => params.search)).toEqual([undefined])
    await tick(1)
    expect(api.listChats.mock.calls.map(([params]) => params.search)).toEqual([undefined, "orchid"])
  })

  it("switches types during the delay and discards an older source response", async () => {
    let finishOld!: (items: unknown[]) => void
    api.listChats.mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve }))
    api.searchMedia.mockResolvedValue({ items: [{ id: 23, title: "Matching PDF", type: "pdf" }] })
    mount()
    const oldSignal: AbortSignal = api.listChats.mock.calls[0][1].signal
    enter("orchid")
    fireEvent.click(screen.getByText("Documents", { exact: true }))
    expect(oldSignal.aborted).toBe(true)
    expect(api.listMedia).not.toHaveBeenCalled()
    await tick(300)
    await tick(1)
    expect(api.searchMedia.mock.calls.map(([params]) => params.query)).toEqual(["orchid"])
    expect(api.listChats).toHaveBeenCalledTimes(1)
    await act(async () => finishOld([{ id: 12, title: "Old chat" }]))
    expect(screen.getByText("Matching PDF")).toBeVisible()
    expect(screen.queryByText("Old chat")).toBeNull()
  })

  it("restores browsing immediately on clear and drops a pending search on unmount", async () => {
    api.listChats.mockResolvedValue([{ id: 1, title: "Browse chat" }])
    const view = mount()
    await tick(1)
    enter("dropped")
    enter("")
    await tick(1)
    expect(screen.getByText("Browse chat")).toBeVisible()
    enter("unmounted")
    view.unmount()
    await tick(350)
    expect(api.listChats.mock.calls.map(([params]) => params.search)).toEqual([undefined])
  })

  it("keeps RAG input local when leaving a pending chat search", async () => {
    mount()
    enter("orchid")
    fireEvent.click(screen.getByText("RAG Search", { exact: true }))
    const input = screen.getByPlaceholderText("Enter a search query for your knowledge base...")
    fireEvent.change(input, { target: { value: "reference" } })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter" })
    await tick(350)
    expect(useDataTablesStore.getState().selectedSources.map(source => source.id)).toEqual(["reference"])
    expect(api.listChats).toHaveBeenCalledTimes(1)
    expect(api.searchMedia).not.toHaveBeenCalled()
    expect(api.listMedia).not.toHaveBeenCalled()
  })
})
