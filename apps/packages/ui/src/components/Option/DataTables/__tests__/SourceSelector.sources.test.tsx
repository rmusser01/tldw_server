import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { SourceSelector } from "../SourceSelector"
import { GenerationPanel } from "../GenerationPanel"
import { TablePreview } from "../TablePreview"
import { useDataTablesStore } from "@/store/data-tables"
import { startCreateTableFromChat } from "@/utils/data-tables-create-flow"
import { mapApiDetailToUi } from "@/services/tldw/data-tables"

const transport = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: transport.request,
  bgStream: vi.fn(),
  bgUpload: vi.fn()
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string) => fallback ?? key })
}))
vi.mock("@/hooks/useDataTableGeneration", () => {
  // Exercise the real generation request without polling a live job or model.
  const run = (start: (options: object) => Promise<unknown>) => start({})
  return { useDataTableGeneration: () => ({ run, cancel: vi.fn(), isGenerating: false }) }
})

type MediaItem = { id: number; type: string; title: string }
type Request = {
  path: string
  method: string
  body?: { media_types?: string[]; query?: string; fields?: string[]; sources?: unknown[] }
  abortSignal?: AbortSignal
}
const documentTypes = ["document", "pdf", "ebook", "email", "code", "html"]
const doc = { id: 42, type: "pdf", title: "Older PDF" }
const videos = Array.from({ length: 50 }, (_, i) => ({
  id: i + 100,
  type: "video",
  title: `Recent video ${i}`
}))
let library: MediaItem[]
let client: QueryClient

function mount(element = <SourceSelector />) {
  return render(<QueryClientProvider client={client}>{element}</QueryClientProvider>)
}
function api(request: Request) {
  const { pathname, searchParams } = new URL(request.path, "https://fixture.invalid")
  if (pathname === "/api/v1/chats/") return { chats: [{ id: "42", title: "Saved chat" }] }
  if (pathname === "/api/v1/data-tables/generate") return { job_id: 17 }
  if (pathname === "/api/v1/media" || pathname === "/api/v1/media/search") {
    const allowed = request.body?.media_types
    const text = request.body?.query?.toLowerCase()
    const rows = library.filter(
      (item) =>
        (!allowed || allowed.includes(item.type)) &&
        (!text || item.title.toLowerCase().includes(text))
    )
    const perPage = Number(searchParams.get("results_per_page"))
    return {
      items: rows.slice(0, perPage),
      pagination: {
        mode: "page",
        page: 1,
        per_page: perPage,
        total: rows.length,
        has_more: rows.length > perPage
      }
    }
  }
  return []
}
const requests = () => transport.request.mock.calls.map(([request]) => request as Request)
const selected = () =>
  useDataTablesStore.getState().selectedSources.map(({ type, id }) => [type, id])

beforeEach(() => {
  useDataTablesStore.getState().resetStore()
  library = [doc]
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  transport.request.mockReset().mockImplementation(async (request) => api(request))
})
afterEach(() => {
  cleanup()
  client.clear()
  vi.restoreAllMocks()
})

describe("Data Tables source selection and generation", () => {
  it("keeps a prefilled chat, document and RAG query with the same ID through generation and targeted removal", async () => {
    const store = useDataTablesStore.getState()
    await startCreateTableFromChat(
      { id: "42", title: "Saved chat" },
      {
        isOptionsPage: true,
        navigate: vi.fn(),
        resetWizard: store.resetWizard,
        addSource: store.addSource,
        setWizardStep: store.setWizardStep,
        queuePrefill: vi.fn(),
        openOptionsPage: vi.fn()
      }
    )
    const keyWarnings = vi.spyOn(console, "error")
    const picker = mount()
    fireEvent.click(screen.getByText("Documents"))
    const row = (await screen.findByText("Older PDF")).closest("li")!
    fireEvent.click(within(row).getByRole("button", { name: "Add" }))
    fireEvent.click(screen.getByText("RAG Search"))
    const input = screen.getByPlaceholderText(/enter a search query/i)
    for (let i = 0; i < 2; i++) {
      fireEvent.change(input, { target: { value: " 42 " } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
    }
    expect(selected()).toEqual([
      ["chat", "42"],
      ["document", "42"],
      ["rag_query", "42"]
    ])
    expect(screen.getByText("Selected Sources (3)")).toBeVisible()
    picker.unmount()
    const summary = mount(<GenerationPanel />)
    for (const title of ["Saved chat", "Older PDF", 'RAG: "42"'])
      expect(screen.getByText(title)).toBeVisible()
    summary.unmount()
    useDataTablesStore.setState({ tableName: "Extract", prompt: "Make a table" })
    const preview = mount(<TablePreview />)
    await waitFor(() =>
      expect(
        requests().find((req) => req.path === "/api/v1/data-tables/generate")?.body?.sources
      ).toEqual([
        { source_type: "chat", source_id: "42", title: "Saved chat" },
        { source_type: "document", source_id: "42", title: "Older PDF" },
        { source_type: "rag_query", source_id: "42", title: 'RAG: "42"' }
      ])
    )
    preview.unmount()
    mount()
    fireEvent.click(screen.getByText("Documents"))
    const selectedRow = await screen.findByRole("listitem")
    fireEvent.click(within(selectedRow).getByText("Selected"))
    expect(selected()).toEqual([
      ["chat", "42"],
      ["rag_query", "42"]
    ])
    const chatTag = screen.getByText("Saved chat").closest(".ant-tag")!
    fireEvent.click(chatTag.querySelector(".ant-tag-close-icon")!)
    expect(selected()).toEqual([["rag_query", "42"]])
    expect(
      keyWarnings.mock.calls.filter((args) => /same key|unique .*key/i.test(String(args[0])))
    ).toEqual([])
  })

  it("preserves existing stored source records without rewriting their IDs or snapshots", () => {
    const sources = ["document", "chat", "rag_query"].map((source_type) => ({
      source_type,
      source_id: "contains:colon",
      title: source_type,
      snapshot: `Saved ${source_type}`
    }))
    const result = mapApiDetailToUi({
      table: { uuid: "table", name: "Demo", prompt: "Extract", status: "completed", row_count: 0 },
      sources,
      rows: [],
      columns: []
    })
    for (const source of [...result.sources, ...result.sources])
      useDataTablesStore.getState().addSource(source)
    expect(useDataTablesStore.getState().selectedSources).toEqual(
      sources.map((s) => ({
        type: s.source_type,
        id: s.source_id,
        title: s.title,
        snippet: s.snapshot
      }))
    )
  })

  it("browses an older PDF behind 50 newer videos and uses the same bounded filter for text searches", async () => {
    library = [...videos, doc]
    useDataTablesStore.getState().setActiveSourceType("document")
    mount()
    expect(await screen.findByText("Older PDF")).toBeVisible()
    fireEvent.change(screen.getByPlaceholderText("Search..."), { target: { value: "Older" } })
    await waitFor(() =>
      expect(requests().filter((req) => req.body?.query === "Older")).toHaveLength(1)
    )
    const media = requests().filter((req) => req.path.startsWith("/api/v1/media"))
    expect(media).toHaveLength(2)
    for (const req of media) {
      const url = new URL(req.path, "https://fixture.invalid")
      expect([
        req.method,
        url.pathname,
        url.searchParams.get("page"),
        url.searchParams.get("results_per_page")
      ]).toEqual(["POST", "/api/v1/media/search", "1", "50"])
      expect(req.body).toMatchObject({ fields: ["title", "content"], media_types: documentTypes })
      expect(req.abortSignal).toBeInstanceOf(AbortSignal)
    }
  })

  it("shows the empty document state for an all-video library", async () => {
    library = videos
    useDataTablesStore.getState().setActiveSourceType("document")
    mount()
    expect(await screen.findByText(/no items found/i)).toBeVisible()
  })

  it("cancels a pending document request when switching to chats", async () => {
    let release!: (value: unknown) => void
    transport.request.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          release = resolve
        })
    )
    useDataTablesStore.getState().setActiveSourceType("document")
    mount()
    await waitFor(() => expect(requests()).toHaveLength(1))
    const pending = requests()[0]
    fireEvent.click(screen.getByText("Chats"))
    expect(await screen.findByText("Saved chat")).toBeVisible()
    expect(pending.abortSignal?.aborted).toBe(true)
    await act(async () => {
      release({ items: [doc] })
    })
    expect(screen.queryByText("Older PDF")).toBeNull()
  })
})
