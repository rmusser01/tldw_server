import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { DEFAULT_CHUNKING_OPTIONS } from "@/services/chunking"
import { ChunkingPlayground } from "../index"
import { ChunkingCapabilitiesPanel } from "../ChunkingCapabilitiesPanel"
import { ChunkingTemplatesPanel } from "../ChunkingTemplatesPanel"
import { CompareView } from "../CompareView"
import { MediaSelector } from "../MediaSelector"
import { SaveAsTemplateModal } from "../SaveAsTemplateModal"
import { SplitView } from "../SplitView"

const { request } = vi.hoisted(() => ({
  request: vi.fn<({ path }: { path: string }) => Promise<unknown>>()
}))
vi.mock("@/services/background-proxy", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/background-proxy")>()),
  bgRequest: request
}))
vi.mock("@/hooks/useMediaQuery", () => ({ useDesktop: () => true }))
vi.mock("@/hooks/useDarkmode", () => ({ useDarkMode: () => ({ mode: "light" }) }))
vi.mock("@/hooks/useAntdMessage", () => ({ useAntdMessage: () => ({ error: vi.fn() }) }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string) => fallback ?? key })
}))

const templates = "/api/v1/chunking/templates?include_builtin=true&include_custom=true"
const media = "/api/v1/media?page=1&results_per_page=100"
const failures = new Map<string, Error>()
const clients: QueryClient[] = []

function mount(surface: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  clients.push(client)
  return render(
    <QueryClientProvider client={client}>
      <ConfigProvider virtual={false} theme={{ zeroRuntime: true, token: { motion: false } }}>
        {surface}
      </ConfigProvider>
    </QueryClientProvider>
  )
}

async function expectNotice(copy: string, role: "alert" | "status" = "alert") {
  const notice = await screen.findByRole(role)
  expect(notice).toHaveAttribute("data-ds-component", "Alert")
  expect(notice).toHaveTextContent(copy)
  return notice
}

beforeEach(() => {
  failures.clear()
  request.mockReset().mockImplementation(async ({ path }) => {
    if (failures.has(path)) throw failures.get(path)
    if (path === "/api/v1/chunking/capabilities") {
      return {
        methods: ["words"],
        default_options: DEFAULT_CHUNKING_OPTIONS,
        options_schema: { properties: {} }
      }
    }
    if (path === templates) return { templates: [], total: 0 }
    if (path === media) return { items: [{ id: 1, title: "Fixture article", type: "text" }] }
    if (path === "/api/v1/media/1?include_content=true") return { id: 1, content: {} }
    throw new Error(`Unexpected request: ${path}`)
  })
})

afterEach(() => {
  cleanup()
  clients.splice(0).forEach((client) => client.clear())
})

describe("Chunking Playground design-system feedback", () => {
  it("shows the shared warning and details when OCR backends fail to load", async () => {
    failures.set("/api/v1/ocr/backends", new Error("OCR provider unavailable"))
    mount(<ChunkingPlayground />)
    fireEvent.click(screen.getByText("Upload PDF", { exact: true }))
    fireEvent.click(screen.getByText("PDF Parsing Options"))
    fireEvent.click(screen.getByRole("switch"))

    const warning = await expectNotice("Failed to load OCR backends")
    expect(warning).toHaveTextContent("OCR provider unavailable")
  })

  it("shows the template list warning in Advanced Options", async () => {
    failures.set(templates, new Error("Template list unavailable"))
    mount(<ChunkingPlayground />)
    fireEvent.click(screen.getByText("Advanced Options"))

    await expectNotice("Template list unavailable")
  })

  it("shows the same warning in the templates browser", async () => {
    failures.set(templates, new Error("Template browser unavailable"))
    mount(<ChunkingTemplatesPanel />)

    await expectNotice("Template browser unavailable")
  })

  it("keeps missing capability data informational", async () => {
    mount(<ChunkingCapabilitiesPanel />)

    await expectNotice("No data", "status")
  })

  it("explains that split view requires a PDF", async () => {
    mount(<SplitView pdfUrl={null} chunks={[]} highlightedIndex={null} />)

    await expectNotice("PDF preview is required to use split view.")
  })

  it("shows the media library error with its details", async () => {
    failures.set(media, new Error("Media library unavailable"))
    mount(<MediaSelector onSelect={vi.fn()} />)

    const alert = await expectNotice("Failed to load media library")
    expect(alert).toHaveTextContent("Media library unavailable")
  })

  it("warns without selecting content when the chosen media has no text", async () => {
    const onSelect = vi.fn()
    mount(<MediaSelector onSelect={onSelect} />)
    fireEvent.mouseDown(screen.getByRole("combobox"))
    fireEvent.click(await screen.findByText("Fixture article"))

    await expectNotice("No text content found for this media item")
    expect(onSelect).not.toHaveBeenCalled()
  })

  it("dismisses a comparison error without clearing the other result", async () => {
    failures.set("/api/v1/chunking/chunk_text", new Error("Comparison failed"))
    mount(<CompareView inputText="Sample input" onTextChange={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: /Compare Both$/ }))

    await waitFor(() => expect(screen.getAllByRole("alert")).toHaveLength(2))
    const [left, right] = screen.getAllByRole("alert")
    for (const alert of [left, right]) {
      expect(alert).toHaveAttribute("data-ds-component", "Alert")
      expect(alert).toHaveTextContent("Comparison failed")
    }
    fireEvent.click(within(left).getByRole("button", { name: "Close" }))
    expect(left).not.toBeInTheDocument()
    expect(right).toBeVisible()
  })

  it("dismisses a save error without closing the template dialog or losing the name", async () => {
    failures.set("/api/v1/chunking/templates", new Error("Template could not be saved"))
    const onClose = vi.fn()
    mount(<SaveAsTemplateModal open chunkingOptions={DEFAULT_CHUNKING_OPTIONS} onClose={onClose} />)
    const dialog = screen.getByRole("dialog", { name: "Save as Template" })
    const name = within(dialog).getByPlaceholderText("e.g., my-custom-chunking")
    fireEvent.change(name, { target: { value: "Draft template" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    const alert = await expectNotice("Template could not be saved")
    fireEvent.click(within(alert).getByRole("button", { name: "Close" }))
    expect(alert).not.toBeInTheDocument()
    expect(name).toHaveValue("Draft template")
    expect(onClose).not.toHaveBeenCalled()
  })
})
