import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"

import { useAudiobookStudioStore } from "@/store/audiobook-studio"
import { ImportFromKnowledgeBase } from "../ContentInput/ImportFromKnowledgeBase"
import { TextEditor } from "../ContentInput/TextEditor"

const { request } = vi.hoisted(() => ({
  request: vi.fn<({ path }: { path: string }) => Promise<unknown>>()
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/components/Common/Markdown", () => ({ default: () => null }))

const i18n = createInstance()
const clients: QueryClient[] = []
const { chapters, rawContent } = useAudiobookStudioStore.getState()

function mount(surface: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  clients.push(client)
  render(
    <I18nextProvider i18n={i18n}>
      <QueryClientProvider client={client}>
        <ConfigProvider virtual={false} theme={{ zeroRuntime: true, token: { motion: false } }}>
          {surface}
        </ConfigProvider>
      </QueryClientProvider>
    </I18nextProvider>
  )
}

function mountImport() {
  const onImport = vi.fn()
  const onClose = vi.fn()
  mount(<ImportFromKnowledgeBase open onImport={onImport} onClose={onClose} />)
  const dialog = within(screen.getByRole("dialog", { name: "Import from Knowledge Base" }))
  return { dialog, onImport, onClose }
}

beforeAll(async () => {
  await i18n.init({ lng: "en", resources: { en: { audiobook: {}, common: {} } } })
})

beforeEach(() => {
  request.mockReset().mockImplementation(async ({ path }) => {
    if (path === "/api/v1/media?page=1&results_per_page=100") {
      return {
        items: [
          { id: 1, title: "Empty article", type: "text" },
          { id: 2, title: "Narration source", type: "text" }
        ]
      }
    }
    if (path === "/api/v1/media/1?include_content=true") return { id: 1, content: {} }
    if (path === "/api/v1/media/2?include_content=true") {
      return { id: 2, title: "Narration source", content: { text: "Ready to narrate." } }
    }
    throw new Error(`Unexpected media request: ${path}`)
  })
})

afterEach(() => {
  cleanup()
  clients.splice(0).forEach((client) => client.clear())
  useAudiobookStudioStore.setState({ chapters, rawContent })
})

describe("Audiobook Studio content-input feedback", () => {
  it("puts the existing-chapter count and replacement hint in a polite shared notice", () => {
    useAudiobookStudioStore.setState({
      rawContent: "# Chapter\n\nDraft narration.",
      chapters: ["first", "second"].map((id, order) => ({
        id, order, title: id, content: "Existing narration", voiceConfig: {}, status: "pending"
      }))
    })
    mount(<TextEditor />)

    const notice = screen.getByRole("status")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveAttribute("aria-live", "polite")
    expect(notice).toHaveTextContent("You have 2 chapters. Splitting again will replace them.")
    expect(screen.getByRole("button", { name: "Split into chapters" })).toBeEnabled()
  })

  it("shows the shared media-library error and keeps import disabled", async () => {
    request.mockRejectedValue(new Error("The media service is unavailable"))
    const { dialog } = mountImport()

    const error = await dialog.findByRole("alert")
    expect(error).toHaveAttribute("data-ds-component", "Alert")
    expect(error).toHaveTextContent("Failed to load media library")
    expect(error).toHaveTextContent("The media service is unavailable")
    expect(dialog.getByRole("button", { name: "Import Content" })).toBeDisabled()
  })

  it("shows the shared no-text warning and allows importing a different item", async () => {
    const { dialog, onImport, onClose } = mountImport()
    fireEvent.mouseDown(dialog.getByRole("combobox"))
    fireEvent.click(await screen.findByText("Empty article"))

    const warning = await dialog.findByRole("alert")
    expect(warning).toHaveAttribute("data-ds-component", "Alert")
    expect(warning).toHaveTextContent("No text content found for this media item")
    expect(dialog.getByRole("button", { name: "Import Content" })).toBeDisabled()
    expect(onImport).not.toHaveBeenCalled()

    fireEvent.mouseDown(dialog.getByRole("combobox"))
    fireEvent.click(await screen.findByText("Narration source"))
    expect(await dialog.findByText("Ready to narrate.")).toBeVisible()
    expect(warning).not.toBeInTheDocument()
    fireEvent.click(dialog.getByRole("button", { name: "Import Content" }))
    expect(onImport).toHaveBeenCalledExactlyOnceWith("Ready to narrate.", "Narration source")
    expect(onClose).toHaveBeenCalledOnce()
  })
})
