import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { Sidebar } from "../Sidebar"
import { PageAssistDatabase } from "@/db/dexie/chat"
import { getHistoriesWithMetadata } from "@/db/dexie/helpers"

const state = vi.hoisted(() => ({
  select: vi.fn(),
  history: vi.fn(),
  retry: vi.fn(),
  connected: true,
  chat: { id: "server", title: "Server conversation" },
}))
vi.mock("@/hooks/useServerChatHistory", () => ({
  useServerChatHistory: state.history,
}))
vi.mock("@/hooks/chat/useSelectServerChat", () => ({ useSelectServerChat: () => state.select }))
vi.mock("@/hooks/chat/useClearChat", () => ({ useClearChat: () => vi.fn() }))
vi.mock("@/hooks/useLoadLocalConversation", () => ({ useLoadLocalConversation: () => vi.fn() }))
vi.mock("@/hooks/useConnectionState", () => ({ useConnectionState: () => ({ isConnected: state.connected }) }))
vi.mock("@/components/Common/confirm-danger", () => ({ useConfirmDanger: () => vi.fn() }))
vi.mock("@/components/Folders", () => ({ FolderToolbar: () => null, FolderTree: () => null }))
vi.mock("@/components/Sidepanel/Chat/ModeToggle", () => ({ ModeToggle: () => null }))
vi.mock("@/db/dexie/helpers", async (original) => ({
  ...(await original<typeof import("@/db/dexie/helpers")>()),
  getHistoriesWithMetadata: vi.fn().mockResolvedValue(new Map()),
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, initial: unknown) => React.useState(initial)
}))
vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const { default: common } = await import("@/assets/locale/en/common.json")
  const instance = createInstance()
  await instance.init({ lng: "en", resources: { en: { common } }, interpolation: { escapeValue: false } })
  return { useTranslation: () => ({ t: instance.t.bind(instance) }) }
})

beforeEach(() => {
  vi.clearAllMocks()
  state.connected = true
  state.history.mockReturnValue({ data: [state.chat], status: "success" })
})

const renderHistory = () => render(
  <MemoryRouter>
    <QueryClientProvider client={new QueryClient()}>
      <Sidebar isOpen onClose={vi.fn()} />
    </QueryClientProvider>
  </MemoryRouter>
)

it("opens and selects a server chat without reading hidden local histories or excerpts", async () => {
  const localPage = vi.spyOn(PageAssistDatabase.prototype, "getChatHistoriesPaginatedOptimized")
    .mockResolvedValue({ histories: [], hasMore: false })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  // A different consumer can already have populated this shared query key.
  client.setQueryData(["fetchChatHistory", ""], {
    pageParams: [undefined],
    pages: [{ groups: [{ label: "older", items: [{ id: "local", title: "Local chat" }] }], hasMore: false }],
  })
  const close = vi.fn()
  render(
    <MemoryRouter>
      <QueryClientProvider client={client}><Sidebar isOpen onClose={close} /></QueryClientProvider>
    </MemoryRouter>,
  )
  const chat = await screen.findByRole("button", { name: /^Server conversation/ })
  chat.focus()
  await userEvent.keyboard("{Enter}")
  expect(state.select).toHaveBeenCalledWith(state.chat)
  expect(close).toHaveBeenCalledOnce()
  expect(screen.queryByText("Local chat")).toBeNull()
  expect(localPage).not.toHaveBeenCalled()
  expect(getHistoriesWithMetadata).not.toHaveBeenCalled()
})

it("keeps the current history while the user composes a search", async () => {
  renderHistory()
  const input = screen.getByRole("textbox", { name: "Find chats" })
  fireEvent.compositionStart(input)
  fireEvent.change(input, { target: { value: "とう" } })
  expect(input).toHaveValue("とう")
  expect(screen.queryByRole("button", { name: "Clear search" })).toBeNull()
  fireEvent.change(input, { target: { value: "東京" } })
  fireEvent.compositionEnd(input)
  await waitFor(() => expect(state.history).toHaveBeenLastCalledWith("東京", expect.objectContaining({ mode: "search" })))
})

it("searches message text on the server and explains a match under an untitled chat", async () => {
  state.history.mockImplementation((_query: string, options?: { mode: string }) => ({
    status: "success",
    data: options?.mode === "search" ? [{
      id: "chat", title: "  ", state: "non-viable",
      match_snippet: "**Project** [orchid](https://example.org)"
    }] : []
  }))
  renderHistory()
  const search = screen.getByRole("textbox", { name: "Find chats" })
  await userEvent.type(search, "orchid")
  const row = await screen.findByRole("button", { name: /Untitled chat.*Project orchid.*Not viable/ })
  expect(row).toHaveTextContent("Project orchid (https://example.org)")
  expect(row).not.toHaveTextContent(/\*\*|\[orchid\]|non-viable/)
  expect(state.history).toHaveBeenLastCalledWith("orchid", expect.objectContaining({ mode: "search" }))
  screen.getByRole("button", { name: "Clear search" }).focus()
  await userEvent.keyboard("{Enter}")
  expect(search).toHaveFocus()
  await waitFor(() => expect(row).not.toBeInTheDocument())
  expect(state.history).toHaveBeenLastCalledWith("", expect.objectContaining({ mode: "overview" }))
})

it("keeps focus on the named pin when a chat moves and does not open it", async () => {
  state.history.mockReturnValue({ status: "success", data: [state.chat, { id: "b", title: "Budget" }] })
  renderHistory()
  const pin = screen.getByRole("button", { name: "Pin Budget", pressed: false })
  pin.focus()
  await userEvent.keyboard("{Enter}")
  const pressed = screen.getByRole("button", { name: "Pin Budget", pressed: true })
  expect(pressed).toHaveFocus()
  expect(screen.getAllByRole("button", { name: /^Pin / })[0]).toBe(pressed)
  await userEvent.keyboard(" ")
  expect(screen.getByRole("button", { name: "Pin Budget", pressed: false })).toHaveFocus()
  expect(state.select).not.toHaveBeenCalled()
})

it("offers retry with plain guidance when server history fails", async () => {
  state.history.mockReturnValue({
    status: "error", error: { status: 429, message: "internal_rate_limit" }, refetch: state.retry
  })
  renderHistory()
  expect(screen.getByRole("alert")).toHaveTextContent("Could not load server chats. Wait a moment and try again.")
  await userEvent.click(screen.getByRole("button", { name: "Retry" }))
  expect(state.retry).toHaveBeenCalledOnce()
})

it("explains a disconnected pending query instead of showing a permanent loader", () => {
  state.connected = false
  state.history.mockReturnValue({ status: "pending", isLoading: false })
  renderHistory()
  expect(screen.getByRole("status")).toHaveTextContent("Connect to your server to see your chats.")
  expect(screen.queryByRole("button", { name: "Retry" })).toBeNull()
})
