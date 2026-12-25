import React from "react"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { expect, it, vi } from "vitest"
import { Sidebar } from "../Sidebar"
import { PageAssistDatabase } from "@/db/dexie/chat"
import { getHistoriesWithMetadata } from "@/db/dexie/helpers"

const state = vi.hoisted(() => ({
  select: vi.fn(),
  chat: { id: "server", title: "Server conversation" },
}))
vi.mock("@/hooks/useServerChatHistory", () => ({
  useServerChatHistory: () => ({ data: [state.chat], status: "success" }),
}))
vi.mock("@/hooks/chat/useSelectServerChat", () => ({ useSelectServerChat: () => state.select }))
vi.mock("@/hooks/chat/useClearChat", () => ({ useClearChat: () => vi.fn() }))
vi.mock("@/hooks/useLoadLocalConversation", () => ({ useLoadLocalConversation: () => vi.fn() }))
vi.mock("@/hooks/useConnectionState", () => ({ useConnectionState: () => ({ isConnected: false }) }))
vi.mock("@/components/Common/confirm-danger", () => ({ useConfirmDanger: () => vi.fn() }))
vi.mock("@/components/Folders", () => ({ FolderToolbar: () => null, FolderTree: () => null }))
vi.mock("@/components/Sidepanel/Chat/ModeToggle", () => ({ ModeToggle: () => null }))
vi.mock("@/db/dexie/helpers", async (original) => ({
  ...(await original<typeof import("@/db/dexie/helpers")>()),
  getHistoriesWithMetadata: vi.fn().mockResolvedValue(new Map()),
}))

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
  const chat = await screen.findByRole("button", { name: /Server conversation/ })
  chat.focus()
  await userEvent.keyboard("{Enter}")
  expect(state.select).toHaveBeenCalledWith(state.chat)
  expect(close).toHaveBeenCalledOnce()
  expect(screen.queryByText("Local chat")).toBeNull()
  expect(localPage).not.toHaveBeenCalled()
  expect(getHistoriesWithMetadata).not.toHaveBeenCalled()
})
