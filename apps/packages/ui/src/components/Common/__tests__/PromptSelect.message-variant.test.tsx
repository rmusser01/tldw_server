/**
 * Insert saved prompt (Stage 2): PromptSelect's message-only mode fills the
 * draft and never touches the chat's instructions. The default mode, which
 * the side panel uses, keeps its instruction groups and actions.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import {
  buildFakeServerPrompt,
  createFakePromptsApi
} from "@/services/__tests__/server-prompts-api-fixture"
import { useStoreMessageOption } from "@/store/option"
import { dispatchOpenPromptSelect } from "@/utils/prompt-select-events"
import { PromptSelect } from "../PromptSelect"

const mocks = vi.hoisted(() => ({
  config: { serverUrl: "http://fixture.localhost", authMode: "multi-user", accessToken: "synthetic-unit-token" },
  ownerView: vi.fn(),
  bgRequest: vi.fn(),
  getAllPrompts: vi.fn(async () => [] as unknown[]),
  getPromptById: vi.fn(async () => undefined),
  upsertServerLibraryPromptCopy: vi.fn(async () => ({ id: "owned-system-copy" }))
}))

vi.mock("@/hooks/usePromptLocalAuthority", () => ({
  usePromptLocalAuthority: () => ({
    ownerId: "recipe-owner:sha256:" + "a".repeat(64), ready: true, boundaryKey: "message-variant-fixture"
  })
}))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({ config: mocks.config, authorityLoading: false })
}))
vi.mock("@/services/tldw/direct-browser-config", () => ({
  resolveDirectBrowserConfig: async () => mocks.config
}))
vi.mock("@/services/recipe-persistence-uncertainty", async (original) => ({
  ...(await original<typeof import("@/services/recipe-persistence-uncertainty")>()),
  resolveRecipePersistenceOwnerView: () => mocks.ownerView()
}))
vi.mock("@/services/api-send", () => ({
  apiSend: async (payload: any) => ({ ok: true, status: 200, data: await mocks.bgRequest(payload) })
}))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))
vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
  return { useTranslation: () => ({ t: (...args: Parameters<typeof i18n.t>) => i18n.t(...args) }) }
})
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => React.useState(defaultValue)
}))
vi.mock("@/db/dexie/helpers", () => ({
  updatePrompt: vi.fn(),
  markPromptSyncError: vi.fn(),
  getAllPrompts: mocks.getAllPrompts,
  getSharedLocalPrompts: async () => [],
  getPromptById: mocks.getPromptById,
  upsertServerLibraryPromptCopy: mocks.upsertServerLibraryPromptCopy
}))

const LOCAL_PROMPTS = [
  { id: "fav-1", title: "Favorite ask", content: "Explain like I'm new", is_system: false, favorite: true, createdAt: 1 },
  { id: "sys-1", title: "Terse rules", content: "Be terse.", system_prompt: "Be terse.", is_system: true, createdAt: 2 },
  { id: "sys-2", title: "Review rules", content: "Review carefully.", system_prompt: "Review carefully.", user_prompt: "Review this diff", is_system: true, createdAt: 3 },
  { id: "quick-1", title: "Summarize", content: "Summarize this", is_system: false, createdAt: 4 },
  // The full-page editor saves a prompt without system text as system_prompt: "".
  { id: "edited-1", title: "Edge cases", content: "List the edge cases", system_prompt: "", is_system: false, createdAt: 5 }
]

const isMenuOpen = () => {
  const popup = screen.queryByRole("menu")?.closest(".ant-dropdown")
  if (!popup) return false
  return !Array.from(popup.classList).some(
    (name) => name === "ant-dropdown-hidden" || name.endsWith("-leave")
  )
}

const renderPicker = (extra: Partial<React.ComponentProps<typeof PromptSelect>> = {}) => {
  const props = {
    selectedSystemPrompt: "sys-1",
    systemPrompt: "Keep answers short.",
    setSystemPrompt: vi.fn(),
    setSelectedSystemPrompt: vi.fn(),
    setSelectedQuickPrompt: vi.fn((value?: string) =>
      useStoreMessageOption.getState().setSelectedQuickPrompt(value ?? null)
    ),
    ...extra
  }
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <PromptSelect {...props} />
    </QueryClientProvider>
  )
  return props
}

const openFromEvent = async () => {
  await act(async () => {
    dispatchOpenPromptSelect({ source: "test" })
  })
  await waitFor(() => expect(isMenuOpen()).toBe(true))
  return screen.getByRole("menu")
}

describe("PromptSelect message variant", { timeout: 60_000 }, () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useStoreMessageOption.getState().startNewChatDraft(false)
    mocks.ownerView.mockResolvedValue({
      ownerId: "recipe-owner:sha256:" + "a".repeat(64), authorizationRevision: "message-variant-fixture"
    })
    mocks.getAllPrompts.mockResolvedValue(LOCAL_PROMPTS)
    const api = createFakePromptsApi([
      buildFakeServerPrompt(7, { name: "Server rules", system_prompt: "Follow the house style.", user_prompt: "Draft the reply" }),
      buildFakeServerPrompt(8, { name: "Server ask", user_prompt: "List the risks" })
    ])
    mocks.bgRequest.mockImplementation(async (request) => api.handle(request) ?? {})
  })

  it("message variant lists every saved prompt and no instruction actions", async () => {
    renderPicker({ variant: "message" })
    const menu = await openFromEvent()
    for (const name of ["Favorite ask", "Terse rules", "Review rules", "Summarize", "Server rules", "Server ask"]) {
      expect(await within(menu).findByRole("menuitem", { name: new RegExp(name) })).toBeInTheDocument()
    }
    expect(within(menu).getByText("Favorites")).toBeInTheDocument()
    expect(within(menu).getByText("Saved prompts")).toBeInTheDocument()
    expect(within(menu).queryByText("System prompts")).not.toBeInTheDocument()
    expect(within(menu).queryByText("Quick prompts")).not.toBeInTheDocument()
    for (const action of ["Edit system prompt", "Edit current system prompt", "Clear current system prompt"]) {
      expect(within(menu).queryByRole("menuitem", { name: action })).not.toBeInTheDocument()
    }
    expect(within(menu).getAllByRole("menuitem", { name: /Favorite ask/ })).toHaveLength(1)
    expect(menu.querySelector(".ant-dropdown-menu-item-selected")).toBeNull()
  })

  it("message variant never changes the instructions", async () => {
    const user = userEvent.setup()
    const props = renderPicker({ variant: "message" })

    await user.click(await within(await openFromEvent()).findByRole("menuitem", { name: /Terse rules/ }))
    await waitFor(() => expect(props.setSelectedQuickPrompt).toHaveBeenLastCalledWith("Be terse."))

    await user.click(await within(await openFromEvent()).findByRole("menuitem", { name: /Review rules/ }))
    await waitFor(() => expect(props.setSelectedQuickPrompt).toHaveBeenLastCalledWith("Review this diff"))

    await user.click(await within(await openFromEvent()).findByRole("menuitem", { name: /Server rules/ }))
    await waitFor(() => expect(props.setSelectedQuickPrompt).toHaveBeenLastCalledWith("Draft the reply"))

    expect(props.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(props.setSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.upsertServerLibraryPromptCopy).not.toHaveBeenCalled()
  })

  it("message variant inserts the main text when the system text is empty", async () => {
    const user = userEvent.setup()
    const props = renderPicker({ variant: "message" })
    await user.click(await within(await openFromEvent()).findByRole("menuitem", { name: /Edge cases/ }))
    await waitFor(() => expect(props.setSelectedQuickPrompt).toHaveBeenLastCalledWith("List the edge cases"))
  })

  it("hidden trigger opens on the event with its search and closes on an outside click", async () => {
    const user = userEvent.setup()
    renderPicker({ variant: "message", hiddenTrigger: true })
    expect(screen.queryByTestId("chat-prompt-select")).toBeNull()

    await act(async () => {
      dispatchOpenPromptSelect({ source: "test", search: "Summ" })
    })
    await waitFor(() => expect(isMenuOpen()).toBe(true))
    expect(screen.getByPlaceholderText("Search prompts...")).toHaveValue("Summ")
    expect(await screen.findByRole("menuitem", { name: /Summarize/ })).toBeInTheDocument()
    expect(screen.queryByRole("menuitem", { name: /Terse rules/ })).toBeNull()

    await user.click(document.body)
    await waitFor(() => expect(isMenuOpen()).toBe(false))
  })

  it("default variant keeps the instruction groups and actions", async () => {
    renderPicker()
    const menu = await openFromEvent()
    expect(await within(menu).findByText("System prompts")).toBeInTheDocument()
    expect(within(menu).getByText("Quick prompts")).toBeInTheDocument()
    expect(within(menu).getByRole("menuitem", { name: "Edit system prompt" })).toBeInTheDocument()
    expect(within(menu).getByRole("menuitem", { name: "Clear current system prompt" })).toBeInTheDocument()
    expect(menu.querySelector(".ant-dropdown-menu-item-selected")).not.toBeNull()
    expect(screen.getByTestId("chat-prompt-select")).toBeInTheDocument()
  })

  it("moves past the selected prompt with the arrow keys", async () => {
    renderPicker()
    const menu = await openFromEvent()
    await within(menu).findByText("System prompts")
    const items = within(menu).getAllByRole("menuitem")
    // The antd menu skips items without a layout box, which jsdom never gives.
    for (const item of items) Object.defineProperty(item, "offsetParent", { value: item.parentElement })
    const selected = items.findIndex(item => item.classList.contains("ant-dropdown-menu-item-selected"))
    act(() => items[selected].focus())
    fireEvent.keyDown(items[selected], { key: "ArrowDown", keyCode: 40 })
    await waitFor(() => expect(items[selected + 1]).toHaveFocus())
    fireEvent.keyDown(items[selected + 1], { key: "ArrowDown", keyCode: 40 })
    await waitFor(() => expect(items[selected + 2]).toHaveFocus())
  })
})
