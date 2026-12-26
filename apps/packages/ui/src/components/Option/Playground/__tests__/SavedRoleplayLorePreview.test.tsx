import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { useStoreMessageOption } from "@/store/option"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { SavedRoleplayLorePreview } from "../SavedRoleplayLorePreview"

const fixture = vi.hoisted(() => ({
  request: vi.fn(),
  valid: true,
  signal: new AbortController().signal
}))
vi.mock("@/services/background-proxy", async (load) => ({
  ...(await load<typeof import("@/services/background-proxy")>()),
  bgRequest: fixture.request
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("@/hooks/chat/useHistorySelection", () => ({
  useHistorySelectionContext: () => ({
    getCurrent: () => source,
    getSignal: () => fixture.signal,
    fence: () => () => fixture.valid
  })
}))

const requestScope = {
  config: { serverUrl: "https://character.example", authMode: "multi-user" },
  userId: 7 as number | null
}

const source = {
  status: "ready",
  bookmarkScope: {},
  capture: {
    status: "captured",
    snapshot: { nodes: [], fences: { conversation: "3", history: "1", settings: "2" } },
    view: { cursor: { kind: "empty" } }
  },
  owner: {
    kind: "native",
    scope: { type: "global" },
    conversation_id: "saved",
    request_scope: requestScope,
    validate_lease: () => fixture.valid
  }
}
const response = {
  chat_id: "saved",
  character_id: 4,
  message_count: 0,
  saved_native_lore_fences: { ...source.capture.snapshot.fences },
  warnings: ["Saved native lore only; other prompt sections are not included."],
  sections: [
    {
      name: "lorebook",
      content: "Private text",
      tokens_effective: 3,
      truncated: false
    }
  ]
}

const initial = useStoreMessageOption.getState()
afterEach(() => {
  useStoreMessageOption.setState(initial, true)
  fixture.valid = true
  source.owner.request_scope = requestScope
  fixture.request.mockReset()
})

function show() {
  useStoreMessageOption.setState({
    serverChatId: "saved",
    serverChatAssistantKind: "character",
    serverChatCharacterId: 4,
    temporaryChat: false
  })
  const view = render(<SavedRoleplayLorePreview />)
  expect(fixture.request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole("button", { name: "Check saved lore" }))
  return view
}

it("checks saved history on the bound server without sending draft text or showing private lore", async () => {
  fixture.request.mockResolvedValue(response)
  show()
  expect(await screen.findByText(/matched saved lore/i)).toBeInTheDocument()
  expect(screen.queryByText(/Private text/)).toBeNull()
  const [{ path, method }] = fixture.request.mock.calls[0]
  expect(isServicePromptRequestPath(path, method)).toBe(true)
  expect(isServicePromptRequestPath(path, "GET")).toBe(false)
  expect(isServicePromptRequestPath(path.replace("global", "workspace"), method)).toBe(false)
  expect(isServicePromptRequestPath(path + "&workspace_id=1", method)).toBe(false)
  expect(isServicePromptRequestPath(path.replace("saved", "saved%2Fother"), method)).toBe(false)
  expect(fixture.request).toHaveBeenCalledWith(
    expect.objectContaining({
      path: expect.stringContaining("/api/v1/chats/saved/prompt-preview"),
      headers: expect.objectContaining({ "X-TLDW-Expected-User-ID": "7" }),
      servicePromptConfig: expect.objectContaining({ expectedUserId: 7 }),
      body: { saved_native_lore: true, limit: 1000 },
      abortSignal: fixture.signal
    })
  )
})

it("uses the captured single-user scope when the principal has no numeric ID", async () => {
  const config = {
    serverUrl: "https://character.example",
    authMode: "single-user",
    authSource: "cookie-session"
  }
  source.owner.request_scope = { config, userId: null }
  fixture.request.mockResolvedValue(response)
  show()
  expect(await screen.findByText(/matched saved lore/i)).toBeInTheDocument()
  expect(fixture.request).toHaveBeenCalledWith(
    expect.objectContaining({
      servicePromptConfig: { ...config, expectedUserId: null },
      headers: { "Content-Type": "application/json" }
    })
  )
})

it("does not read a multi-user history without its principal", () => {
  source.owner.request_scope = { ...requestScope, userId: null }
  show()
  expect(screen.getByRole("button", { name: "Check saved lore" })).toBeDisabled()
  expect(fixture.request).not.toHaveBeenCalled()
})

it("uses the typed snapshot evidence independently of warning wording", async () => {
  fixture.request.mockResolvedValue({ ...response, warnings: [] })
  show()
  expect(await screen.findByText(/matched saved lore/i)).toBeInTheDocument()
})

it.each([
  { saved_native_lore_fences: undefined },
  { saved_native_lore_fences: { ...response.saved_native_lore_fences, history: "4" } },
  { saved_native_lore_fences: { ...response.saved_native_lore_fences, settings: "3" } },
  { saved_native_lore_fences: { ...response.saved_native_lore_fences, conversation: "4" } },
  { chat_id: "other" },
  { character_id: 9 },
  { message_count: 1 },
  { sections: [] }
])(
  "leaves generic, foreign or incomplete previews unconfirmed (%j)",
  async (change) => {
    fixture.request.mockResolvedValue({ ...response, ...change })
    show()
    expect(
      await screen.findByText(/could not confirm saved lore/i)
    ).toBeInTheDocument()
  }
)

it("reports no matches for this history without claiming there are no books", async () => {
  fixture.request.mockResolvedValue({
    ...response,
    sections: [{ ...response.sections[0], tokens_effective: 0, content: "" }]
  })
  show()
  expect(await screen.findByText(/No saved lore matched/i)).toBeInTheDocument()
})

it("drops late results when the captured view retires", async () => {
  let release!: (value: unknown) => void
  fixture.request.mockReturnValue(
    new Promise((resolve) => {
      release = resolve
    })
  )
  const view = show()
  fixture.valid = false
  await act(async () => {
    release(response)
  })
  view.rerender(<SavedRoleplayLorePreview />)
  expect(screen.queryByText(/matched saved lore/i)).toBeNull()
})
