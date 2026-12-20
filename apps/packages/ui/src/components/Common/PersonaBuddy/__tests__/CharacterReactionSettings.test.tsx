import React from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { useStoreMessageOption } from "@/store/option"
import { canShareVisualStates } from "@/services/visual-state-permission"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import CharacterReactionSettings from "../CharacterReactionSettings"

const data = vi.hoisted(() => ({
  listPersonaProfiles: vi.fn(),
  getChat: vi.fn(),
  getPersonaProfile: vi.fn(),
  attached: false,
  session: "one",
  owner: {
    kind: "native",
    conversation_id: "c",
    request_scope: {
      userId: 1,
      config: {
        serverUrl: "https://example.test",
        authMode: "multi-user" as const
      }
    },
    validate_lease: () => true
  }
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: data }))
vi.mock("@/hooks/chat/useHistorySelection", () => {
  const current = () => ({
    owner: data.owner,
    view: { conversation_id: "c", view_session_id: data.session }
  })
  return {
    useHistorySelectionContext: () => ({ ...current(), getCurrent: current })
  }
})
vi.mock("@/store/buddy-management", () => ({
  useBuddyManagementStore: (select: (s: typeof data) => unknown) => select(data)
}))
vi.mock("@/services/character-visual-state", () => ({
  subscribeVisualHosts: () => () => {},
  shareableCharacterStates: () => ["happy", "sad-smile"]
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_: string, value: string) => value })
}))
const profile = {
  id: "p",
  name: "Owl",
  buddy_summary: { has_buddy: true, persona_name: "Owl" }
}
const chat = {
  id: "c",
  scope_type: "global",
  character_id: 42,
  assistant_id: "42",
  assistant_kind: "character"
}
const before = useStoreMessageOption.getState()
const shared = () =>
  canShareVisualStates(
    chatDraftOwnerKey(data.owner.request_scope),
    "c",
    "42",
    ["happy", "sad-smile"],
    "gpt-4o-mini"
  )
const view = <CharacterReactionSettings conversationId="c" characterId="42" />
beforeEach(() => {
  data.attached = false
  data.session = "one"
  data.listPersonaProfiles.mockResolvedValue([profile])
  data.getPersonaProfile.mockResolvedValue(profile)
  data.getChat.mockResolvedValue(chat)
  useStoreMessageOption.setState({
    serverChatId: "c",
    serverChatCharacterId: 42,
    serverChatAssistantKind: "character",
    temporaryChat: false,
    selectedModel: "tldw:openai:gpt-4o-mini"
  })
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  useStoreMessageOption.setState(before)
})
async function open() {
  const panel = screen.getByText("Avatar reactions").closest("details")!
  panel.open = true
  fireEvent(panel, new Event("toggle"))
  await screen.findByRole("option", { name: "Owl" })
  fireEvent.change(screen.getByLabelText("Character artwork"), {
    target: { value: "p" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Link artwork" }))
}
it("separates a verified link from sharing and revokes the explicit choice on model change", async () => {
  const page = render(view)
  await open()
  await screen.findByRole("button", { name: "Unlink artwork" })
  expect(data.getPersonaProfile).toHaveBeenCalledWith(
    "p",
    expect.objectContaining({ requestScope: data.owner.request_scope })
  )
  expect(data.getChat).toHaveBeenCalledWith(
    "c",
    expect.objectContaining({ requestScope: data.owner.request_scope })
  )
  expect(shared()).toBe(false)
  expect(screen.getByText(/happy, sad-smile/)).toBeTruthy()
  fireEvent.click(screen.getByRole("checkbox"))
  await screen.findByText(/Native streaming active/)
  expect(shared()).toBe(true)
  act(() =>
    useStoreMessageOption.setState({ selectedModel: "tldw:openai:gpt-4o" })
  )
  expect(shared()).toBe(false)
  fireEvent.click(screen.getByRole("button", { name: "Unlink artwork" }))
  expect(screen.getByRole("button", { name: "Link artwork" })).toBeTruthy()
  page.unmount()
})
it("ignores late verification for another open view", async () => {
  let resolve!: (chat: unknown) => void
  data.getChat.mockReturnValueOnce(
    new Promise((done) => {
      resolve = done
    })
  )
  render(view)
  await open()
  data.session = "another"
  await act(async () => {
    resolve(chat)
  })
  expect(screen.queryByRole("button", { name: "Unlink artwork" })).toBeNull()
  expect(shared()).toBe(false)
})
it("an independent Buddy takes priority and closing a view revokes consent", async () => {
  data.attached = true
  const page = render(view)
  fireEvent.click(screen.getByText("Avatar reactions"))
  expect(screen.queryByLabelText("Character artwork")).toBeNull()
  fireEvent.click(screen.getByRole("checkbox"))
  await screen.findByText(/Native streaming active/)
  expect(shared()).toBe(true)
  page.unmount()
  expect(shared()).toBe(false)
})

it("links the exact saved fork without switching its snapshot to live native Chat", async () => {
  useStoreMessageOption.setState({
    serverChatCharacterId: null,
    serverChatAssistantId: "snapshot:c"
  })
  data.getChat.mockResolvedValueOnce({
    ...chat,
    character_id: null,
    assistant_id: "snapshot:c",
    parent_conversation_id: "source"
  })
  render(
    <CharacterReactionSettings conversationId="c" characterId="snapshot:c" />
  )
  await open()
  await screen.findByRole("button", { name: "Unlink artwork" })
  expect(screen.queryByRole("checkbox")).toBeNull()
})

it("withholds consent for an ambiguous unqualified model", () => {
  data.attached = true
  useStoreMessageOption.setState({ selectedModel: "tldw:gpt-4o-mini" })
  render(view)
  fireEvent.click(screen.getByText("Avatar reactions"))
  expect(screen.queryByRole("checkbox")).toBeNull()
})
