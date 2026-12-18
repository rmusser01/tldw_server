import React from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { PlayerPersonaControl } from "../PlayerPersonaControl"
import type { PlayerLibrary } from "@/services/player-personas"

const mocks = vi.hoisted(() => ({
  read: vi.fn(),
  save: vi.fn(),
  update: vi.fn(),
  current: vi.fn(),
  settings: {} as Record<string, string>,
  file: vi.fn()
}))
vi.mock("@/services/player-personas", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/player-personas")>()),
  readPlayerLibrary: mocks.read,
  savePlayerLibrary: mocks.save,
  watchPlayerLibrary: () => () => {},
  importPlayerProfiles: mocks.file
}))
vi.mock("@/services/chat-settings", () => ({ readServerChatSettings: async () => mocks.settings }))
const captureTarget = () => ({ validate_lease: mocks.current })
vi.mock("@/hooks/chat/useChatSettingsRecord", () => ({
  useChatSettingsRecord: () => ({
    target: {
      draftAddress: { kind: "fresh", id: "d", scope: { type: "global" }, temporary: false }
    },
    settings: mocks.settings,
    updateSettings: mocks.update,
    isReady: true,
    mode: "ordinary",
    isCurrent: mocks.current,
    captureTarget
  })
}))
const props = {
  characterId: "42",
  characterName: "Mira",
  historyId: null,
  serverChatId: "chat-1",
  ownerKey: "a".repeat(64)
}
const jo = { id: "f5c120ed-eda5-4111-b7e5-bb41c021ab41", name: "Jo", description: "Sailor" }
const ren = { id: "1c2e49da-355b-4163-8dae-3dac5c4a2095", name: "Ren", description: "Engineer" }
const library: PlayerLibrary = {
  profiles: [jo, ren],
  characters: { "42": ren.id },
  defaultId: jo.id,
  revision: "first"
}
beforeEach(() => {
  vi.clearAllMocks()
  mocks.read.mockResolvedValue(library)
  mocks.update.mockImplementation(async (patch) => patch)
  mocks.current.mockReturnValue(true)
  mocks.settings = { roleplayPlayerName: "Alex", roleplayPlayerDescription: "Botanist" }
})
afterEach(cleanup)
const manage = async () =>
  fireEvent.click(await screen.findByRole("button", { name: "Manage player" }))
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
it("keeps an imported player until the current default is explicitly applied", async () => {
  render(<PlayerPersonaControl {...props} />)
  expect(await screen.findByText("Alex")).toBeVisible()
  await manage()
  expect(mocks.update).not.toHaveBeenCalled()
  click("Use current default (Ren)")
  await waitFor(() =>
    expect(mocks.update).toHaveBeenCalledWith({
      roleplayPlayerName: "Ren",
      roleplayPlayerId: ren.id,
      roleplayPlayerDescription: "Engineer"
    })
  )
  expect(mocks.save).not.toHaveBeenCalled()
})
it("can override a character default for only one fresh draft and undo it", async () => {
  render(<PlayerPersonaControl {...props} serverChatId={null} />)
  expect(await screen.findByText("Character default")).toBeVisible()
  await manage()
  fireEvent.change(screen.getByLabelText("Player profile"), { target: { value: jo.id } })
  click("Pin to this chat")
  await screen.findByText("This draft")
  await manage()
  click("Use current default (Ren)")
  await screen.findByText("Character default")
  expect(mocks.update).not.toHaveBeenCalled()
  expect(mocks.save).not.toHaveBeenCalled()
})
it("retains the editor for a failed write and sends only the reviewed fields", async () => {
  mocks.update.mockRejectedValueOnce(new Error("network"))
  render(<PlayerPersonaControl {...props} />)
  await manage()
  fireEvent.change(screen.getByLabelText("Player profile"), { target: { value: jo.id } })
  click("Pin to this chat")
  expect(await screen.findByRole("alert")).toHaveTextContent(/could not confirm/i)
  expect(screen.getByLabelText("Player profile")).toHaveValue(jo.id)
  click("Pin to this chat")
  await waitFor(() => expect(mocks.update).toHaveBeenCalledTimes(2))
  expect(mocks.update).toHaveBeenLastCalledWith({
    roleplayPlayerName: "Jo",
    roleplayPlayerId: jo.id,
    roleplayPlayerDescription: "Sailor"
  })
})
it("reviews an import before saving and allows cancellation", async () => {
  mocks.file.mockResolvedValue([jo])
  render(<PlayerPersonaControl {...props} />)
  await manage()
  fireEvent.change(screen.getByLabelText("Import SillyTavern personas"), {
    target: { files: [new File(["{}"], "file.json")] }
  })
  await screen.findByRole("button", { name: "Import 1 profile" })
  click("Cancel")
  expect(mocks.save).not.toHaveBeenCalled()
  expect(mocks.update).not.toHaveBeenCalled()
})
it("changes the default for future chats without changing a saved player", async () => {
  render(<PlayerPersonaControl {...props} />)
  await manage()
  fireEvent.change(screen.getByLabelText("Player profile"), { target: { value: jo.id } })
  click("Use for new chats with Mira")
  await waitFor(() =>
    expect(mocks.save).toHaveBeenCalledWith(
      props.ownerKey,
      { ...library, characters: { "42": jo.id } },
      expect.any(Function)
    )
  )
  expect(mocks.update).not.toHaveBeenCalled()
})
it("rejects a write if navigation invalidates the target", async () => {
  render(<PlayerPersonaControl {...props} />)
  await manage()
  mocks.current.mockReturnValue(false)
  click("Pin to this chat")
  expect(mocks.update).not.toHaveBeenCalled()
  expect(mocks.save).not.toHaveBeenCalled()
})
it("can release a draft pin matching today's default before choosing a different default", async () => {
  render(<PlayerPersonaControl {...props} serverChatId={null} />)
  await manage()
  click("Pin to this chat")
  await screen.findByText("This draft")
  await manage()
  click("Use current default (Ren)")
  await screen.findByText("Character default")
})
it("offers an explicit reset to User when there is no local profile", async () => {
  mocks.read.mockResolvedValueOnce({ profiles: [], characters: {} })
  render(<PlayerPersonaControl {...props} />)
  await manage()
  click("Use current default (User)")
  await waitFor(() =>
    expect(mocks.update).toHaveBeenCalledWith({
      roleplayPlayerId: "",
      roleplayPlayerName: "User",
      roleplayPlayerDescription: ""
    })
  )
})
it("saves a new local player without replacing a saved chat's player", async () => {
  render(<PlayerPersonaControl {...props} />)
  await manage()
  click("New player")
  fireEvent.change(screen.getByLabelText("Player name"), { target: { value: "Ash" } })
  fireEvent.change(screen.getByLabelText(/Description sent/), { target: { value: "Pilot" } })
  click("Save profile")
  await waitFor(() =>
    expect(mocks.save).toHaveBeenCalledWith(
      props.ownerKey,
      expect.objectContaining({
        profiles: [jo, ren, expect.objectContaining({ name: "Ash", description: "Pilot" })],
        revision: "first"
      }),
      expect.any(Function)
    )
  )
  expect(mocks.update).not.toHaveBeenCalled()
})
