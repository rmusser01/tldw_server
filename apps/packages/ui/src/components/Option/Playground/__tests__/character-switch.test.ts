import { describe, expect, it } from "vitest"
import {
  assistantSwitchStartsNewChat,
  type SwitchChat,
  type SwitchHistory
} from "../character-switch"
import type { AssistantSelection } from "@/types/assistant-selection"

const saved: SwitchChat = {
  serverChatId: "c1",
  historyId: "h1",
  temporaryChat: false,
  serverChatMetaLoaded: true,
  serverChatAssistantKind: "character",
  serverChatAssistantId: null,
  serverChatCharacterId: 7
}
const fresh: SwitchChat = {
  serverChatId: null,
  historyId: null,
  temporaryChat: false,
  serverChatMetaLoaded: false,
  serverChatAssistantKind: null,
  serverChatAssistantId: null,
  serverChatCharacterId: null
}
const history: SwitchHistory = { present: true, ownerKind: "native" }
const noOwner: SwitchHistory = { present: true, ownerKind: null }
const pick = (id: string, mode: "tracked" | "overlay"): AssistantSelection => ({
  kind: "character",
  id,
  name: id,
  metadata: { selectionMode: mode }
})

describe("assistantSwitchStartsNewChat", () => {
  it("keeps the chat when the pick is the saved chat's own character", () => {
    expect(assistantSwitchStartsNewChat(pick("7", "tracked"), saved, history)).toBe(false)
  })

  it("starts a new chat for another tracked character in a saved chat", () => {
    expect(assistantSwitchStartsNewChat(pick("8", "tracked"), saved, history)).toBe(true)
  })

  it("keeps the chat for an overlay pick", () => {
    expect(assistantSwitchStartsNewChat(pick("8", "overlay"), saved, history)).toBe(false)
  })

  it("starts a new chat for No character in a saved character chat", () => {
    expect(assistantSwitchStartsNewChat(null, saved, history)).toBe(true)
  })

  it("keeps a fresh unsaved chat", () => {
    expect(assistantSwitchStartsNewChat(pick("8", "tracked"), fresh, noOwner)).toBe(false)
  })

  it("starts a new chat in a temporary chat", () => {
    expect(
      assistantSwitchStartsNewChat(pick("8", "tracked"), { ...fresh, temporaryChat: true }, noOwner)
    ).toBe(true)
  })

  it("starts a new chat when the chat lives only on this device", () => {
    expect(
      assistantSwitchStartsNewChat(pick("8", "tracked"), fresh, { present: true, ownerKind: "local" })
    ).toBe(true)
  })

  it("never starts a new chat for saved settings only", () => {
    expect(
      assistantSwitchStartsNewChat(pick("8", "tracked"), saved, history, { savedSettingsOnly: true })
    ).toBe(false)
  })
})
