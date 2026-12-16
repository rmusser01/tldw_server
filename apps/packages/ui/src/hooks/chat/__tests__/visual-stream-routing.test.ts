import { afterEach, expect, it } from "vitest"
import { useStoreMessageOption } from "@/store/option"
import { permitVisualStates } from "@/services/visual-state-permission"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { shouldResumeRoleplay } from "../roleplay-resume-source"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import type { HistorySelectionController } from "../useHistorySelection"

const before = useStoreMessageOption.getState()
afterEach(() => {
  useStoreMessageOption.setState(before)
})
it("pins the read-only Persona catalogue under the verified request scope", () => {
  expect(isServicePromptRequestPath("/api/v1/persona/catalog", "GET")).toBe(
    true
  )
  expect(isServicePromptRequestPath("/api/v1/persona/catalog", "POST")).toBe(
    false
  )
})
it("preserves saved Roleplay except on the same explicitly opted-in Playground view", () => {
  const request_scope = {
    userId: 1,
    config: {
      serverUrl: "https://example.test",
      authMode: "multi-user" as const
    }
  }
  useStoreMessageOption.setState({
    serverChatId: "c",
    serverChatAssistantKind: "character",
    serverChatCharacterId: 42,
    temporaryChat: false
  })
  const owner = {
    kind: "native",
    conversation_id: "c",
    request_scope,
    validate_lease: () => true
  }
  const controller = {
    getCurrent: () => ({ owner })
  } as unknown as HistorySelectionController
  expect(shouldResumeRoleplay(controller, "playground")).toBe(true)
  const revoke = permitVisualStates(
    {
      ownerKey: chatDraftOwnerKey(request_scope),
      conversationId: "c",
      characterId: "42",
      isCurrent: () => true
    },
    ["curious"],
    "gpt-4o-mini"
  )
  try {
    useStoreMessageOption.setState({ selectedModel: "tldw:openai:gpt-4o-mini" })
    expect(shouldResumeRoleplay(controller, "playground")).toBe(false)
    expect(
      shouldResumeRoleplay(controller, "playground", { model: "openai:gpt-4o" })
    ).toBe(true)
    expect(
      shouldResumeRoleplay(controller, "playground", {
        model: "openrouter:gpt-4o-mini"
      })
    ).toBe(true)
    expect(
      shouldResumeRoleplay(controller, "playground", {
        model: "gpt-4o-mini",
        apiProvider: "custom"
      })
    ).toBe(true)
    expect(
      shouldResumeRoleplay(controller, "playground", {
        model: "gpt-4o-mini",
        apiProvider: "openai"
      })
    ).toBe(false)
    expect(shouldResumeRoleplay(controller, "sidepanel")).toBe(true)
    owner.validate_lease = () => false
    expect(shouldResumeRoleplay(controller, "playground")).toBe(true)
    owner.validate_lease = () => true
    useStoreMessageOption.setState({ serverChatCharacterId: 43 })
    expect(shouldResumeRoleplay(controller, "playground")).toBe(true)
  } finally {
    revoke()
  }
})

it("does not require an active lease to keep an ungranted view on saved Roleplay", () => {
  useStoreMessageOption.setState({
    serverChatId: "c",
    serverChatAssistantKind: "character",
    serverChatCharacterId: 42,
    temporaryChat: false
  })
  const controller = {
    getCurrent: () => ({ owner: { kind: "native", conversation_id: "c" } })
  } as unknown as HistorySelectionController
  expect(shouldResumeRoleplay(controller, "playground")).toBe(true)
})
