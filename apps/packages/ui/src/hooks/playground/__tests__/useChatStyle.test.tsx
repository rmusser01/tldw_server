import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, vars?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(vars?.[name]))
  })
}))
vi.mock("@/services/model-settings", () => ({
  getAllDefaultModelSettings: async () => ({}),
  getModelSettings: async () => ({})
}))

import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "@/store/model"
import { chatStyleTarget, useChatStyle } from "../useChatStyle"

const model = () => useStoreChatModelSettings.getState()
const plainRecord = { settings: null, updateSettings: vi.fn(), isReady: true }
const input = (overrides: Partial<Parameters<typeof useChatStyle>[0]> = {}) => ({
  modelId: "openai:gpt-4.1-mini",
  serverChatId: null,
  trackedCharacter: false,
  savedRoleplay: false,
  record: plainRecord,
  ...overrides
})

describe("chatStyleTarget", () => {
  it("picks where a chat's style goes", () => {
    expect(chatStyleTarget({ trackedCharacter: false, serverChatId: null, savedRoleplay: false })).toBe("store")
    expect(chatStyleTarget({ trackedCharacter: true, serverChatId: null, savedRoleplay: false })).toBe("characterStore")
    expect(chatStyleTarget({ trackedCharacter: true, serverChatId: "c1", savedRoleplay: false })).toBe("override")
    expect(chatStyleTarget({ trackedCharacter: false, serverChatId: "c1", savedRoleplay: true })).toBe("override")
  })
})

describe("useChatStyle", () => {
  beforeEach(() => {
    model().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    model().reset()
  })

  it("presses no preset and reads Model default in a new chat", async () => {
    const { result } = renderHook(() => useChatStyle(input()))
    await waitFor(() => expect(result.current.valueLine).toBe("Model default · temperature 0.7 · top-p 1"))
    expect(result.current.preset).toBeNull()
    expect(result.current.isSet).toBe(false)
    expect(result.current.ready).toBe(true)
  })

  it("presses Balanced and sets its values when it is picked", () => {
    const { result } = renderHook(() => useChatStyle(input()))
    act(() => result.current.choose("balanced"))
    expect(model()).toMatchObject({ temperature: 0.7, topP: 0.9, topK: 40, frequencyPenalty: 0, presencePenalty: 0, repeatPenalty: 1 })
    expect(result.current.preset).toBe("balanced")
    expect(result.current.valueLine).toBe("Temperature 0.7 · top-p 0.9")
  })

  it("drops top-k and repeat penalty in a character chat", () => {
    const { result } = renderHook(() => useChatStyle(input({ trackedCharacter: true })))
    act(() => result.current.choose("creative"))
    expect(model().temperature).toBe(1.2)
    expect(model().topP).toBe(0.95)
    expect(model().topK).toBeUndefined()
    expect(model().repeatPenalty).toBeUndefined()
    expect(result.current.preset).toBe("creative")
  })

  it("writes the chat's generation override in a saved character chat", () => {
    const record = { settings: { chatGenerationOverride: { stop: ["END"] } }, updateSettings: vi.fn(), isReady: true }
    const { result } = renderHook(() => useChatStyle(input({ savedRoleplay: true, serverChatId: "c1", record })))
    act(() => result.current.choose("precise"))
    expect(record.updateSettings).toHaveBeenCalledWith({
      chatGenerationOverride: { stop: ["END"], enabled: true, temperature: 0.2, top_p: 0.8, repetition_penalty: 1 }
    })
    expect(model().temperature).toBeUndefined()
  })

  it("reads the override's values while it is on", () => {
    const record = { settings: { chatGenerationOverride: { enabled: true, temperature: 0.2, top_p: 0.8 } }, updateSettings: vi.fn(), isReady: true }
    const { result } = renderHook(() => useChatStyle(input({ savedRoleplay: true, serverChatId: "c1", record })))
    expect(result.current.preset).toBe("precise")
    expect(result.current.isSet).toBe(true)
    expect(result.current.valueLine).toBe("Temperature 0.2 · top-p 0.8")
  })

  it("reads Character default when the override is off", () => {
    const record = { settings: { chatGenerationOverride: { enabled: false, temperature: 0.4 } }, updateSettings: vi.fn(), isReady: true }
    const { result } = renderHook(() => useChatStyle(input({ savedRoleplay: true, serverChatId: "c1", record })))
    expect(result.current.valueLine).toBe("Character default")
    expect(result.current.preset).toBeNull()
    expect(result.current.isSet).toBe(false)
    act(() => result.current.reset())
    expect(record.updateSettings).toHaveBeenCalledWith({ chatGenerationOverride: { enabled: false, temperature: 0.4 } })
  })

  // Final review, Important 1: a character chat's line must say what its send carries
  // (native-history-character-send: the override's temperature and top-p, else the store's).
  it("keeps a Style picked before the first send on the line once the character chat is saved", () => {
    const record = { settings: null, updateSettings: vi.fn(), isReady: true }
    const { result, rerender } = renderHook((props: Parameters<typeof useChatStyle>[0]) => useChatStyle(props), {
      initialProps: input({ trackedCharacter: true, record })
    })
    act(() => result.current.choose("creative"))
    rerender(input({ trackedCharacter: true, serverChatId: "c1", record }))
    expect(result.current.isSet).toBe(true)
    expect(result.current.preset).toBe("creative")
    expect(result.current.valueLine).toBe("Temperature 1.2 · top-p 0.95")
    act(() => result.current.reset())
    expect(record.updateSettings).toHaveBeenCalledWith({ chatGenerationOverride: { enabled: false } })
    for (const key of ["temperature", "topP", "frequencyPenalty", "presencePenalty"] as const)
      expect(model()[key]).toBeUndefined()
  })

  it("clears the store's values when a Style is picked in a saved character chat", () => {
    model().updateSettings({ temperature: 1.2, topP: 0.95, frequencyPenalty: 0.3, presencePenalty: 0.3 })
    const record = { settings: null, updateSettings: vi.fn(), isReady: true }
    const { result } = renderHook(() => useChatStyle(input({ trackedCharacter: true, serverChatId: "c1", record })))
    act(() => result.current.choose("precise"))
    for (const key of ["temperature", "topP", "topK", "frequencyPenalty", "presencePenalty", "repeatPenalty"] as const)
      expect(model()[key]).toBeUndefined()
  })

  it("reads Character default in an unsaved character chat with nothing set", () => {
    const { result } = renderHook(() => useChatStyle(input({ trackedCharacter: true })))
    expect(result.current.valueLine).toBe("Character default")
    expect(result.current.isSet).toBe(false)
  })

  it("isn't ready until the chat's settings load", () => {
    const record = { settings: null, updateSettings: vi.fn(), isReady: false }
    const { result } = renderHook(() => useChatStyle(input({ savedRoleplay: true, serverChatId: "c1", record })))
    expect(result.current.ready).toBe(false)
  })

  it("returns to the model default", () => {
    const { result } = renderHook(() => useChatStyle(input()))
    act(() => result.current.choose("creative"))
    act(() => result.current.reset())
    expect(result.current.isSet).toBe(false)
    for (const key of ["temperature", "topP", "topK", "frequencyPenalty", "presencePenalty", "repeatPenalty"] as const)
      expect(model()[key]).toBeUndefined()
  })
})
