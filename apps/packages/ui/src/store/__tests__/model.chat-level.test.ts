import { beforeEach, describe, expect, it } from "vitest"
import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "../model"

const store = () => useStoreChatModelSettings.getState()

describe("chat-level model settings", () => {
  beforeEach(() => {
    store().setChatLevelKeys([])
    store().reset()
  })

  it("keeps temperature and instructions across a model switch once chat-level keys are set", () => {
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ temperature: 0.2, systemPrompt: "x" })
    store().setActiveSettingsScope("openai:b")
    expect(store().temperature).toBe(0.2)
    expect(store().systemPrompt).toBe("x")
  })

  it("applies an Advanced save of temperature to this chat", () => {
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().setActiveSettingsScope("openai:a")
    store().updateScopedSetting("openai:a", "temperature", 0.4)
    expect(store().temperature).toBe(0.4)
    store().setActiveSettingsScope("openai:b")
    expect(store().temperature).toBe(0.4)
    expect(store().scopedSettingsByModelKey["openai:a"]?.temperature).toBeUndefined()
  })

  it("keeps per-model scoping for other settings", () => {
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ numCtx: 4096 })
    store().setActiveSettingsScope("openai:b")
    expect(store().numCtx).toBeUndefined()
    store().setActiveSettingsScope("openai:a")
    expect(store().numCtx).toBe(4096)
  })

  it("keeps per-model scoping when chat-level keys aren't set", () => {
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ temperature: 0.2 })
    store().setActiveSettingsScope("openai:b")
    expect(store().temperature).toBeUndefined()
  })

  it("lets the chat-level value win over an older scoped one", () => {
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ temperature: 0.9 })
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().updateSettings({ temperature: 0.3 })
    expect(store().temperature).toBe(0.3)
    expect(store().getEffectiveSettings("openai:a").temperature).toBe(0.3)
  })

  it("reads a chat-level key from the chat value only, not an older scoped one", () => {
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ temperature: 0.9 })
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    expect(store().temperature).toBeUndefined()
  })

  it("leaves a model's own temperature alone when the chat sets one", () => {
    store().setActiveSettingsScope("openai:a")
    store().updateSettings({ temperature: 0.9 })
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().updateSettings({ temperature: 0.3 })
    expect(store().temperature).toBe(0.3)
    store().setChatLevelKeys([])
    expect(store().temperature).toBe(0.9)
  })

  it("gives other pages their own values back when /chat closes", () => {
    store().updateSettings({ temperature: 0.5 })
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().updateSettings({ temperature: 0.3, systemPrompt: "chat" })
    store().setChatLevelKeys([])
    expect(store().temperature).toBe(0.5)
    expect(store().systemPrompt).toBeUndefined()
  })

  it("brings the chat's values back when /chat opens again", () => {
    store().updateSettings({ temperature: 0.5 })
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().updateSettings({ temperature: 0.3, systemPrompt: "chat" })
    store().setChatLevelKeys([])
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    expect(store().temperature).toBe(0.3)
    expect(store().systemPrompt).toBe("chat")
  })

  it("brings nothing back after a reset", () => {
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().updateSettings({ temperature: 0.3 })
    store().setChatLevelKeys([])
    store().reset()
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    expect(store().temperature).toBeUndefined()
  })

  it("keeps the chat-level keys across reset", () => {
    store().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    store().reset("openai")
    expect(store().chatLevelKeys).toEqual(CHAT_LEVEL_SETTING_KEYS)
  })
})
