import { renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const storage = vi.hoisted(() => ({ value: null as string | null, set: vi.fn() }))
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: () => [storage.value, storage.set] }))

import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import { usePromptPersistence } from "../usePromptPersistence"

/** Mounts with storage still unread, then lets the stored prompt arrive late. */
const storedPromptArrivesLate = (selectedSystemPrompt: string | null) => {
  const setSelectedSystemPrompt = vi.fn()
  storage.value = null
  const view = renderHook(() => usePromptPersistence({ selectedSystemPrompt, setSelectedSystemPrompt }))
  storage.value = "global-last"
  view.rerender()
  return setSelectedSystemPrompt
}

describe("usePromptPersistence", () => {
  beforeEach(() => {
    storage.set.mockReset()
    useStoreChatModelSettings.getState().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
  })

  it("does not restore the stored prompt into a saved chat /chat has opened", () => {
    useStoreMessageOption.getState().setHistoryId("chat-1")
    expect(storedPromptArrivesLate("chat-own")).not.toHaveBeenCalled()
  })

  it("keeps an explicitly selected library prompt in a new draft", () => {
    useStoreMessageOption.getState().setHistoryId(null as never)
    expect(storedPromptArrivesLate("from-library")).not.toHaveBeenCalled()
  })

  it("does not pair explicit draft text with a late stored library selection", () => {
    useStoreMessageOption.getState().setHistoryId(null as never)
    useStoreChatModelSettings.getState().setSystemPrompt("Explicit text")
    try {
      expect(storedPromptArrivesLate(null)).not.toHaveBeenCalled()
    } finally {
      useStoreChatModelSettings.getState().reset()
    }
  })

  it("still restores the stored prompt into a new draft", () => {
    useStoreMessageOption.getState().setHistoryId(null as never)
    expect(storedPromptArrivesLate(null)).toHaveBeenCalledWith("global-last")
  })
})
