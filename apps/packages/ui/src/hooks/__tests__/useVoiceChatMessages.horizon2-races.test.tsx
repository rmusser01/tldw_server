// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import {
  applyDictationTranscriptAtOrigin,
  pinDictationOrigin
} from "@/utils/dictation-caret"

const saveMessageOnSuccessMock = vi.fn(async () => undefined)
let idCounter = 0

const storeState = {
  messages: [] as any[],
  history: [] as any[],
  historyId: "hist-1" as string | null,
  serverChatId: "srv-1" as string | null,
  temporaryChat: false,
  chatDraftRevision: 1,
  setMessages: (updater: any) => {
    storeState.messages =
      typeof updater === "function" ? updater(storeState.messages) : updater
  },
  setHistory: (updater: any) => {
    storeState.history =
      typeof updater === "function" ? updater(storeState.history) : updater
  },
  setHistoryId: vi.fn((id: string | null) => {
    storeState.historyId = id
  })
}

vi.mock("@/store/option", () => {
  const useStoreMessageOption: any = () => storeState
  useStoreMessageOption.getState = () => storeState
  return { useStoreMessageOption }
})

vi.mock("@/db/dexie/helpers", () => ({
  generateID: () => `voice-msg-${++idCounter}`
}))

vi.mock("@/hooks/utils/messageHelpers", () => ({
  createSaveMessageOnSuccess: () => saveMessageOnSuccessMock
}))

vi.mock("@/hooks/useVoiceChatSettings", () => ({
  useVoiceChatSettings: () => ({ voiceChatModel: "gpt-4o-mini" })
}))

vi.mock("@/hooks/chat/useSelectedModel", () => ({
  useSelectedModel: () => ({ selectedModel: "gpt-4o-mini" })
}))

import { useVoiceChatMessages } from "@/hooks/useVoiceChatMessages"

describe("Horizon 2.5: Voice Turn-Finalization Races & Dictation Caret Pinning (D6, M06-M09)", () => {
  beforeEach(() => {
    storeState.messages = []
    storeState.history = []
    storeState.historyId = "hist-1"
    storeState.serverChatId = "srv-1"
    storeState.chatDraftRevision = 1
    idCounter = 0
    saveMessageOnSuccessMock.mockClear()
  })

  it("isolates overlapping turns by immutable turn_id and deduplicates duplicate final llm_message frames", async () => {
    const { result } = renderHook(() => useVoiceChatMessages())

    act(() => {
      result.current.beginTurn("First question", "turn-1")
      result.current.appendAssistantDelta("Answer 1 ", "turn-1")
      result.current.beginTurn("Second question", "turn-2")
      result.current.appendAssistantDelta("Answer 2", "turn-2")
      // Late delta for turn-1 lands on turn-1 without mutating turn-2
      result.current.appendAssistantDelta("complete", "turn-1")
    })

    await act(async () => {
      await result.current.finalizeAssistant("Answer 1 complete", "turn-1")
      // Duplicate final frame for turn-1 must be ignored
      await result.current.finalizeAssistant("Answer 1 complete", "turn-1")
    })

    expect(saveMessageOnSuccessMock).toHaveBeenCalledTimes(1)
    const msg1 = storeState.messages.find((m) => m.id === "voice-msg-2")
    const msg2 = storeState.messages.find((m) => m.id === "voice-msg-4")
    expect(msg1?.message).toBe("Answer 1 complete")
    expect(msg2?.message).toBe("Answer 2▋")
    expect(
      storeState.history.filter((h) => h.content === "Answer 1 complete")
    ).toHaveLength(1)
  })

  it("settles barge-in interrupted turns with partial text preserved and no stranded cursor", async () => {
    const { result } = renderHook(() => useVoiceChatMessages())

    act(() => {
      result.current.beginTurn("Explain RAG", "turn-9")
      result.current.appendAssistantDelta("Retrieval-augmented", "turn-9")
    })

    await act(async () => {
      await result.current.interruptTurn("turn-9", "barge_in")
    })

    const assistant = storeState.messages.find((m) => m.id === "voice-msg-2")
    expect(assistant?.message).toBe("Retrieval-augmented")
    expect(assistant?.generationInfo?.interrupted).toBe(true)
    expect(assistant?.generationInfo?.interruptionReason).toBe("barge_in")
  })

  it("drops late frames after chat owner / draft revision switches (D6 lease fencing)", async () => {
    const { result } = renderHook(() => useVoiceChatMessages())

    act(() => {
      result.current.beginTurn("Old chat question", "turn-old")
      result.current.appendAssistantDelta("Partial", "turn-old")
    })

    // User switches to a different conversation
    storeState.chatDraftRevision = 2
    storeState.serverChatId = "srv-2"
    storeState.messages = []
    storeState.history = []

    await act(async () => {
      result.current.appendAssistantDelta(" leaked delta", "turn-old")
      await result.current.finalizeAssistant("leaked final", "turn-old")
    })

    expect(storeState.messages).toHaveLength(0)
    expect(storeState.history).toHaveLength(0)
    expect(saveMessageOnSuccessMock).not.toHaveBeenCalled()
  })

  it("pins dictation origin and caret range and refuses switched drafts (M06)", () => {
    const origin = pinDictationOrigin(5, "Hello world", 5, 5)
    const applied = applyDictationTranscriptAtOrigin({
      origin,
      currentDraftRevision: 5,
      currentValue: "Hello world",
      transcript: "brave new"
    })
    expect(applied.applied).toBe(true)
    expect(applied.nextValue).toBe("Hello brave new world")

    const stale = applyDictationTranscriptAtOrigin({
      origin,
      currentDraftRevision: 6,
      currentValue: "Different chat draft",
      transcript: "late transcript"
    })
    expect(stale.applied).toBe(false)
    expect(stale.nextValue).toBe("Different chat draft")
  })
})
