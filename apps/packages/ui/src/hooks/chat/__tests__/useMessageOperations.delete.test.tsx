import { act, renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { ChatHistory, Message } from "@/store/option"
import { useMessageOperations } from "../useMessageOperations"

const message = (id: string, isBot: boolean, text: string) => ({ id, isBot, name: "", message: text, sources: [] }) as Message

it.each([[0, ["A1", "Same question", "A2"]], [2, ["Same question", "A1", "A2"]]])(
  "deleting question %s of two equal ones removes that question from the request history", async (index, expected) => {
    const messages = [message("q1", false, "Same question"), message("a1", true, "A1"), message("q2", false, "Same question"), message("a2", true, "A2")]
    let history: ChatHistory = messages.map(row => ({ role: row.isBot ? "assistant" : "user", content: row.message }))
    const setHistory = vi.fn((update: (previous: ChatHistory) => ChatHistory) => { history = update(history) })
    const options = { messages, history, historyId: null, serverChatId: null, replyTarget: null, setMessages: vi.fn(), setHistory, currentChatModelSettings: {} }
    const { result } = renderHook(() => useMessageOperations(options as never))
    await act(async () => { await result.current.deleteMessage(index) })
    expect(history.map(entry => entry.content)).toEqual(expected)
  })
