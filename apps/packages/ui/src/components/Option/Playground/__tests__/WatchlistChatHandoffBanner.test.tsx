// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import {
  WatchlistChatHandoffBanner,
  useWatchlistChatHandoff
} from "../WatchlistChatHandoffBanner"

const clearSettingMock = vi.hoisted(() => vi.fn().mockResolvedValue(undefined))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string, values?: Record<string, unknown>) => {
      if (!fallback) return _key
      if (!values) return fallback
      return fallback.replace(/\{\{(\w+)\}\}/g, (_m, token) => String(values[token] ?? ""))
    }
  })
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    clearSetting: (...args: unknown[]) => clearSettingMock(...args)
  }
})

describe("useWatchlistChatHandoff & WatchlistChatHandoffBanner", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("appends RAG mediaIds instead of overwriting existing selection, emits concise prompt, and supports Undo", () => {
    const setChatMode = vi.fn()
    const setRagMediaIds = vi.fn()
    const setFileRetrievalEnabled = vi.fn()
    const setMessageValue = vi.fn()
    const textAreaFocus = vi.fn()
    const onClearCharacter = vi.fn()

    const Harness = () => {
      const hook = useWatchlistChatHandoff({
        currentMessage: "",
        currentChatMode: "rag",
        currentRagMediaIds: [10, 20],
        currentFileRetrievalEnabled: true,
        activeCharacterName: "Pirate Bot",
        hasChatHistory: false,
        onClearCharacter,
        setChatMode,
        setRagMediaIds,
        setFileRetrievalEnabled,
        setMessageValue,
        textAreaFocus
      })
      return (
        <div>
          <button
            type="button"
            data-testid="trigger"
            onClick={() =>
              hook.applyDiscussWatchlistPayload({
                handoffId: "h1",
                articles: [
                  {
                    title: "CVE Advisory",
                    content: "X".repeat(90_000),
                    sourceType: "item",
                    mediaId: 55
                  }
                ],
                returnPath: "/watchlists?tab=updates&watchlist=3&item_id=101"
              })
            }
          >
            Trigger
          </button>
          <WatchlistChatHandoffBanner
            context={hook.watchlistHandoffContext}
            onReturn={vi.fn()}
            onDismiss={hook.dismissWatchlistHandoff}
            onUndoRagSources={hook.undoWatchlistRagSources}
          />
        </div>
      )
    }

    render(<Harness />)
    fireEvent.click(screen.getByTestId("trigger"))

    // Appends 55 to existing [10, 20]
    expect(setRagMediaIds).toHaveBeenCalledWith([10, 20, 55])
    expect(setChatMode).toHaveBeenCalledWith("rag")
    expect(setFileRetrievalEnabled).toHaveBeenCalledWith(true)
    // Automatically cleared character persona on empty chat
    expect(onClearCharacter).toHaveBeenCalledTimes(1)
    // Concise prompt instead of 90k pasted chars
    const [promptText] = setMessageValue.mock.calls[0]
    expect(promptText).toContain("CVE Advisory")
    expect(promptText).toContain("media #55")
    expect(promptText.length).toBeLessThan(400)

    // Undo restores prior RAG sources
    fireEvent.click(screen.getByTestId("playground-watchlist-handoff-undo-rag"))
    expect(setRagMediaIds).toHaveBeenLastCalledWith([10, 20])
  })

  it("offers Switch to clean chat when a character persona is active with existing chat history", () => {
    const onStartCleanChat = vi.fn()
    const onClearCharacter = vi.fn()

    const Harness = () => {
      const hook = useWatchlistChatHandoff({
        currentMessage: "",
        activeCharacterName: "Pirate Bot",
        hasChatHistory: true,
        onClearCharacter,
        onStartCleanChat,
        setChatMode: vi.fn(),
        setRagMediaIds: vi.fn(),
        setFileRetrievalEnabled: vi.fn(),
        setMessageValue: vi.fn(),
        textAreaFocus: vi.fn()
      })
      return (
        <div>
          <button
            type="button"
            data-testid="trigger"
            onClick={() =>
              hook.applyDiscussWatchlistPayload({
                handoffId: "h2",
                articles: [{ title: "Daily Brief", content: "Summary" }]
              })
            }
          >
            Trigger
          </button>
          <WatchlistChatHandoffBanner
            context={hook.watchlistHandoffContext}
            onReturn={vi.fn()}
            onDismiss={hook.dismissWatchlistHandoff}
            onStartCleanChat={hook.startCleanChatForHandoff}
          />
        </div>
      )
    }

    render(<Harness />)
    fireEvent.click(screen.getByTestId("trigger"))

    expect(onClearCharacter).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId("playground-watchlist-handoff-clean-chat"))
    expect(onStartCleanChat).toHaveBeenCalledTimes(1)
  })
})
