// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  isViewingNonLatestHistoryTip,
  latestDescendantLeafId
} from "@/utils/history-selection"
import { formatSelectedHistory } from "@/db/dexie/helpers"
import { PlaygroundUserMessageBubble } from "@/components/Common/Playground/PlaygroundUserMessage"
import { EditMessageForm } from "@/components/Common/Playground/EditMessageForm"
import { HistorySelectionContext } from "@/hooks/chat/useHistorySelection"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String((defaultValueOrOptions as { defaultValue?: unknown }).defaultValue || key)
          : key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue, vi.fn()]
}))

vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({ cancel: vi.fn(), isSpeaking: false, speak: vi.fn() })
}))

describe("Horizon 1.4: Non-Destructive Tree, Sibling Branch Pagers, Rewind & 409 Recovery", () => {
  afterEach(() => {
    cleanup()
  })

  it("resolves latest descendant leaf without truncating continuations and detects non-latest branch tip", () => {
    const nodes = [
      { id: "u1", parent_id: null, role: "user" },
      { id: "a1", parent_id: "u1", role: "assistant" },
      { id: "u2", parent_id: "a1", role: "user" },
      { id: "a2", parent_id: "u2", role: "assistant" },
      // Sibling user branch off root
      { id: "u1b", parent_id: null, role: "user" },
      { id: "a1b", parent_id: "u1b", role: "assistant" }
    ] as any

    // Swiping from u1b back to u1 must descend to its latest continuation leaf a2 (not truncate at u1)
    expect(latestDescendantLeafId(nodes, "u1")).toBe("a2")
    expect(latestDescendantLeafId(nodes, "u1b")).toBe("a1b")

    // Latest overall tip is a1b
    expect(
      isViewingNonLatestHistoryTip(nodes, { kind: "after_message", message_id: "a1b" })
    ).toEqual({ isNonLatest: false, latestTipId: "a1b" })
    expect(
      isViewingNonLatestHistoryTip(nodes, { kind: "after_message", message_id: "a2" })
    ).toEqual({ isNonLatest: true, latestTipId: "a1b" })
    expect(
      isViewingNonLatestHistoryTip(nodes, { kind: "before_message", message_id: "u1b" })
    ).toEqual({ isNonLatest: true, latestTipId: "a1b" })
  })

  it("populates sibling variants on BOTH user turns (including root turns) and assistant turns", () => {
    const capture: any = {
      status: "captured",
      owner: { kind: "local", owner_key: "local-history-v1:test" },
      view: {
        conversation_id: "conv-1",
        cursor: { kind: "after_message", message_id: "a1b" }
      },
      snapshot: {
        nodes: [
          { id: "u1a", parent_id: null, role: "user", revision: "1", preview: "First prompt" },
          { id: "u1b", parent_id: null, role: "user", revision: "1", preview: "Edited prompt" },
          { id: "a1a", parent_id: "u1b", role: "assistant", revision: "1", preview: "Reply A" },
          { id: "a1b", parent_id: "u1b", role: "assistant", revision: "1", preview: "Reply B" }
        ]
      },
      rows: [
        { id: "u1b", parent_id: null, role: "user", revision: "1", preview: "Edited prompt" },
        { id: "a1b", parent_id: "u1b", role: "assistant", revision: "1", preview: "Reply B" }
      ],
      selected_content: [
        { id: "u1b", revision: "1", message: "Edited prompt", images: [] },
        { id: "a1b", revision: "1", message: "Reply B", images: [] }
      ]
    }

    const { messages } = formatSelectedHistory(capture)
    expect(messages).toHaveLength(2)
    // User turn has 2 sibling variants with activeVariantIndex === 1
    expect(messages[0].variants).toHaveLength(2)
    expect(messages[0].activeVariantIndex).toBe(1)
    // Assistant turn also has 2 sibling variants with activeVariantIndex === 1
    expect(messages[1].variants).toHaveLength(2)
    expect(messages[1].activeVariantIndex).toBe(1)
  })

  it("renders sibling branch pager and Rewind to here button on user turns", () => {
    const onSwipePrev = vi.fn()
    const onSwipeNext = vi.fn()
    const onRewindToHere = vi.fn()

    render(
      <PlaygroundUserMessageBubble
        messageView="research"
        message="Original question"
        isBot={false}
        name="You"
        role="user"
        ariaLabel="User message 1 of 2"
        currentMessageIndex={0}
        totalMessages={2}
        onRegenerate={vi.fn()}
        onEditFormSubmit={vi.fn()}
        isProcessing={false}
        isStreaming={false}
        messageId="u1b"
        variants={[
          { id: "u1a", message: "First" },
          { id: "u1b", message: "Original question" }
        ]}
        activeVariantIndex={1}
        onSwipePrev={onSwipePrev}
        onSwipeNext={onSwipeNext}
        onRewindToHere={onRewindToHere}
      />
    )

    const pager = screen.getByTestId("user-message-variant-pager")
    expect(pager).toHaveTextContent("2 / 2")
    fireEvent.click(screen.getByTestId("user-message-variant-prev"))
    expect(onSwipePrev).toHaveBeenCalledTimes(1)

    const rewindBtn = screen.getByRole("button", { name: /Rewind to here/i })
    fireEvent.click(rewindBtn)
    expect(onRewindToHere).toHaveBeenCalledTimes(1)
  })

  it("offers one-click Load latest messages recovery alongside Copy edit on 409 conflict without losing draft", async () => {
    const refresh = vi.fn(async () => true)
    const onClose = vi.fn()
    const onSumbit = vi.fn(async () => ({ status: 409, code: "version_conflict" }))

    render(
      <HistorySelectionContext.Provider
        value={{
          status: "ready",
          view: { conversation_id: "c1" },
          sendConflict: false,
          refresh,
          loadLatest: vi.fn(),
          fence: () => () => true
        } as any}
      >
        <EditMessageForm
          value="Original text"
          isBot={false}
          onSumbit={onSumbit}
          onClose={onClose}
        />
      </HistorySelectionContext.Provider>
    )

    const textarea = screen.getByRole("textbox")
    fireEvent.change(textarea, { target: { value: "My precious unsent edit" } })
    fireEvent.click(screen.getByRole("button", { name: /^save$/i }))

    await waitFor(() => {
      expect(screen.getByTestId("edit-message-load-latest")).toBeInTheDocument()
    })
    // User draft is preserved verbatim and Copy edit stays available
    expect((textarea as HTMLTextAreaElement).value).toBe("My precious unsent edit")
    expect(screen.getByRole("button", { name: /Copy edit/i })).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("edit-message-load-latest"))
    await waitFor(() => {
      expect(refresh).toHaveBeenCalledTimes(1)
    })
  })
})
