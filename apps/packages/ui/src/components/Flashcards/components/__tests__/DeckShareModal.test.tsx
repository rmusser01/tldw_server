import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { DeckShareModal } from "../DeckShareModal"
import { DEFAULT_SCHEDULER_SETTINGS_ENVELOPE } from "../../utils/scheduler-settings"
import type { Deck } from "@/services/flashcards"

const {
  messageApi,
  sharesQueryState,
  upsertMutateAsync,
  deleteMutateAsync,
  updateDeckMutateAsync
} = vi.hoisted(() => ({
  messageApi: {
    success: vi.fn(),
    error: vi.fn()
  },
  sharesQueryState: {
    data: [] as Array<{
      deck_id: number
      user_id: number
      role: "owner" | "editor" | "viewer"
      shared_by: number
      client_id: string
      version: number
    }>,
    isLoading: false,
    isError: false
  },
  upsertMutateAsync: vi.fn(),
  deleteMutateAsync: vi.fn(),
  updateDeckMutateAsync: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, opts?: { defaultValue?: string; name?: string; userId?: number }) => {
      let text = opts?.defaultValue ?? _key
      if (opts?.name) text = text.replace("{{name}}", opts.name)
      if (opts?.userId != null) text = text.replace("{{userId}}", String(opts.userId))
      return text
    }
  })
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => messageApi
}))

vi.mock("../../hooks", () => ({
  useDeckSharesQuery: () => ({
    data: sharesQueryState.data,
    isLoading: sharesQueryState.isLoading,
    isError: sharesQueryState.isError
  }),
  useUpsertDeckShareMutation: () => ({
    mutateAsync: upsertMutateAsync,
    isPending: false
  }),
  useDeleteDeckShareMutation: () => ({
    mutateAsync: deleteMutateAsync,
    isPending: false
  }),
  useUpdateDeckMutation: () => ({
    mutateAsync: updateDeckMutateAsync,
    isPending: false
  })
}))

vi.mock("antd", () => {
  const Space = ({ children }: any) => <div>{children}</div>
  Space.Compact = ({ children }: any) => <div>{children}</div>
  return {
    Button: ({ children, icon, loading: _loading, danger: _danger, htmlType, ...props }: any) => (
      <button type={htmlType ?? "button"} {...props}>
        {icon}
        {children}
      </button>
    ),
    InputNumber: ({ id, value, onChange, onPressEnter, placeholder, ...props }: any) => (
      <input
        id={id}
        type="number"
        placeholder={placeholder}
        value={value ?? ""}
        aria-label={props["aria-label"]}
        onChange={(e) => {
          const parsed = e.target.value === "" ? null : Number(e.target.value)
          onChange?.(parsed)
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") onPressEnter?.()
        }}
      />
    ),
    Modal: ({ open, title, children }: any) =>
      open ? (
        <div role="dialog" aria-label={title}>
          <h2>{title}</h2>
          {children}
        </div>
      ) : null,
    Select: ({ id, value, onChange, options = [], ...props }: any) => (
      <select
        id={id}
        value={value}
        aria-label={props["aria-label"]}
        disabled={props.disabled}
        onChange={(e) => onChange?.(e.target.value)}
      >
        {options.map((opt: any) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    ),
    Space,
    Spin: () => <span>Loading...</span>,
    Typography: {
      Text: ({ children }: any) => <span>{children}</span>
    }
  }
})

const makeDeck = (overrides: Partial<Deck> = {}): Deck => ({
  id: 10,
  name: "Biology Deck",
  visibility: "private",
  review_prompt_side: "front",
  scheduler_type: "sm2_plus",
  scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE,
  version: 2,
  created_at: "2026-12-01T00:00:00Z",
  last_modified: "2026-12-01T00:00:00Z",
  deleted: false,
  client_id: "1",
  ...overrides
})

describe("DeckShareModal", () => {
  beforeEach(() => {
    messageApi.success.mockReset()
    messageApi.error.mockReset()
    upsertMutateAsync.mockReset()
    deleteMutateAsync.mockReset()
    updateDeckMutateAsync.mockReset()
    sharesQueryState.data = []
    sharesQueryState.isLoading = false
    sharesQueryState.isError = false
  })

  it("resets form inputs when closing or switching decks and rolls back visibility on failure", async () => {
    const deckA = makeDeck({ id: 10, name: "Deck A", visibility: "private", version: 2 })
    const deckB = makeDeck({ id: 11, name: "Deck B", visibility: "team", version: 5 })
    updateDeckMutateAsync.mockRejectedValueOnce(new Error("Version conflict"))

    const { rerender } = render(
      <DeckShareModal deck={deckA} open={true} onClose={vi.fn()} />
    )

    const userIdInput = screen.getByLabelText("Share with user ID") as HTMLInputElement
    const roleSelect = screen.getByLabelText("Share role") as HTMLSelectElement
    const visibilitySelect = screen.getByLabelText("Deck visibility") as HTMLSelectElement

    fireEvent.change(userIdInput, { target: { value: "42" } })
    fireEvent.change(roleSelect, { target: { value: "editor" } })
    expect(userIdInput.value).toBe("42")
    expect(roleSelect.value).toBe("editor")

    // Visibility mutation failure rolls back select value and displays error toast
    fireEvent.change(visibilitySelect, { target: { value: "public" } })
    await waitFor(() => {
      expect(visibilitySelect.value).toBe("private")
      expect(messageApi.error).toHaveBeenCalledWith("Version conflict")
    })

    // Switching to another deck resets userId, role, and visibility cleanly
    rerender(<DeckShareModal deck={deckB} open={true} onClose={vi.fn()} />)
    expect((screen.getByLabelText("Share with user ID") as HTMLInputElement).value).toBe("")
    expect((screen.getByLabelText("Share role") as HTMLSelectElement).value).toBe("viewer")
    expect((screen.getByLabelText("Deck visibility") as HTMLSelectElement).value).toBe("team")
  })

  it("submits share via Enter key, renders accessible remove button, and surfaces load errors", async () => {
    const deck = makeDeck()
    upsertMutateAsync.mockResolvedValueOnce({})
    deleteMutateAsync.mockResolvedValueOnce({ removed: true })
    sharesQueryState.data = [
      {
        deck_id: deck.id,
        user_id: 99,
        role: "viewer",
        shared_by: 1,
        client_id: "1",
        version: 1
      }
    ]

    const { rerender } = render(
      <DeckShareModal deck={deck} open={true} onClose={vi.fn()} />
    )

    const userIdInput = screen.getByLabelText("Share with user ID")
    fireEvent.change(userIdInput, { target: { value: "77" } })
    fireEvent.keyDown(userIdInput, { key: "Enter" })

    await waitFor(() => {
      expect(upsertMutateAsync).toHaveBeenCalledWith({
        deckId: deck.id,
        userId: 77,
        role: "viewer"
      })
      expect(messageApi.success).toHaveBeenCalledWith("Deck shared.")
    })

    const removeBtn = screen.getByRole("button", { name: "Remove share for user #99" })
    fireEvent.click(removeBtn)
    await waitFor(() => {
      expect(deleteMutateAsync).toHaveBeenCalledWith({ deckId: deck.id, userId: 99 })
      expect(messageApi.success).toHaveBeenCalledWith("Share removed.")
    })

    // Error state renders an alert instead of empty-state copy
    sharesQueryState.isError = true
    sharesQueryState.data = []
    rerender(<DeckShareModal deck={deck} open={true} onClose={vi.fn()} />)
    expect(screen.getByText("Could not load active shares for this deck.")).toBeInTheDocument()
  })
})
