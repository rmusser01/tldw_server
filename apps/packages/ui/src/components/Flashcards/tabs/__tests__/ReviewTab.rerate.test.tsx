import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { ReviewTab } from "../ReviewTab"
import { useFlashcardShortcuts as useRealShortcuts } from "../../hooks/useFlashcardShortcuts"
import {
  useDecksQuery,
  useCramQueueQuery,
  useReviewQuery,
  useReviewFlashcardMutation,
  useEndFlashcardReviewSessionMutation,
  useRecentFlashcardReviewSessionsQuery,
  useGlobalFlashcardTagSuggestionsQuery,
  useFlashcardAssistantQuery,
  useFlashcardAssistantRespondMutation,
  useUpdateFlashcardMutation,
  useResetFlashcardSchedulingMutation,
  useDeleteFlashcardMutation,
  useFlashcardShortcuts,
  useDebouncedFormField,
  useDueCountsQuery,
  useDeckDueCountsQuery,
  useReviewAnalyticsSummaryQuery,
  useHasCardsQuery,
  useNextDueQuery
} from "../../hooks"

const messageSpies = {
  success: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
  warning: vi.fn(),
  loading: vi.fn(),
  open: vi.fn(),
  destroy: vi.fn()
}

vi.mock("@/services/service-prompts", async importOriginal => ({
  ...await importOriginal<typeof import("@/services/service-prompts")>(),
  ...await import("./review-scope-fixture")
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue.replace(
          /\{\{(\w+)\}\}/g,
          (_match, token: string) =>
            String((defaultValueOrOptions as Record<string, unknown>)[token] ?? `{{${token}}}`)
        )
      }
      return key
    }
  })
}))

vi.mock("react-router-dom", async (importOriginal) => {
  const actual = await importOriginal<typeof import("react-router-dom")>()
  return {
    ...actual,
    useNavigate: () => vi.fn()
  }
})

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => messageSpies
}))

vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({
    speak: vi.fn(),
    cancel: vi.fn(),
    isSpeaking: false
  })
}))

vi.mock("@/hooks/useSpeechRecognition", () => ({
  useSpeechRecognition: () => ({
    supported: false,
    isListening: false,
    transcript: "",
    start: vi.fn(),
    stop: vi.fn(),
    resetTranscript: vi.fn()
  })
}))

vi.mock("../../hooks", () => ({
  useUndoLastReviewMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),
  useFlashcardStateMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),

  useDecksQuery: vi.fn(),
  useCramQueueQuery: vi.fn(),
  useReviewQuery: vi.fn(),
  useReviewFlashcardMutation: vi.fn(),
  useEndFlashcardReviewSessionMutation: vi.fn(() => ({ mutateAsync: vi.fn().mockResolvedValue({ id: 77 }), isPending: false })),
  useRecentFlashcardReviewSessionsQuery: vi.fn(() => ({
    data: [],
    isLoading: false,
    isError: false,
    error: null,
    refetch: vi.fn()
  })),
  useGlobalFlashcardTagSuggestionsQuery: vi.fn(),
  useFlashcardAssistantQuery: vi.fn(),
  useFlashcardAssistantRespondMutation: vi.fn(),
  useUpdateFlashcardMutation: vi.fn(),
  useResetFlashcardSchedulingMutation: vi.fn(),
  useDeleteFlashcardMutation: vi.fn(),
  useFlashcardShortcuts: vi.fn(),
  useDebouncedFormField: vi.fn(() => undefined),
  useDueCountsQuery: vi.fn(),
  useDeckDueCountsQuery: vi.fn(),
  useReviewAnalyticsSummaryQuery: vi.fn(),
  useHasCardsQuery: vi.fn(),
  useNextDueQuery: vi.fn()
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

if (typeof window !== "undefined" && typeof window.matchMedia !== "function") {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    }))
  })
}

const makeCard = (overrides: Partial<Record<string, unknown>> = {}) => ({
  uuid: "review-card-1",
  deck_id: 1,
  front: "Question one",
  back: "Answer one",
  notes: null,
  extra: null,
  is_cloze: false,
  tags: [],
  ef: 2.5,
  interval_days: 1,
  repetitions: 1,
  lapses: 0,
  due_at: null,
  last_reviewed_at: null,
  last_modified: null,
  deleted: false,
  client_id: "test",
  version: 1,
  model_type: "basic",
  reverse: false,
  ...overrides
})

describe("ReviewTab re-rate action", () => {
  let currentCard: ReturnType<typeof makeCard> | null
  const firstCard = makeCard({
    uuid: "review-card-1",
    front: "Question one",
    back: "Answer one",
    next_intervals: { again: "< 1 min", hard: "6 days", good: "10 days", easy: "13 days" }
  })
  const secondCard = makeCard({
    uuid: "review-card-2",
    front: "Question two",
    back: "Answer two",
    version: 3
  })

  beforeEach(() => {
    vi.clearAllMocks()
    currentCard = firstCard

    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 1, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockImplementation(
      () =>
        ({
          data: currentCard,
          refetch: vi.fn().mockResolvedValue(undefined)
        }) as any
    )
    vi.mocked(useCramQueueQuery).mockReturnValue({ data: [] } as any)
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn().mockImplementation(async ({ rating }) => {
        currentCard = secondCard
        return {
          review_session_id: 77,
          uuid: firstCard.uuid,
          ef: 2.6,
          interval_days: 2,
          repetitions: 2,
          lapses: 0,
          due_at: "2026-02-20T09:30:00.000Z",
          version: 2,
          next_intervals: rating === 2
            ? { again: "< 1 min", hard: "20 days", good: "35 days", easy: "2 mo" }
            : { again: "< 1 min", hard: "14 days", good: "25 days", easy: "1 mo" }
        }
      }),
      isPending: false
    } as any)
    vi.mocked(useEndFlashcardReviewSessionMutation).mockReturnValue({
      mutateAsync: vi.fn().mockResolvedValue({ id: 77 }),
      isPending: false
    } as any)
    vi.mocked(useRecentFlashcardReviewSessionsQuery).mockReturnValue({
      data: [],
      isLoading: false
    } as any)
    vi.mocked(useFlashcardAssistantQuery).mockReturnValue({
      data: null,
      isLoading: false,
      isError: false
    } as any)
    vi.mocked(useFlashcardAssistantRespondMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useUpdateFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useResetFlashcardSchedulingMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useDeleteFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useGlobalFlashcardTagSuggestionsQuery).mockReturnValue({
      data: { items: [] },
      isLoading: false,
      isFetching: false,
      isError: false
    } as any)
    vi.mocked(useFlashcardShortcuts).mockImplementation(() => undefined)
    vi.mocked(useDebouncedFormField).mockReturnValue(undefined as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 2, new: 0, learning: 0, total: 2 },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useDeckDueCountsQuery).mockReturnValue({ data: {} } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: null,
      isLoading: false
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)
  })

  it("keeps re-rate visible after advancing and restores the reviewed card", async () => {
    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={1}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByText("Question one")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    expect(screen.getByText("Answer one")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))

    await waitFor(() => {
      expect(screen.getByText("Question two")).toBeInTheDocument()
    })
    expect(screen.queryByText("Answer two")).not.toBeInTheDocument()

    const rerateButton = screen.getByRole("button", {
      name: /Undo last rating/i
    })
    expect(rerateButton).toBeInTheDocument()
    expect(within(rerateButton).getByRole("timer")).toHaveTextContent(/\d+s/)

    fireEvent.click(rerateButton)

    await waitFor(() => {
      expect(screen.getByText("Question one")).toBeInTheDocument()
      expect(screen.getByText("Answer one")).toBeInTheDocument()
    })
    fireEvent.click(screen.getByTestId("flashcards-review-rate-4"))
    const mutation = vi.mocked(useReviewFlashcardMutation).mock.results[0].value.mutateAsync
    await waitFor(() => expect(mutation).toHaveBeenCalledTimes(2))
    expect(mutation.mock.calls[1][0]).toEqual(expect.objectContaining({
      cardUuid: firstCard.uuid, rating: 5, reviewSessionId: 77,
      reviewContext: { review_mode: "due", deck_id: 1, tag_filter: null }
    }))
    expect(vi.mocked(useEndFlashcardReviewSessionMutation).mock.results[0].value.mutateAsync).not.toHaveBeenCalled()
  })

  it("uses each saved schedule for the next re-rate preview while retaining card content", async () => {
    render(<ReviewTab onNavigateToCreate={vi.fn()} onNavigateToImport={vi.fn()}
      reviewDeckId={1} onReviewDeckChange={vi.fn()} isActive />)
    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    expect(screen.getByTestId("flashcards-review-rate-2")).toHaveTextContent("6 days")
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))
    await screen.findByText("Question two")
    fireEvent.click(screen.getByTestId("flashcards-review-undo-rating"))
    expect(await screen.findByText("Answer one")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-rate-2")).toHaveTextContent("14 days")
    expect(screen.getByTestId("flashcards-review-rate-3")).toHaveTextContent("25 days")
    expect(screen.getByTestId("flashcards-review-rate-4")).toHaveTextContent("1 mo")
    fireEvent.click(screen.getByTestId("flashcards-review-rate-2"))
    await screen.findByText("Question two")
    fireEvent.click(screen.getByTestId("flashcards-review-undo-rating"))
    expect(await screen.findByText("Question one")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-rate-2")).toHaveTextContent("20 days")
    expect(screen.getByTestId("flashcards-review-rate-3")).toHaveTextContent("35 days")
    expect(screen.getByTestId("flashcards-review-rate-4")).toHaveTextContent("2 mo")
  })

  it("keeps the current preview on failure and retries the original rating", async () => {
    const mutation = vi.mocked(useReviewFlashcardMutation)().mutateAsync
    vi.mocked(mutation).mockRejectedValueOnce(new Error("Controlled review failure"))
    render(<ReviewTab onNavigateToCreate={vi.fn()} onNavigateToImport={vi.fn()}
      reviewDeckId={1} onReviewDeckChange={vi.fn()} isActive />)
    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))
    await screen.findByText("Review not saved")
    expect(screen.getByText("Answer one")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-rate-2")).toHaveTextContent("6 days")
    expect(screen.queryByTestId("flashcards-review-undo-rating")).not.toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-rate-3")).toBeEnabled()
    fireEvent.click(screen.getByTestId("flashcards-review-retry-button"))
    await screen.findByText("Question two")
    expect(mutation).toHaveBeenCalledTimes(2)
    expect(mutation).toHaveBeenLastCalledWith(expect.objectContaining({ cardUuid: firstCard.uuid, rating: 3 }))
  })

  it("records one rating across mouse and keyboard while a displayed card is pending", async () => {
    vi.mocked(useFlashcardShortcuts).mockImplementation(useRealShortcuts)
    const mutation = vi.mocked(useReviewFlashcardMutation)().mutateAsync
    const save = vi.mocked(mutation).getMockImplementation()!
    let finish!: () => void
    const held = new Promise<void>(resolve => { finish = resolve })
    vi.mocked(mutation).mockImplementationOnce(async (...args) => { await held; return save(...args) })
    render(<ReviewTab onNavigateToCreate={vi.fn()} onNavigateToImport={vi.fn()}
      reviewDeckId={1} onReviewDeckChange={vi.fn()} isActive />)
    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))
    await waitFor(() => expect(mutation).toHaveBeenCalledOnce())
    const ratings = screen.getByRole("group", { name: "Rating options" })
    expect(ratings).toHaveAttribute("aria-busy", "true")
    for (const button of within(ratings).getAllByRole("button")) expect(button).toBeDisabled()
    fireEvent.click(screen.getByTestId("flashcards-review-rate-2"))
    fireEvent.keyDown(window, { key: "4" })
    expect(mutation).toHaveBeenCalledOnce()
    expect(screen.getByText("Question one")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent("0 reviewed")
    await act(async () => finish())
    expect(await screen.findByText("Question two")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent("1 reviewed")
    expect(mutation).toHaveBeenCalledOnce()
  })
})
