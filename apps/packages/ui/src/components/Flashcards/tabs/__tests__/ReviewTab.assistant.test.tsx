import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { ReviewTab } from "../ReviewTab"
import {
  useCramQueueQuery,
  useDeckDueCountsQuery,
  useDecksQuery,
  useDeleteFlashcardMutation,
  useDueCountsQuery,
  useGlobalFlashcardTagSuggestionsQuery,
  useFlashcardAssistantQuery,
  useFlashcardAssistantRespondMutation,
  useFlashcardShortcuts,
  useHasCardsQuery,
  useNextDueQuery,
  useRecentFlashcardReviewSessionsQuery,
  useResetFlashcardSchedulingMutation,
  useReviewAnalyticsSummaryQuery,
  useReviewFlashcardMutation,
  useReviewQuery,
  useUpdateFlashcardMutation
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

const assistantMutateAsync = vi.fn()
const speakMock = vi.fn()
const assistantRefetchMock = vi.fn()
const speechRecognitionState = {
  supported: true,
  isListening: false,
  transcript: "",
  start: vi.fn(),
  stop: vi.fn(),
  resetTranscript: vi.fn()
}

const createDeferred = <T,>() => {
  let resolve!: (value: T | PromiseLike<T>) => void
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise
  })
  return { promise, resolve }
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
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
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
    speak: speakMock,
    cancel: vi.fn(),
    isSpeaking: false
  })
}))

vi.mock("@/hooks/useSpeechRecognition", () => ({
  useSpeechRecognition: () => speechRecognitionState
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
  useUpdateFlashcardMutation: vi.fn(),
  useResetFlashcardSchedulingMutation: vi.fn(),
  useDeleteFlashcardMutation: vi.fn(),
  useFlashcardShortcuts: vi.fn(),
  useDebouncedFormField: vi.fn(() => undefined),
  useDueCountsQuery: vi.fn(),
  useDeckDueCountsQuery: vi.fn(),
  useReviewAnalyticsSummaryQuery: vi.fn(),
  useHasCardsQuery: vi.fn(),
  useNextDueQuery: vi.fn(),
  useFlashcardAssistantQuery: vi.fn(),
  useFlashcardAssistantRespondMutation: vi.fn()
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

describe("ReviewTab study assistant panel", () => {
  let assistantQueryState: any
  let activeReviewCard: any

  beforeEach(() => {
    vi.clearAllMocks()
    assistantMutateAsync.mockReset()
    speechRecognitionState.supported = true
    speechRecognitionState.isListening = false
    speechRecognitionState.transcript = ""
    assistantRefetchMock.mockReset()

    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 1, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({ data: [] } as any)
    activeReviewCard = {
      uuid: "card-1",
      deck_id: 1,
      front: "What filters blood?",
      back: "The glomerulus.",
      notes: null,
      extra: null,
      is_cloze: false,
      tags: ["renal"],
      ef: 2.5,
      interval_days: 2,
      repetitions: 1,
      lapses: 0,
      due_at: null,
      last_reviewed_at: null,
      last_modified: null,
      deleted: false,
      client_id: "test",
      version: 2,
      model_type: "basic",
      reverse: false
    }
    vi.mocked(useReviewQuery).mockImplementation(() => ({
      data: activeReviewCard
    } as any))
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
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
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)
    vi.mocked(useDeckDueCountsQuery).mockReturnValue({ data: {} } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: null,
      isLoading: false
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)
    vi.mocked(useRecentFlashcardReviewSessionsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      isError: false,
      error: null,
      refetch: vi.fn()
    } as any)
    assistantQueryState = {
      data: {
        thread: {
          id: 9,
          context_type: "flashcard",
          flashcard_uuid: "card-1",
          quiz_attempt_id: null,
          question_id: null,
          last_message_at: "2026-03-13T08:00:00Z",
          message_count: 1,
          deleted: false,
          client_id: "test",
          version: 1,
          created_at: "2026-03-13T08:00:00Z",
          last_modified: "2026-03-13T08:00:00Z"
        },
        messages: [
          {
            id: 12,
            thread_id: 9,
            role: "assistant",
            action_type: "explain",
            input_modality: "text",
            content: "Earlier explanation",
            structured_payload: {},
            context_snapshot: {},
            provider: "openai",
            model: "gpt-5",
            created_at: "2026-03-13T08:00:01Z",
            client_id: "test"
          }
        ],
        context_snapshot: {},
        available_actions: ["explain", "mnemonic", "follow_up", "fact_check", "freeform"]
      },
      isLoading: false,
      isError: false
    }
    assistantRefetchMock.mockImplementation(async () => {
      const nextMessageId = 12 + (assistantQueryState.data?.messages?.length ?? 1)
      assistantQueryState = {
        ...assistantQueryState,
        data: {
          ...assistantQueryState.data,
          thread: {
            ...assistantQueryState.data.thread,
            version: 2,
            message_count: 2
          },
          messages: [
            ...(assistantQueryState.data?.messages ?? []),
            {
              id: nextMessageId,
              thread_id: 9,
              role: "assistant",
              action_type: "follow_up",
              input_modality: "text",
              content: "Fresh thread update",
              structured_payload: {},
              context_snapshot: {},
              provider: "openai",
              model: "gpt-5",
              created_at: "2026-03-13T08:05:00Z",
              client_id: "test"
            }
          ]
        }
      }
      return assistantQueryState
    })
    vi.mocked(useFlashcardAssistantQuery).mockImplementation(
      () =>
        ({
          ...assistantQueryState,
          refetch: assistantRefetchMock
        }) as any
    )
    vi.mocked(useFlashcardAssistantRespondMutation).mockReturnValue({
      mutateAsync: assistantMutateAsync,
      isPending: false
    } as any)
  })

  const renderReviewTab = () =>
    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={1}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

  const openReviewHelp = () => {
    fireEvent.click(screen.getByTestId("flashcards-review-assistant-toggle"))
  }

  const openAssistantPanel = () => {
    openReviewHelp()
  }

  it("keeps review recall first and resets explicit help when the active card changes", async () => {
    const { rerender } = renderReviewTab()

    expect(screen.getByRole("button", { name: "Show answer (Space)" })).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-review-study-assistant")).not.toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-assistant-toggle")).toHaveTextContent("Need help?")
    expect(screen.getByTestId("flashcards-review-assistant-toggle")).toHaveAttribute("aria-expanded", "false")

    openReviewHelp()

    expect(screen.getByTestId("flashcards-review-study-assistant")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-assistant-toggle")).toHaveAttribute("aria-expanded", "true")

    activeReviewCard = {
      ...activeReviewCard,
      uuid: "card-2",
      front: "What reabsorbs glucose?",
      back: "The proximal tubule."
    }
    rerender(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={1}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    await waitFor(() => {
      expect(screen.queryByTestId("flashcards-review-study-assistant")).not.toBeInTheDocument()
    })
    expect(screen.getByTestId("flashcards-review-assistant-toggle")).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("What reabsorbs glucose?")).toBeInTheDocument()
  })

  it("keeps assistant hidden before answer reveal and opens expanded in drawer on demand", () => {
    renderReviewTab()

    expect(screen.queryByRole("button", { name: "Explain" })).not.toBeInTheDocument()
    expect(screen.queryByText("Earlier explanation")).not.toBeInTheDocument()

    openReviewHelp()

    expect(screen.getByTestId("flashcards-review-study-assistant")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Explain" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Fact-check me" })).toBeInTheDocument()
    expect(screen.getByText("Earlier explanation")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Play reply" })).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("flashcards-study-assistant-toggle"))
    expect(screen.queryByRole("button", { name: "Explain" })).not.toBeInTheDocument()
  })

  it("submits explain actions immediately", async () => {
    assistantMutateAsync.mockResolvedValue({
      assistant_message: { content: "Fresh explanation" }
    })
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))

    await waitFor(() => {
      expect(assistantMutateAsync).toHaveBeenCalledWith({
        cardUuid: "card-1",
        request: { action: "explain" }
      })
    })
  })

  it("requires transcript confirmation before submitting fact-check requests", async () => {
    assistantMutateAsync.mockResolvedValue({
      assistant_message: { content: "Fact check reply" }
    })
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Fact-check me" }))
    expect(assistantMutateAsync).not.toHaveBeenCalled()
    expect(screen.getByText("Confirm transcript")).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText("Transcript"), {
      target: { value: "I think the glomerulus filters blood." }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send fact-check" }))

    await waitFor(() => {
      expect(assistantMutateAsync).toHaveBeenCalledWith({
        cardUuid: "card-1",
        request: {
          action: "fact_check",
          message: "I think the glomerulus filters blood.",
          input_modality: "text"
        }
      })
    })
  })

  it("stops voice capture and clears the transcript when the assistant is collapsed", () => {
    const { rerender } = renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Fact-check me" }))
    expect(speechRecognitionState.start).not.toHaveBeenCalled()
    expect(screen.getByText("Confirm transcript")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Start dictation" }))
    expect(speechRecognitionState.start).toHaveBeenCalledTimes(1)

    speechRecognitionState.isListening = true
    speechRecognitionState.stop.mockClear()
    speechRecognitionState.resetTranscript.mockClear()

    rerender(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={1}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-study-assistant-toggle"))

    expect(speechRecognitionState.stop).toHaveBeenCalledTimes(1)
    expect(speechRecognitionState.resetTranscript).toHaveBeenCalledTimes(1)
    expect(screen.queryByText("Confirm transcript")).not.toBeInTheDocument()
  })

  it("plays back assistant replies on demand", async () => {
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Play reply" }))

    await waitFor(() => {
      expect(speakMock).toHaveBeenCalledWith({
        utterance: "Earlier explanation"
      })
    })
  })

  it("shows assistant errors without blocking review controls", async () => {
    assistantMutateAsync.mockRejectedValue(new Error("assistant failed"))
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))

    await waitFor(() => {
      expect(
        screen.getByText(
          "Study assistant requires an LLM provider. Configure one in Settings → LLM Providers."
        )
      ).toBeInTheDocument()
    })
    expect(screen.getByText("Study assistant unavailable")).toBeInTheDocument()
    const banner = screen
      .getByText("Study assistant requires an LLM provider. Configure one in Settings → LLM Providers.")
      .closest("[role='alert']")
    expect(banner).toHaveAttribute("data-ds-component", "Alert")
    expect(screen.getByTestId("flashcards-review-show-answer")).toBeInTheDocument()
  })

  it.each([
    ["nested response", { response: { status: 409 } }],
    ["transport status", { status: 409 }]
  ])("reloads the latest thread and offers retry actions after a conflict (%s)", async (_shape, status) => {
    assistantMutateAsync
      .mockRejectedValueOnce(Object.assign(new Error("Version mismatch"), status))
      .mockResolvedValueOnce({
        assistant_message: { content: "Retried explanation" }
      })
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))

    await waitFor(() => {
      expect(assistantRefetchMock).toHaveBeenCalled()
      expect(screen.getByText("Fresh thread update")).toBeInTheDocument()
      expect(screen.getByText("Conversation changed elsewhere.")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Retry my message" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry my message" }))

    await waitFor(() => {
      expect(assistantMutateAsync).toHaveBeenNthCalledWith(2, {
        cardUuid: "card-1",
        request: { action: "explain" }
      })
    })
  })

  it("clears the pending request when reloading the latest thread", async () => {
    assistantMutateAsync.mockRejectedValueOnce(
      Object.assign(new Error("Version mismatch"), { response: { status: 409 } })
    )
    const automaticReload = createDeferred<unknown>()
    assistantRefetchMock.mockImplementationOnce(() => automaticReload.promise)
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))

    await waitFor(() => {
      expect(assistantRefetchMock).toHaveBeenCalledTimes(1)
      expect(screen.getByRole("button", { name: /Reload latest/i })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Retry my message" })).toBeInTheDocument()
    })

    const reloadButton = screen.getByRole("button", { name: /Reload latest/i })
    expect(reloadButton).toHaveClass("ant-btn-loading")
    fireEvent.click(reloadButton)
    expect(assistantRefetchMock).toHaveBeenCalledTimes(1)
    expect(
      screen.getByRole("button", { name: "Retry my message" })
    ).toBeInTheDocument()

    automaticReload.resolve(assistantQueryState)
    await waitFor(() => expect(reloadButton).not.toHaveClass("ant-btn-loading"))

    const manualReload = createDeferred<unknown>()
    assistantRefetchMock.mockImplementationOnce(() => manualReload.promise)
    fireEvent.click(reloadButton)

    await waitFor(() => expect(assistantRefetchMock).toHaveBeenCalledTimes(2))
    expect(reloadButton).toHaveClass("ant-btn-loading")
    expect(
      screen.getByRole("button", { name: "Retry my message" })
    ).toBeInTheDocument()

    manualReload.resolve(assistantQueryState)
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Retry my message" })).not.toBeInTheDocument()
    })
    expect(assistantMutateAsync).toHaveBeenCalledTimes(1)
  })

  it("preserves transcript fact-check requests across conflict recovery", async () => {
    assistantMutateAsync
      .mockRejectedValueOnce(Object.assign(new Error("Version mismatch"), { response: { status: 409 } }))
      .mockResolvedValueOnce({
        assistant_message: { content: "Retried fact-check" }
      })
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Fact-check me" }))
    fireEvent.change(screen.getByLabelText("Transcript"), {
      target: { value: "I think the glomerulus filters blood." }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send fact-check" }))

    await waitFor(() => {
      expect(screen.getByText("Conversation changed elsewhere.")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: /Retry/i })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: /Retry/i }))

    await waitFor(() => {
      expect(assistantMutateAsync).toHaveBeenNthCalledWith(2, {
        cardUuid: "card-1",
        request: {
          action: "fact_check",
          message: "I think the glomerulus filters blood.",
          input_modality: "text"
        }
      })
    })
  })

  it("uses refreshed top-level remediation context after conflict recovery", async () => {
    assistantMutateAsync.mockRejectedValueOnce(
      Object.assign(new Error("Version mismatch"), { response: { status: 409 } })
    )
    assistantRefetchMock.mockImplementationOnce(async () => {
      assistantQueryState = {
        ...assistantQueryState,
        data: {
          ...assistantQueryState.data,
          thread: {
            ...assistantQueryState.data.thread,
            version: 2,
            message_count: 2
          },
          messages: [
            ...(assistantQueryState.data?.messages ?? []),
            {
              id: 13,
              thread_id: 9,
              role: "assistant",
              action_type: "follow_up",
              input_modality: "text",
              content: "Fresh thread update",
              structured_payload: {},
              context_snapshot: {},
              provider: "openai",
              model: "gpt-5",
              created_at: "2026-03-13T08:05:00Z",
              client_id: "test"
            }
          ],
          citations: [
            {
              id: 1,
              flashcard_uuid: "card-1",
              source_type: "note",
              source_id: "88",
              citation_text: "Retry context adds the missing remediation quote.",
              locator: "{\"section\":\"retry-context\"}",
              ordinal: 0,
              deleted: false,
              client_id: "test",
              version: 1
            }
          ],
          primary_citation: {
            id: 1,
            flashcard_uuid: "card-1",
            source_type: "note",
            source_id: "88",
            citation_text: "Retry context adds the missing remediation quote.",
            locator: "{\"section\":\"retry-context\"}",
            ordinal: 0,
            deleted: false,
            client_id: "test",
            version: 1
          },
          deep_dive_target: {
            source_type: "note",
            source_id: "88",
            citation_ordinal: 0,
            route_kind: "exact_locator",
            route: "/notes/88?section=retry-context",
            available: true,
            fallback_reason: null
          }
        }
      }
      return assistantQueryState
    })
    renderReviewTab()

    openAssistantPanel()
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))

    await waitFor(() => {
      expect(screen.getByText(/Retry context adds the missing remediation quote\./)).toBeInTheDocument()
      expect(screen.getByRole("link", { name: "Deep dive to source" })).toHaveAttribute(
        "href",
        "/notes/88?section=retry-context"
      )
    })
  })
})
