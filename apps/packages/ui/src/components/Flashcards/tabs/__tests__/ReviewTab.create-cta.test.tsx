import type { Flashcard } from "@/services/flashcards"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { ReviewTab } from "../ReviewTab"
import { clearSetting } from "@/services/settings/registry"
import {
  FLASHCARDS_REVIEW_ONBOARDING_DISMISSED_SETTING,
  FLASHCARDS_SHORTCUT_HINT_DENSITY_SETTING
} from "@/services/settings/ui-settings"
import { FLASHCARDS_HELP_LINKS, FLASHCARDS_LAYOUT_GUARDRAILS } from "../../constants"
import {
  useDecksQuery,
  useCramQueueQuery,
  useReviewQuery,
  useReviewFlashcardMutation,
  useEndFlashcardReviewSessionMutation,
  useRecentFlashcardReviewSessionsQuery,
  useFlashcardAssistantQuery,
  useFlashcardAssistantRespondMutation,
  useUpdateFlashcardMutation,
  useResetFlashcardSchedulingMutation,
  useDeleteFlashcardMutation,
  useGlobalFlashcardTagSuggestionsQuery,
  useFlashcardShortcuts,
  useDebouncedFormField,
  useDueCountsQuery,
  useDeckDueCountsQuery,
  useReviewAnalyticsSummaryQuery,
  useHasCardsQuery,
  useNextDueQuery
} from "../../hooks"

const { trackErrorRecoveryTelemetryMock } = vi.hoisted(() => ({
  trackErrorRecoveryTelemetryMock: vi.fn().mockResolvedValue(undefined)
}))

const { settingsStore } = vi.hoisted(() => ({
  settingsStore: new Map<string, unknown>()
}))

const { navigateMock } = vi.hoisted(() => ({
  navigateMock: vi.fn()
}))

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
    useNavigate: () => navigateMock
  }
})

vi.mock("@/utils/flashcards-error-recovery-telemetry", () => ({
  trackFlashcardsErrorRecoveryTelemetry: trackErrorRecoveryTelemetryMock
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: vi.fn(async (key: string) => settingsStore.get(key) ?? false),
    setSetting: vi.fn(async (key: string, value: unknown) => {
      settingsStore.set(key, value)
    }),
    clearSetting: vi.fn(async (key: string) => {
      settingsStore.delete(key)
    })
  }
})

const messageSpies = {
  success: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
  warning: vi.fn(),
  loading: vi.fn(),
  open: vi.fn(),
  destroy: vi.fn()
}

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

const createReviewCard = (overrides: Partial<Flashcard> = {}): Flashcard => ({
  uuid: "active-card-1",
  deck_id: 11,
  front: "Question",
  back: "Answer",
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
  queue_state: "review",
  ...overrides
})

describe("ReviewTab create CTA visibility", () => {
  const originalMatchMedia = window.matchMedia

  beforeAll(() => {
    if (typeof window.matchMedia !== "function") {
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
  })

  afterAll(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: originalMatchMedia
    })
  })

  beforeEach(async () => {
    vi.clearAllMocks()
    trackErrorRecoveryTelemetryMock.mockClear()
    navigateMock.mockReset()
    settingsStore.clear()
    Object.values(messageSpies).forEach((spy) => spy.mockReset())
    await clearSetting(FLASHCARDS_SHORTCUT_HINT_DENSITY_SETTING)
    await clearSetting(FLASHCARDS_REVIEW_ONBOARDING_DISMISSED_SETTING)
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [],
      isLoading: false
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({ data: [] } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: null,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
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
      data: { due: 0, new: 0, learning: 0, total: 0 },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useDeckDueCountsQuery).mockReturnValue({
      data: {}
    } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: null,
      isLoading: false
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({
      data: false
    } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({
      data: null
    } as any)
    vi.mocked(useEndFlashcardReviewSessionMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useRecentFlashcardReviewSessionsQuery).mockReturnValue({
      data: [],
      isLoading: false
    } as any)
  })

  it("avoids duplicate top-bar create CTA and routes empty-state create action when there is no active review card", () => {
    const onNavigateToCreate = vi.fn()

    render(
      <ReviewTab
        onNavigateToCreate={onNavigateToCreate}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.queryByTestId("flashcards-review-create-cta")).not.toBeInTheDocument()
    const topbarPrimaryButtons = screen
      .getByTestId("flashcards-review-topbar")
      .querySelectorAll(".ant-btn-primary")
    expect(topbarPrimaryButtons.length).toBeLessThanOrEqual(
      FLASHCARDS_LAYOUT_GUARDRAILS.review.maxTopbarPrimaryCtas.empty
    )

    fireEvent.click(screen.getByTestId("flashcards-review-empty-create-cta"))
    expect(onNavigateToCreate).toHaveBeenCalledTimes(1)
  })

  it("shows first-run onboarding guidance with create/import/generate actions", () => {
    const onNavigateToCreate = vi.fn()
    const onNavigateToImport = vi.fn()
    const onNavigateToGenerate = vi.fn()

    render(
      <ReviewTab
        onNavigateToCreate={onNavigateToCreate}
        onNavigateToImport={onNavigateToImport}
        onNavigateToGenerate={onNavigateToGenerate}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    const onboardingGuide = screen.getByTestId("flashcards-review-onboarding-guide")
    expect(onboardingGuide).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(onboardingGuide).toHaveAttribute("aria-live", "off")
    expect(within(onboardingGuide).queryByText(/LLM provider/i)).not.toBeInTheDocument()
    expect(
      within(onboardingGuide).queryByText(/require.*provider/i)
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("flashcards-review-scheduler-preview")).toHaveTextContent(
      "Scheduler"
    )
    expect(screen.getByTestId("flashcards-review-onboarding-doc-link")).toHaveAttribute(
      "href",
      FLASHCARDS_HELP_LINKS.ratings
    )
    expect(screen.getByTestId("flashcards-review-empty-actions")).toHaveClass(
      "flex",
      "flex-wrap",
      "justify-center"
    )

    fireEvent.click(screen.getByTestId("flashcards-review-empty-create-cta"))
    fireEvent.click(screen.getByTestId("flashcards-review-empty-import-cta"))
    fireEvent.click(screen.getByTestId("flashcards-review-empty-generate-cta"))

    expect(onNavigateToCreate).toHaveBeenCalledTimes(1)
    expect(onNavigateToImport).toHaveBeenCalledTimes(1)
    expect(onNavigateToGenerate).toHaveBeenCalledTimes(1)
  })

  it("persists onboarding dismissal across remounts", async () => {
    const { unmount } = render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-review-onboarding-dismiss"))
    await waitFor(() => {
      expect(screen.queryByTestId("flashcards-review-onboarding-guide")).not.toBeInTheDocument()
    })
    unmount()

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    await waitFor(() => {
      expect(screen.queryByTestId("flashcards-review-onboarding-guide")).not.toBeInTheDocument()
    })
  })

  it("hides the top-bar create action during active review while keeping controls accessible", () => {
    vi.mocked(useReviewQuery).mockReturnValue({
      data: {
        uuid: "active-card-1",
        deck_id: 11,
        front: "Question",
        back: "Answer",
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
        reverse: false
      }
    } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({
      data: true
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.queryByTestId("flashcards-review-create-cta")).not.toBeInTheDocument()
    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: false })
    )
    expect(screen.getByTestId("flashcards-focus-header")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Show answer (Space)" })).toBeInTheDocument()
    const focusHeaderPrimaryButtons = screen
      .getByTestId("flashcards-focus-header")
      .querySelectorAll(".ant-btn-primary")
    expect(focusHeaderPrimaryButtons).toHaveLength(
      FLASHCARDS_LAYOUT_GUARDRAILS.review.maxTopbarPrimaryCtas.active
    )
  })

  it("keeps a visible re-rate action after rating an active review card", async () => {
    const user = userEvent.setup()
    let currentCard = createReviewCard({
      uuid: "active-card-1",
      deck_id: 11,
      front: "Question",
      back: "Answer"
    })
    const nextCard = createReviewCard({
      uuid: "active-card-2",
      deck_id: 11,
      front: "Next question",
      back: "Next answer",
      version: 3
    })

    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockImplementation(
      () =>
        ({
          data: currentCard,
          isLoading: false,
          isFetching: false,
          refetch: vi.fn().mockResolvedValue(undefined)
        }) as any
    )
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn().mockImplementation(async () => {
        currentCard = nextCard
        return {
          uuid: "active-card-1",
          ef: 2.6,
          interval_days: 2,
          repetitions: 2,
          lapses: 0,
          due_at: "2026-02-20T09:30:00.000Z",
          version: 2
        }
      }),
      isPending: false
    } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 2, new: 0, learning: 0, total: 2 },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({
      data: true
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(await screen.findByRole("button", { name: /show answer/i })).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: /show answer/i }))
    await user.click(screen.getByRole("button", { name: /good/i }))
    expect(await screen.findByRole("button", { name: /undo last rating/i })).toBeInTheDocument()
  })

  it("shows due counts in deck selector labels when available", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useDeckDueCountsQuery).mockReturnValue({
      data: {
        11: { due: 7, new: 3, learning: 2, total: 12 }
      }
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.mouseDown(screen.getByRole("combobox"))
    expect(screen.getByText("Biology (12 ready)")).toBeInTheDocument()
  })

  it("shows deck study dashboard actions from review analytics", () => {
    const onReviewDeckChange = vi.fn()
    const onNavigateToManageDeck = vi.fn()
    const onNavigateToSchedulerDeck = vi.fn()
    const onNavigateToExportDeck = vi.fn()

    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: {
        reviewed_today: 0,
        retention_rate_today: null,
        lapse_rate_today: null,
        avg_answer_time_ms_today: null,
        study_streak_days: 0,
        generated_at: "2026-02-18T12:00:00.000Z",
        decks: [
          {
            deck_id: 11,
            deck_name: "Biology",
            total: 20,
            new: 2,
            learning: 1,
            due: 1,
            mature: 16
          }
        ]
      },
      isLoading: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={onReviewDeckChange}
        isActive
        onNavigateToManageDeck={onNavigateToManageDeck}
        onNavigateToSchedulerDeck={onNavigateToSchedulerDeck}
        onNavigateToExportDeck={onNavigateToExportDeck}
      />
    )

    const dashboard = screen.getByTestId("flashcards-deck-study-dashboard")
    const row = within(dashboard).getByTestId("flashcards-deck-study-dashboard-row-11")
    expect(within(row).getByText("Biology")).toBeInTheDocument()
    expect(within(row).getByText("Due: 1")).toBeInTheDocument()
    expect(within(row).getByText("New: 2")).toBeInTheDocument()
    expect(within(row).getByText("Learning: 1")).toBeInTheDocument()

    fireEvent.click(within(row).getByRole("button", { name: "Review 3 ready" }))
    fireEvent.click(within(row).getByRole("button", { name: "Cram" }))
    fireEvent.click(within(row).getByRole("button", { name: "Edit" }))
    fireEvent.click(within(row).getByRole("button", { name: "Scheduler" }))
    fireEvent.click(within(row).getByRole("button", { name: "Export" }))

    expect(onReviewDeckChange).toHaveBeenCalledWith(11)
    expect(onReviewDeckChange).toHaveBeenCalledTimes(2)
    expect(onNavigateToManageDeck).toHaveBeenCalledWith(11)
    expect(onNavigateToSchedulerDeck).toHaveBeenCalledWith(11)
    expect(onNavigateToExportDeck).toHaveBeenCalledWith(11)
  })

  it("shows the all-deck dashboard before starting an all-deck due review", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: createReviewCard({ front: "Global due question" }),
      isLoading: false,
      isFetching: false,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: {
        reviewed_today: 0,
        retention_rate_today: null,
        lapse_rate_today: null,
        avg_answer_time_ms_today: null,
        study_streak_days: 0,
        generated_at: "2026-02-18T12:00:00.000Z",
        decks: [
          {
            deck_id: 11,
            deck_name: "Biology",
            total: 20,
            new: 2,
            learning: 1,
            due: 1,
            mature: 16
          }
        ]
      },
      isLoading: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-review-deck-dashboard")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-deck-study-dashboard")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Review all due" })).toBeInTheDocument()
    expect(screen.queryByText("Global due question")).not.toBeInTheDocument()
  })

  it("keeps the all-due action name stable through loading and completion", async () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }], isLoading: false,
    } as ReturnType<typeof useDecksQuery>)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as ReturnType<typeof useHasCardsQuery>)
    const card = createReviewCard({ front: "Global due question" })
    type ReviewQueryFixture = Pick<ReturnType<typeof useReviewQuery>, "data" | "isLoading" | "isFetching" | "refetch">
    const setReviewQuery = (loading: boolean) => {
      vi.mocked<(...args: Parameters<typeof useReviewQuery>) => ReviewQueryFixture>(useReviewQuery).mockReturnValue({
        data: card, isLoading: loading, isFetching: loading,
        refetch: vi.fn<ReturnType<typeof useReviewQuery>["refetch"]>().mockResolvedValue(undefined),
      })
    }
    setReviewQuery(false)
    const props = {
      onNavigateToCreate: vi.fn(), onNavigateToImport: vi.fn(),
      reviewDeckId: undefined, onReviewDeckChange: vi.fn(), isActive: true,
    }
    const { rerender } = render(<ReviewTab {...props} />)
    for (const loading of [true, false]) {
      setReviewQuery(loading)
      rerender(<ReviewTab {...props} />)
      const button = await screen.findByRole("button", { name: "Review all due" })
      expect(button).toHaveAttribute("aria-busy", String(loading))
      if (loading) expect(button).toBeDisabled()
      else {
        expect(button).toBeEnabled()
        expect(within(button).queryByRole("img", { name: "loading" })).not.toBeInTheDocument()
      }
    }
  })

  it("starts the all-deck due review from the dashboard action", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: createReviewCard({ front: "Global due question" }),
      isLoading: false,
      isFetching: false,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Review all due" }))

    expect(screen.getByTestId("flashcards-review-active-card")).toBeInTheDocument()
    expect(screen.getByText("Global due question")).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-review-deck-dashboard")).not.toBeInTheDocument()
  })

  it("keeps the selected-deck study path direct", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: createReviewCard({ front: "Selected deck question" }),
      isLoading: false,
      isFetching: false,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-review-active-card")).toBeInTheDocument()
    expect(screen.getByText("Selected deck question")).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-review-deck-dashboard")).not.toBeInTheDocument()
  })

  it("resets the all-deck dashboard gate after scope changes", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: createReviewCard({ front: "Global due question" }),
      isLoading: false,
      isFetching: false,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)

    const { rerender } = render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )
    fireEvent.click(screen.getByRole("button", { name: "Review all due" }))
    expect(screen.getByText("Global due question")).toBeInTheDocument()

    rerender(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )
    expect(screen.getByTestId("flashcards-review-active-card")).toBeInTheDocument()

    rerender(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={undefined}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-review-deck-dashboard")).toBeInTheDocument()
    expect(screen.queryByText("Global due question")).not.toBeInTheDocument()
  })

  it("does not fetch dashboard analytics while the review card query is loading", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: null,
      isLoading: true,
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(useReviewAnalyticsSummaryQuery).toHaveBeenCalledWith(11, undefined)
    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: false })
    )
    expect(useReviewAnalyticsSummaryQuery).toHaveBeenCalledWith(
      null,
      expect.objectContaining({ enabled: false })
    )
  })

  it("force-shows the addressed workspace deck without widening the visible deck list", () => {
    vi.mocked(useDecksQuery).mockImplementation((params: any) => ({
      data: params?.includeWorkspaceItems
        ? [
            {
              id: 9,
              name: "Workspace Biology",
              workspace_id: "workspace-77"
            }
          ]
        : [],
      isLoading: false
    } as any))

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={9}
        onReviewDeckChange={() => {}}
        isActive
        forceShowWorkspaceItems
      />
    )

    expect(screen.getByText("Workspace Biology")).toBeInTheDocument()
    expect(vi.mocked(useHasCardsQuery)).toHaveBeenLastCalledWith(
      expect.objectContaining({
        includeWorkspaceItems: true
      })
    )
  })

  it("matches baseline snapshot for active review state", () => {
    vi.mocked(useReviewQuery).mockReturnValue({
      data: {
        uuid: "active-card-snapshot",
        deck_id: 11,
        front: "Question snapshot",
        back: "Answer snapshot",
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
        reverse: false
      }
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 }
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-focus-header")).toMatchSnapshot()
    expect(screen.getByTestId("flashcards-review-active-card")).toMatchSnapshot()
  })

  it("matches baseline snapshot for caught-up completion state", () => {
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({
      data: [
        {
          uuid: "cram-card-snapshot",
          deck_id: 11,
          front: "Cram snapshot front",
          back: "Cram snapshot back",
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
          reverse: false
        }
      ]
    } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-review-topbar")).toMatchSnapshot()
    expect(screen.getByTestId("flashcards-review-empty-card")).toMatchSnapshot()
  })

  it("keeps undo visible after rating into the completion state", async () => {
    let currentCard: any = {
      uuid: "active-card-complete",
      deck_id: 11,
      front: "Question complete",
      back: "Answer complete",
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
      reverse: false
    }
    vi.mocked(useReviewQuery).mockImplementation(
      () =>
        ({
          data: currentCard,
          refetch: vi.fn().mockResolvedValue(undefined)
        }) as any
    )
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn().mockImplementation(async () => {
        currentCard = null
        return {
          uuid: "active-card-complete",
          ef: 2.6,
          interval_days: 2,
          repetitions: 2,
          lapses: 0,
          due_at: "2026-02-20T09:30:00.000Z",
          version: 2
        }
      }),
      isPending: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-review-empty-card")).toBeInTheDocument()
      expect(screen.getByTestId("flashcards-review-undo-rating")).toBeInTheDocument()
    })
  })

  it("does not offer practice again when caught up without cram cards", () => {
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({ data: [] } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: true, limit: 1 })
    )
    expect(screen.queryByRole("button", { name: /Practice again/i })).not.toBeInTheDocument()
  })

  it("keeps practice again hidden while caught-up cram availability is loading", () => {
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({
      data: undefined,
      isLoading: true,
      isFetching: true
    } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: true, limit: 1 })
    )
    expect(screen.queryByRole("button", { name: /Practice again/i })).not.toBeInTheDocument()
  })

  it("offers completion actions for recovery, creation, management, and scheduling", () => {
    const onNavigateToCreate = vi.fn()
    const onNavigateToManageDeck = vi.fn()
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({
      data: [
        {
          uuid: "cram-card-completion",
          deck_id: 11,
          front: "Cram completion front",
          back: "Cram completion back",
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
          reverse: false
        }
      ]
    } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)

    render(
      <ReviewTab
        onNavigateToCreate={onNavigateToCreate}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
        onNavigateToManageDeck={onNavigateToManageDeck}
      />
    )

    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: true, limit: 1 })
    )

    const completionCard = screen.getByTestId("flashcards-review-empty-card")
    expect(completionCard).toHaveTextContent("You're all caught up!")
    expect(completionCard).toHaveTextContent("No cards are due for review. Great job!")
    expect(within(completionCard).getByRole("button", { name: "Practice again" })).toBeInTheDocument()
    expect(within(completionCard).getByRole("button", { name: "Create card" })).toBeInTheDocument()
    expect(within(completionCard).getByRole("button", { name: "Manage deck/cards" })).toBeInTheDocument()
    expect(within(completionCard).getByRole("button", { name: "Open scheduler" })).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-review-create-cta")).not.toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-deck-study-dashboard")).not.toBeInTheDocument()
    expect(screen.getAllByRole("button", { name: "Create card" })).toHaveLength(1)

    fireEvent.click(within(completionCard).getByRole("button", { name: "Create card" }))
    expect(onNavigateToCreate).toHaveBeenCalledTimes(1)

    fireEvent.click(within(completionCard).getByRole("button", { name: "Manage deck/cards" }))
    expect(onNavigateToManageDeck).toHaveBeenCalledWith(11)

    fireEvent.click(screen.getByTestId("flashcards-review-open-scheduler"))
    const schedulerRoute = navigateMock.mock.calls.at(-1)?.[0]
    expect(schedulerRoute).toEqual(expect.stringContaining("tab=scheduler"))
    expect(schedulerRoute).toEqual(expect.stringContaining("deck_id=11"))

    fireEvent.click(screen.getByTestId("flashcards-review-practice-again"))
    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.not.objectContaining({ limit: 1 })
    )
    expect(screen.getByTestId("flashcards-review-cram-tag")).toBeInTheDocument()
  })

  it("does not apply a hidden cram tag to caught-up due-mode availability probes", () => {
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({ data: [] } as any)
    vi.mocked(useNextDueQuery).mockReturnValue({ data: null } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByText("Cram"))
    fireEvent.change(screen.getByTestId("flashcards-review-cram-tag"), {
      target: { value: "biology" }
    })
    fireEvent.click(screen.getByText("Due only"))

    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[1]).toBeUndefined()
    expect(vi.mocked(useCramQueueQuery).mock.calls.at(-1)?.[2]).toEqual(
      expect.objectContaining({ enabled: true, limit: 1 })
    )
  })

  it("keeps deck navigation available when a cram tag filter has no matches", () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [{ id: 11, name: "Biology" }],
      isLoading: false
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 0, learning: 0, total: 0 }
    } as any)
    vi.mocked(useCramQueueQuery).mockReturnValue({
      data: [],
      isSuccess: true,
      isError: false,
      isLoading: false,
      isFetching: false
    } as any)
    vi.mocked(useReviewAnalyticsSummaryQuery).mockReturnValue({
      data: {
        reviewed_today: 0,
        retention_rate_today: null,
        lapse_rate_today: null,
        avg_answer_time_ms_today: null,
        study_streak_days: 0,
        generated_at: "2026-02-18T12:00:00.000Z",
        decks: [
          {
            deck_id: 11,
            deck_name: "Biology",
            total: 20,
            new: 2,
            learning: 1,
            due: 0,
            mature: 17
          }
        ]
      },
      isLoading: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByText("Cram"))
    fireEvent.change(screen.getByTestId("flashcards-review-cram-tag"), {
      target: { value: "biology" }
    })

    const emptyCard = screen.getByTestId("flashcards-review-empty-card")
    expect(emptyCard).toHaveTextContent("No cards match this cram tag filter.")
    expect(screen.getByTestId("flashcards-deck-study-dashboard")).toBeInTheDocument()
  })

  it("distinguishes scheduled due cards from the available study queue", () => {
    vi.mocked(useReviewQuery).mockReturnValue({
      data: {
        uuid: "active-card-new",
        deck_id: 11,
        front: "New question",
        back: "New answer",
        notes: null,
        extra: null,
        is_cloze: false,
        tags: [],
        ef: 2.5,
        interval_days: 0,
        repetitions: 0,
        lapses: 0,
        due_at: null,
        last_reviewed_at: null,
        last_modified: null,
        deleted: false,
        client_id: "test",
        version: 1,
        model_type: "basic",
        reverse: false
      }
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 0, new: 1, learning: 0, total: 1 }
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent(
      "Study queue"
    )
    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent(
      "Available now: 1"
    )
    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent(
      "new: 1"
    )
    expect(screen.getByTestId("flashcards-review-progress")).toHaveTextContent(
      "due: 0"
    )
    expect(screen.getByTestId("flashcards-review-progress")).not.toHaveTextContent(
      "Scheduled due"
    )
  })

  it("shows explicit version-conflict guidance when review submission fails with conflict", async () => {
    const refetchReviewMock = vi.fn().mockResolvedValue(undefined)
    const refetchCountsMock = vi.fn().mockResolvedValue(undefined)
    vi.mocked(useReviewQuery).mockReturnValue({
      data: {
        uuid: "active-card-error",
        deck_id: 11,
        front: "Question error",
        back: "Answer error",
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
        reverse: false
      },
      refetch: refetchReviewMock
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 },
      refetch: refetchCountsMock
    } as any)
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn().mockRejectedValue({
        status: 409,
        message: "Version mismatch: expected 4, got 5"
      }),
      isPending: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))

    await waitFor(() => {
      expect(messageSpies.error).toHaveBeenCalled()
    })
    expect(screen.getByTestId("flashcards-review-retry-alert")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("flashcards-review-reload-button"))
    await waitFor(() => {
      expect(refetchReviewMock).toHaveBeenCalledTimes(1)
      expect(refetchCountsMock).toHaveBeenCalledTimes(1)
      expect(messageSpies.info).toHaveBeenCalled()
    })
    const latestError = String(messageSpies.error.mock.calls.at(-1)?.[0] || "")
    expect(latestError).toContain("FLASHCARDS_VERSION_CONFLICT")
    expect(latestError).toContain("Refresh")
    expect(trackErrorRecoveryTelemetryMock).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "flashcards_mutation_failed",
        surface: "review",
        error_code: "FLASHCARDS_VERSION_CONFLICT"
      })
    )
    expect(trackErrorRecoveryTelemetryMock).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "flashcards_recovered_by_reload",
        surface: "review",
        error_code: "FLASHCARDS_VERSION_CONFLICT"
      })
    )
  })

  it("retries failed review submissions with preserved answer timing", async () => {
    const mutateAsync = vi
      .fn()
      .mockRejectedValueOnce(new Error("Failed to fetch"))
      .mockResolvedValueOnce({
        uuid: "active-card-retry",
        ef: 2.6,
        interval_days: 2,
        repetitions: 2,
        lapses: 0,
        due_at: "2026-02-20T09:30:00.000Z",
        version: 2
      })
    vi.mocked(useReviewQuery).mockReturnValue({
      data: {
        uuid: "active-card-retry",
        deck_id: 11,
        front: "Retry question",
        back: "Retry answer",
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
        reverse: false
      },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useHasCardsQuery).mockReturnValue({ data: true } as any)
    vi.mocked(useDueCountsQuery).mockReturnValue({
      data: { due: 1, new: 0, learning: 0, total: 1 },
      refetch: vi.fn().mockResolvedValue(undefined)
    } as any)
    vi.mocked(useReviewFlashcardMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(
      <ReviewTab
        onNavigateToCreate={() => {}}
        onNavigateToImport={() => {}}
        reviewDeckId={11}
        onReviewDeckChange={() => {}}
        isActive
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-review-show-answer"))
    fireEvent.click(screen.getByTestId("flashcards-review-rate-3"))
    await waitFor(() => {
      expect(screen.getByTestId("flashcards-review-retry-alert")).toBeInTheDocument()
    })
    const retryAlert = screen.getByTestId("flashcards-review-retry-alert")
    expect(retryAlert).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(retryAlert).toHaveClass("w-full", "text-left")

    const firstAttempt = mutateAsync.mock.calls[0][0]
    expect(typeof firstAttempt.answerTimeMs).toBe("number")

    fireEvent.click(screen.getByTestId("flashcards-review-retry-button"))

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(2)
    })
    const secondAttempt = mutateAsync.mock.calls[1][0]
    expect(secondAttempt.answerTimeMs).toBe(firstAttempt.answerTimeMs)
    await waitFor(() => {
      expect(screen.queryByTestId("flashcards-review-retry-alert")).not.toBeInTheDocument()
    })
    expect(trackErrorRecoveryTelemetryMock).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "flashcards_retry_requested",
        surface: "review",
        error_code: "FLASHCARDS_NETWORK"
      })
    )
    expect(trackErrorRecoveryTelemetryMock).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "flashcards_retry_succeeded",
        surface: "review",
        error_code: "FLASHCARDS_NETWORK"
      })
    )
  }, 15000)
})
