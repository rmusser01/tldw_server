import React from "react"
import { isInactiveFlashcardReviewSessionError, useFlashcardReviewRun } from "../hooks/useFlashcardReviewRun"
import {
  Button,
  Card,
  Drawer,
  Empty,
  Input,
  Segmented,
  Select,
  Space,
  Switch,
  Tag,
  Tooltip,
  Typography
} from "antd"
import { ArrowLeft, X, Minus, Check, Star, Calendar, Undo2, HelpCircle, Loader2, PauseCircle, Clock } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useInRouterContext, useNavigate } from "react-router-dom"
import { SafeFlashcardLink } from "../components/SafeFlashcardLink"
import { Alert } from "@/components/ui/primitives"
import { LoadingState } from "@/components/ui/feedback/LoadingState"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { Deck, DeckReviewPromptSide, Flashcard, FlashcardStateAction, FlashcardUpdate } from "@/services/flashcards"
import type {
  SourceReviewFlashcardsIntent,
  SourceReviewHandoffPayload
} from "@/services/tldw/source-review-handoff"
import { getSetting, setSetting } from "@/services/settings/registry"
import { FLASHCARDS_REVIEW_ONBOARDING_DISMISSED_SETTING } from "@/services/settings/ui-settings"
import { trackFlashcardsShortcutHintTelemetry } from "@/utils/flashcards-shortcut-hint-telemetry"
import { FLASHCARDS_DRAWER_WRAPPER_STYLE, FLASHCARDS_HELP_LINKS } from "../constants"
import {
  useDecksQuery,
  useCramQueueQuery,
  useReviewQuery,
  useReviewFlashcardMutation,
  useUndoLastReviewMutation,
  useFlashcardStateMutation,
  useEndFlashcardReviewSessionMutation,
  useFlashcardAssistantQuery,
  useFlashcardAssistantRespondMutation,
  useUpdateFlashcardMutation,
  useResetFlashcardSchedulingMutation,
  useDeleteFlashcardMutation,
  useFlashcardShortcuts,
  useDueCountsQuery,
  useDeckDueCountsQuery,
  useReviewAnalyticsSummaryQuery,
  useHasCardsQuery,
  useNextDueQuery
} from "../hooks"
import {
  DeckStudyDashboard,
  MarkdownWithBoundary,
  ReviewProgress,
  ReviewAnalyticsSummary,
  FlashcardEditDrawer,
  FlashcardStudyAssistantPanel,
  SourceReviewDuePanel
} from "../components"
import { RecentStudySessions } from "../components/RecentStudySessions"
import { StudyPackCardBrowser } from "../components/StudyPackCardBrowser"
import { calculateIntervals } from "../utils/calculateIntervals"
import {
  formatFlashcardLongDateTime,
  formatFlashcardReviewGap,
  formatFlashcardRelativeTime
} from "../utils/date-display"
import { formatCardType } from "../utils/model-type-labels"
import { FlashcardQueueStateBadge } from "../utils/queue-state-badges"
import { buildReviewUndoState } from "../utils/review-undo"
import { getFlashcardSourceMeta } from "../utils/source-reference"
import {
  formatFlashcardsUiErrorMessage,
  mapFlashcardsUiError,
  type FlashcardsUiErrorCode
} from "../utils/error-taxonomy"
import type { StudyAssistantRespondRequest } from "@/services/flashcards"
import { trackFlashcardsErrorRecoveryTelemetry } from "@/utils/flashcards-error-recovery-telemetry"
import { StudySuggestionsPanel } from "@/components/StudySuggestions/StudySuggestionsPanel"
import {
  parseStudySuggestionTargetId,
  type StudySuggestionActionRequest,
  type StudySuggestionActionResponse
} from "@/services/studySuggestions"
import { buildQuizAssessmentRouteFromFlashcards } from "@/services/tldw/quiz-flashcards-handoff"
import { useFlashcardsShortcutHintDensity } from "../hooks/useFlashcardsShortcutHintDensity"

const { Text, Title } = Typography
const CRAM_AVAILABILITY_LIMIT = 1

interface ReviewTabProps {
  onNavigateToCreate: () => void
  onNavigateToImport: () => void
  onNavigateToGenerate?: () => void
  reviewDeckId: number | null | undefined
  onReviewDeckChange: (deckId: number | null | undefined) => void
  reviewOverrideCard?: Flashcard | null
  onClearOverride?: () => void
  isActive: boolean
  forceShowWorkspaceItems?: boolean
  onNavigateToManageDeck?: (deckId: number) => void
  onNavigateToSchedulerDeck?: (deckId: number) => void
  onNavigateToExportDeck?: (deckId: number) => void
  onDeleteDeck?: (deck: Deck) => void
  onShareDeck?: (deck: Deck) => void
  onNavigateToReviewPlans?: () => void
  onSourceReviewGenerate?: (intent: SourceReviewFlashcardsIntent) => void
  onSourceReviewQuiz?: (payload: SourceReviewHandoffPayload) => void
  onFocusModeChange?: (active: boolean) => void
}

interface ReviewFailureState {
  code: FlashcardsUiErrorCode
  message: string
  retry: {
    cardUuid: string
    rating: number
    answerTimeMs?: number
  }
  canReload: boolean
}

/**
 * Review tab for studying flashcards with spaced repetition.
 */
export const ReviewTab: React.FC<ReviewTabProps> = ({
  onNavigateToCreate,
  onNavigateToImport,
  onNavigateToGenerate,
  reviewDeckId,
  onReviewDeckChange,
  reviewOverrideCard,
  onClearOverride,
  isActive,
  forceShowWorkspaceItems = false,
  onNavigateToManageDeck,
  onNavigateToSchedulerDeck,
  onNavigateToExportDeck,
  onDeleteDeck,
  onShareDeck,
  onNavigateToReviewPlans,
  onSourceReviewGenerate,
  onSourceReviewQuiz,
  onFocusModeChange
}) => {
  const { t } = useTranslation(["option", "common"])
  const navigate = useNavigate()
  const inRouterContext = useInRouterContext()
  const message = useAntdMessage()
  const promptContainerRef = React.useRef<HTMLDivElement | null>(null)
  const answerContainerRef = React.useRef<HTMLDivElement | null>(null)
  const [liveAnnouncement, setLiveAnnouncement] = React.useState("")
  const reportUiError = React.useCallback(
    (error: unknown, operation: string, fallback: string) => {
      const mapped = mapFlashcardsUiError(error, {
        operation,
        fallback
      })
      if (isInactiveFlashcardReviewSessionError(error)) {
        mapped.message = t("option:flashcards.reviewSessionInactive", {
          defaultValue: "This study session has ended. Start a new session to rate this card."
        })
      }
      console.warn("[flashcards:error]", {
        code: mapped.code,
        status: mapped.status,
        operation,
        raw: mapped.rawMessage
      })
      void trackFlashcardsErrorRecoveryTelemetry({
        type: "flashcards_mutation_failed",
        surface: "review",
        operation,
        error_code: mapped.code,
        status: mapped.status ?? null,
        retriable: mapped.code !== "FLASHCARDS_VALIDATION"
      })
      message.error(formatFlashcardsUiErrorMessage(mapped))
      return mapped
    },
    [message, t]
  )

  // State
  const [showAnswer, setShowAnswer] = React.useState(false)
  const [assistantOpen, setAssistantOpen] = React.useState(false)
  const [reviewedCount, setReviewedCount] = React.useState(0)
  const [localOverrideCard, setLocalOverrideCard] = React.useState<Flashcard | null>(null)
  const [editDrawerOpen, setEditDrawerOpen] = React.useState(false)
  const [browseDeckId, setBrowseDeckId] = React.useState<number | null>(null)
  const closeCardBrowser = React.useCallback(() => setBrowseDeckId(null), [])
  const browseOpen = isActive && reviewDeckId != null && browseDeckId === reviewDeckId
  const [showRatingRationale, setShowRatingRationale] = React.useState(false)
  const [reviewMode, setReviewMode] = React.useState<"due" | "cram">("due")
  const [cramTag, setCramTag] = React.useState("")
  const [cramUpdatesSchedule, setCramUpdatesSchedule] = React.useState(false)
  const [practicedCramCardIds, setPracticedCramCardIds] = React.useState<Set<string>>(() => new Set())
  const [reviewFailure, setReviewFailure] = React.useState<ReviewFailureState | null>(
    null
  )
  const [isReloadingFailedCard, setIsReloadingFailedCard] = React.useState(false)
  const [isReviewOnboardingDismissed, setIsReviewOnboardingDismissed] = React.useState(false)
  const [selectedStudySessionId, setSelectedStudySessionId] = React.useState<number | null>(null)
  const [allDeckReviewStarted, setAllDeckReviewStarted] = React.useState(false)
  const [shortcutHintDensity, setShortcutHintDensity] = useFlashcardsShortcutHintDensity()
  const [sessionReviewPromptSide, setSessionReviewPromptSide] = React.useState<DeckReviewPromptSide | null>(null)

  // Undo state - stores the last reviewed card for potential re-rating
  const [lastReviewedCard, setLastReviewedCard] = React.useState<Flashcard | null>(null)
  const [showUndoButton, setShowUndoButton] = React.useState(false)
  const [undoCountdown, setUndoCountdown] = React.useState(0)
  const undoTimeoutRef = React.useRef<number | null>(null)
  const undoIntervalRef = React.useRef<number | null>(null)
  const autoRevealAnswerRef = React.useRef(false)
  const autoEndSessionAttemptedRef = React.useRef<number | null>(null)

  // Auto-track answer time - stores the timestamp when answer was revealed
  const answerStartTimeRef = React.useRef<number | null>(null)

  // Queries and mutations
  const visibilityOptions = React.useMemo(
    () => (forceShowWorkspaceItems ? { includeWorkspaceItems: true } : undefined),
    [forceShowWorkspaceItems]
  )
  const decksQuery = useDecksQuery(visibilityOptions)
  const directPathDecksQuery = useDecksQuery(
    forceShowWorkspaceItems && reviewDeckId != null
      ? { includeWorkspaceItems: true }
      : { enabled: false }
  )
  const reviewQuery = useReviewQuery(reviewDeckId, {
    enabled: reviewMode === "due",
    ...(visibilityOptions ?? {})
  })
  const cramTagFilter = cramTag.trim() || undefined
  const reviewMutation = useReviewFlashcardMutation()
  const undoReviewMutation = useUndoLastReviewMutation()
  const stateMutation = useFlashcardStateMutation()
  const updateMutation = useUpdateFlashcardMutation()
  const resetSchedulingMutation = useResetFlashcardSchedulingMutation()
  const deleteMutation = useDeleteFlashcardMutation()
  const dueCountsQuery = useDueCountsQuery(reviewDeckId, visibilityOptions)
  const deckDueCountsQuery = useDeckDueCountsQuery()
  const analyticsSummaryQuery = useReviewAnalyticsSummaryQuery(reviewDeckId, visibilityOptions)
  const hasCardsQuery = useHasCardsQuery(visibilityOptions)
  const endReviewSessionMutation = useEndFlashcardReviewSessionMutation()
  const activeCramTagFilter = reviewMode === "cram" ? cramTagFilter : undefined
  const reviewRun = useFlashcardReviewRun({
    context: { review_mode: reviewMode, deck_id: reviewDeckId ?? null, tag_filter: activeCramTagFilter ?? null },
    enabled: isActive && (reviewMode === "due" || cramUpdatesSchedule),
    review: reviewMutation.mutateAsync,
    end: endReviewSessionMutation.mutateAsync,
    onCloseError: error => reportUiError(error, "ending the review session", t("option:flashcards.reviewSessionEndFailed", { defaultValue: "Failed to end session." }))
  })
  const activeReviewSessionId = reviewRun.activeSessionId

  const rawDueModeActiveCard = localOverrideCard ?? reviewOverrideCard ?? reviewQuery.data
  const isAllDeckDueReview = reviewMode === "due" && reviewDeckId == null
  const canShowAllDeckDashboard =
    isAllDeckDueReview &&
    hasCardsQuery.data !== false &&
    rawDueModeActiveCard != null &&
    !allDeckReviewStarted &&
    !reviewOverrideCard &&
    !localOverrideCard
  const dueModeActiveCard = canShowAllDeckDashboard ? null : rawDueModeActiveCard
  const isReviewCardLoading =
    reviewMode === "due" && (reviewQuery.isLoading || reviewQuery.isFetching)
  const isDueModeCaughtUp =
    reviewMode === "due" &&
    !dueModeActiveCard &&
    !isReviewCardLoading &&
    hasCardsQuery.data === true &&
    dueCountsQuery.data != null &&
    (dueCountsQuery.data.due ?? 0) === 0 &&
    (dueCountsQuery.data.new ?? 0) === 0 &&
    (dueCountsQuery.data.learning ?? 0) === 0
  const nextDueQuery = useNextDueQuery(reviewDeckId, {
    enabled: isActive && isDueModeCaughtUp,
    ...(visibilityOptions ?? {})
  })
  const shouldLoadCramQueue =
    reviewMode === "cram" || (isActive && isDueModeCaughtUp)
  const cramQueueQuery = useCramQueueQuery(reviewDeckId, activeCramTagFilter, {
    enabled: shouldLoadCramQueue,
    ...(reviewMode === "cram" ? {} : { limit: CRAM_AVAILABILITY_LIMIT }),
    ...(visibilityOptions ?? {})
  })
  const nextDueInfo = nextDueQuery.data
  const nextDueRelativeLabel = nextDueInfo?.nextDueAt
    ? formatFlashcardRelativeTime(nextDueInfo.nextDueAt)
    : null
  const nextDueAbsoluteLabel = nextDueInfo?.nextDueAt
    ? formatFlashcardLongDateTime(nextDueInfo.nextDueAt)
    : null
  const cramQueue = cramQueueQuery.data || []
  const hasCramPracticeCards = cramQueue.length > 0
  // Due-date refetches reorder the queue after each scheduled rating. Track
  // progress by identity while continuing to use the latest card data.
  const pendingCramCards = cramQueue.filter(card => !practicedCramCardIds.has(card.uuid))
  const cramQueueCard =
    reviewMode === "cram"
      ? pendingCramCards[0] ?? null
      : null
  const activeCard =
    reviewMode === "cram"
      ? localOverrideCard ?? reviewOverrideCard ?? cramQueueCard
      : dueModeActiveCard
  const isCramQueueLoading =
    reviewMode === "cram" && (cramQueueQuery.isLoading || cramQueueQuery.isFetching)
  const deckDashboardAnalyticsQuery = useReviewAnalyticsSummaryQuery(null, {
    enabled: isActive && !activeCard && !isReviewCardLoading && !isCramQueueLoading,
    ...(visibilityOptions ?? {})
  })
  // Gate eager Study Assistant fetch on assistantOpen (ADR-144 / A6)
  const assistantQuery = useFlashcardAssistantQuery(activeCard?.uuid, {
    enabled: isActive && !!activeCard && assistantOpen
  })
  const assistantRespondMutation = useFlashcardAssistantRespondMutation()
  const isFocusReviewMode = Boolean(activeCard)
  React.useEffect(() => {
    onFocusModeChange?.(isActive && isFocusReviewMode)
  }, [isActive, isFocusReviewMode, onFocusModeChange])
  const remainingReviewCount =
    reviewMode === "cram"
      ? pendingCramCards.length
      : dueCountsQuery.data?.total ?? 0
  const scheduledDueCount = reviewMode === "cram" ? undefined : dueCountsQuery.data?.due
  const availableNowCount =
    reviewMode === "cram"
      ? cramQueue.length
      : dueCountsQuery.data?.total
  const newQueueCount = reviewMode === "cram" ? undefined : dueCountsQuery.data?.new
  const learningQueueCount =
    reviewMode === "cram" ? undefined : dueCountsQuery.data?.learning
  const isCramMode = reviewMode === "cram"
  const isCramCompletionRecoveryState =
    isCramMode &&
    !activeCard &&
    !cramTagFilter &&
    cramQueueQuery.isSuccess &&
    !isCramQueueLoading &&
    cramQueue.length === 0
  const isCompletionRecoveryState =
    !activeCard &&
    hasCardsQuery.data === true &&
    !canShowAllDeckDashboard &&
    (isDueModeCaughtUp || isCramCompletionRecoveryState)
  const showTopBarCreateCta = false
  const handleDashboardReviewDeck = React.useCallback(
    (deckId: number) => {
      onReviewDeckChange(deckId)
      setReviewMode("due")
      setPracticedCramCardIds(new Set())
      setSelectedStudySessionId(null)
      if (reviewOverrideCard) {
        onClearOverride?.()
      }
    },
    [onClearOverride, onReviewDeckChange, reviewOverrideCard]
  )
  const handleDashboardCramDeck = React.useCallback(
    (deckId: number) => {
      onReviewDeckChange(deckId)
      setReviewMode("cram")
      setPracticedCramCardIds(new Set())
      setSelectedStudySessionId(null)
      if (reviewOverrideCard) {
        onClearOverride?.()
      }
    },
    [onClearOverride, onReviewDeckChange, reviewOverrideCard]
  )
  const handleStartAllDeckReview = React.useCallback(() => {
    setAllDeckReviewStarted(true)
    setSelectedStudySessionId(null)
  }, [])
  const reviewScopeKey = React.useMemo(
    () => [
      reviewMode,
      reviewDeckId != null ? `deck:${reviewDeckId}` : "global",
      activeCramTagFilter ? `tag:${activeCramTagFilter}` : "untagged"
    ].join(":"),
    [activeCramTagFilter, reviewDeckId, reviewMode]
  )
  const activeCardSource = React.useMemo(
    () => (activeCard ? getFlashcardSourceMeta(activeCard) : null),
    [activeCard]
  )
  React.useEffect(() => {
    if (!isActive || !activeCard || shortcutHintDensity === "hidden") return
    void trackFlashcardsShortcutHintTelemetry({
      type: "flashcards_shortcut_hints_exposed",
      surface: "review",
      density: shortcutHintDensity
    })
  }, [isActive, activeCard?.uuid, shortcutHintDensity])
  React.useEffect(() => {
    let active = true
    void getSetting(FLASHCARDS_REVIEW_ONBOARDING_DISMISSED_SETTING).then((stored) => {
      if (!active) return
      setIsReviewOnboardingDismissed(stored)
    })
    return () => {
      active = false
    }
  }, [])
  const setReviewOnboardingDismissed = React.useCallback((dismissed: boolean) => {
    setIsReviewOnboardingDismissed(dismissed)
    void setSetting(FLASHCARDS_REVIEW_ONBOARDING_DISMISSED_SETTING, dismissed)
  }, [])
  const showReviewOnboardingGuide = hasCardsQuery.data === false && !isReviewOnboardingDismissed
  const cycleShortcutHintDensity = React.useCallback(() => {
    void setShortcutHintDensity((prev) => {
      const next =
        prev === "expanded"
          ? "compact"
          : prev === "compact"
            ? "hidden"
            : "expanded"
      void trackFlashcardsShortcutHintTelemetry({
        type: "flashcards_shortcut_hint_density_changed",
        surface: "review",
        from_density: prev,
        to_density: next
      })
      if (next === "hidden" && prev !== "hidden") {
        void trackFlashcardsShortcutHintTelemetry({
          type: "flashcards_shortcut_hints_dismissed",
          surface: "review",
          from_density: prev
        })
      }
      return next
    })
  }, [setShortcutHintDensity])
  const shortcutHintToggleLabel =
    shortcutHintDensity === "expanded"
      ? t("option:flashcards.shortcutHintsCompact", {
          defaultValue: "Compact hints"
        })
      : shortcutHintDensity === "compact"
        ? t("option:flashcards.shortcutHintsHide", {
            defaultValue: "Hide hints"
          })
        : t("option:flashcards.shortcutHintsShow", {
            defaultValue: "Show hints"
          })

  const availableDecks = React.useMemo(() => {
    const items = [...(decksQuery.data || [])]
    const directPreviewDeck =
      directPathDecksQuery.data?.find((deck) => deck.id === reviewDeckId) ?? null
    if (directPreviewDeck && !items.some((deck) => deck.id === directPreviewDeck.id)) {
      items.unshift(directPreviewDeck)
    }
    return items
  }, [decksQuery.data, directPathDecksQuery.data, reviewDeckId])

  // Get deck name for progress display
  const currentDeckName = React.useMemo(() => {
    if (!reviewDeckId) return undefined
    return availableDecks.find((d) => d.id === reviewDeckId)?.name ?? `Deck ${reviewDeckId}`
  }, [availableDecks, reviewDeckId])
  const selectedDeck = React.useMemo(
    () => (reviewDeckId ? availableDecks.find((deck) => deck.id === reviewDeckId) ?? null : null),
    [availableDecks, reviewDeckId]
  )
  const isPromptSideLockedToFront = activeCard?.model_type === "cloze"
  const effectivePromptSide: DeckReviewPromptSide =
    isPromptSideLockedToFront
      ? "front"
      : sessionReviewPromptSide ?? selectedDeck?.review_prompt_side ?? "front"
  const promptLabel =
    effectivePromptSide === "back"
      ? t("option:flashcards.back", { defaultValue: "Back" })
      : t("option:flashcards.front", { defaultValue: "Front" })
  const promptContent =
    effectivePromptSide === "back" ? activeCard?.back ?? "" : activeCard?.front ?? ""
  const answerLabel =
    effectivePromptSide === "back"
      ? t("option:flashcards.front", { defaultValue: "Front" })
      : t("option:flashcards.back", { defaultValue: "Back" })
  const answerContent =
    effectivePromptSide === "back" ? activeCard?.front ?? "" : activeCard?.back ?? ""

  const activeSchedulerLabel = React.useMemo(() => {
    if (!activeCard?.scheduler_type) return null
    return activeCard.scheduler_type === "fsrs" ? "FSRS" : "SM-2+"
  }, [activeCard?.scheduler_type])

  // Calculate intervals for current card
  const intervals = React.useMemo(() => {
    if (!activeCard) return null
    return activeCard.next_intervals ?? calculateIntervals(activeCard)
  }, [activeCard])

  // Rating options for Anki-style review with colors, shortcuts, icons, and interval previews
  const ratingOptions = React.useMemo(
    () => [
      {
        value: 0,
        key: "1",
        label: t("option:flashcards.ratingAgain", { defaultValue: "Again" }),
        description: t("option:flashcards.ratingAgainHelp", {
          defaultValue: "I didn't remember this card."
        }),
        interval: intervals?.again ?? "< 1 min",
        // WCAG AA compliant: 5.6:1 contrast ratio
        bgClass: "bg-danger hover:bg-danger/90 border-danger text-white",
        icon: X
      },
      {
        value: 2,
        key: "2",
        label: t("option:flashcards.ratingHard", { defaultValue: "Hard" }),
        description: t("option:flashcards.ratingHardHelp", {
          defaultValue: "I barely remembered; it felt difficult."
        }),
        interval: intervals?.hard ?? "< 10 min",
        // WCAG AA compliant: 9.3:1 contrast ratio (dark text on light bg)
        bgClass: "bg-warn/10 hover:bg-warn/20 border-warn/30 !text-warn",
        icon: Minus
      },
      {
        value: 3,
        key: "3",
        label: t("option:flashcards.ratingGood", { defaultValue: "Good" }),
        description: t("option:flashcards.ratingGoodHelp", {
          defaultValue: "I remembered with a bit of effort."
        }),
        interval: intervals?.good ?? "1 day",
        // WCAG AA compliant: 4.8:1 contrast ratio
        bgClass: "bg-success hover:bg-success/90 border-success text-white",
        primary: true,
        icon: Check
      },
      {
        value: 5,
        key: "4",
        label: t("option:flashcards.ratingEasy", { defaultValue: "Easy" }),
        description: t("option:flashcards.ratingEasyHelp", {
          defaultValue: "I remembered easily; no problem."
        }),
        interval: intervals?.easy ?? "4 days",
        // WCAG AA compliant: 5.8:1 contrast ratio
        bgClass: "bg-primary hover:bg-primaryStrong border-primary text-white",
        icon: Star
      }
    ],
    [t, intervals]
  )

  const onSubmitReview = React.useCallback(
    async (
      rating: number,
      retryOptions?: {
        cardUuid?: string
        answerTimeMs?: number
      }
    ): Promise<boolean> => {
      let attemptedAnswerTimeMs: number | undefined = retryOptions?.answerTimeMs
      try {
        const card = activeCard
        if (!card) return false
        if (retryOptions?.cardUuid && retryOptions.cardUuid !== card.uuid) {
          setReviewFailure((prev) =>
            prev
              ? {
                  ...prev,
                  message: t("option:flashcards.retryCardChanged", {
                    defaultValue:
                      "The review queue changed before retry. Reload and submit again."
                  })
                }
              : prev
          )
          return false
        }

        // Auto-calculate answer time from when the answer was shown
        if (
          typeof attemptedAnswerTimeMs !== "number" &&
          answerStartTimeRef.current
        ) {
          attemptedAnswerTimeMs = Date.now() - answerStartTimeRef.current
        }

        // Preserve content while the successful response supplies its new schedule.
        const cardForUndo = { ...card }

        const advanceCramQueue = () => {
          if (reviewMode !== "cram") return
          setPracticedCramCardIds(ids => new Set(ids).add(card.uuid))
        }

        if (reviewMode === "cram" && !cramUpdatesSchedule) {
          setShowAnswer(false)
          answerStartTimeRef.current = null
          setReviewedCount((c) => c + 1)
          setShowUndoButton(false)
          setLastReviewedCard(null)
          setUndoCountdown(0)
          if (undoTimeoutRef.current) {
            window.clearTimeout(undoTimeoutRef.current)
          }
          if (undoIntervalRef.current) {
            window.clearInterval(undoIntervalRef.current)
          }
          if (reviewOverrideCard) {
            onClearOverride?.()
          }
          if (localOverrideCard) {
            setLocalOverrideCard(null)
          }
          advanceCramQueue()
          message.success(
            t("option:flashcards.cramPracticeSaved", {
              defaultValue: "Practice saved. Scheduling unchanged."
            })
          )
          setReviewFailure(null)
          return true
        }

        const reviewResult = await reviewRun.submit({
          cardUuid: card.uuid,
          rating,
          answerTimeMs: attemptedAnswerTimeMs
        })
        if (!reviewResult) return false
        setSelectedStudySessionId(null)
        setReviewFailure(null)
        setShowAnswer(false)
        answerStartTimeRef.current = null
        if (reviewedCount === 0) {
          message.success(
            t("option:flashcards.milestoneFirstReview", {
              defaultValue: "First card reviewed! Review daily for best results."
            })
          )
        }
        setReviewedCount((c) => c + 1)
        if (reviewOverrideCard) {
          onClearOverride?.()
        }
        if (localOverrideCard) {
          setLocalOverrideCard(null)
        }
        advanceCramQueue()

        // Enable undo for 10 seconds with visible countdown
        setLastReviewedCard({ ...cardForUndo, ...reviewResult })
        setShowUndoButton(true)
        setUndoCountdown(10)
        if (undoTimeoutRef.current) {
          window.clearTimeout(undoTimeoutRef.current)
        }
        if (undoIntervalRef.current) {
          window.clearInterval(undoIntervalRef.current)
        }
        // Countdown interval for visual feedback
        undoIntervalRef.current = window.setInterval(() => {
          setUndoCountdown((prev) => {
            if (prev <= 1) {
              if (undoIntervalRef.current) {
                window.clearInterval(undoIntervalRef.current)
              }
              return 0
            }
            return prev - 1
          })
        }, 1000)
        // Timeout to hide undo button
        undoTimeoutRef.current = window.setTimeout(() => {
          setShowUndoButton(false)
          setLastReviewedCard(null)
          setUndoCountdown(0)
          if (undoIntervalRef.current) {
            window.clearInterval(undoIntervalRef.current)
          }
        }, 10000) // 10 second undo window

        if (reviewResult.queue_state === "suspended" && reviewResult.suspended_reason === "leech") {
          message.warning(
            t("option:flashcards.leechAutoSuspendedNotice", {
              defaultValue:
                "Card suspended as a leech after repeated lapses. Edit or unsuspend it in Library."
            })
          )
        } else {
          const dueLabel =
            (reviewResult.due_at
              ? formatFlashcardRelativeTime(reviewResult.due_at)
              : null) ??
            t("option:flashcards.nextReviewUnknown", {
              defaultValue: "soon"
            })
          const intervalLabel = formatFlashcardReviewGap(reviewResult, t)

          message.success(
            t("option:flashcards.reviewSavedWithSchedule", {
              defaultValue: "Saved. Next review {{due}} (next review gap: {{interval}}).",
              due: dueLabel,
              interval: intervalLabel
            })
          )
        }
        setLiveAnnouncement(
          t("option:flashcards.nextCardReadyAnnouncement", {
            defaultValue: "Rating saved. Loading next card."
          })
        )
        return true
      } catch (e: unknown) {
        const mapped = reportUiError(
          e,
          "submitting your review",
          t("option:flashcards.reviewSubmitFailed", {
            defaultValue: "Failed to submit review."
          })
        )
        if (activeCard) {
          setReviewFailure({
            code: mapped.code,
            message: formatFlashcardsUiErrorMessage(mapped),
            retry: {
              cardUuid: activeCard.uuid,
              rating,
              answerTimeMs: attemptedAnswerTimeMs
            },
            canReload: !isInactiveFlashcardReviewSessionError(e) && (
              mapped.code === "FLASHCARDS_VERSION_CONFLICT" || mapped.code === "FLASHCARDS_NOT_FOUND"
            )
          })
        }
        return false
      }
    },
    [
      activeCard,
      cramUpdatesSchedule,
      localOverrideCard,
      message,
      onClearOverride,
      reportUiError,
      reviewMode,
      reviewRun,
      reviewOverrideCard,
      t
    ]
  )

  const handleRestartReviewSession = () => {
    if (!reviewRun.restart()) return
    setReviewFailure(null)
    setSelectedStudySessionId(null)
    setReviewedCount(0)
    setShowUndoButton(false)
    setLastReviewedCard(null)
    if (undoTimeoutRef.current) window.clearTimeout(undoTimeoutRef.current)
    if (undoIntervalRef.current) window.clearInterval(undoIntervalRef.current)
  }

  const handleRetryFailedReview = React.useCallback(async () => {
    if (!reviewFailure || reviewMutation.isPending) return
    void trackFlashcardsErrorRecoveryTelemetry({
      type: "flashcards_retry_requested",
      surface: "review",
      operation: "submitting your review",
      error_code: reviewFailure.code
    })
    const succeeded = await onSubmitReview(reviewFailure.retry.rating, {
      cardUuid: reviewFailure.retry.cardUuid,
      answerTimeMs: reviewFailure.retry.answerTimeMs
    })
    if (succeeded) {
      void trackFlashcardsErrorRecoveryTelemetry({
        type: "flashcards_retry_succeeded",
        surface: "review",
        operation: "submitting your review",
        error_code: reviewFailure.code
      })
    }
  }, [onSubmitReview, reviewFailure, reviewMutation.isPending])

  const handleReloadFailedReviewCard = React.useCallback(async () => {
    if (!reviewFailure?.retry.cardUuid) return
    setIsReloadingFailedCard(true)
    try {
      await Promise.all([reviewQuery.refetch(), dueCountsQuery.refetch()])
      setReviewFailure((prev) =>
        prev
          ? {
              ...prev,
              canReload: false,
              message: t("option:flashcards.retryReloadReady", {
                defaultValue:
                  "Latest card data loaded. Retry the review to submit your rating."
              })
            }
          : prev
      )
      message.info(
        t("option:flashcards.cardReloaded", {
          defaultValue: "Card reloaded."
        })
      )
      void trackFlashcardsErrorRecoveryTelemetry({
        type: "flashcards_recovered_by_reload",
        surface: "review",
        operation: "submitting your review",
        error_code: reviewFailure.code
      })
    } catch (error: unknown) {
      reportUiError(
        error,
        "reloading the latest card state",
        t("option:flashcards.cardReloadFailed", {
          defaultValue: "Failed to reload card."
        })
      )
    } finally {
      setIsReloadingFailedCard(false)
    }
  }, [dueCountsQuery, message, reportUiError, reviewFailure, reviewQuery, t])

  const completeReviewSession = React.useCallback(
    async (reason: "manual" | "auto") => {
      const sessionId = activeReviewSessionId
      if (sessionId == null || reviewRun.isPending) return
      if (reason === "auto" && autoEndSessionAttemptedRef.current === sessionId) return
      if (reason === "auto") autoEndSessionAttemptedRef.current = sessionId
      try {
        const completedSession = await reviewRun.complete()
        if (completedSession) {
          setSelectedStudySessionId(completedSession.id)
          autoEndSessionAttemptedRef.current = null
        }
      } catch (error: unknown) {
        reportUiError(error, "ending the review session", t("option:flashcards.reviewSessionEndFailed", {
          defaultValue: "Failed to end session."
        }))
      }
    },
    [activeReviewSessionId, reviewRun, reportUiError, t]
  )

  const handleStudySuggestionActionResult = React.useCallback(
    async (response: StudySuggestionActionResponse, request: StudySuggestionActionRequest) => {
      const targetId = parseStudySuggestionTargetId(response.target_id)

      if (response.target_service === "flashcards" && targetId) {
        setSelectedStudySessionId(null)
        onReviewDeckChange(targetId)
        return
      }

      if (response.target_service === "quiz" && request.actionKind === "follow_up_quiz" && targetId) {
        navigate(
          buildQuizAssessmentRouteFromFlashcards({
            startQuizId: targetId,
            highlightQuizId: targetId,
            deckId: reviewDeckId ?? undefined,
            deckName: currentDeckName,
            forceShowWorkspaceItems
          })
        )
      }
    },
    [currentDeckName, forceShowWorkspaceItems, navigate, onReviewDeckChange, reviewDeckId]
  )

  // Handle atomic server-side undo (ADR-144) — rolls back the last review on server before re-presenting
  const handleUndoReview = React.useCallback(async () => {
    const undoState = buildReviewUndoState(lastReviewedCard, reviewedCount)
    if (!undoState || undoReviewMutation.isPending) return

    if (undoTimeoutRef.current) {
      window.clearTimeout(undoTimeoutRef.current)
    }
    if (undoIntervalRef.current) {
      window.clearInterval(undoIntervalRef.current)
    }

    let restoredCard: Flashcard = undoState.overrideCard
    try {
      const undoResponse = await undoReviewMutation.mutateAsync(undoState.overrideCard.uuid)
      if (undoResponse && typeof undoResponse === "object") {
        const maybeEnvelope = undoResponse as { card?: Flashcard | null; uuid?: string }
        if (maybeEnvelope.card && typeof maybeEnvelope.card.uuid === "string") {
          restoredCard = maybeEnvelope.card
        } else if (typeof maybeEnvelope.uuid === "string") {
          restoredCard = undoResponse as unknown as Flashcard
        }
      }
    } catch (error: unknown) {
      reportUiError(
        error,
        "undoing the last rating",
        t("option:flashcards.undoReviewFailed", {
          defaultValue: "Could not roll back the last rating."
        })
      )
      return
    }

    setShowUndoButton(false)
    setUndoCountdown(0)
    setReviewedCount(undoState.nextReviewedCount)
    if (reviewMode === "cram") {
      setPracticedCramCardIds(ids => {
        const next = new Set(ids)
        next.delete(restoredCard.uuid)
        return next
      })
    }

    const shouldRevealOnCurrent = activeCard?.uuid === restoredCard.uuid
    if (shouldRevealOnCurrent) {
      autoRevealAnswerRef.current = false
      setShowAnswer(true)
      answerStartTimeRef.current = Date.now()
    } else {
      autoRevealAnswerRef.current = true
    }
    setLocalOverrideCard(restoredCard)

    message.info(
      t("option:flashcards.undoReviewRestored", {
        defaultValue: "Last rating undone. Choose a new rating."
      })
    )
  }, [activeCard?.uuid, lastReviewedCard, reviewedCount, reviewMode, message, reportUiError, t, undoReviewMutation])

  const handleUpdateCardStateFromReview = React.useCallback(
    async (action: FlashcardStateAction) => {
      if (!activeCard) return
      try {
        await stateMutation.mutateAsync({
          uuid: activeCard.uuid,
          action,
          expectedVersion: activeCard.version
        })
        const actionLabel =
          action === "suspend"
            ? t("option:flashcards.cardSuspendedNotice", { defaultValue: "Card suspended." })
            : action === "unsuspend"
              ? t("option:flashcards.cardUnsuspendedNotice", { defaultValue: "Card unsuspended." })
              : action === "bury"
                ? t("option:flashcards.cardBuriedNotice", { defaultValue: "Card buried until tomorrow." })
                : t("option:flashcards.cardUnburiedNotice", { defaultValue: "Card returned to queue." })
        message.success(actionLabel)
        setEditDrawerOpen(false)
        setShowAnswer(false)
        if (reviewOverrideCard) onClearOverride?.()
        if (localOverrideCard?.uuid === activeCard.uuid) setLocalOverrideCard(null)
      } catch (error: unknown) {
        reportUiError(
          error,
          "updating card state",
          t("option:flashcards.cardStateUpdateFailed", { defaultValue: "Failed to update card state." })
        )
      }
    },
    [activeCard, localOverrideCard?.uuid, message, onClearOverride, reportUiError, reviewOverrideCard, stateMutation, t]
  )

  const handleExitFocusReview = React.useCallback(() => {
    setAllDeckReviewStarted(false)
    setLocalOverrideCard(null)
    if (reviewOverrideCard) onClearOverride?.()
    if (reviewDeckId != null) {
      onReviewDeckChange(undefined)
    }
    if (reviewMode === "cram") {
      setReviewMode("due")
    }
  }, [onClearOverride, onReviewDeckChange, reviewDeckId, reviewMode, reviewOverrideCard])

  const renderUndoRatingAction = () => {
    if (!showUndoButton || !lastReviewedCard) return null
    return (
      <div className="mt-3 pt-3 border-t border-border">
        <Button
          type="text"
          icon={<Undo2 className="size-4" />}
          loading={undoReviewMutation.isPending}
          onClick={() => void handleUndoReview()}
          className="text-text-muted hover:text-text min-h-11 focus:ring-2 focus:ring-primary focus:ring-offset-2"
          aria-label={t("option:flashcards.undoRatingAria", {
            defaultValue: "Undo last rating, {{seconds}} seconds remaining",
            seconds: undoCountdown
          })}
          data-testid="flashcards-review-undo-rating"
        >
          <span className="flex items-center gap-2">
            {t("option:flashcards.undoRating", {
              defaultValue: "Undo last rating"
            })}
            <span
              className="inline-flex items-center justify-center min-w-6 h-6 px-1.5 rounded-full bg-surface2 text-xs font-medium tabular-nums"
              role="timer"
              aria-live="off"
            >
              {undoCountdown}s
            </span>
          </span>
        </Button>
      </div>
    )
  }

  // Cleanup timeout and interval on unmount
  React.useEffect(() => {
    return () => {
      if (undoTimeoutRef.current) {
        window.clearTimeout(undoTimeoutRef.current)
      }
      if (undoIntervalRef.current) {
        window.clearInterval(undoIntervalRef.current)
      }
    }
  }, [])

  React.useEffect(() => {
    setAssistantOpen(false)
    if (autoRevealAnswerRef.current) {
      autoRevealAnswerRef.current = false
      setShowAnswer(true)
      answerStartTimeRef.current = Date.now()
      return
    }
    setShowAnswer(false)
    setShowRatingRationale(false)
    answerStartTimeRef.current = null
  }, [activeCard?.uuid])

  React.useEffect(() => {
    const exhausted = reviewMode === "due"
      ? reviewQuery.isSuccess && !reviewQuery.isFetching && reviewQuery.data === null
      : cramQueueQuery.isSuccess && !isCramQueueLoading && pendingCramCards.length === 0
    if (isActive && exhausted && !activeCard && !reviewRun.isPending && activeReviewSessionId != null) {
      void completeReviewSession("auto")
    }
  }, [isActive, reviewMode, reviewQuery.isSuccess, reviewQuery.isFetching, reviewQuery.data,
    cramQueueQuery.isSuccess, isCramQueueLoading, pendingCramCards.length, activeCard,
    reviewRun.isPending, activeReviewSessionId, completeReviewSession])

  // Track when the answer is shown (for auto-timing & a11y focus)
  const handleShowAnswer = React.useCallback(() => {
    setShowAnswer(true)
    answerStartTimeRef.current = Date.now()
    setLiveAnnouncement(
      t("option:flashcards.answerRevealedAnnouncement", {
        defaultValue: "Answer revealed. Choose a rating from 1 to 4."
      })
    )
    window.requestAnimationFrame(() => {
      answerContainerRef.current?.focus()
    })
  }, [t])

  const handleOpenEdit = React.useCallback(() => {
    if (!activeCard) return
    setEditDrawerOpen(true)
  }, [activeCard])

  const handleSaveEdit = React.useCallback(
    async (values: FlashcardUpdate) => {
      if (!activeCard) return
      try {
        await updateMutation.mutateAsync({
          uuid: activeCard.uuid,
          update: values
        })
        message.success(
          t("option:flashcards.cardUpdated", {
            defaultValue: "Card updated."
          })
        )
        setEditDrawerOpen(false)
      } catch (error: unknown) {
        reportUiError(
          error,
          "saving card edits",
          t("option:flashcards.cardUpdateFailed", {
            defaultValue: "Failed to update card."
          })
        )
      }
    },
    [activeCard, updateMutation, message, reportUiError, t]
  )

  const handleDeleteFromReview = React.useCallback(async () => {
    if (!activeCard) return
    try {
      await deleteMutation.mutateAsync({
        uuid: activeCard.uuid,
        version: activeCard.version
      })
      message.success(
        t("option:flashcards.cardDeleted", {
          defaultValue: "Card deleted."
        })
      )
      setEditDrawerOpen(false)
      setShowAnswer(false)
      setShowRatingRationale(false)
      answerStartTimeRef.current = null
      if (reviewOverrideCard) {
        onClearOverride?.()
      }
      if (localOverrideCard?.uuid === activeCard.uuid) {
        setLocalOverrideCard(null)
      }
    } catch (error: unknown) {
      reportUiError(
        error,
        "deleting this card",
        t("option:flashcards.cardDeleteFailed", {
          defaultValue: "Failed to delete card."
        })
      )
    }
  }, [
    activeCard,
    deleteMutation,
    message,
    reportUiError,
    t,
    reviewOverrideCard,
    onClearOverride,
    localOverrideCard?.uuid
  ])

  const handleResetSchedulingFromReview = React.useCallback(async () => {
    if (!activeCard) return
    try {
      await resetSchedulingMutation.mutateAsync({
        uuid: activeCard.uuid,
        expectedVersion: activeCard.version
      })
      message.success(
        t("option:flashcards.schedulingResetSuccess", {
          defaultValue: "Scheduling reset to new-card defaults."
        })
      )
      setEditDrawerOpen(false)
    } catch (error: unknown) {
      reportUiError(
        error,
        "resetting scheduling",
        t("option:flashcards.schedulingResetFailed", {
          defaultValue: "Failed to reset scheduling."
        })
      )
    }
  }, [activeCard, resetSchedulingMutation, message, reportUiError, t])

  const handleAssistantRespond = React.useCallback(
    async (request: StudyAssistantRespondRequest) => {
      if (!activeCard) return
      await assistantRespondMutation.mutateAsync({
        cardUuid: activeCard.uuid,
        request
      })
    },
    [activeCard, assistantRespondMutation]
  )

  // Presentation state belongs to the same review scope and authenticated owner.
  React.useEffect(() => {
    setReviewedCount(0)
    setPracticedCramCardIds(new Set())
    setLocalOverrideCard(null)
    setShowUndoButton(false)
    setLastReviewedCard(null)
    setUndoCountdown(0)
    setSelectedStudySessionId(null)
    setAllDeckReviewStarted(false)
    setSessionReviewPromptSide(null)
    autoEndSessionAttemptedRef.current = null
    autoRevealAnswerRef.current = false

    setReviewFailure(null)
    setShowAnswer(false)
    setAssistantOpen(false)
    setEditDrawerOpen(false)
    setBrowseDeckId(null)
    if (undoTimeoutRef.current) window.clearTimeout(undoTimeoutRef.current)
    if (undoIntervalRef.current) window.clearInterval(undoIntervalRef.current)
  }, [reviewScopeKey, reviewRun.authorityRevision])

  React.useEffect(() => {
    if (!isActive) closeCardBrowser()
  }, [closeCardBrowser, isActive])

  React.useEffect(() => {
    if (reviewOverrideCard) {
      setLocalOverrideCard(null)
    }
  }, [reviewOverrideCard])

  // Keyboard shortcuts for review — disabled whenever any drawer/modal is open
  useFlashcardShortcuts({
    enabled: isActive && !!activeCard && !browseOpen && !editDrawerOpen && !assistantOpen,
    showingAnswer: showAnswer,
    onFlip: handleShowAnswer,
    onRate: onSubmitReview,
    onEdit: handleOpenEdit,
    onUndo: showUndoButton ? () => void handleUndoReview() : undefined
  })

  return (
    <div>
      <span className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {liveAnnouncement}
      </span>

      {isFocusReviewMode ? (
        <div
          className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-3 py-2"
          data-testid="flashcards-focus-header"
        >
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="small"
              icon={<ArrowLeft className="size-4" aria-hidden="true" />}
              onClick={handleExitFocusReview}
              data-testid="flashcards-focus-exit"
            >
              {t("option:flashcards.exitToDecks", { defaultValue: "Decks" })}
            </Button>
            <Text strong className="text-sm">
              {currentDeckName ?? t("option:flashcards.allDecks", { defaultValue: "All decks" })}
            </Text>
            <Segmented
              size="small"
              value={reviewMode}
              onChange={(value) => {
                setReviewMode(value as "due" | "cram")
              }}
              options={[
                {
                  label: t("option:flashcards.reviewModeDueOnly", {
                    defaultValue: "Due only"
                  }),
                  value: "due"
                },
                {
                  label: t("option:flashcards.reviewModeCram", {
                    defaultValue: "Cram"
                  }),
                  value: "cram"
                }
              ]}
              data-testid="flashcards-review-mode-toggle"
            />
            <Segmented
              size="small"
              value={effectivePromptSide}
              onChange={(value) => {
                setSessionReviewPromptSide(value as DeckReviewPromptSide)
              }}
              disabled={isPromptSideLockedToFront}
              options={[
                {
                  label: t("option:flashcards.reviewPromptSideFront", {
                    defaultValue: "Front first"
                  }),
                  value: "front"
                },
                {
                  label: t("option:flashcards.reviewPromptSideBack", {
                    defaultValue: "Back first"
                  }),
                  value: "back"
                }
              ]}
              data-testid="flashcards-review-prompt-side-toggle"
            />
            {reviewMode === "cram" && (
              <>
                <Input
                  size="small"
                  allowClear
                  value={cramTag}
                  onChange={(event) => setCramTag(event.target.value)}
                  placeholder={t("option:flashcards.cramTagFilterPlaceholder", {
                    defaultValue: "Filter cram by tag (optional)"
                  })}
                  className="w-44 max-w-full"
                  data-testid="flashcards-review-cram-tag"
                />
                <Space size={4}>
                  <Text type="secondary" className="text-xs">
                    {t("option:flashcards.cramUpdateSchedule", {
                      defaultValue: "Update schedule"
                    })}
                  </Text>
                  <Switch
                    size="small"
                    aria-label={t("option:flashcards.cramUpdateSchedule", {
                      defaultValue: "Update schedule"
                    })}
                    checked={cramUpdatesSchedule}
                    onChange={setCramUpdatesSchedule}
                    data-testid="flashcards-review-cram-update-schedule"
                  />
                </Space>
              </>
            )}
          </div>
          <Space wrap size="small">
            {reviewDeckId != null && (
              <Button
                size="small"
                onClick={() => setBrowseDeckId(reviewDeckId)}
                onKeyDown={(event) => {
                  if (event.key === " ") event.stopPropagation()
                }}
              >
                {t("option:flashcards.studyPackBrowseCards", { defaultValue: "Browse cards" })}
              </Button>
            )}
            <Button
              size="small"
              icon={<Clock className="size-3.5" aria-hidden="true" />}
              loading={stateMutation.isPending}
              onClick={() => void handleUpdateCardStateFromReview("bury")}
              data-testid="flashcards-focus-bury"
            >
              {t("option:flashcards.buryShort", { defaultValue: "Bury" })}
            </Button>
            <Button
              size="small"
              icon={<PauseCircle className="size-3.5" aria-hidden="true" />}
              loading={stateMutation.isPending}
              onClick={() => void handleUpdateCardStateFromReview("suspend")}
              data-testid="flashcards-focus-suspend"
            >
              {t("option:flashcards.suspendShort", { defaultValue: "Suspend" })}
            </Button>
            {activeReviewSessionId != null && (
              <Button
                size="small"
                loading={reviewRun.isPending}
                onClick={async () => {
                  await completeReviewSession("manual")
                  message.success(
                    t("option:flashcards.sessionEndedNotice", {
                      defaultValue: "Study session saved."
                    })
                  )
                }}
                data-testid="flashcards-review-end-session"
              >
                {t("option:flashcards.endSession", { defaultValue: "End Session" })}
              </Button>
            )}
          </Space>
        </div>
      ) : (
        <div
          className="mb-3 flex flex-wrap items-center gap-2"
          data-testid="flashcards-review-topbar"
        >
          <Select
            placeholder={t("option:flashcards.selectDeck", {
              defaultValue: "Select deck (optional)"
            })}
            allowClear
            loading={decksQuery.isLoading || directPathDecksQuery.isLoading}
            value={reviewDeckId ?? undefined}
            className="min-w-64 max-w-full flex-1"
            onChange={(v) => {
              onReviewDeckChange(v)
              if (reviewOverrideCard) {
                onClearOverride?.()
              }
            }}
            data-testid="flashcards-review-deck-select"
            options={availableDecks.map((d) => ({
              label:
                ((deckDueCountsQuery.data?.[d.id]?.total ?? 0) > 0)
                  ? t("option:flashcards.deckWithDueCount", {
                      defaultValue: "{{deckName}} ({{count}} ready)",
                      deckName: d.name,
                      count: deckDueCountsQuery.data?.[d.id]?.total ?? 0
                    })
                  : d.name,
              value: d.id
            }))}
          />
          {isActive && reviewDeckId != null ? (
            <Button
              onClick={() => setBrowseDeckId(reviewDeckId)}
              onKeyDown={(event) => {
                if (event.key === " ") event.stopPropagation()
              }}
            >
              {t("option:flashcards.studyPackBrowseCards", { defaultValue: "Browse cards" })}
            </Button>
          ) : null}
          <Segmented
            value={reviewMode}
            onChange={(value) => {
              setReviewMode(value as "due" | "cram")
            }}
            options={[
              {
                label: t("option:flashcards.reviewModeDueOnly", {
                  defaultValue: "Due only"
                }),
                value: "due"
              },
              {
                label: t("option:flashcards.reviewModeCram", {
                  defaultValue: "Cram"
                }),
                value: "cram"
              }
            ]}
            data-testid="flashcards-review-mode-toggle"
          />
          <Segmented
            value={effectivePromptSide}
            onChange={(value) => {
              setSessionReviewPromptSide(value as DeckReviewPromptSide)
            }}
            disabled={isPromptSideLockedToFront}
            options={[
              {
                label: t("option:flashcards.reviewPromptSideFront", {
                  defaultValue: "Front first"
                }),
                value: "front"
              },
              {
                label: t("option:flashcards.reviewPromptSideBack", {
                  defaultValue: "Back first"
                }),
                value: "back"
              }
            ]}
            data-testid="flashcards-review-prompt-side-toggle"
          />
          {reviewMode === "cram" && (
            <>
              <Input
                allowClear
                value={cramTag}
                onChange={(event) => setCramTag(event.target.value)}
                placeholder={t("option:flashcards.cramTagFilterPlaceholder", {
                  defaultValue: "Filter cram by tag (optional)"
                })}
                className="min-w-56 max-w-full flex-1"
                data-testid="flashcards-review-cram-tag"
              />
              <Space size={6}>
                <Text type="secondary" className="text-xs">
                  {t("option:flashcards.cramUpdateSchedule", {
                    defaultValue: "Update schedule"
                  })}
                </Text>
                <Switch
                  aria-label={t("option:flashcards.cramUpdateSchedule", {
                    defaultValue: "Update schedule"
                  })}
                  checked={cramUpdatesSchedule}
                  onChange={setCramUpdatesSchedule}
                  data-testid="flashcards-review-cram-update-schedule"
                />
              </Space>
            </>
          )}
        </div>
      )}

      <StudyPackCardBrowser
        deckId={reviewDeckId}
        deckName={currentDeckName}
        open={browseOpen}
        onClose={closeCardBrowser}
      />

      {!isFocusReviewMode && onSourceReviewGenerate && onSourceReviewQuiz ? (
        <div className="space-y-1">
          <SourceReviewDuePanel
            isActive={isActive}
            onSourceReviewGenerate={onSourceReviewGenerate}
            onSourceReviewQuiz={onSourceReviewQuiz}
          />
          {onNavigateToReviewPlans && (
            <div className="mb-3 flex justify-end">
              <Button type="link" size="small" onClick={onNavigateToReviewPlans}>
                {t("option:flashcards.manageReviewPlansLink", {
                  defaultValue: "Manage all source review plans"
                })}
              </Button>
            </div>
          )}
        </div>
      ) : null}

      {isCramMode && cramQueueQuery.isError && (
        <Alert
          variant="error"
          title={t("option:flashcards.cramQueueLoadFailed", {
            defaultValue: "Unable to load cram cards"
          })}
          action={{
            label: t("option:flashcards.retryAction", { defaultValue: "Retry" }),
            onClick: () => void cramQueueQuery.refetch(),
            loading: cramQueueQuery.isFetching,
            "data-testid": "flashcards-review-cram-retry"
          }}
        >
          {t("option:flashcards.cramQueueLoadFailedDetail", {
            defaultValue: "Try again to load cards for the selected deck and tag filter."
          })}
        </Alert>
      )}
      {isCramQueueLoading && !activeCard && (
        <LoadingState
          mode="spinner"
          size="sm"
          label={t("option:flashcards.cramQueueLoading", {
            defaultValue: "Loading cram cards..."
          })}
        />
      )}

      {canShowAllDeckDashboard && (
        <div
          className="mb-3 rounded border border-border bg-surface2 p-3"
          data-testid="flashcards-review-deck-dashboard"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <Text strong className="block">
                {t("option:flashcards.allDeckReviewDashboardTitle", {
                  defaultValue: "Choose a study path"
                })}
              </Text>
              <Text type="secondary" className="text-sm">
                {t("option:flashcards.allDeckReviewDashboardDescription", {
                  defaultValue:
                    "Start with all due cards, or pick a specific deck below."
                })}
              </Text>
            </div>
            <Button
              type="primary"
              onClick={handleStartAllDeckReview}
              icon={isReviewCardLoading
                ? <Loader2 className="size-4 animate-spin" aria-hidden="true" />
                : undefined}
              disabled={isReviewCardLoading || !rawDueModeActiveCard}
              data-testid="flashcards-review-all-due"
              aria-label={t("option:flashcards.reviewAllDue", {
                defaultValue: "Review all due"
              })}
              aria-busy={isReviewCardLoading}
            >
              {t("option:flashcards.reviewAllDue", {
                defaultValue: "Review all due"
              })}
            </Button>
          </div>
        </div>
      )}

      {!activeCard && !isCompletionRecoveryState && (
        <DeckStudyDashboard
          decks={availableDecks}
          deckProgress={deckDashboardAnalyticsQuery.data?.decks}
          selectedDeckId={reviewDeckId ?? null}
          isLoading={deckDashboardAnalyticsQuery.isLoading}
          onReviewDeck={handleDashboardReviewDeck}
          onCramDeck={handleDashboardCramDeck}
          onManageDeck={(deckId) => {
            onNavigateToManageDeck?.(deckId)
          }}
          onOpenScheduler={onNavigateToSchedulerDeck}
          onExportDeck={onNavigateToExportDeck}
          onDeleteDeck={onDeleteDeck}
          onShareDeck={onShareDeck}
        />
      )}

      {!isFocusReviewMode && (
        <ReviewAnalyticsSummary
          summary={analyticsSummaryQuery.data}
          isLoading={analyticsSummaryQuery.isLoading}
          selectedDeckId={reviewDeckId ?? null}
        />
      )}

      {remainingReviewCount > 0 && (
        <ReviewProgress
          remainingCount={remainingReviewCount}
          reviewedCount={reviewedCount}
          deckName={currentDeckName}
          availableNowCount={availableNowCount}
          scheduledDueCount={scheduledDueCount}
          newCount={newQueueCount}
          learningCount={learningQueueCount}
        />
      )}

      {activeCard ? (
        <Card data-testid="flashcards-review-active-card" className="mx-auto max-w-3xl">
          <div className="flex flex-col gap-3">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <Tag>{formatCardType(activeCard, t)}</Tag>
                <FlashcardQueueStateBadge
                  card={activeCard}
                  testId="flashcards-review-queue-state"
                />
                {activeSchedulerLabel && (
                  <Tag data-testid="flashcards-review-scheduler-type">
                    {activeSchedulerLabel}
                  </Tag>
                )}
                {activeCard.scheduler_type === "fsrs" &&
                  (activeCard.stability != null || activeCard.fsrs_state) && (
                    <Tag color="geekblue" data-testid="flashcards-review-fsrs-metrics">
                      {`S ${(activeCard.stability ?? activeCard.fsrs_state?.stability ?? 0).toFixed(1)}d · D ${(activeCard.difficulty ?? activeCard.fsrs_state?.difficulty ?? 0).toFixed(1)}`}
                    </Tag>
                  )}
                {activeCard.tags?.map((tag) => (
                  <Tag key={tag}>{tag}</Tag>
                ))}
                {activeCardSource && (
                  <Tag
                    color={
                      activeCardSource.unavailable
                        ? "default"
                        : activeCardSource.type === "media"
                          ? "blue"
                          : activeCardSource.type === "note"
                            ? "gold"
                            : "green"
                    }
                  >
                    {activeCardSource.href ? (
                      inRouterContext && activeCardSource.href.startsWith("/") ? (
                        <SafeFlashcardLink to={activeCardSource.href}>{activeCardSource.label}</SafeFlashcardLink>
                      ) : (
                        <a href={activeCardSource.href}>{activeCardSource.label}</a>
                      )
                    ) : (
                      activeCardSource.label
                    )}
                  </Tag>
                )}
                <Tooltip
                  title={t("option:flashcards.shortcutEditTooltip", {
                    defaultValue: "Shortcut: E"
                  })}
                >
                  <Button
                    size="small"
                    onClick={handleOpenEdit}
                    data-testid="flashcards-review-edit-card"
                    aria-label={t("option:flashcards.shortcutEditAria", {
                      defaultValue: "Edit card (E)"
                    })}
                  >
                    {t("option:flashcards.editCardAction", {
                      defaultValue: "Edit"
                    })}
                  </Button>
                </Tooltip>
              </div>
            </div>

            <div ref={promptContainerRef} tabIndex={-1} className="focus:outline-none">
              <h2 className="mb-2 text-sm font-semibold text-text-muted">
                {promptLabel}
              </h2>
              <div className="rounded border border-border bg-surface p-4 text-sm text-text">
                <MarkdownWithBoundary
                  content={promptContent}
                  size="sm"
                  className="prose-headings:!text-text prose-p:!text-text prose-li:!text-text prose-strong:!text-text"
                />
              </div>
            </div>

            {showAnswer && (
              <div ref={answerContainerRef} tabIndex={-1} className="focus:outline-none">
                <h2 className="mb-2 text-sm font-semibold text-text-muted">
                  {answerLabel}
                </h2>
                <div className="rounded border border-border bg-surface p-4 text-sm text-text">
                  <MarkdownWithBoundary
                    content={answerContent}
                    size="sm"
                    className="prose-headings:!text-text prose-p:!text-text prose-li:!text-text prose-strong:!text-text"
                  />
                </div>
                {activeCard.extra && (
                  <div className="mt-2 rounded border border-border bg-surface p-3 text-sm text-text/80">
                    <MarkdownWithBoundary
                      content={activeCard.extra}
                      size="xs"
                      className="prose-headings:!text-text prose-p:!text-text prose-li:!text-text prose-strong:!text-text"
                    />
                  </div>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2">
              <Button
                type="default"
                icon={<HelpCircle className="size-4" />}
                onClick={() => setAssistantOpen(true)}
                aria-expanded={assistantOpen}
                data-testid="flashcards-review-assistant-toggle"
              >
                {t("option:flashcards.needReviewHelp", {
                  defaultValue: "Need help?"
                })}
              </Button>
            </div>

            <Drawer
              placement="right"
              styles={{ wrapper: FLASHCARDS_DRAWER_WRAPPER_STYLE }}
              open={assistantOpen}
              onClose={() => setAssistantOpen(false)}
              title={t("option:flashcards.studyAssistantTitle", {
                defaultValue: "Study assistant"
              })}
              destroyOnClose={false}
            >
              {assistantOpen && (
                <FlashcardStudyAssistantPanel
                  key={activeCard.uuid}
                  cardUuid={activeCard.uuid}
                  threadVersion={assistantQuery.data?.thread.version ?? null}
                  messages={assistantQuery.data?.messages ?? []}
                  availableActions={assistantQuery.data?.available_actions ?? null}
                  assistantContext={assistantQuery.data}
                  isLoading={assistantQuery.isLoading}
                  isError={assistantQuery.isError}
                  queryError={assistantQuery.error}
                  isResponding={assistantRespondMutation.isPending}
                  onReloadContext={() => assistantQuery.refetch()}
                  onRespond={handleAssistantRespond}
                  defaultExpanded
                />
              )}
            </Drawer>

            <div className="mt-2 flex flex-col gap-3">
              {!showAnswer ? (
                <div className="flex flex-col gap-2">
                  <Tooltip
                    title={t("option:flashcards.shortcutFlipTooltip", {
                      defaultValue: "Shortcut: Space"
                    })}
                  >
                    <Button
                      type="primary"
                      className="min-h-12 w-full sm:w-auto sm:self-center sm:px-10"
                      onClick={handleShowAnswer}
                      data-testid="flashcards-review-show-answer"
                      aria-label={t("option:flashcards.shortcutFlipAria", {
                        defaultValue: "Show answer (Space)"
                      })}
                    >
                      {t("option:flashcards.showAnswer", {
                        defaultValue: "Show Answer"
                      })}
                    </Button>
                  </Tooltip>
                  <div
                    className="flex flex-wrap items-center gap-2"
                    data-testid="flashcards-review-shortcut-chips-question"
                  >
                    {shortcutHintDensity === "expanded" && (
                      <>
                        <Tag className="!m-0">
                          {t("option:flashcards.shortcutChipFlip", {
                            defaultValue: "Space Flip"
                          })}
                        </Tag>
                        <Tag className="!m-0">
                          {t("option:flashcards.shortcutChipEdit", {
                            defaultValue: "E Edit"
                          })}
                        </Tag>
                      </>
                    )}
                    {shortcutHintDensity === "compact" && (
                      <Tag className="!m-0">
                        {t("option:flashcards.shortcutChipReviewCompactQuestion", {
                          defaultValue: "Space / E"
                        })}
                      </Tag>
                    )}
                    <Button
                      type="link"
                      size="small"
                      className="!h-auto !px-0 text-xs"
                      onClick={cycleShortcutHintDensity}
                      data-testid="flashcards-review-shortcut-hints-toggle"
                    >
                      {shortcutHintToggleLabel}
                    </Button>
                  </div>
                </div>
              ) : (
                <>
                  <div className="flex flex-col gap-2">
                    <Text>
                      {t("option:flashcards.rate", {
                        defaultValue: "How well did you remember this card?"
                      })}
                    </Text>
                    <div className="sticky bottom-0 z-10 -mx-2 bg-surface/95 px-2 py-2 sm:static sm:mx-0 sm:bg-transparent sm:p-0">
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-busy={reviewRun.isRating} aria-label={t("option:flashcards.ratingGroup", { defaultValue: "Rating options" })}>
                        {ratingOptions.map((opt) => {
                          const Icon = opt.icon
                          return (
                            <Tooltip
                              key={opt.value}
                              title={`${opt.description} (${opt.key})`}
                            >
                              <Button
                                disabled={reviewRun.isRating}
                                onClick={() => onSubmitReview(opt.value)}
                                aria-label={`${opt.label}: ${opt.description} Press ${opt.key}`}
                                className={`${opt.bgClass} h-auto min-h-12 w-full py-2 focus:ring-2 focus:ring-offset-2 focus:ring-current focus:outline-none`}
                                data-testid={`flashcards-review-rate-${opt.key}`}
                              >
                                <div className="flex flex-col items-center gap-0.5">
                                  {/* Larger icons (24px) for colorblind accessibility */}
                                  <Icon className="size-6" aria-hidden="true" />
                                  <span className="font-medium">
                                    {opt.label}
                                    {/* Keyboard shortcut badge for additional visual differentiation */}
                                    <span className="ml-1.5 inline-flex items-center justify-center w-5 h-5 rounded text-xs font-bold bg-black/20">
                                      {opt.key}
                                    </span>
                                  </span>
                                  <span className="text-xs opacity-80">
                                    {opt.interval}
                                  </span>
                                </div>
                              </Button>
                            </Tooltip>
                          )
                        })}
                      </div>
                    </div>
                    {reviewFailure && (
                      <Alert
                        variant={
                          reviewFailure.code === "FLASHCARDS_VERSION_CONFLICT"
                            ? "warning"
                            : "error"
                        }
                        className="w-full text-left"
                        title={t("option:flashcards.reviewRetryTitle", {
                          defaultValue: "Review not saved"
                        })}
                        data-testid="flashcards-review-retry-alert"
                      >
                        <div className="space-y-2">
                          <Text type="secondary" className="block">
                            {reviewFailure.message}
                          </Text>
                          <Space orientation="vertical" size={8}>
                            <Button
                              size="small"
                              type="primary"
                              loading={reviewRun.isPending}
                              onClick={reviewRun.canRestart ? handleRestartReviewSession : handleRetryFailedReview}
                              data-testid="flashcards-review-retry-button"
                            >
                              {reviewRun.canRestart
                                ? t("option:flashcards.restartSessionAction", { defaultValue: "Start new session" })
                                : t("option:flashcards.retryAction", { defaultValue: "Retry" })}
                            </Button>
                            {reviewFailure.canReload && (
                              <Button
                                size="small"
                                onClick={handleReloadFailedReviewCard}
                                loading={isReloadingFailedCard}
                                data-testid="flashcards-review-reload-button"
                              >
                                {t("option:flashcards.reloadCardAction", {
                                  defaultValue: "Reload card"
                                })}
                              </Button>
                            )}
                          </Space>
                        </div>
                      </Alert>
                    )}
                    <Text type="secondary" className="text-xs text-center">
                      {t("option:flashcards.ratingIntervalsMeaning", {
                        defaultValue:
                          "Again = shortest gap, Hard = short gap, Good = medium gap, Easy = longest gap."
                      })}
                    </Text>
                    {isCramMode && !cramUpdatesSchedule && (
                      <Text type="secondary" className="text-xs text-center">
                        {t("option:flashcards.cramNoScheduleHint", {
                          defaultValue:
                            "Practice-only mode: ratings do not change your review schedule."
                        })}
                      </Text>
                    )}
                    <Button
                      type="link"
                      size="small"
                      className="self-start !px-0"
                      onClick={() => setShowRatingRationale((prev) => !prev)}
                    >
                      {t("option:flashcards.whyTheseRatings", {
                        defaultValue: "Why these ratings?"
                      })}
                    </Button>
                    {showRatingRationale && (
                      <div className="rounded border border-border bg-surface p-2 text-xs text-text-muted">
                        <Text className="block text-xs">
                          {t("option:flashcards.ratingMapAgain", {
                            defaultValue: "Again (1): Forgot it — repeat soon."
                          })}
                        </Text>
                        <Text className="block text-xs">
                          {t("option:flashcards.ratingMapHard", {
                            defaultValue: "Hard (2): Remembered with effort — shorter review gap."
                          })}
                        </Text>
                        <Text className="block text-xs">
                          {t("option:flashcards.ratingMapGood", {
                            defaultValue: "Good (3): Normal recall — standard spaced interval."
                          })}
                        </Text>
                        <Text className="block text-xs">
                          {t("option:flashcards.ratingMapEasy", {
                            defaultValue: "Easy (4): Effortless recall — longest interval jump."
                          })}
                        </Text>
                      </div>
                    )}
                    <div
                      className="flex flex-wrap items-center gap-2"
                      data-testid="flashcards-review-shortcut-chips-answer"
                    >
                      {shortcutHintDensity === "expanded" && (
                        <>
                          <Tag className="!m-0">
                            {t("option:flashcards.shortcutChipRate", {
                              defaultValue: "1-4 Rate"
                            })}
                          </Tag>
                          <Tag className="!m-0">
                            {t("option:flashcards.shortcutChipEdit", {
                              defaultValue: "E Edit"
                            })}
                          </Tag>
                          <Tag className="!m-0">
                            {t("option:flashcards.shortcutChipUndo", {
                              defaultValue: "Ctrl+Z Re-rate"
                            })}
                          </Tag>
                        </>
                      )}
                      {shortcutHintDensity === "compact" && (
                        <Tag className="!m-0">
                          {t("option:flashcards.shortcutChipReviewCompactAnswer", {
                            defaultValue: "1-4 / E / Ctrl+Z"
                          })}
                        </Tag>
                      )}
                      <Button
                        type="link"
                        size="small"
                        className="!h-auto !px-0 text-xs"
                        onClick={cycleShortcutHintDensity}
                        data-testid="flashcards-review-shortcut-hints-toggle"
                      >
                        {shortcutHintToggleLabel}
                      </Button>
                    </div>

                  </div>
                </>
              )}
              {renderUndoRatingAction()}
            </div>
          </div>
        </Card>
      ) : (
        !canShowAllDeckDashboard && !isReviewCardLoading && !isCramQueueLoading &&
        (!isCramMode || cramQueueQuery.isSuccess) &&
        <Card data-testid="flashcards-review-empty-card">
          <Empty
            description={
              hasCardsQuery.data === false
                ? t("option:flashcards.noCardsYet", {
                    defaultValue: "No flashcards yet"
                  })
                : isCramMode && cramTagFilter && !hasCramPracticeCards
                  ? t("option:flashcards.cramNoCardsForTag", {
                      defaultValue: "No cards match this cram tag filter."
                    })
                  : isCramMode
                    ? t("option:flashcards.cramComplete", {
                        defaultValue: "Cram session complete!"
                      })
                : t("option:flashcards.allCaughtUp", {
                    defaultValue: "You're all caught up!"
                  })
            }
          >
            <Space orientation="vertical" align="center">
              {hasCardsQuery.data === false ? (
                <>
                  {showReviewOnboardingGuide ? (
                    <Alert
                      variant="info"
                      aria-live="off"
                      className="w-full max-w-2xl text-left"
                      data-testid="flashcards-review-onboarding-guide"
                      title={t("option:flashcards.onboardingTitle", {
                        defaultValue: "How flashcard study works"
                      })}
                    >
                      <div className="space-y-2">
                        <Text type="secondary" className="block">
                          {t("option:flashcards.onboardingDescription", {
                            defaultValue:
                              "Spaced repetition focuses on cards right before you forget them, so short daily sessions are enough."
                          })}
                        </Text>
                        <ol className="mb-0 list-decimal pl-5 text-xs text-text-muted">
                          <li>
                            {t("option:flashcards.onboardingStepCreate", {
                              defaultValue:
                                "Add cards manually, import a deck, or generate cards from text."
                            })}
                          </li>
                          <li>
                            {t("option:flashcards.onboardingStepReview", {
                              defaultValue:
                                "Review due cards each day and reveal answers with Space."
                            })}
                          </li>
                          <li>
                            {t("option:flashcards.onboardingStepRate", {
                              defaultValue:
                                "Rate recall with Again/Hard/Good/Easy so the next review is scheduled automatically."
                            })}
                          </li>
                        </ol>
                        <Text
                          type="secondary"
                          className="block text-xs"
                          data-testid="flashcards-review-scheduler-preview"
                        >
                          {t("option:flashcards.onboardingSchedulerPreview", {
                            defaultValue:
                              "Scheduler defaults become available after you create a deck. Use Scheduler to tune daily limits and review algorithm settings before future sessions."
                          })}
                        </Text>
                        <a
                          href={FLASHCARDS_HELP_LINKS.ratings}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-xs text-primary hover:underline"
                          data-testid="flashcards-review-onboarding-doc-link"
                        >
                          {t("option:flashcards.onboardingDocLink", {
                            defaultValue: "Open the full Flashcards study guide"
                          })}
                        </a>
                        <div>
                          <Button
                            size="small"
                            onClick={() => setReviewOnboardingDismissed(true)}
                            data-testid="flashcards-review-onboarding-dismiss"
                          >
                            {t("option:flashcards.onboardingDismiss", {
                              defaultValue: "Hide guide"
                            })}
                          </Button>
                        </div>
                      </div>
                    </Alert>
                  ) : (
                    <Button
                      type="link"
                      size="small"
                      className="!px-0"
                      onClick={() => setReviewOnboardingDismissed(false)}
                      data-testid="flashcards-review-onboarding-reopen"
                    >
                      {t("option:flashcards.onboardingReopen", {
                        defaultValue: "Show study guide"
                      })}
                    </Button>
                  )}
                  <Text type="secondary">
                    {t("option:flashcards.noCardsDescription", {
                      defaultValue:
                        "Get started by creating cards, importing a deck, or generating flashcards from your content."
                    })}
                  </Text>
                  <div
                    className="flex flex-wrap justify-center gap-2"
                    data-testid="flashcards-review-empty-actions"
                  >
                    <Button
                      type="primary"
                      onClick={onNavigateToCreate}
                      data-testid="flashcards-review-empty-create-cta"
                    >
                      {t("option:flashcards.createFirstCard", {
                        defaultValue: "Create card"
                      })}
                    </Button>
                    <Button
                      onClick={onNavigateToImport}
                      data-testid="flashcards-review-empty-import-cta"
                    >
                      {t("option:flashcards.noDueImportCta", {
                        defaultValue: "Import a deck"
                      })}
                    </Button>
                    <Button
                      onClick={onNavigateToGenerate ?? onNavigateToImport}
                      data-testid="flashcards-review-empty-generate-cta"
                    >
                      {t("option:flashcards.generateFromTextCta", {
                        defaultValue: "Generate from text"
                      })}
                    </Button>
                  </div>
                </>
              ) : (
                <>
                  {/* Celebratory state with session stats */}
                  {reviewedCount > 0 && (
                    <div className="text-center mb-3">
                      <Text className="text-4xl" aria-hidden="true">🎉</Text>
                      <div className="mt-2">
                        <Text strong className="text-lg">
                          {isCramMode
                            ? t("option:flashcards.reviewedThisCramSession", {
                                defaultValue:
                                  "{count, plural, one {# card practiced in this cram session} other {# cards practiced in this cram session}}",
                                count: reviewedCount
                              })
                            : t("option:flashcards.reviewedThisSession", {
                                defaultValue:
                                  "{count, plural, one {# card reviewed this session} other {# cards reviewed this session}}",
                                count: reviewedCount
                              })}
                        </Text>
                      </div>
                    </div>
                  )}
                  <Text type="secondary">
                    {isCramMode
                      ? t("option:flashcards.cramCompleteDescription", {
                          defaultValue:
                            "You reached the end of your cram queue."
                        })
                      : t("option:flashcards.allCaughtUpDescription", {
                          defaultValue:
                            "No cards are due for review. Great job!"
                        })}
                  </Text>

                  {/* Next due date information */}
                  {!isCramMode && nextDueInfo && (
                    <div className="mt-4 p-3 rounded-lg bg-surface2 border border-border">
                      {nextDueInfo.nextDueAt ? (
                        <>
                          <div className="flex items-center gap-2 text-sm">
                            <Calendar className="size-4 text-primary" aria-hidden="true" />
                            <Text strong>
                              {t("option:flashcards.nextDueAt", {
                                defaultValue: "Next review: {{time}}",
                                time: nextDueRelativeLabel ?? nextDueInfo.nextDueAt
                              })}
                            </Text>
                          </div>
                          <Text type="secondary" className="text-xs mt-1 block">
                            {nextDueAbsoluteLabel ?? nextDueInfo.nextDueAt}
                            {" · "}
                            {t("option:flashcards.nextDueHourCount", {
                              defaultValue: "{{count}} cards due within the following hour",
                              count: nextDueInfo.cardsDue
                            })}
                          </Text>
                        </>
                      ) : (
                        <Text strong className="text-sm">
                          {t("option:flashcards.nextDueUnavailable", {
                            defaultValue: "Next review estimate unavailable"
                          })}
                        </Text>
                      )}
                      {nextDueInfo.isCapped && (
                        <Text type="secondary" className="text-xs mt-2 block">
                          {t("option:flashcards.nextDueScanLimited", {
                            defaultValue:
                              "Estimate based on the first {{count}} cards. The count may be incomplete. Narrow filters to improve the estimate.",
                            count: nextDueInfo.scanned
                          })}
                        </Text>
                      )}
                    </div>
                  )}

                  {renderUndoRatingAction()}
                  <Space wrap>
                    {hasCramPracticeCards && (
                      <Button
                        type="primary"
                        onClick={() => {
                          setReviewMode("cram")
                          setPracticedCramCardIds(new Set())
                          setReviewedCount(0)
                          setSelectedStudySessionId(null)
                        }}
                        data-testid="flashcards-review-practice-again"
                      >
                        {t("option:flashcards.practiceAgain", {
                          defaultValue: "Practice again"
                        })}
                      </Button>
                    )}
                    <Button onClick={onNavigateToCreate}>
                      {t("option:flashcards.createMoreCards", {
                        defaultValue: "Create card"
                      })}
                    </Button>
                    {reviewDeckId != null && onNavigateToManageDeck && (
                      <Button
                        onClick={() => onNavigateToManageDeck(reviewDeckId)}
                        data-testid="flashcards-review-manage-deck"
                      >
                        {t("option:flashcards.manageDeckCards", {
                          defaultValue: "Manage deck/cards"
                        })}
                      </Button>
                    )}
                    {reviewDeckId != null && (
                      <Button
                        onClick={() => {
                          const schedulerParams = new URLSearchParams({
                            tab: "scheduler",
                            deck_id: String(reviewDeckId)
                          })
                          if (forceShowWorkspaceItems) {
                            schedulerParams.set("include_workspace_items", "1")
                          }
                          navigate(`/flashcards?${schedulerParams.toString()}`)
                        }}
                        data-testid="flashcards-review-open-scheduler"
                      >
                        {t("option:flashcards.openScheduler", {
                          defaultValue: "Open scheduler"
                        })}
                      </Button>
                    )}
                  </Space>
                  {activeReviewSessionId != null && (
                    <Button
                      type="default"
                      loading={reviewRun.isPending}
                      onClick={() => {
                        void completeReviewSession("manual")
                      }}
                      data-testid="flashcards-review-end-session-empty"
                    >
                      {t("option:flashcards.endSession", {
                        defaultValue: "End Session"
                      })}
                    </Button>
                  )}
                </>
              )}
          </Space>
        </Empty>
      </Card>
      )}
      {selectedStudySessionId != null && (
        <div className="mt-4">
          <div className="mb-2 flex justify-end">
            <Button size="small" onClick={() => setSelectedStudySessionId(null)}>
              {t("common:close", { defaultValue: "Close session summary" })}
            </Button>
          </div>
          <StudySuggestionsPanel
            anchorType="flashcard_review_session"
            anchorId={selectedStudySessionId}
            onActionResult={handleStudySuggestionActionResult}
          />
        </div>
      )}
      {!isFocusReviewMode && hasCardsQuery.data !== false && (
        <div className="mt-4">
          <RecentStudySessions
            deckId={reviewDeckId ?? null}
            decks={availableDecks}
            selectedSessionId={selectedStudySessionId}
            onOpenSession={(sessionId) => {
              setSelectedStudySessionId((prev) => (prev === sessionId ? null : sessionId))
            }}
            isActive={isActive}
          />
        </div>
      )}
      <FlashcardEditDrawer
        open={editDrawerOpen}
        onClose={() => setEditDrawerOpen(false)}
        card={activeCard ?? null}
        onSave={handleSaveEdit}
        onDelete={handleDeleteFromReview}
        confirmDelete
        onResetScheduling={handleResetSchedulingFromReview}
        onUpdateState={handleUpdateCardStateFromReview}
        isLoading={
          updateMutation.isPending ||
          deleteMutation.isPending ||
          resetSchedulingMutation.isPending ||
          stateMutation.isPending
        }
        decks={availableDecks}
        decksLoading={decksQuery.isLoading}
      />
    </div>
  )
}

export default ReviewTab
