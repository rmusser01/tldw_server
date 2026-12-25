import React from "react"
import { extractFlashcardsErrorStatus, mapFlashcardsUiError, type FlashcardsGroundingDiagnostics } from "../../utils/error-taxonomy"
import { Link } from "react-router-dom"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { AutoComplete, Button, Card, Collapse, Form, Input, Select, Space, Switch, Tooltip, Typography } from "antd"
import { useTranslation } from "react-i18next"

import { Alert, type AlertVariant } from "@/components/ui/primitives"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { getLlmProviders } from "@/services/prompt-studio"
import type { Deck, DeckReviewPromptSide, FlashcardPlanItem } from "@/services/flashcards"

import { NewDeckConfigurationFields } from "../../components/NewDeckConfigurationFields"
import {
  useCreateDeckMutation,
  useCreateFlashcardMutation,
  useCreateFlashcardsBulkMutation,
  useDecksQuery,
  useGenerateFlashcardsMutation
} from "../../hooks"
import { useDeckSchedulerDraft } from "../../hooks/useDeckSchedulerDraft"
import { formatSchedulerSummary } from "../../utils/scheduler-settings"
import {
  DeckSelectionValue,
  GeneratePanelProps,
  GenerateSourceContext,
  GeneratedCardDraft,
  NEW_DECK_OPTION_VALUE,
  TransferActionReporterProps,
  normalizeGeneratedCards
} from "./shared"

type GeneratedSaveStatus = {
  variant: AlertVariant
  title: string
  detail: string
  retryable: boolean
}

type GenerationFailure = GeneratePanelProps & {
  message: string
  grounding?: FlashcardsGroundingDiagnostics
}

type CardPlanDraftItem = FlashcardPlanItem & {
  enabled: boolean
}

const DEFAULT_CARD_PLAN_DRAFT: CardPlanDraftItem[] = [
  { card_type: "basic", count: 5, enabled: true },
  { card_type: "basic_reverse", count: 2, enabled: true },
  { card_type: "cloze", count: 2, enabled: true },
  { card_type: "true_false", count: 1, enabled: true }
]

const CARD_PLAN_LABELS: Record<FlashcardPlanItem["card_type"], string> = {
  basic: "Basic",
  basic_reverse: "Reverse",
  cloze: "Cloze",
  true_false: "True/False"
}

const CARD_PLAN_COUNT_TEST_IDS: Record<FlashcardPlanItem["card_type"], string> = {
  basic: "flashcards-generate-plan-basic-count",
  basic_reverse: "flashcards-generate-plan-basic-reverse-count",
  cloze: "flashcards-generate-plan-cloze-count",
  true_false: "flashcards-generate-plan-true-false-count"
}

const ADVANCED_MIX_LABEL_ID = "flashcards-generate-advanced-label"
const ADVANCED_MIX_ERROR_ID = "flashcards-generate-plan-error"

/**
 * Generate panel for LLM-assisted card generation from free text.
 */
export const GeneratePanel: React.FC<GeneratePanelProps & TransferActionReporterProps> = ({
  generationScope,
  initialIntent,
  sourceReviewIntent,
  onTransferAction
}) => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const qc = useQueryClient()
  const decksQuery = useDecksQuery(generationScope === undefined ? undefined : { scope: generationScope })
  const { isError: deckListFailed, refetch: refetchDecks } = decksQuery
  const generateMutation = useGenerateFlashcardsMutation()
  const createMutation = useCreateFlashcardMutation()
  const createBulkMutation = useCreateFlashcardsBulkMutation()
  const createDeckMutation = useCreateDeckMutation()
  const [createdDeck, setCreatedDeck] = React.useState<{ scope: typeof generationScope; deck: Deck; listUpdatedAt: number } | null>(null)
  const decks = React.useMemo(() => {
    const listed = decksQuery.data || []
    const created = createdDeck && createdDeck.scope === generationScope && createdDeck.listUpdatedAt === decksQuery.dataUpdatedAt ? createdDeck.deck : null
    return created && !listed.some(deck => deck.id === created.id) ? [...listed, created] : listed
  }, [decksQuery.data, decksQuery.dataUpdatedAt, createdDeck, generationScope])
  const deckListReady = generationScope === undefined
    ? !decksQuery.isLoading && !decksQuery.isError
    : decksQuery.isSuccess
  // The create acknowledgment bridges only the current list revision. A later
  // successful catalogue is authoritative, including an empty one.
  const latestListUpdatedAt = React.useRef(decksQuery.dataUpdatedAt)
  latestListUpdatedAt.current = decksQuery.dataUpdatedAt
  const mounted = React.useRef(false)
  const currentScope = React.useRef(generationScope)
  currentScope.current = generationScope
  React.useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const assertCurrentScope = React.useCallback(() => {
    if (!mounted.current || currentScope.current !== generationScope || generationScope === null || generationScope?.scopeSignal.aborted) {
      throw new DOMException("The source account changed.", "AbortError")
    }
  }, [generationScope])
  const requestOptions = React.useMemo(() => generationScope ? {
    signal: generationScope.scopeSignal,
    requestScope: generationScope.requestScope
  } : undefined, [generationScope])

  const llmProvidersQuery = useQuery({
    queryKey: ["flashcards", "llm-providers"],
    queryFn: () => getLlmProviders(),
    staleTime: 60_000,
    retry: 1
  })

  const { hasLlmProviders, providerOptions, modelsByProvider } = React.useMemo(() => {
    const raw = llmProvidersQuery.data as any
    const data = raw?.data ?? raw
    const providersList: Array<any> = Array.isArray(data?.providers) ? data.providers : []
    const pOptions: Array<{ value: string; label: string }> = []
    const mMap = new Map<string, string[]>()
    providersList.forEach((entry) => {
      if (typeof entry === "string") {
        pOptions.push({ value: entry, label: entry })
        return
      }
      const name = String(entry?.name ?? entry?.id ?? entry?.provider ?? "").trim()
      if (!name) return
      pOptions.push({ value: name, label: String(entry?.display_name ?? name) })
      const models: string[] = Array.isArray(entry?.models)
        ? entry.models
            .map((m: any) => (typeof m === "string" ? m : String(m?.id ?? m?.name ?? "")))
            .filter(Boolean)
        : []
      if (models.length > 0) {
        mMap.set(name, models)
      }
    })
    let available = true
    if (!llmProvidersQuery.isLoading && !llmProvidersQuery.isError && llmProvidersQuery.data != null) {
      if (Array.isArray(data?.providers)) available = data.providers.length > 0
      else if (typeof data?.total_configured === "number") available = data.total_configured > 0
    }
    return {
      hasLlmProviders: available,
      providerOptions: pOptions,
      modelsByProvider: mMap
    }
  }, [llmProvidersQuery.data, llmProvidersQuery.isLoading, llmProvidersQuery.isError])

  const sourceContext = React.useMemo<GenerateSourceContext | null>(() => {
    const sourceReviewItem =
      sourceReviewIntent?.source_items.length === 1
        ? sourceReviewIntent.source_items[0]
        : null
    if (sourceReviewItem) {
      return {
        sourceType: sourceReviewItem.source_type,
        sourceId: sourceReviewItem.source_id,
        sourceTitle:
          sourceReviewItem.label?.trim() ||
          sourceReviewItem.source_title?.trim() ||
          null
      }
    }
    if (!initialIntent) return null
    if (
      initialIntent.sourceType !== "manual" &&
      initialIntent.sourceType !== "media" &&
      initialIntent.sourceType !== "note" &&
      initialIntent.sourceType !== "message"
    ) {
      return null
    }
    const sourceId = initialIntent.sourceId?.trim() || null
    const sourceTitle = initialIntent.sourceTitle?.trim() || null
    if (initialIntent.sourceType === "manual" && !sourceId && !sourceTitle) {
      return null
    }
    return {
      sourceType: initialIntent.sourceType,
      sourceId: sourceId || (initialIntent.sourceType === "manual" ? sourceTitle : null),
      sourceTitle
    }
  }, [initialIntent, sourceReviewIntent])

  const [sourceText, setSourceText] = React.useState(
    () => sourceReviewIntent?.text || initialIntent?.text || ""
  )
  const [numCards, setNumCards] = React.useState(10)
  const [cardType, setCardType] = React.useState<"basic" | "basic_reverse" | "cloze">(
    () => (sourceReviewIntent?.activity_type === "cloze" ? "cloze" : "basic")
  )
  const [advancedMixEnabled, setAdvancedMixEnabled] = React.useState(false)
  const [cardPlanDraft, setCardPlanDraft] = React.useState<CardPlanDraftItem[]>(DEFAULT_CARD_PLAN_DRAFT)
  const [difficulty, setDifficulty] = React.useState<"easy" | "medium" | "hard" | "mixed">("mixed")
  const [provider, setProvider] = React.useState("")
  const [model, setModel] = React.useState("")
  const [claimsVerificationProvider, setClaimsVerificationProvider] = React.useState("")
  const [claimsVerificationModel, setClaimsVerificationModel] = React.useState("")
  const [draftTagTextById, setDraftTagTextById] = React.useState<Record<string, string>>({})
  const [focusTopicsInput, setFocusTopicsInput] = React.useState("")

  const modelOptions = React.useMemo(() => {
    const selectedKey = provider.trim()
    const list = selectedKey
      ? modelsByProvider.get(selectedKey) ?? []
      : Array.from(new Set(Array.from(modelsByProvider.values()).flat()))
    return list.map((m) => ({ value: m, label: m }))
  }, [modelsByProvider, provider])

  const verifierModelOptions = React.useMemo(() => {
    const selectedKey = claimsVerificationProvider.trim()
    const list = selectedKey
      ? modelsByProvider.get(selectedKey) ?? []
      : Array.from(new Set(Array.from(modelsByProvider.values()).flat()))
    return list.map((m) => ({ value: m, label: m }))
  }, [claimsVerificationProvider, modelsByProvider])
  const [targetDeckId, setTargetDeckId] = React.useState<DeckSelectionValue>(undefined)
  const [newDeckName, setNewDeckName] = React.useState(() =>
    t("option:flashcards.generatedDeckName", {
      defaultValue: "Generated Flashcards"
    })
  )
  const [reviewPromptSide, setReviewPromptSide] = React.useState<DeckReviewPromptSide>("front")
  const [generatedCards, setGeneratedCards] = React.useState<GeneratedCardDraft[]>([])
  const [generationError, setGenerationError] = React.useState<GenerationFailure | null>(null)
  const generationAttempt = React.useRef(0)
  const currentGenerationContext = React.useRef({ generationScope, initialIntent, sourceReviewIntent })
  currentGenerationContext.current = { generationScope, initialIntent, sourceReviewIntent }
  const visibleGenerationError =
    generationError?.generationScope === generationScope &&
    generationError?.initialIntent === initialIntent &&
    generationError?.sourceReviewIntent === sourceReviewIntent &&
    generationScope !== null &&
    !generationScope?.scopeSignal.aborted &&
    !generationScope?.scopeInvalidatedSignal.aborted
      ? generationError : null
  const [saveStatus, setSaveStatus] = React.useState<GeneratedSaveStatus | null>(null)
  const [isSaving, setIsSaving] = React.useState(false)
  const generatedDeckSchedulerDraft = useDeckSchedulerDraft()
  const selectedDeck = React.useMemo(
    () => (typeof targetDeckId === "number" ? decks.find((deck) => deck.id === targetDeckId) ?? null : null),
    [decks, targetDeckId]
  )
  const deckOptions = React.useMemo(
    () => [
      ...decks.map((deck) => ({
        label: deck.name,
        value: deck.id
      })),
      {
        label: t("option:flashcards.createNewDeck", {
          defaultValue: "Create new deck"
        }),
        value: NEW_DECK_OPTION_VALUE
      }
    ],
    [decks, t]
  )
  const activeCardPlan = React.useMemo<FlashcardPlanItem[]>(
    () =>
      cardPlanDraft
        .filter((item) => item.enabled && item.count > 0)
        .map(({ card_type, count }) => ({ card_type, count })),
    [cardPlanDraft]
  )
  const plannedCardTotal = React.useMemo(
    () => activeCardPlan.reduce((total, item) => total + item.count, 0),
    [activeCardPlan]
  )
  const advancedPlanInvalid = advancedMixEnabled && (plannedCardTotal < 1 || plannedCardTotal > 100)
  const generationDisabled =
    generationScope === null || Boolean(generationScope?.scopeSignal.aborted) ||
    !sourceText.trim() ||
    !hasLlmProviders ||
    advancedPlanInvalid

  React.useEffect(() => {
    if (!sourceReviewIntent) return
    setSourceText(sourceReviewIntent.text)
    setCardType(sourceReviewIntent.activity_type === "cloze" ? "cloze" : "basic")
    setAdvancedMixEnabled(false)
    setGeneratedCards([])
    setGenerationError(null)
    setSaveStatus(null)
  }, [sourceReviewIntent])

  React.useEffect(() => {
    const clearFailure = () => {
      generationAttempt.current += 1
      setGenerationError(null)
    }
    clearFailure()
    const signals = new Set([generationScope?.scopeSignal, generationScope?.scopeInvalidatedSignal])
    signals.forEach(signal => signal?.addEventListener("abort", clearFailure))
    return () => signals.forEach(signal => signal?.removeEventListener("abort", clearFailure))
  }, [generationScope, initialIntent, sourceReviewIntent])

  React.useEffect(() => {
    if (!deckListReady || targetDeckId === NEW_DECK_OPTION_VALUE) return
    if (typeof targetDeckId === "number" && decks.some(deck => deck.id === targetDeckId)) return
    if (decks.length > 0) {
      setTargetDeckId(decks[0].id)
      return
    }
    setTargetDeckId(NEW_DECK_OPTION_VALUE)
  }, [deckListReady, decks, targetDeckId])

  const clearRetryableSaveStatus = React.useCallback(() => {
    setSaveStatus((current) => (current?.retryable ? null : current))
  }, [])

  const updateGeneratedCard = React.useCallback(
    (id: string, patch: Partial<GeneratedCardDraft>) => {
      clearRetryableSaveStatus()
      setGeneratedCards((prev) =>
        prev.map((card) => (card.id === id ? { ...card, ...patch } : card))
      )
    },
    [clearRetryableSaveStatus]
  )

  const removeGeneratedCard = React.useCallback((id: string) => {
    clearRetryableSaveStatus()
    setGeneratedCards((prev) => prev.filter((card) => card.id !== id))
  }, [clearRetryableSaveStatus])

  const updateCardPlanCount = React.useCallback((cardType: FlashcardPlanItem["card_type"], value: string) => {
    const next = Number(value)
    if (!Number.isFinite(next)) return
    setCardPlanDraft((current) =>
      current.map((item) =>
        item.card_type === cardType
          ? { ...item, count: Math.max(0, Math.min(100, Math.round(next))) }
          : item
      )
    )
  }, [])

  const handleGenerate = React.useCallback(async () => {
    const attempt = ++generationAttempt.current
    try {
      assertCurrentScope()
      setGenerationError(null)
      setSaveStatus(null)
      const result = await generateMutation.mutateAsync({
        requestOptions,
        text: sourceText,
        ...(advancedMixEnabled
          ? {
              numCards: plannedCardTotal,
              cardPlan: activeCardPlan
            }
          : {
              numCards,
              cardType
            }),
        difficulty,
        focusTopics: focusTopicsInput
          .split(",")
          .map((topic) => topic.trim())
          .filter((topic) => topic.length > 0),
        provider: provider.trim() || undefined,
        model: model.trim() || undefined,
        claimsVerificationProvider: claimsVerificationProvider.trim() || undefined,
        claimsVerificationModel: claimsVerificationModel.trim() || undefined
      })
      assertCurrentScope()
      if (generationAttempt.current !== attempt) return
      const drafts = normalizeGeneratedCards(result.flashcards)
      setGeneratedCards(drafts)
      setDraftTagTextById(
        Object.fromEntries(drafts.map((draft) => [draft.id, draft.tags.join(", ")]))
      )
      if (drafts.length === 0) {
        const warningCopy = t("option:flashcards.generateEmptyResult", {
          defaultValue:
            "No cards were generated. Try reducing card count, simplifying text, or adjusting provider/model."
        })
        setGenerationError({ generationScope, initialIntent, sourceReviewIntent, message: warningCopy })
        onTransferAction?.({
          area: "generate",
          status: "warning",
          message: warningCopy
        })
        return
      }
      const successCopy = t("option:flashcards.generateSuccess", {
        defaultValue: "Generated {count, plural, one {# card} other {# cards}}.",
        count: drafts.length
      })
      message.success(successCopy)
      onTransferAction?.({
        area: "generate",
        status: "success",
        message: successCopy
      })
    } catch (e: unknown) {
      if (!mounted.current || currentScope.current !== generationScope || generationScope?.scopeSignal.aborted) return
      const context = currentGenerationContext.current
      if (generationAttempt.current !== attempt ||
        context.initialIntent !== initialIntent || context.sourceReviewIntent !== sourceReviewIntent) return
      const mapped = mapFlashcardsUiError(e, {
        operation: "generating cards",
        fallback: "Generation failed. Check provider/model settings and try shorter source text."
      })
      const errorCopy = mapped.message
      setGenerationError({ generationScope, initialIntent, sourceReviewIntent, message: errorCopy, grounding: mapped.grounding })
      onTransferAction?.({
        area: "generate",
        status: "error",
        message: errorCopy
      })
    }
  }, [
    assertCurrentScope,
    generationScope,
    initialIntent,
    sourceReviewIntent,
    requestOptions,
    activeCardPlan,
    advancedMixEnabled,
    cardType,
    claimsVerificationModel,
    claimsVerificationProvider,
    difficulty,
    focusTopicsInput,
    generateMutation,
    message,
    model,
    numCards,
    onTransferAction,
    plannedCardTotal,
    provider,
    sourceText,
    t
  ])

  const resolveTargetDeckId = React.useCallback(async (): Promise<number> => {
    assertCurrentScope()
    let availableDecks = decks
    if (!deckListReady) {
      if (!deckListFailed) throw new Error("Wait for the current account's decks to load before saving.")
      const refreshed = await refetchDecks({ throwOnError: true })
      assertCurrentScope()
      if (!refreshed.isSuccess) throw new Error("Wait for the current account's decks to load before saving.")
      availableDecks = refreshed.data
    }
    if (typeof targetDeckId === "number") {
      if (availableDecks.some(deck => deck.id === targetDeckId)) return targetDeckId
      throw new Error("Choose a deck from the current account before saving.")
    }
    if (targetDeckId === undefined && availableDecks.length > 0) return availableDecks[0].id
    if (targetDeckId === NEW_DECK_OPTION_VALUE || (targetDeckId == null && availableDecks.length === 0)) {
      const name = newDeckName.trim()
      if (!name) {
        throw new Error(
          t("option:flashcards.newDeckNameRequired", {
            defaultValue: "Enter a deck name."
          })
        )
      }
      const schedulerSettings = generatedDeckSchedulerDraft.getValidatedSettings()
      if (!schedulerSettings) {
        throw new Error(
          t("option:flashcards.schedulerDraftInvalid", {
            defaultValue: "Draft has validation errors."
          })
        )
      }
      const createdDeck = await createDeckMutation.mutateAsync({
        requestOptions,
        name,
        review_prompt_side: reviewPromptSide,
        scheduler_type: schedulerSettings.scheduler_type,
        scheduler_settings: schedulerSettings.scheduler_settings
      }).catch((error: unknown) => {
        if (extractFlashcardsErrorStatus(error) === 409) {
          throw new Error(t("option:flashcards.generateDeckNameConflict", {
            defaultValue: "A deck with this name already exists. Choose a different name or select the existing deck."
          }), { cause: error })
        }
        throw error
      })
      assertCurrentScope()
      setCreatedDeck({ scope: generationScope, deck: createdDeck, listUpdatedAt: latestListUpdatedAt.current })
      setTargetDeckId(createdDeck.id)
      return createdDeck.id
    }
    if (targetDeckId == null && availableDecks.length > 0) return availableDecks[0].id
    throw new Error(
      t("option:flashcards.newDeckNameRequired", {
        defaultValue: "Enter a deck name."
      })
    )
  }, [assertCurrentScope, generationScope, deckListReady, deckListFailed, refetchDecks, requestOptions, createDeckMutation, decks, generatedDeckSchedulerDraft, newDeckName, reviewPromptSide, t, targetDeckId])

  const handleSaveGeneratedCards = React.useCallback(async () => {
    if (generatedCards.length === 0) return
    setIsSaving(true)
    setSaveStatus(null)
    try {
      assertCurrentScope()
      const deckId = await resolveTargetDeckId()
      assertCurrentScope()
      let created = 0
      let failed = 0
      const successfulDraftIds = new Set<string>()
      const buildCardPayload = (card: GeneratedCardDraft) => ({
        deck_id: deckId,
        front: card.front,
        back: card.back,
        tags: card.tags,
        notes: card.notes || undefined,
        extra: card.extra || undefined,
        model_type: card.model_type,
        reverse: card.model_type === "basic_reverse",
        is_cloze: card.model_type === "cloze",
        ...(sourceContext?.sourceType && sourceContext.sourceId
          ? {
              source_ref_type: sourceContext.sourceType,
              source_ref_id: sourceContext.sourceId
            }
          : {})
      })

      let bulkHandled = false
      if (generatedCards.length > 1) {
        try {
          assertCurrentScope()
          const bulkResult = await createBulkMutation.mutateAsync({
            cards: generatedCards.map(buildCardPayload),
            requestOptions
          })
          assertCurrentScope()
          if (bulkResult && Array.isArray(bulkResult.items) && bulkResult.items.length > 0) {
            created = bulkResult.items.length
            generatedCards.slice(0, bulkResult.items.length).forEach((card) => {
              successfulDraftIds.add(card.id)
            })
            failed = Math.max(0, generatedCards.length - created)
            bulkHandled = true
          }
        } catch {
          assertCurrentScope()
          bulkHandled = false
        }
      }

      if (!bulkHandled) {
        for (const card of generatedCards) {
          try {
            assertCurrentScope()
            await createMutation.mutateAsync({
              requestOptions,
              ...buildCardPayload(card)
            })
            assertCurrentScope()
            created += 1
            successfulDraftIds.add(card.id)
          } catch {
            assertCurrentScope()
            failed += 1
          }
        }
      }

      await qc.invalidateQueries({
        predicate: (query) =>
          Array.isArray(query.queryKey) &&
          typeof query.queryKey[0] === "string" &&
          query.queryKey[0].startsWith("flashcards:")
      })
      assertCurrentScope()

      if (created > 0 && failed === 0) {
        const successCopy = t("option:flashcards.generateSaveSuccess", {
          defaultValue: "Saved {count, plural, one {# generated card} other {# generated cards}}.",
          count: created
        })
        message.success(successCopy)
        setSaveStatus({
          variant: "success",
          title: successCopy,
          detail: t("option:flashcards.generateSaveSuccessDetail", {
            defaultValue: "All generated drafts were saved to the selected deck."
          }),
          retryable: false
        })
        onTransferAction?.({
          area: "generate",
          status: "success",
          message: successCopy
        })
        setGeneratedCards([])
        return
      }

      if (created > 0 && failed > 0) {
        const warningCopy = t("option:flashcards.generateSavePartial", {
          defaultValue: "Saved {created, plural, one {# card} other {# cards}}; {failed} failed.",
          created,
          failed
        })
        message.warning(warningCopy)
        setSaveStatus({
          variant: "warning",
          title: warningCopy,
          detail: t("option:flashcards.generateSavePartialDetail", {
            defaultValue:
              "Only failed drafts remain below. Review them, then retry saving."
          }),
          retryable: true
        })
        onTransferAction?.({
          area: "generate",
          status: "warning",
          message: warningCopy
        })
        setGeneratedCards((prev) =>
          prev.filter((card) => !successfulDraftIds.has(card.id))
        )
        return
      }

      const errorCopy = t("option:flashcards.generateSaveFailed", {
        defaultValue: "Failed to save generated cards."
      })
      message.error(errorCopy)
      setSaveStatus({
        variant: "error",
        title: errorCopy,
        detail: t("option:flashcards.generateSaveFailedDetail", {
          defaultValue:
            "All generated drafts are still available. Check the deck and draft content, then retry saving."
        }),
        retryable: true
      })
      onTransferAction?.({
        area: "generate",
        status: "error",
        message: errorCopy
      })
    } catch (e: unknown) {
      if (!mounted.current || currentScope.current !== generationScope || generationScope?.scopeSignal.aborted) return
      const errorCopy =
        e instanceof Error && e.message
          ? e.message
          : t("option:flashcards.generateSaveFailed", {
              defaultValue: "Failed to save generated cards."
            })
      message.error(errorCopy)
      setSaveStatus({
        variant: "error",
        title: errorCopy,
        detail: t("option:flashcards.generateSaveFatalDetail", {
          defaultValue:
            "Generated drafts are still available. Check the deck settings and draft content, then retry saving."
        }),
        retryable: generatedCards.length > 0
      })
      onTransferAction?.({
        area: "generate",
        status: "error",
        message: errorCopy
      })
    } finally {
      if (mounted.current && currentScope.current === generationScope && !generationScope?.scopeSignal.aborted) setIsSaving(false)
    }
  }, [
    assertCurrentScope,
    generationScope,
    requestOptions,
    createBulkMutation,
    createMutation,
    generatedCards,
    message,
    onTransferAction,
    qc,
    resolveTargetDeckId,
    sourceContext,
    t
  ])

  const saveInProgress =
    isSaving ||
    createMutation.isPending ||
    createBulkMutation.isPending ||
    createDeckMutation.isPending

  return (
    <div className="flex flex-col gap-3">
      {initialIntent?.truncated && <Alert variant="warning" title="Source text was limited to the first 12,000 characters. Review it before generating cards." />}
      <Typography.Text type="secondary">
        {t("option:flashcards.generateHelp", {
          defaultValue:
            "Generate cards from pasted text, review/edit them, then save to a deck."
        })}
      </Typography.Text>
      {sourceContext && (
        <Alert
          variant="info"
          data-testid="flashcards-generate-source-context"
          title={t("option:flashcards.generateSourceContextTitle", {
            defaultValue: "Source context attached"
          })}
        >
          {t("option:flashcards.generateSourceContextDescription", {
            defaultValue:
              "Cards saved from this draft will be linked to {{sourceType}} {{sourceId}}.",
            sourceType: sourceContext.sourceType,
            sourceId:
              sourceContext.sourceTitle ||
              sourceContext.sourceId ||
              t("option:flashcards.unknownSource", {
                defaultValue: "unknown source"
              })
          })}
        </Alert>
      )}
      <Input.TextArea
        rows={6}
        value={sourceText}
        onChange={(event) => setSourceText(event.target.value)}
        placeholder={t("option:flashcards.generateTextPlaceholder", {
          defaultValue: "Paste transcript, notes, or study material..."
        })}
        data-testid="flashcards-generate-text"
      />
      <Typography.Text type="secondary" className="text-xs -mt-1">
        {t("option:flashcards.generateQualityTip", {
          defaultValue:
            "Tip: Longer, more detailed source text produces higher quality flashcards. Aim for at least a paragraph."
        })}
      </Typography.Text>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <div className="md:col-span-2 flex flex-wrap items-center gap-2">
          <Switch
            checked={advancedMixEnabled}
            onChange={setAdvancedMixEnabled}
            aria-labelledby={ADVANCED_MIX_LABEL_ID}
            data-testid="flashcards-generate-advanced-toggle"
          />
          <Typography.Text id={ADVANCED_MIX_LABEL_ID}>
            {t("option:flashcards.generateAdvancedMix", {
              defaultValue: "Advanced mix"
            })}
          </Typography.Text>
        </div>
        {advancedMixEnabled ? (
          <div
            className="md:col-span-2 grid grid-cols-1 gap-2 md:grid-cols-4"
            role="group"
            aria-labelledby={ADVANCED_MIX_LABEL_ID}
            aria-invalid={advancedPlanInvalid ? "true" : undefined}
            aria-describedby={advancedPlanInvalid ? ADVANCED_MIX_ERROR_ID : undefined}
          >
            {cardPlanDraft.map((item) => (
              <Form.Item
                key={item.card_type}
                label={CARD_PLAN_LABELS[item.card_type]}
                className="!mb-2"
              >
                <Input
                  value={String(item.count)}
                  type="number"
                  min={0}
                  max={100}
                  onChange={(event) => updateCardPlanCount(item.card_type, event.target.value)}
                  data-testid={CARD_PLAN_COUNT_TEST_IDS[item.card_type]}
                />
              </Form.Item>
            ))}
            <Typography.Text
              type={plannedCardTotal < 1 || plannedCardTotal > 100 ? "danger" : "secondary"}
              className="md:col-span-4 text-xs"
              data-testid="flashcards-generate-plan-total"
            >
              {t("option:flashcards.generatePlanTotal", {
                defaultValue: "Total: {{count}}",
                count: plannedCardTotal
              })}
            </Typography.Text>
            {advancedPlanInvalid && (
              <Typography.Text
                id={ADVANCED_MIX_ERROR_ID}
                type="danger"
                className="md:col-span-4 text-xs"
              >
                {t("option:flashcards.generatePlanTotalError", {
                  defaultValue: "Total must be 1-100 cards."
                })}
              </Typography.Text>
            )}
          </div>
        ) : (
          <>
            <Form.Item
              label={t("option:flashcards.generateNumCards", {
                defaultValue: "Number of cards"
              })}
              className="!mb-2"
            >
              <Input
                value={String(numCards)}
                type="number"
                min={1}
                max={100}
                onChange={(event) => {
                  const next = Number(event.target.value)
                  if (!Number.isFinite(next)) return
                  setNumCards(Math.max(1, Math.min(100, Math.round(next))))
                }}
                data-testid="flashcards-generate-count"
              />
            </Form.Item>
            <Form.Item
              label={t("option:flashcards.generateCardType", {
                defaultValue: "Card type"
              })}
              className="!mb-2"
            >
              <Select
                value={cardType}
                onChange={(value) => setCardType(value)}
                data-testid="flashcards-generate-card-type"
                options={[
                  { value: "basic", label: "Basic" },
                  { value: "basic_reverse", label: "Basic (reverse)" },
                  { value: "cloze", label: "Cloze" }
                ]}
              />
            </Form.Item>
          </>
        )}
        <Form.Item
          label={t("option:flashcards.generateDifficulty", {
            defaultValue: "Difficulty"
          })}
          className="!mb-2"
        >
          <Select
            value={difficulty}
            onChange={(value) => setDifficulty(value)}
            data-testid="flashcards-generate-difficulty"
            options={[
              { value: "easy", label: "Easy" },
              { value: "medium", label: "Medium" },
              { value: "hard", label: "Hard" },
              { value: "mixed", label: "Mixed" }
            ]}
          />
        </Form.Item>
        <Form.Item
          label={t("option:flashcards.deck", { defaultValue: "Deck" })}
          className="!mb-2"
        >
          <Select
            value={targetDeckId ?? undefined}
            onChange={(value) => setTargetDeckId((value as DeckSelectionValue) ?? null)}
            data-testid="flashcards-generate-deck"
            options={deckOptions}
          />
        </Form.Item>
        {targetDeckId === NEW_DECK_OPTION_VALUE ? (
          <NewDeckConfigurationFields
            deckName={newDeckName}
            onDeckNameChange={setNewDeckName}
            reviewPromptSide={reviewPromptSide}
            onReviewPromptSideChange={setReviewPromptSide}
            schedulerDraft={generatedDeckSchedulerDraft}
            nameTestId="flashcards-generate-new-deck-name"
          />
        ) : selectedDeck?.scheduler_settings ? (
          <Typography.Text
            type="secondary"
            className="block text-xs -mt-2 mb-2"
            data-testid="flashcards-generate-selected-deck-summary"
          >
            {formatSchedulerSummary(selectedDeck.scheduler_type, selectedDeck.scheduler_settings)}
          </Typography.Text>
        ) : null}
        {!hasLlmProviders && (
          <Alert
            variant="info"
            className="mb-3 md:col-span-2"
            data-testid="flashcards-generate-no-llm-banner"
          >
            {t("option:flashcards.generateNoLlmBanner", {
              defaultValue:
                "Flashcard generation requires an LLM provider. Configure one in Settings \u2192 LLM Providers."
            })}
          </Alert>
        )}
        <Form.Item
          label={t("option:flashcards.generateProvider", {
            defaultValue: "Provider (optional)"
          })}
          className="!mb-2"
        >
          <AutoComplete
            value={provider}
            options={providerOptions}
            onChange={(val) => setProvider(val)}
            filterOption={(inputValue, option) =>
              String(option?.label ?? option?.value ?? "")
                .toLowerCase()
                .includes(inputValue.toLowerCase())
            }
          >
            <Input
              placeholder={t("option:flashcards.generateProviderPlaceholder", {
                defaultValue: "Default configured provider"
              })}
              data-testid="flashcards-generate-provider"
            />
          </AutoComplete>
        </Form.Item>
        <Form.Item
          label={t("option:flashcards.generateModel", {
            defaultValue: "Model (optional)"
          })}
          className="!mb-2"
        >
          <AutoComplete
            value={model}
            options={modelOptions}
            onChange={(val) => setModel(val)}
            filterOption={(inputValue, option) =>
              String(option?.label ?? option?.value ?? "")
                .toLowerCase()
                .includes(inputValue.toLowerCase())
            }
          >
            <Input
              placeholder={t("option:flashcards.generateModelPlaceholder", {
                defaultValue: "Default model for provider"
              })}
              data-testid="flashcards-generate-model"
            />
          </AutoComplete>
        </Form.Item>
      </div>
      <Collapse
        size="small"
        ghost
        items={[
          {
            key: "grounding-verifier",
            label: t("option:flashcards.groundingVerifierOptions", {
              defaultValue: "Grounding verifier overrides (optional)"
            }),
            children: (
              <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                <Form.Item
                  label={t("option:flashcards.verifierProvider", {
                    defaultValue: "Verifier provider (optional)"
                  })}
                  className="!mb-1"
                >
                  <AutoComplete
                    value={claimsVerificationProvider}
                    options={providerOptions}
                    onChange={(val) => setClaimsVerificationProvider(val)}
                  >
                    <Input
                      placeholder={t("option:flashcards.verifierProviderPlaceholder", {
                        defaultValue: "Same as generator"
                      })}
                      data-testid="flashcards-generate-verifier-provider"
                    />
                  </AutoComplete>
                </Form.Item>
                <Form.Item
                  label={t("option:flashcards.verifierModel", {
                    defaultValue: "Verifier model (optional)"
                  })}
                  className="!mb-1"
                >
                  <AutoComplete
                    value={claimsVerificationModel}
                    options={verifierModelOptions}
                    onChange={(val) => setClaimsVerificationModel(val)}
                  >
                    <Input
                      placeholder={t("option:flashcards.verifierModelPlaceholder", {
                        defaultValue: "Default verifier model"
                      })}
                      data-testid="flashcards-generate-verifier-model"
                    />
                  </AutoComplete>
                </Form.Item>
              </div>
            )
          }
        ]}
      />
      <Form.Item
        label={t("option:flashcards.generateFocusTopics", {
          defaultValue: "Focus topics (comma-separated)"
        })}
        className="!mb-2"
      >
        <Input
          value={focusTopicsInput}
          onChange={(event) => setFocusTopicsInput(event.target.value)}
          placeholder={t("option:flashcards.generateFocusTopicsPlaceholder", {
            defaultValue: "exam 1, chapter 3, formulas"
          })}
          data-testid="flashcards-generate-focus-topics"
        />
      </Form.Item>
      {visibleGenerationError && (
        <Alert
          variant="error"
          title={visibleGenerationError.message}
        >
          {visibleGenerationError.grounding && (
            <details className="mb-2">
              <summary className="cursor-pointer font-medium">
                Why these cards were not saved
              </summary>
              <div className="mt-2 space-y-2">
                <p>Verification verdict: {visibleGenerationError.grounding.verdict}</p>
                <p>Generation model: {visibleGenerationError.grounding.generationModel ?? "Not reported"}</p>
                <p>Verification model: {visibleGenerationError.grounding.verificationModel ?? "Not reported"}</p>
                <ol className="space-y-3">
                  {visibleGenerationError.grounding.claims.map((claim, index) => (
                    <li key={index}>
                      <p className="font-medium">Card {claim.cardNumber} · {claim.field}: {claim.status}</p>
                      <p className="whitespace-pre-wrap">{claim.claim}</p>
                      {claim.rationale && <p className="whitespace-pre-wrap">{claim.rationale}</p>}
                      {claim.evidence.map((snippet, evidenceIndex) => (
                        <blockquote key={evidenceIndex} className="mt-1 border-l-2 pl-2 whitespace-pre-wrap">
                          Source evidence: {snippet}
                        </blockquote>
                      ))}
                    </li>
                  ))}
                </ol>
              </div>
            </details>
          )}
          <span className="text-xs">
            {t("option:flashcards.generateProviderKeyHint", {
              defaultValue: "If this is a provider or API key issue, "
            })}
            <Link to="/settings/provider-keys" className="text-primary hover:text-primaryStrong underline">
              {t("option:flashcards.generateProviderKeyLink", {
                defaultValue: "configure provider keys in Settings"
              })}
            </Link>
            .
          </span>
        </Alert>
      )}
      <Tooltip
        title={
          !hasLlmProviders
            ? t("option:flashcards.generateNoLlmTooltip", {
                defaultValue: "No LLM provider configured"
              })
            : undefined
        }
      >
        <span>
          <Button
            type="primary"
            onClick={handleGenerate}
            loading={generateMutation.isPending}
            disabled={generationDisabled}
            data-testid="flashcards-generate-button"
          >
            {t("option:flashcards.generateButton", { defaultValue: "Generate cards" })}
          </Button>
        </span>
      </Tooltip>

      {saveStatus && (
        <Alert
          variant={saveStatus.variant}
          title={saveStatus.title}
          action={
            saveStatus.retryable
              ? {
                  label: t("option:flashcards.generateSaveRetry", {
                    defaultValue: "Retry saving remaining drafts"
                  }),
                  onClick: handleSaveGeneratedCards,
                  loading: saveInProgress,
                  disabled: generatedCards.length === 0 || saveInProgress,
                  "data-testid": "flashcards-generate-save-retry"
                }
              : undefined
          }
          data-testid="flashcards-generate-save-status"
        >
          {saveStatus.detail}
        </Alert>
      )}

      {generatedCards.length > 0 && (
        <div className="space-y-2">
          <Typography.Text strong>
            {t("option:flashcards.generatePreviewTitle", {
              defaultValue: "Generated cards (editable before save)"
            })}
          </Typography.Text>
          {generatedCards.map((card, index) => (
            <Card
              key={card.id}
              size="small"
              title={t("option:flashcards.generatedCardTitle", {
                defaultValue: "Card {{index}}",
                index: index + 1
              })}
              extra={
                <Button
                  type="text"
                  danger
                  size="small"
                  onClick={() => removeGeneratedCard(card.id)}
                >
                  {t("common:remove", { defaultValue: "Remove" })}
                </Button>
              }
            >
              <Space orientation="vertical" className="w-full">
                <Typography.Text type="secondary" className="text-xs">
                  {CARD_PLAN_LABELS[card.generation_type || card.model_type]}
                </Typography.Text>
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.front", { defaultValue: "Front" })}
                  <Input.TextArea
                    className="mt-1"
                    value={card.front}
                    rows={2}
                    placeholder={t("option:flashcards.frontPlaceholder", {
                      defaultValue: "Question or prompt..."
                    })}
                    aria-label={`${t("option:flashcards.front", { defaultValue: "Front" })} — Card ${index + 1}`}
                    onChange={(event) =>
                      updateGeneratedCard(card.id, { front: event.target.value })
                    }
                  />
                </label>
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.back", { defaultValue: "Back" })}
                  <Input.TextArea
                    className="mt-1"
                    value={card.back}
                    rows={3}
                    placeholder={t("option:flashcards.backPlaceholder", {
                      defaultValue: "Answer..."
                    })}
                    aria-label={`${t("option:flashcards.back", { defaultValue: "Back" })} — Card ${index + 1}`}
                    onChange={(event) =>
                      updateGeneratedCard(card.id, { back: event.target.value })
                    }
                  />
                </label>
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.tags", { defaultValue: "Tags" })}
                  <Input
                    className="mt-1"
                    value={draftTagTextById[card.id] ?? card.tags.join(", ")}
                    aria-label={`${t("option:flashcards.tags", { defaultValue: "Tags" })} — Card ${index + 1}`}
                    onChange={(event) => {
                      const rawText = event.target.value
                      setDraftTagTextById((prev) => ({ ...prev, [card.id]: rawText }))
                      updateGeneratedCard(card.id, {
                        tags: rawText
                          .split(",")
                          .map((tag) => tag.trim())
                          .filter((tag) => tag.length > 0)
                      })
                    }}
                    placeholder={t("option:flashcards.tagsPlaceholder", {
                      defaultValue: "tag-1, tag-2"
                    })}
                  />
                </label>
              </Space>
            </Card>
          ))}
          <Button
            type="primary"
            onClick={handleSaveGeneratedCards}
            loading={saveInProgress}
            data-testid="flashcards-generate-save-button"
          >
            {t("option:flashcards.generateSaveButton", {
              defaultValue: "Save generated cards"
            })}
          </Button>
        </div>
      )}
    </div>
  )
}
