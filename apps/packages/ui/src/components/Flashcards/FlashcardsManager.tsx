import React from "react"
import { Button, Card, Dropdown, Empty, Modal, Segmented, Space, Tabs, Tooltip, Typography } from "antd"
import { ChevronDown, HelpCircle, Plus } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useLocation, useNavigate } from "react-router-dom"
import {
  ReviewTab,
  ManageTab,
  ImportExportTab,
  SchedulerTab,
  TemplatesTab,
  type CreateSubToolKey,
  type TransferTaskKey
} from "./tabs"
import {
  DeckShareModal,
  KeyboardShortcutsModal,
  SourceReviewPlansPanel,
  StudyPacksLibraryPanel
} from "./components"
import {
  useDeleteDeckMutation,
  useReviewDeckCatalog,
  type UseFlashcardQueriesOptions
} from "./hooks"
import type { Deck, Flashcard } from "@/services/flashcards"
import { Alert } from "@/components/ui/primitives"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useConnectionUxState } from "@/hooks/useConnectionState"
import { useFlashcardsGenerateHandoff, useStudyPackHandoff } from "./hooks/useFlashcardsGenerateHandoff"
import {
  buildQuizAssessmentRouteFromFlashcards,
  parseFlashcardsStudyIntentFromLocation
} from "@/services/tldw/quiz-flashcards-handoff"
import {
  buildSourceReviewQuizRoute,
  type SourceReviewFlashcardsIntent,
  type SourceReviewHandoffPayload
} from "@/services/tldw/source-review-handoff"
import { isEditableTarget } from "@/utils/editable-target"

const { Text } = Typography

type PrimaryFlashcardsTab = "review" | "cards" | "create" | "importExport"
type LibrarySectionKey = "cards" | "studyPacks" | "reviewPlans" | "scheduler"
type CreateSectionKey = "studio" | "templates"
type DeckScopeMode = "all" | "personal"

const parseCreateToolParam = (raw: string | null): CreateSubToolKey | undefined => {
  switch (raw?.trim().toLowerCase()) {
    case "generate":
    case "ai":
      return "generate"
    case "studypack":
    case "study-pack":
    case "study_pack":
      return "studyPack"
    case "occlusion":
    case "image-occlusion":
    case "image_occlusion":
      return "occlusion"
    default:
      return undefined
  }
}

const parseInitialFlashcardsRoute = (locationLike: {
  search?: string
  hash?: string
}): {
  tab: PrimaryFlashcardsTab | null
  librarySection?: LibrarySectionKey
  createSection?: CreateSectionKey
  createTool?: CreateSubToolKey
} => {
  const search = locationLike.search || ""
  const normalized = search.startsWith("?") ? search.slice(1) : search
  const params = new URLSearchParams(normalized)
  const rawTab = params.get("tab")?.trim().toLowerCase()
  const parsedCreateTool = parseCreateToolParam(params.get("tool"))

  switch (rawTab) {
    case "review":
    case "study":
      return { tab: "review" }
    case "manage":
    case "cards":
    case "library":
      return { tab: "cards", librarySection: "cards" }
    case "studypacks":
    case "study-packs":
      return { tab: "cards", librarySection: "studyPacks" }
    case "reviewplans":
    case "review-plans":
      return { tab: "cards", librarySection: "reviewPlans" }
    case "scheduler":
      return { tab: "cards", librarySection: "scheduler" }
    case "create":
      return { tab: "create", createSection: "studio", createTool: parsedCreateTool }
    case "occlusion":
    case "image-occlusion":
      return { tab: "create", createSection: "studio", createTool: "occlusion" }
    case "template":
    case "templates":
      return { tab: "create", createSection: "templates" }
    case "transfer":
    case "importexport":
      return { tab: "importExport" }
    default:
      return { tab: null }
  }
}

export interface FlashcardsManagerProps {
  onFocusModeChange?: (active: boolean) => void
}

/**
 * FlashcardsManager implements the ADR-144 4-tab primary IA:
 * Study | Library (Decks & Cards · Study Packs · Review Plans · Scheduler) | Create (AI · Study Packs · Occlusion · Templates) | Transfer (Import · Export)
 */
export const FlashcardsManager: React.FC<FlashcardsManagerProps> = ({
  onFocusModeChange
}) => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const location = useLocation()
  const navigate = useNavigate()
  useConnectionUxState()

  const generateHandoff = useFlashcardsGenerateHandoff(location, navigate)
  const isMultiUser =
    generateHandoff.scope?.requestScope?.config?.authMode === "multi-user"
  const currentGenerateIntent = generateHandoff.intent
  const hasGenerateHandoff = generateHandoff.hasRoute || Boolean(currentGenerateIntent)
  const studyPackHandoff = useStudyPackHandoff(location, navigate)
  const currentStudyPackIntent = studyPackHandoff.intent
  const hasStudyPackHandoff = studyPackHandoff.hasRoute || Boolean(currentStudyPackIntent)
  const currentStudyIntent = React.useMemo(
    () => parseFlashcardsStudyIntentFromLocation(location),
    [location]
  )
  const parsedRoute = React.useMemo(() => parseInitialFlashcardsRoute(location), [location])
  const currentTab = parsedRoute.tab

  const [activeTab, setActiveTab] = React.useState<PrimaryFlashcardsTab>(() =>
    hasGenerateHandoff || hasStudyPackHandoff
      ? "create"
      : (currentTab ?? "review")
  )
  const [librarySection, setLibrarySection] = React.useState<LibrarySectionKey>(
    () => parsedRoute.librarySection ?? "cards"
  )
  const [createSection, setCreateSection] = React.useState<CreateSectionKey>(
    () => parsedRoute.createSection ?? "studio"
  )
  // ADR-144 Decision 4: Default to Scope: All (Personal + Workspace decks unified)
  const [scopeMode, setScopeMode] = React.useState<DeckScopeMode>("all")
  const [focusModeActive, setFocusModeActive] = React.useState(false)
  const [shareModalDeck, setShareModalDeck] = React.useState<Deck | null>(null)

  const includeWorkspaceItems =
    scopeMode === "all" || currentStudyIntent?.forceShowWorkspaceItems === true
  const deckVisibilityOptions = React.useMemo<UseFlashcardQueriesOptions>(
    () => ({ includeWorkspaceItems }),
    [includeWorkspaceItems]
  )
  const [selectedDeckId, setReviewDeckId] = React.useState<number | null | undefined>(
    currentStudyIntent?.deckId ?? undefined
  )
  const { data: initialDecks, refetch: refreshDeckCatalog, selectedDeckMissing } =
    useReviewDeckCatalog(deckVisibilityOptions, selectedDeckId)
  const deleteDeckMutation = useDeleteDeckMutation()
  const previousStudyDeck = React.useRef(currentStudyIntent?.deckId)
  const hasNoInitialDecks = initialDecks !== undefined && initialDecks.length === 0
  const reviewDeckId = selectedDeckMissing ? undefined : selectedDeckId
  const selectedReviewDeck = React.useMemo(
    () => (initialDecks ?? []).find((d) => d.id === reviewDeckId) ?? null,
    [initialDecks, reviewDeckId]
  )
  const schedulerHandoffDeckId = reviewDeckId ?? null
  const schedulerHandoffKey =
    parsedRoute.librarySection === "scheduler" && currentStudyIntent?.deckId != null
      ? (location.key ?? `${location.pathname}:${location.search}:${location.hash}`)
      : schedulerHandoffDeckId != null
        ? `review:${schedulerHandoffDeckId}`
        : null
  const [reviewOverrideCard, setReviewOverrideCard] = React.useState<Flashcard | null>(null)
  const [openCreateSignal, setOpenCreateSignal] = React.useState(0)
  const [shortcutsModalOpen, setShortcutsModalOpen] = React.useState(false)
  const [schedulerDirty, setSchedulerDirty] = React.useState(false)
  const [templatesDirty, setTemplatesDirty] = React.useState(false)
  const [schedulerDiscardSignal, setSchedulerDiscardSignal] = React.useState(0)
  const [manageDeckHandoff, setManageDeckHandoff] = React.useState<{
    deckId: number
    key: string
    showWorkspaceDecks: boolean
  } | null>(null)
  const [createDeckHandoff, setCreateDeckHandoff] = React.useState<{
    deckId: number | null
    showWorkspaceDecks: boolean
  } | null>(null)
  const [schedulerDeckHandoff, setSchedulerDeckHandoff] = React.useState<{
    deckId: number
    key: string
  } | null>(null)
  const [exportDeckHandoff, setExportDeckHandoff] = React.useState<{
    deckId: number
    key: string
  } | null>(null)
  const [transferTaskHandoff, setTransferTaskHandoff] = React.useState<{
    task: TransferTaskKey
    key: string
  } | null>(null)
  const [createToolHandoff, setCreateToolHandoff] = React.useState<{
    tool: CreateSubToolKey
    key: string
  } | null>(null)
  const [sourceReviewGenerateIntent, setSourceReviewGenerateIntent] =
    React.useState<SourceReviewFlashcardsIntent | null>(null)
  const sourceReviewAuthorityRevision = React.useRef(generateHandoff.authorityRevision)
  React.useEffect(() => { setSourceReviewGenerateIntent(null) }, [generateHandoff.authorityRevision])
  const clearSourceReviewGenerateIntent = React.useCallback(() => {
    setSourceReviewGenerateIntent(null)
  }, [])
  const deckHandoffCounterRef = React.useRef(0)
  const transferTaskHandoffCounterRef = React.useRef(0)
  const createToolHandoffCounterRef = React.useRef(0)
  const nextDeckHandoffKey = React.useCallback((prefix: string, deckId: number) => {
    deckHandoffCounterRef.current += 1
    return `${prefix}:${deckId}:${deckHandoffCounterRef.current}`
  }, [])
  const nextTransferTaskHandoffKey = React.useCallback((task: TransferTaskKey) => {
    transferTaskHandoffCounterRef.current += 1
    return `${task}:${transferTaskHandoffCounterRef.current}`
  }, [])
  const nextCreateToolHandoffKey = React.useCallback((tool: CreateSubToolKey) => {
    createToolHandoffCounterRef.current += 1
    return `${tool}:${createToolHandoffCounterRef.current}`
  }, [])
  const clearDeckHandoffs = React.useCallback(() => {
    setManageDeckHandoff(null)
    setCreateDeckHandoff(null)
    setSchedulerDeckHandoff(null)
    setExportDeckHandoff(null)
  }, [])
  const clearCreateDeckHandoff = React.useCallback(() => {
    setCreateDeckHandoff(null)
  }, [])
  const discardSchedulerChanges = React.useCallback(() => {
    setSchedulerDirty(false)
    setSchedulerDiscardSignal((current) => current + 1)
  }, [])
  const applyReviewDeckChange = React.useCallback(
    (deckId: number | null | undefined) => {
      setReviewDeckId(deckId)
      clearDeckHandoffs()
    },
    [clearDeckHandoffs]
  )

  React.useEffect(() => {
    const active = activeTab === "review" && focusModeActive
    onFocusModeChange?.(active)
  }, [activeTab, focusModeActive, onFocusModeChange])

  // Listen for "?" key to open keyboard shortcuts modal
  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (isEditableTarget(e.target)) {
        return
      }
      if (e.key === "?" || (e.shiftKey && e.key === "/")) {
        e.preventDefault()
        setShortcutsModalOpen(true)
      }
    }

    window.addEventListener("keydown", handleKeyDown)
    return () => window.removeEventListener("keydown", handleKeyDown)
  }, [])

  const appliedHandoffRouteRef = React.useRef<string | null>(
    hasGenerateHandoff || hasStudyPackHandoff
      ? `${location.pathname}:${location.search}:${location.hash}`
      : null
  )

  React.useEffect(() => {
    const handoffRouteSig = `${location.pathname}:${location.search}:${location.hash}`
    if (generateHandoff.hasRoute || studyPackHandoff.hasRoute) {
      if (appliedHandoffRouteRef.current !== handoffRouteSig) {
        appliedHandoffRouteRef.current = handoffRouteSig
        setSourceReviewGenerateIntent(null)
        setCreateSection("studio")
        setActiveTab("create")
      }
      return
    }
    if (parsedRoute.tab) {
      if (parsedRoute.librarySection) {
        setLibrarySection(parsedRoute.librarySection)
      }
      if (parsedRoute.createSection) {
        setCreateSection(parsedRoute.createSection)
      }
      if (parsedRoute.tab === "importExport") {
        setTransferTaskHandoff(null)
      } else if (parsedRoute.tab !== "create") {
        clearSourceReviewGenerateIntent()
      }
      setActiveTab(parsedRoute.tab)
    }
  }, [
    clearSourceReviewGenerateIntent,
    generateHandoff.hasRoute,
    location.hash,
    location.pathname,
    location.search,
    parsedRoute,
    studyPackHandoff.hasRoute
  ])

  React.useEffect(() => {
    const deckId = currentStudyIntent?.deckId
    if (deckId !== undefined) {
      if (deckId !== previousStudyDeck.current) void refreshDeckCatalog()
      applyReviewDeckChange(deckId)
    }
    previousStudyDeck.current = deckId
  }, [applyReviewDeckChange, refreshDeckCatalog, currentStudyIntent?.deckId, currentStudyIntent?.quizId, currentStudyIntent?.attemptId])

  React.useEffect(() => {
    if (selectedDeckMissing) {
      setReviewDeckId(current => current === selectedDeckId ? undefined : current)
    }
  }, [selectedDeckId, selectedDeckMissing])

  React.useEffect(() => {
    if (hasNoInitialDecks && activeTab === "cards" && librarySection === "scheduler" && schedulerDirty) {
      discardSchedulerChanges()
    }
  }, [activeTab, discardSchedulerChanges, hasNoInitialDecks, librarySection, schedulerDirty])

  const handleReviewCard = React.useCallback(
    (card: Flashcard) => {
      applyReviewDeckChange(card.deck_id ?? undefined)
      setReviewOverrideCard(card)
      setActiveTab("review")
    },
    [applyReviewDeckChange]
  )

  const handleStudyDeck = React.useCallback(
    (deckId: number) => {
      applyReviewDeckChange(deckId)
      setActiveTab("review")
    },
    [applyReviewDeckChange]
  )

  const routeToCreateEntryPoint = React.useCallback(() => {
    const createDeckId = reviewDeckId ?? null
    setCreateDeckHandoff({
      deckId: createDeckId,
      showWorkspaceDecks: includeWorkspaceItems
    })
    setLibrarySection("cards")
    setActiveTab("cards")
    setOpenCreateSignal((prev) => prev + 1)
  }, [includeWorkspaceItems, reviewDeckId])

  const navigateToManageDeck = React.useCallback(
    (deckId: number) => {
      applyReviewDeckChange(deckId)
      setManageDeckHandoff({
        deckId,
        key: nextDeckHandoffKey("manage", deckId),
        showWorkspaceDecks: includeWorkspaceItems
      })
      setLibrarySection("cards")
      setActiveTab("cards")
    },
    [applyReviewDeckChange, includeWorkspaceItems, nextDeckHandoffKey]
  )

  const navigateToSchedulerDeck = React.useCallback(
    (deckId: number) => {
      applyReviewDeckChange(deckId)
      setSchedulerDeckHandoff({
        deckId,
        key: nextDeckHandoffKey("scheduler", deckId)
      })
      setLibrarySection("scheduler")
      setActiveTab("cards")
    },
    [applyReviewDeckChange, nextDeckHandoffKey]
  )

  const requestTransferTask = React.useCallback(
    (task: TransferTaskKey) => {
      setTransferTaskHandoff({
        task,
        key: nextTransferTaskHandoffKey(task)
      })
    },
    [nextTransferTaskHandoffKey]
  )

  const navigateToImportTask = React.useCallback(() => {
    clearDeckHandoffs()
    setSourceReviewGenerateIntent(null)
    requestTransferTask("import")
    setActiveTab("importExport")
  }, [clearDeckHandoffs, requestTransferTask])

  const navigateToCreateTool = React.useCallback(
    (tool: CreateSubToolKey) => {
      clearDeckHandoffs()
      setSourceReviewGenerateIntent(null)
      setCreateToolHandoff({
        tool,
        key: nextCreateToolHandoffKey(tool)
      })
      setCreateSection("studio")
      setActiveTab("create")
      const params = new URLSearchParams(location.search)
      params.set("tab", "create")
      params.set("tool", tool)
      navigate(
        {
          pathname: location.pathname,
          search: `?${params.toString()}`,
          hash: location.hash
        },
        { replace: true }
      )
    },
    [clearDeckHandoffs, location, navigate, nextCreateToolHandoffKey]
  )

  const navigateToGenerateTask = React.useCallback(() => {
    navigateToCreateTool("generate")
  }, [navigateToCreateTool])

  const navigateToExportDeck = React.useCallback(
    (deckId: number) => {
      applyReviewDeckChange(deckId)
      setSourceReviewGenerateIntent(null)
      setExportDeckHandoff({
        deckId,
        key: nextDeckHandoffKey("export", deckId)
      })
      requestTransferTask("export")
      setActiveTab("importExport")
    },
    [applyReviewDeckChange, nextDeckHandoffKey, requestTransferTask]
  )

  const handleDeleteDeck = React.useCallback(
    (deck: Deck) => {
      Modal.confirm({
        title: t("option:flashcards.deleteDeckConfirmTitle", {
          defaultValue: "Delete deck?"
        }),
        content: t("option:flashcards.deleteDeckConfirmBody", {
          defaultValue:
            'Soft-delete deck "{{name}}"? Cards inside this deck will remain recoverable in Trash/Library.',
          name: deck.name
        }),
        okText: t("common:delete", { defaultValue: "Delete" }),
        okButtonProps: { danger: true },
        onOk: async () => {
          try {
            await deleteDeckMutation.mutateAsync({
              deckId: deck.id,
              expectedVersion: deck.version
            })
            if (reviewDeckId === deck.id) {
              applyReviewDeckChange(undefined)
            }
            void refreshDeckCatalog()
            message.success(
              t("option:flashcards.deckDeleted", {
                defaultValue: "Deck deleted."
              })
            )
          } catch {
            message.error(
              t("option:flashcards.deckDeleteFailed", {
                defaultValue: "Failed to delete deck."
              })
            )
          }
        }
      })
    },
    [applyReviewDeckChange, deleteDeckMutation, message, refreshDeckCatalog, reviewDeckId, t]
  )

  const handleSourceReviewGenerate = React.useCallback(
    (intent: SourceReviewFlashcardsIntent) => {
      clearDeckHandoffs()
      sourceReviewAuthorityRevision.current = generateHandoff.authorityRevision
      setSourceReviewGenerateIntent(intent)
      setCreateSection("studio")
      setActiveTab("create")
    },
    [clearDeckHandoffs, generateHandoff.authorityRevision]
  )
  const handleSourceReviewQuiz = React.useCallback(
    (payload: SourceReviewHandoffPayload) => {
      navigate(buildSourceReviewQuizRoute(payload))
    },
    [navigate]
  )

  const quizCtaRoute = React.useMemo(() => {
    const startQuizId = currentStudyIntent?.quizId
    return buildQuizAssessmentRouteFromFlashcards({
      startQuizId,
      highlightQuizId: startQuizId,
      deckId: reviewDeckId ?? undefined,
      deckName: selectedReviewDeck?.name,
      sourceAttemptId: currentStudyIntent?.attemptId,
      forceShowWorkspaceItems: includeWorkspaceItems
    })
  }, [
    currentStudyIntent?.attemptId,
    currentStudyIntent?.quizId,
    includeWorkspaceItems,
    reviewDeckId,
    selectedReviewDeck?.name
  ])
  const canOpenQuizCta = currentStudyIntent?.quizId !== undefined || reviewDeckId != null
  const effectiveActiveTab = activeTab
  const effectiveSchedulerDeckId = schedulerDeckHandoff?.deckId ?? schedulerHandoffDeckId
  const effectiveSchedulerHandoffKey =
    schedulerDeckHandoff?.key ?? schedulerHandoffKey

  const confirmDiscardIfDirty = React.useCallback(
    (onProceed: () => void) => {
      const isLeavingScheduler =
        activeTab === "cards" && librarySection === "scheduler" && schedulerDirty
      const isLeavingTemplates =
        activeTab === "create" && createSection === "templates" && templatesDirty

      if (!isLeavingScheduler && !isLeavingTemplates) {
        onProceed()
        return
      }

      Modal.confirm({
        title: isLeavingScheduler
          ? t("option:flashcards.schedulerDiscardChangesPrompt", {
              defaultValue: "Discard unsaved scheduler changes?"
            })
          : t("option:flashcards.templatesDiscardChangesPrompt", {
              defaultValue: "Discard unsaved template changes?"
            }),
        okText: t("common:discard", { defaultValue: "Discard" }),
        okButtonProps: { danger: true },
        onOk: () => {
          if (isLeavingScheduler) discardSchedulerChanges()
          if (isLeavingTemplates) setTemplatesDirty(false)
          onProceed()
        }
      })
    },
    [activeTab, createSection, discardSchedulerChanges, librarySection, schedulerDirty, t, templatesDirty]
  )

  const handleTabChange = React.useCallback(
    (nextTabRaw: string) => {
      const nextTab = nextTabRaw as PrimaryFlashcardsTab
      if (nextTab === activeTab) return
      confirmDiscardIfDirty(() => {
        if (nextTab === "importExport") {
          setTransferTaskHandoff(null)
        }
        if (nextTab !== "create") {
          setCreateToolHandoff(null)
          clearSourceReviewGenerateIntent()
        }
        setActiveTab(nextTab)
        const params = new URLSearchParams(location.search)
        params.set("tab", nextTab)
        if (nextTab !== "create") {
          params.delete("tool")
        }
        navigate(
          {
            pathname: location.pathname,
            search: `?${params.toString()}`,
            hash: location.hash
          },
          { replace: true }
        )
      })
    },
    [activeTab, clearSourceReviewGenerateIntent, confirmDiscardIfDirty, location, navigate]
  )

  const handleLibrarySectionChange = React.useCallback(
    (nextSection: LibrarySectionKey) => {
      if (nextSection === librarySection) return
      confirmDiscardIfDirty(() => {
        setLibrarySection(nextSection)
        const params = new URLSearchParams(location.search)
        params.set("tab", nextSection === "cards" ? "cards" : nextSection)
        params.delete("tool")
        navigate(
          {
            pathname: location.pathname,
            search: `?${params.toString()}`,
            hash: location.hash
          },
          { replace: true }
        )
      })
    },
    [confirmDiscardIfDirty, librarySection, location, navigate]
  )

  const handleCreateSectionChange = React.useCallback(
    (nextSection: CreateSectionKey) => {
      if (nextSection === createSection) return
      confirmDiscardIfDirty(() => {
        setCreateSection(nextSection)
        const params = new URLSearchParams(location.search)
        params.set("tab", nextSection === "templates" ? "templates" : "create")
        if (nextSection === "templates") {
          setCreateToolHandoff(null)
          params.delete("tool")
        }
        navigate(
          {
            pathname: location.pathname,
            search: `?${params.toString()}`,
            hash: location.hash
          },
          { replace: true }
        )
      })
    },
    [confirmDiscardIfDirty, createSection, location, navigate]
  )

  const createMenuItems = React.useMemo(
    () => [
      {
        key: "manual-card",
        label: t("option:flashcards.createMenuNewCard", { defaultValue: "New flashcard" }),
        onClick: () => confirmDiscardIfDirty(routeToCreateEntryPoint)
      },
      {
        key: "ai-generate",
        label: t("option:flashcards.createMenuAiGenerate", { defaultValue: "Generate with AI" }),
        onClick: () => confirmDiscardIfDirty(() => navigateToCreateTool("generate"))
      },
      {
        key: "study-pack",
        label: t("option:flashcards.createMenuStudyPack", { defaultValue: "New Study Pack" }),
        onClick: () => confirmDiscardIfDirty(() => navigateToCreateTool("studyPack"))
      },
      {
        key: "image-occlusion",
        label: t("option:flashcards.createMenuImageOcclusion", {
          defaultValue: "Image Occlusion"
        }),
        onClick: () => confirmDiscardIfDirty(() => navigateToCreateTool("occlusion"))
      },
      {
        key: "templates",
        label: t("option:flashcards.tabTemplates", { defaultValue: "Templates" }),
        onClick: () =>
          confirmDiscardIfDirty(() => {
            setCreateToolHandoff(null)
            setCreateSection("templates")
            setActiveTab("create")
            const params = new URLSearchParams(location.search)
            params.set("tab", "templates")
            params.delete("tool")
            navigate(
              {
                pathname: location.pathname,
                search: `?${params.toString()}`,
                hash: location.hash
              },
              { replace: true }
            )
          })
      }
    ],
    [confirmDiscardIfDirty, location, navigate, navigateToCreateTool, routeToCreateEntryPoint, t]
  )

  const schedulerEmptyPreview = (
    <Card size="small" data-testid="flashcards-scheduler-empty-preview">
      <Empty
        image={Empty.PRESENTED_IMAGE_SIMPLE}
        description={
          <Space orientation="vertical" size={8} align="center">
            <Text strong>
              {t("option:flashcards.schedulerEmptyTitle", {
                defaultValue: "Create a deck before tuning scheduler rules."
              })}
            </Text>
            <Text type="secondary" className="max-w-xl text-center">
              {t("option:flashcards.schedulerEmptyDescription", {
                defaultValue:
                  "Scheduler policies control review timing per deck. Start with a new deck, or import and generate cards first."
              })}
            </Text>
          </Space>
        }
      >
        <Space wrap>
          <Button type="primary" onClick={routeToCreateEntryPoint}>
            {t("option:flashcards.schedulerEmptyCreateDeck", {
              defaultValue: "Create a deck"
            })}
          </Button>
          <Button onClick={navigateToImportTask}>
            {t("option:flashcards.schedulerEmptyImportGenerate", {
              defaultValue: "Import or generate cards"
            })}
          </Button>
        </Space>
      </Empty>
    </Card>
  )

  const hideTabsChrome = effectiveActiveTab === "review" && focusModeActive

  return (
    <div className="mx-auto max-w-6xl p-4">
      {generateHandoff.error && <Alert variant="warning" title={generateHandoff.error} />}
      {studyPackHandoff.error && <Alert variant="warning" title={studyPackHandoff.error} />}
      <Tabs
        data-testid="flashcards-tabs"
        className={`flashcards-responsive-tabs [&_.ant-tabs-nav-list]:min-w-max [&_.ant-tabs-nav-wrap]:min-w-0 ${
          hideTabsChrome ? "[&>.ant-tabs-nav]:!hidden" : ""
        }`}
        activeKey={effectiveActiveTab}
        onChange={handleTabChange}
        renderTabBar={
          hideTabsChrome
            ? () => <></>
            : (tabBarProps, DefaultTabBar) => (
                <div className="mb-4 flex flex-col gap-2 border-b border-border pb-2 md:flex-row md:items-center md:justify-between md:gap-4 md:pb-0">
                  <div className="min-w-0 flex-1 [&_.ant-tabs-nav]:!mb-0 [&_.ant-tabs-nav::before]:!border-b-0">
                    <DefaultTabBar {...tabBarProps} />
                  </div>
                  <div
                    className="flex min-w-0 max-w-full flex-wrap items-center justify-start gap-1.5 md:shrink-0 md:flex-nowrap md:justify-end"
                    data-testid="flashcards-tab-actions"
                  >
                    <Segmented
                      size="small"
                      aria-label={t("option:flashcards.deckScopeAriaLabel", {
                        defaultValue: "Deck scope filter"
                      })}
                      value={scopeMode}
                      onChange={(val) => setScopeMode(val as DeckScopeMode)}
                      data-testid="flashcards-scope-toggle"
                      options={[
                        {
                          value: "all",
                          label: t("option:flashcards.scopeAll", { defaultValue: "All decks" })
                        },
                        {
                          value: "personal",
                          label: t("option:flashcards.scopePersonal", {
                            defaultValue: "Personal"
                          })
                        }
                      ]}
                    />
                    <Dropdown menu={{ items: createMenuItems }} trigger={["click"]}>
                      <Button
                        type="primary"
                        size="small"
                        icon={<Plus className="size-3.5" />}
                        data-testid="flashcards-unified-create-menu"
                      >
                        <span className="inline-flex items-center gap-1">
                          {t("option:flashcards.createAction", { defaultValue: "Create" })}
                          <ChevronDown className="size-3.5" aria-hidden="true" />
                        </span>
                      </Button>
                    </Dropdown>
                    {(effectiveActiveTab === "review" || canOpenQuizCta) && (
                      <Tooltip
                        title={
                          canOpenQuizCta
                            ? undefined
                            : t("option:flashcards.quizCtaNeedsContext", {
                                defaultValue: "Select a review deck before testing with Quiz."
                              })
                        }
                      >
                        <span>
                          <Button
                            size="small"
                            data-testid="flashcards-to-quiz-cta"
                            disabled={!canOpenQuizCta}
                            onClick={() => {
                              if (!canOpenQuizCta) return
                              navigate(quizCtaRoute)
                            }}
                          >
                            {t("option:flashcards.testWithQuiz", {
                              defaultValue: "Test with Quiz"
                            })}
                          </Button>
                        </span>
                      </Tooltip>
                    )}
                    <Tooltip
                      title={t("option:flashcards.keyboardShortcutsHelp", {
                        defaultValue: "Press ? to show shortcuts"
                      })}
                    >
                      <Button
                        type="text"
                        size="small"
                        icon={<HelpCircle className="size-4" />}
                        onClick={() => setShortcutsModalOpen(true)}
                        aria-label={t("option:flashcards.keyboardShortcutsTitle", {
                          defaultValue: "Keyboard Shortcuts"
                        })}
                      />
                    </Tooltip>
                  </div>
                </div>
              )
        }
        items={[
          {
            key: "review",
            label: t("option:flashcards.tabStudy", { defaultValue: "Study" }),
            children: (
              <ReviewTab
                onNavigateToCreate={routeToCreateEntryPoint}
                onNavigateToImport={navigateToImportTask}
                onNavigateToGenerate={navigateToGenerateTask}
                reviewDeckId={reviewDeckId}
                onReviewDeckChange={applyReviewDeckChange}
                reviewOverrideCard={reviewOverrideCard}
                onClearOverride={() => setReviewOverrideCard(null)}
                isActive={effectiveActiveTab === "review"}
                forceShowWorkspaceItems={includeWorkspaceItems}
                onNavigateToManageDeck={navigateToManageDeck}
                onNavigateToSchedulerDeck={navigateToSchedulerDeck}
                onNavigateToExportDeck={navigateToExportDeck}
                onDeleteDeck={handleDeleteDeck}
                onShareDeck={isMultiUser ? setShareModalDeck : undefined}
                onNavigateToReviewPlans={() => {
                  setLibrarySection("reviewPlans")
                  setActiveTab("cards")
                }}
                onSourceReviewGenerate={handleSourceReviewGenerate}
                onSourceReviewQuiz={handleSourceReviewQuiz}
                onFocusModeChange={setFocusModeActive}
              />
            )
          },
          {
            key: "cards",
            label: t("option:flashcards.tabLibrary", { defaultValue: "Library" }),
            children: (
              <div className="space-y-4">
                <div className="max-w-full overflow-x-auto pb-1">
                  <Segmented
                    aria-label={t("option:flashcards.librarySectionAria", {
                      defaultValue: "Library section"
                    })}
                    value={librarySection}
                    onChange={(val) => handleLibrarySectionChange(val as LibrarySectionKey)}
                    data-testid="flashcards-library-section-toggle"
                    options={[
                      {
                        value: "cards",
                        label: t("option:flashcards.libraryDecksAndCards", {
                          defaultValue: "Decks & Cards"
                        })
                      },
                      {
                        value: "studyPacks",
                        label: t("option:flashcards.libraryStudyPacks", {
                          defaultValue: "Study Packs"
                        })
                      },
                      {
                        value: "reviewPlans",
                        label: t("option:flashcards.libraryReviewPlans", {
                          defaultValue: "Review Plans"
                        })
                      },
                      {
                        value: "scheduler",
                        label: t("option:flashcards.tabScheduler", {
                          defaultValue: "Scheduler"
                        })
                      }
                    ]}
                  />
                </div>
                {librarySection === "cards" && (
                  <ManageTab
                    scope={generateHandoff.scope}
                    onNavigateToImport={navigateToImportTask}
                    onNavigateToGenerate={navigateToGenerateTask}
                    onReviewCard={handleReviewCard}
                    openCreateSignal={openCreateSignal}
                    isActive={effectiveActiveTab === "cards" && librarySection === "cards"}
                    initialDeckId={
                      manageDeckHandoff?.deckId ??
                      (currentTab === "cards" ? (reviewDeckId ?? undefined) : undefined)
                    }
                    initialDeckHandoffKey={manageDeckHandoff?.key ?? null}
                    initialShowWorkspaceDecks={
                      manageDeckHandoff?.showWorkspaceDecks ?? includeWorkspaceItems
                    }
                    createInitialDeckId={createDeckHandoff?.deckId ?? null}
                    createInitialShowWorkspaceDecks={
                      createDeckHandoff?.showWorkspaceDecks ?? includeWorkspaceItems
                    }
                    onCreateHandoffConsumed={clearCreateDeckHandoff}
                  />
                )}
                {librarySection === "studyPacks" && (
                  <StudyPacksLibraryPanel
                    includeWorkspaceItems={includeWorkspaceItems}
                    onStudyDeck={handleStudyDeck}
                    onCreateStudyPack={() => navigateToCreateTool("studyPack")}
                  />
                )}
                {librarySection === "reviewPlans" && <SourceReviewPlansPanel />}
                {librarySection === "scheduler" && (
                  hasNoInitialDecks ? (
                    schedulerEmptyPreview
                  ) : (
                    <SchedulerTab
                      isActive={effectiveActiveTab === "cards" && librarySection === "scheduler"}
                      initialDeckId={effectiveSchedulerDeckId}
                      initialDeckHandoffKey={effectiveSchedulerHandoffKey}
                      deckVisibilityOptions={deckVisibilityOptions}
                      onDirtyChange={setSchedulerDirty}
                      discardSignal={schedulerDiscardSignal}
                    />
                  )
                )}
              </div>
            )
          },
          {
            key: "create",
            label: t("option:flashcards.tabCreate", { defaultValue: "Create" }),
            children: (
              <div className="space-y-4">
                <div className="max-w-full overflow-x-auto pb-1">
                  <Segmented
                    aria-label={t("option:flashcards.createSectionAria", {
                      defaultValue: "Create section"
                    })}
                    value={createSection}
                    onChange={(val) => handleCreateSectionChange(val as CreateSectionKey)}
                    data-testid="flashcards-create-section-toggle"
                    options={[
                      {
                        value: "studio",
                        label: t("option:flashcards.createStudioLabel", {
                          defaultValue: "AI, Study Packs & Occlusion"
                        })
                      },
                      {
                        value: "templates",
                        label: t("option:flashcards.tabTemplates", {
                          defaultValue: "Templates"
                        })
                      }
                    ]}
                  />
                </div>
                {createSection === "studio" ? (
                  <ImportExportTab
                    key={`create:${generateHandoff.generationKey}:${studyPackHandoff.generationKey}`}
                    mode="create"
                    generateIntent={currentGenerateIntent}
                    generationScope={generateHandoff.scope}
                    sourceReviewIntent={
                      sourceReviewAuthorityRevision.current === generateHandoff.authorityRevision
                        ? sourceReviewGenerateIntent
                        : null
                    }
                    studyPackIntent={currentStudyPackIntent}
                    initialCreateTool={createToolHandoff?.tool ?? parsedRoute.createTool ?? null}
                    initialCreateToolHandoffKey={
                      createToolHandoff?.key ??
                      (parsedRoute.createTool
                        ? `route:${location.search}:${parsedRoute.createTool}`
                        : null)
                    }
                    includeWorkspaceItems={includeWorkspaceItems}
                    onSourceReviewIntentExit={clearSourceReviewGenerateIntent}
                  />
                ) : (
                  <TemplatesTab onDirtyChange={setTemplatesDirty} />
                )}
              </div>
            )
          },
          {
            key: "importExport",
            label: t("option:flashcards.tabTransfer", { defaultValue: "Transfer" }),
            children: (
              <ImportExportTab
                key={`transfer:${transferTaskHandoff?.key ?? "default"}`}
                mode="transfer"
                generationScope={generateHandoff.scope}
                initialTask={transferTaskHandoff?.task ?? "import"}
                initialTaskHandoffKey={transferTaskHandoff?.key ?? null}
                initialExportDeckId={exportDeckHandoff?.deckId ?? null}
                initialExportDeckHandoffKey={exportDeckHandoff?.key ?? null}
                includeWorkspaceItems={includeWorkspaceItems}
              />
            )
          }
        ]}
      />

      <DeckShareModal
        deck={shareModalDeck}
        open={shareModalDeck != null}
        onClose={() => setShareModalDeck(null)}
      />

      <KeyboardShortcutsModal
        open={shortcutsModalOpen}
        onClose={() => setShortcutsModalOpen(false)}
        activeSchedulerType={selectedReviewDeck?.scheduler_type ?? null}
        activeTab={
          effectiveActiveTab === "importExport"
            ? "import"
            : effectiveActiveTab === "create"
              ? createSection === "templates"
                ? "templates"
                : "create"
              : effectiveActiveTab === "cards" && librarySection === "scheduler"
                ? "scheduler"
                : (effectiveActiveTab as "review" | "cards")
        }
      />
    </div>
  )
}

export default FlashcardsManager
