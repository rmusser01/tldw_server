import React, { useEffect, useMemo, useRef, useState } from "react"
import { Modal, message } from "antd"
import { Download, FolderKanban, PanelLeftOpen, PanelLeftClose } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { useHomeMilestoneScope } from "@/hooks/useHomeMilestoneScope"
import {
  buildKnowledgeQaWorkspacePrefill,
  queueResearchWorkspacePrefill,
} from "@/utils/research-workspace-prefill"
import { cn } from "@/libs/utils"
import { useKnowledgeQA } from "../KnowledgeQAProvider"
import { DEFAULT_RAG_SETTINGS, type RagSettings } from "@/services/rag/unified-rag"
import { isKnowledgeQaHistoryItem, sortHistoryNewestFirst } from "../historyUtils"
import { containDialogTab } from "../dialogKeyboard"
import { KnowledgeContextBar } from "../context/KnowledgeContextBar"
import { CompactToolbar } from "../context/CompactToolbar"
import { KnowledgeComposer } from "../composer/KnowledgeComposer"
import { KnowledgeReadyState } from "../empty/KnowledgeReadyState"
import { classifyKnowledgeReadyRecoveryState } from "../empty/recoveryState"
import type { KnowledgeReadyRecoveryState } from "../empty/recoveryState"
import { AnswerWorkspace } from "../panels/AnswerWorkspace"
import { useLayoutMode } from "../hooks/useLayoutMode"
import { useMobile } from "@/hooks/useMediaQuery"
import type { KnowledgeStatus } from "@/types/connection"
import { requestQuickIngestOpen } from "@/utils/quick-ingest-open"
import {
  ALL_RAG_SOURCES,
  getRagSourceLabel,
  isRagSource,
} from "@/services/rag/sourceMetadata"

const LazyHistoryPane = React.lazy(() =>
  import("../history/HistoryPane").then((module) => ({ default: module.HistoryPane })),
)
const LazyInlineRecentSessions = React.lazy(() =>
  import("../empty/InlineRecentSessions").then((module) => ({
    default: module.InlineRecentSessions,
  })),
)
const LazyNoResultsRecovery = React.lazy(() =>
  import("../panels/NoResultsRecovery").then((module) => ({
    default: module.NoResultsRecovery,
  })),
)
const LazyEvidenceRail = React.lazy(() =>
  import("../evidence/EvidenceRail").then((module) => ({ default: module.EvidenceRail })),
)

type KnowledgeQALayoutProps = {
  onExportClick: () => void
  knowledgeStatus?: KnowledgeStatus
  webFallbackAvailable?: boolean
}

const READY_STATE_SUGGESTIONS = [
  "Explain the methodology used in this study",
  "Summarize the key findings in my latest sources",
  "What claims have direct citations?",
  "Compare conclusions across my documents",
]

const READY_STATE_ONBOARDING_SUGGESTIONS = [
  "How do I add my first source?",
  "What file types can I search here?",
  "Try a web-first search about this topic",
  "Show me an example of a cited answer",
]

function normalizeSourceSet(values: Array<string | null | undefined>): string {
  return Array.from(
    new Set(values.filter((value): value is typeof ALL_RAG_SOURCES[number] => isRagSource(value)))
  )
    .sort(
      (left, right) =>
        ALL_RAG_SOURCES.indexOf(left) -
        ALL_RAG_SOURCES.indexOf(right)
    )
    .join("|")
}

function normalizeNumberSet(values: Array<number | null | undefined>): string {
  return dedupeNumberValues(values).join("|")
}

function normalizeStringSet(values: Array<string | null | undefined>): string {
  return dedupeStringValues(values).join("|")
}

function dedupeNumberValues(values: Array<number | null | undefined>): number[] {
  return Array.from(
    new Set(
      values
        .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
        .map((value) => Math.round(value))
    )
  ).sort((left, right) => left - right)
}

function dedupeStringValues(values: Array<string | null | undefined>): string[] {
  return Array.from(
    new Set(
      values
        .filter((value): value is string => typeof value === "string" && value.trim().length > 0)
        .map((value) => value.trim())
    )
  ).sort((left, right) => left.localeCompare(right))
}

function hasConversationId(item: { conversationId?: string }): boolean {
  return (
    typeof item.conversationId === "string" &&
    item.conversationId.trim().length > 0
  )
}

function hasQueryText(item: { query?: string }): boolean {
  return typeof item.query === "string" && item.query.trim().length > 0
}

function getLatestUserTurnKey(
  messages: Array<{ id?: string; role?: string; content?: string }>
): string | null {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]
    if (message?.role !== "user") continue
    if (typeof message.id === "string" && message.id.trim().length > 0) {
      return `id:${message.id.trim()}`
    }
    if (typeof message.content === "string" && message.content.trim().length > 0) {
      return `content:${message.content.trim()}`
    }
    return `index:${index}`
  }
  return null
}

function getReadySearchBlockedMessage(
  recoveryState: KnowledgeReadyRecoveryState
): string | null {
  if (recoveryState.kind === "backend_unavailable") {
    return "Reconnect the Knowledge QA backend before asking Knowledge QA."
  }
  if (recoveryState.kind === "no_indexed_sources") {
    return "Add or index library sources before asking Knowledge QA."
  }
  return null
}

export function KnowledgeQALayout({
  onExportClick,
  knowledgeStatus = "ready",
  webFallbackAvailable = true,
}: KnowledgeQALayoutProps) {
  const knowledgeQa = useKnowledgeQA()
  const results = knowledgeQa.results ?? []
  const answer = knowledgeQa.answer ?? null
  const citations = knowledgeQa.citations ?? []
  const hasSearched = knowledgeQa.hasSearched ?? false
  const isSearching = knowledgeQa.isSearching ?? false
  const error = knowledgeQa.error ?? null
  const queryStage = knowledgeQa.queryStage ?? "idle"
  const preset = knowledgeQa.preset ?? "balanced"
  const setPreset = knowledgeQa.setPreset ?? (() => undefined)
  const settings: RagSettings = knowledgeQa.settings ?? {
    ...DEFAULT_RAG_SETTINGS,
    sources: [],
    enable_web_fallback: true,
    top_k: 10,
    include_media_ids: [],
    include_note_ids: [],
  }
  const updateSetting =
    knowledgeQa.updateSetting ??
    (() => undefined as unknown as void)
  const setSettingsPanelOpen = knowledgeQa.setSettingsPanelOpen ?? (() => undefined)
  const setQuery = knowledgeQa.setQuery ?? (() => undefined)
  const restoreFromHistory =
    knowledgeQa.restoreFromHistory ?? (async () => undefined)
  const searchHistory = knowledgeQa.searchHistory ?? []
  const messages = knowledgeQa.messages ?? []
  const evidenceRailOpen = knowledgeQa.evidenceRailOpen ?? false
  const canControlEvidence = typeof knowledgeQa.setEvidenceRailOpen === "function"
  const setEvidenceRailOpen = knowledgeQa.setEvidenceRailOpen ?? (() => undefined)
  const evidenceRailTab = knowledgeQa.evidenceRailTab ?? "sources"
  const setEvidenceRailTab = knowledgeQa.setEvidenceRailTab ?? (() => undefined)
  const lastSearchScope = knowledgeQa.lastSearchScope ?? null
  const searchDetails = knowledgeQa.searchDetails ?? null
  const answerTrustReasonCodes = knowledgeQa.answerTrustReasonCodes ?? []
  const pinnedSourceFilters = knowledgeQa.pinnedSourceFilters ?? {
    mediaIds: [],
    noteIds: [],
  }
  const focusSource = knowledgeQa.focusSource ?? (() => undefined)
  const settingsPanelOpen = knowledgeQa.settingsPanelOpen ?? false
  const sourceHealth = knowledgeQa.sourceHealth
  const refreshSourceHealth =
    knowledgeQa.refreshSourceHealth ?? (async () => undefined)

  const isMobile = useMobile()
  const navigate = useNavigate()
  const ownerScope = useHomeMilestoneScope()
  const [savingWorkspace, setSavingWorkspace] = useState(false)
  const { mode, setLayoutMode, isSimple, isResearch, showPromotionToast, dismissPromotion, acceptPromotion } =
    useLayoutMode({ messageCount: messages.length })

  const handleSaveAsResearchWorkspace = async () => {
    if (savingWorkspace || !ownerScope || !knowledgeQa.isAuthorityCurrent()) return
    setSavingWorkspace(true)
    try {
      const payload = buildKnowledgeQaWorkspacePrefill({
        threadId: knowledgeQa.currentThreadId ?? null,
        query: (knowledgeQa.resultQuery ?? knowledgeQa.query ?? "").trim() || "Library Q&A",
        answer,
        citations: citations.map((citation) => citation.index),
        results,
        answerTrustState: knowledgeQa.answerTrustState ?? null,
        answerEvidenceOrigin: knowledgeQa.answerEvidenceOrigin ?? null,
        answerTrustReasonCodes,
        scope: lastSearchScope
          ? {
              sources: lastSearchScope.sources,
              include_media_ids: lastSearchScope.includeMediaIds,
              include_note_ids: lastSearchScope.includeNoteIds,
              collection_id: lastSearchScope.collectionId,
              keyword_filter: lastSearchScope.keywordFilter,
              enable_web_fallback: lastSearchScope.webFallback,
            }
          : {
              sources: settings.sources,
              include_media_ids: settings.include_media_ids,
              include_note_ids: settings.include_note_ids,
              collection_id: settings.collection_id,
              keyword_filter: settings.keyword_filter,
              enable_web_fallback: settings.enable_web_fallback,
            },
      })
      await queueResearchWorkspacePrefill(payload, ownerScope)
      if (!knowledgeQa.isAuthorityCurrent()) return
      navigate("/research-workspace")
    } catch (err) {
      if (!knowledgeQa.isAuthorityCurrent()) return
      message.error(
        err instanceof Error
          ? err.message
          : "Unable to save as Research Workspace right now."
      )
    } finally {
      setSavingWorkspace(false)
    }
  }

  // Mobile always forces simple mode layout (no sidebars)
  const effectiveSimple = isMobile || isSimple
  const [compactScopePanelOpen, setCompactScopePanelOpen] = useState(false)
  const scopeDialogRef = useRef<HTMLDivElement>(null)

  // Track whether user manually closed the evidence rail for this search
  const userClosedRailRef = useRef(false)
  const latestUserTurnKeyRef = useRef<string | null>(null)

  const hasResults = results.length > 0 || Boolean(answer)
  const showNoResultsState =
    hasSearched && queryStage !== "cancelled" && !isSearching && !error && results.length === 0 && !answer
  const hasVisibleResultsArea =
    hasResults || showNoResultsState || Boolean(error) || isSearching || queryStage === "cancelled"
  const recentHistoryItem = useMemo(() => {
    const sortedHistory = sortHistoryNewestFirst(searchHistory)
    const recentKnowledgeThreadItem = sortedHistory.find(
      (item) => isKnowledgeQaHistoryItem(item) && hasConversationId(item)
    )
    const recentKnowledgeQueryItem = sortedHistory.find(
      (item) => isKnowledgeQaHistoryItem(item) && hasQueryText(item)
    )
    return (
      recentKnowledgeThreadItem ||
      recentKnowledgeQueryItem ||
      sortedHistory.find(hasConversationId) ||
      sortedHistory.find(hasQueryText) ||
      null
    )
  }, [searchHistory])

  const recentSessions = useMemo(() => {
    return sortHistoryNewestFirst(searchHistory)
      .filter((item) => isKnowledgeQaHistoryItem(item) && hasQueryText(item))
      .slice(0, 5)
  }, [searchHistory])

  const isEvidenceRailOpen = canControlEvidence
    ? evidenceRailOpen
    : hasVisibleResultsArea
  const readyRecoveryState = useMemo(
    () =>
      classifyKnowledgeReadyRecoveryState({
        knowledgeStatus,
        sourceHealth,
        selectedSourceCount: settings.sources.length,
        webFallbackAvailable,
        webFallbackEnabled: settings.enable_web_fallback,
      }),
    [
      knowledgeStatus,
      sourceHealth,
      settings.enable_web_fallback,
      settings.sources.length,
      webFallbackAvailable,
    ]
  )
  const readyStateSuggestions =
    readyRecoveryState.canSearchPersonalLibrary
      ? READY_STATE_SUGGESTIONS
      : READY_STATE_ONBOARDING_SUGGESTIONS
  const readySearchBlockedMessage =
    getReadySearchBlockedMessage(readyRecoveryState)
  const isDesktopReadyState = effectiveSimple && !isMobile && !hasVisibleResultsArea
  const hasNearestMatches =
    Array.isArray(searchDetails?.alsoConsidered) &&
    searchDetails.alsoConsidered.length > 0

  const scopeChangeDetails = useMemo<string[]>(() => {
    if (!lastSearchScope) return []
    const changes: string[] = []
    const currentMediaScope = dedupeNumberValues([
      ...(Array.isArray(settings.include_media_ids) ? settings.include_media_ids : []),
      ...pinnedSourceFilters.mediaIds,
    ])
    const currentNoteScope = dedupeStringValues([
      ...(Array.isArray(settings.include_note_ids) ? settings.include_note_ids : []),
      ...pinnedSourceFilters.noteIds,
    ])
    if (lastSearchScope.preset !== preset) {
      const presetLabels: Record<string, string> = {
        fast: "Fast",
        balanced: "Balanced",
        thorough: "Deep",
        custom: "Custom",
      }
      changes.push(
        `Preset: changed from '${presetLabels[lastSearchScope.preset] ?? lastSearchScope.preset}' to '${presetLabels[preset] ?? preset}'`
      )
    }
    if (normalizeSourceSet(lastSearchScope.sources) !== normalizeSourceSet(settings.sources)) {
      const formatSources = (sources: Array<string | null | undefined>) => {
        const normalizedSources = Array.from(
          new Set(
            sources.filter((source): source is typeof ALL_RAG_SOURCES[number] => isRagSource(source))
          )
        ).sort(
          (left, right) =>
            ALL_RAG_SOURCES.indexOf(left) - ALL_RAG_SOURCES.indexOf(right)
        )

        if (normalizedSources.length === 0) return "None"
        if (normalizedSources.length >= ALL_RAG_SOURCES.length) return "All sources"
        return normalizedSources.map((source) => getRagSourceLabel(source)).join(", ")
      }
      changes.push(
        `Sources: changed from '${formatSources(lastSearchScope.sources)}' to '${formatSources(settings.sources)}'`
      )
    }
    if (lastSearchScope.webFallback !== settings.enable_web_fallback) {
      changes.push(
        `Web fallback: turned ${settings.enable_web_fallback ? "on" : "off"}`
      )
    }
    if (
      normalizeNumberSet(lastSearchScope.includeMediaIds ?? []) !==
      normalizeNumberSet(currentMediaScope)
    ) {
      const prevCount = dedupeNumberValues(lastSearchScope.includeMediaIds ?? []).length
      const currCount = currentMediaScope.length
      changes.push(
        `Document filters: changed from ${prevCount === 0 ? "all" : `${prevCount} selected`} to ${currCount === 0 ? "all" : `${currCount} selected`}`
      )
    }
    if (
      normalizeStringSet(lastSearchScope.includeNoteIds ?? []) !==
      normalizeStringSet(currentNoteScope)
    ) {
      const prevCount = dedupeStringValues(lastSearchScope.includeNoteIds ?? []).length
      const currCount = currentNoteScope.length
      changes.push(
        `Note filters: changed from ${prevCount === 0 ? "all" : `${prevCount} selected`} to ${currCount === 0 ? "all" : `${currCount} selected`}`
      )
    }
    return changes
  }, [
    lastSearchScope,
    pinnedSourceFilters.mediaIds,
    pinnedSourceFilters.noteIds,
    preset,
    settings.enable_web_fallback,
    settings.include_media_ids,
    settings.include_note_ids,
    settings.sources,
  ])

  const contextChangedSinceLastRun = scopeChangeDetails.length > 0
  const latestUserTurnKey = useMemo(() => getLatestUserTurnKey(messages), [messages])

  useEffect(() => {
    if (latestUserTurnKeyRef.current === latestUserTurnKey) {
      return
    }
    latestUserTurnKeyRef.current = latestUserTurnKey
    if (latestUserTurnKey) {
      userClosedRailRef.current = false
    }
  }, [latestUserTurnKey])

  useEffect(() => {
    const resultsCount = results?.length ?? 0
    const citationsCount = citations?.length ?? 0
    const shouldOpenForEvidence = resultsCount >= 3 || citationsCount > 0
    if (
      hasResults &&
      shouldOpenForEvidence &&
      queryStage !== "searching" &&
      !settingsPanelOpen &&
      !evidenceRailOpen &&
      !userClosedRailRef.current
    ) {
      setEvidenceRailOpen(true)
    }
    if (!hasResults) {
      userClosedRailRef.current = false
      return
    }
  }, [
    evidenceRailOpen,
    hasResults,
    queryStage,
    citations?.length,
    results?.length,
    setEvidenceRailOpen,
    settingsPanelOpen,
  ])

  useEffect(() => {
    if (settingsPanelOpen && evidenceRailOpen) {
      setEvidenceRailOpen(false)
    }
  }, [settingsPanelOpen, evidenceRailOpen, setEvidenceRailOpen])

  useEffect(() => {
    if ((!effectiveSimple || settingsPanelOpen) && compactScopePanelOpen) {
      setCompactScopePanelOpen(false)
    }
  }, [compactScopePanelOpen, effectiveSimple, settingsPanelOpen])

  const focusSearchInput = () => {
    const input = document.getElementById(
      "knowledge-search-input",
    ) as HTMLInputElement | null
    if (!input) return
    input.focus()
    input.setSelectionRange(input.value.length, input.value.length)
  }

  const handleSuggestedPrompt = (prompt: string) => {
    setQuery(prompt)
    // Select all text so the user can type to replace without manually clearing
    requestAnimationFrame(() => {
      const input = document.getElementById(
        "knowledge-search-input",
      ) as HTMLInputElement | null
      if (!input) return
      input.focus()
      input.select()
    })
  }

  const handleSearchMoreResults = () => {
    updateSetting("top_k", Math.min(50, Math.max(settings.top_k + 5, 10)))
    setSettingsPanelOpen(true)
  }

  const handleEnableWeb = () => {
    if (webFallbackAvailable && !settings.enable_web_fallback) {
      updateSetting("enable_web_fallback", true)
    }
  }

  const handleToggleWebFallback = () => {
    if (!webFallbackAvailable) return
    updateSetting("enable_web_fallback", !settings.enable_web_fallback)
  }

  const handleShowNearestMatches = () => {
    setEvidenceRailOpen(true)
    setEvidenceRailTab(results.length > 0 ? "sources" : "details")
    if (results.length > 0) {
      focusSource(0)
    }
  }

  const handleOpenSourceSelector = () => {
    if (effectiveSimple) {
      setCompactScopePanelOpen(true)
      return
    }
    const sourceSelectorButton = document.getElementById(
      "knowledge-source-selector-toggle",
    ) as HTMLButtonElement | null
    if (sourceSelectorButton) {
      sourceSelectorButton.focus()
      sourceSelectorButton.click()
      return
    }
    setSettingsPanelOpen(true)
  }

  const handleAddSources = () => {
    const request = requestQuickIngestOpen(
      { source: "knowledge_qa" },
      { focusTrigger: true },
    )
    if (!request) {
      handleOpenSourceSelector()
    }
  }

  const handleOpenSettingsFromScopePanel = () => {
    setCompactScopePanelOpen(false)
    setSettingsPanelOpen(true)
  }

  return (
    <div className="relative flex h-full min-h-0 w-full min-w-0 flex-1">
      <a
        href="#knowledge-search-input"
        className="sr-only z-50 rounded-md bg-surface px-3 py-2 text-sm text-text focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:ring-2 focus:ring-primary"
      >
        Skip to search
      </a>

      {/* History sidebar - only in Research mode (desktop) */}
      {!effectiveSimple && (
        <aside
          aria-label="Search history"
          className="transition-all duration-300"
        >
          <React.Suspense fallback={null}>
            <LazyHistoryPane />
          </React.Suspense>
        </aside>
      )}

      <main className="flex min-w-0 flex-1">
        <section className="flex min-w-0 flex-1 flex-col">
          <div
            data-testid="knowledge-search-shell"
            className={cn(
              "transition-all duration-300",
              effectiveSimple && !hasVisibleResultsArea
                ? "mx-auto flex flex-1 w-full max-w-5xl items-start justify-center px-4 py-4 md:px-6"
                : effectiveSimple
                  ? "mx-auto w-full max-w-3xl px-4 pt-6 pb-4 md:px-6"
                  : "px-4 pt-6 pb-4 md:px-6",
            )}
          >
            <div
              className={cn(
                "w-full space-y-4",
                isDesktopReadyState && "mx-auto flex max-w-5xl flex-col items-center",
              )}
            >
              {/* Compact toolbar in Simple mode, full context bar in Research mode */}
              {effectiveSimple ? (
                <CompactToolbar
                  sources={settings.sources}
                  includeMediaIds={Array.isArray(settings.include_media_ids) ? settings.include_media_ids : []}
                  includeNoteIds={
                    Array.isArray(settings.include_note_ids) ? settings.include_note_ids : []
                  }
                  preset={preset}
                  webEnabled={settings.enable_web_fallback}
                  webFallbackAvailable={webFallbackAvailable}
                  onToggleWeb={handleToggleWebFallback}
                  onOpenSourceSelector={handleOpenSourceSelector}
                  onAddSources={handleAddSources}
                  onOpenSettings={() => setSettingsPanelOpen(true)}
                  generationProvider={settings.generation_provider ?? null}
                  generationModel={settings.generation_model ?? null}
                  onGenerationProviderChange={(provider) =>
                    updateSetting("generation_provider", provider)
                  }
                  onGenerationModelChange={(model) =>
                    updateSetting("generation_model", model)
                  }
                  contextChangedSinceLastRun={contextChangedSinceLastRun}
                  scopeChangeDetails={scopeChangeDetails}
                  sourceHealth={sourceHealth}
                  onRefreshSourceHealth={refreshSourceHealth}
                  showAddSources={isMobile}
                  className={isDesktopReadyState ? "justify-center" : undefined}
                />
              ) : (
                <KnowledgeContextBar
                  preset={preset}
                  onPresetChange={setPreset}
                  sources={settings.sources}
                  onSourcesChange={(sources) => updateSetting("sources", sources)}
                  includeMediaIds={Array.isArray(settings.include_media_ids) ? settings.include_media_ids : []}
                  onIncludeMediaIdsChange={(ids) => updateSetting("include_media_ids", ids)}
                  includeNoteIds={
                    Array.isArray(settings.include_note_ids) ? settings.include_note_ids : []
                  }
                  onIncludeNoteIdsChange={(ids) => updateSetting("include_note_ids", ids)}
                  webEnabled={settings.enable_web_fallback}
                  webFallbackAvailable={webFallbackAvailable}
                  onToggleWeb={handleToggleWebFallback}
                  generationProvider={settings.generation_provider ?? null}
                  generationModel={settings.generation_model ?? null}
                  onGenerationProviderChange={(provider) =>
                    updateSetting("generation_provider", provider)
                  }
                  onGenerationModelChange={(model) =>
                    updateSetting("generation_model", model)
                  }
                  contextChangedSinceLastRun={contextChangedSinceLastRun}
                  scopeChangeDetails={scopeChangeDetails}
                  sourceHealth={sourceHealth}
                  onRefreshSourceHealth={refreshSourceHealth}
                  onOpenSettings={() => setSettingsPanelOpen(true)}
                />
              )}

              {hasVisibleResultsArea ? (
                <KnowledgeComposer
                  autoFocus={!hasVisibleResultsArea}
                  showWebToggle={false}
                  webFallbackAvailable={webFallbackAvailable}
                  searchBlockedMessage={readySearchBlockedMessage}
                  widthMode={
                    isDesktopReadyState
                      ? "wide"
                      : effectiveSimple
                        ? "compact"
                        : "wide"
                  }
                />
              ) : null}

              {!hasVisibleResultsArea ? (
                <>
                  <KnowledgeReadyState
                    suggestedPrompts={readyStateSuggestions}
                    onPromptClick={handleSuggestedPrompt}
                    onContinueRecent={() => {
                      if (recentHistoryItem) {
                        void restoreFromHistory(recentHistoryItem)
                      }
                    }}
                    onSelectSources={handleOpenSourceSelector}
                    onAddSources={handleAddSources}
                    onEnableWebFallback={handleEnableWeb}
                    hasSources={settings.sources.length > 0}
                    hasRecentSession={Boolean(recentHistoryItem)}
                    webFallbackEnabled={settings.enable_web_fallback}
                    recoveryState={readyRecoveryState}
                    selectedSources={settings.sources}
                    sourceHealth={sourceHealth}
                  >
                    <KnowledgeComposer
                      autoFocus={!hasVisibleResultsArea}
                      showWebToggle={false}
                      webFallbackAvailable={webFallbackAvailable}
                      searchBlockedMessage={readySearchBlockedMessage}
                      widthMode={
                        isDesktopReadyState
                          ? "wide"
                          : effectiveSimple
                            ? "compact"
                            : "wide"
                      }
                    />
                  </KnowledgeReadyState>
                  {/* Inline recent sessions for returning users in Simple mode */}
                  {effectiveSimple && recentSessions.length > 0 && (
                    <React.Suspense fallback={null}>
                      <LazyInlineRecentSessions
                        items={recentSessions}
                        onRestore={(item) => void restoreFromHistory(item)}
                        className={isDesktopReadyState ? "max-w-5xl" : undefined}
                      />
                    </React.Suspense>
                  )}
                </>
              ) : null}
            </div>
          </div>

          {hasVisibleResultsArea ? (
            <div
              data-testid="knowledge-results-shell"
              className={cn(
                "flex-1 overflow-y-auto pb-24 md:pb-6 animate-in fade-in duration-200",
                effectiveSimple
                  ? "mx-auto w-full max-w-3xl px-4 md:px-6"
                  : "px-4 md:px-6",
              )}
            >
              <div className="w-full space-y-6">
                {hasResults ? (
                  <div className="flex flex-wrap justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => void handleSaveAsResearchWorkspace()}
                      disabled={savingWorkspace || !ownerScope || isSearching}
                      className="flex items-center gap-2 rounded-md border border-primary/40 bg-primary/10 px-3 py-1.5 text-sm font-medium text-primary hover:bg-primary/15 disabled:opacity-60 transition-colors"
                    >
                      <FolderKanban className="h-4 w-4" />
                      {savingWorkspace
                        ? "Saving to Research Workspace..."
                        : "Save as Research Workspace"}
                    </button>
                    <button
                      type="button"
                      onClick={onExportClick}
                      className="flex items-center gap-2 rounded-md border border-border bg-surface px-3 py-1.5 text-sm text-text-subtle hover:bg-hover hover:text-text transition-colors"
                    >
                      <Download className="h-4 w-4" />
                      Export
                    </button>
                  </div>
                ) : null}

                {showNoResultsState ? (
                  <React.Suspense fallback={null}>
                    <LazyNoResultsRecovery
                      onSearchMoreResults={handleSearchMoreResults}
                      onChangeIncludedSources={handleOpenSourceSelector}
                      onOpenQuickIngest={handleAddSources}
                      onEnableWeb={handleEnableWeb}
                      onShowNearestMatches={handleShowNearestMatches}
                      webEnabled={settings.enable_web_fallback}
                      webAvailable={webFallbackAvailable}
                      hasNearestMatches={hasNearestMatches}
                      selectedSources={settings.sources}
                      sourceHealth={sourceHealth}
                      sourceStatus={searchDetails?.sourceStatus}
                      trustReasonCodes={answerTrustReasonCodes}
                    />
                  </React.Suspense>
                ) : null}

                <AnswerWorkspace queryStage={queryStage} />
              </div>
            </div>
          ) : null}
        </section>

        {hasVisibleResultsArea ? (
          <React.Suspense fallback={null}>
            <LazyEvidenceRail
              open={isEvidenceRailOpen}
              tab={evidenceRailTab}
              onOpenChange={(open) => {
                if (!open && hasResults) {
                  userClosedRailRef.current = true
                }
                setEvidenceRailOpen(open)
              }}
              onTabChange={setEvidenceRailTab}
              resultsCount={results.length}
              citationsCount={citations.length}
              showTrigger={!isMobile || !(hasResults || isSearching)}
              className="bg-surface/20"
            />
          </React.Suspense>
        ) : null}
      </main>

      {effectiveSimple ? (
        <Modal
          open={compactScopePanelOpen}
          modalRender={(content) => (
            <div ref={scopeDialogRef} onKeyDown={containDialogTab}>
              {content}
            </div>
          )}
          afterOpenChange={(open) => {
            if (open)
              scopeDialogRef.current
                ?.querySelector<HTMLButtonElement>("button")
                ?.focus()
          }}
          title="Source scope and profiles"
          onCancel={() => setCompactScopePanelOpen(false)}
          closable={{ "aria-label": "Close source scope" }}
          width={1000}
          footer={
            <button
              type="button"
              className="rounded-md border border-border px-4 py-2"
              onClick={() => setCompactScopePanelOpen(false)}
            >
              Done
            </button>
          }
          styles={{
            body: { maxHeight: "calc(100dvh - 14rem)", overflowY: "auto" },
          }}
        >
          <KnowledgeContextBar
            preset={preset}
            onPresetChange={setPreset}
            sources={settings.sources}
            onSourcesChange={(sources) => updateSetting("sources", sources)}
            includeMediaIds={
              Array.isArray(settings.include_media_ids)
                ? settings.include_media_ids
                : []
            }
            onIncludeMediaIdsChange={(ids) =>
              updateSetting("include_media_ids", ids)
            }
            includeNoteIds={
              Array.isArray(settings.include_note_ids)
                ? settings.include_note_ids
                : []
            }
            onIncludeNoteIdsChange={(ids) =>
              updateSetting("include_note_ids", ids)
            }
            webEnabled={settings.enable_web_fallback}
            webFallbackAvailable={webFallbackAvailable}
            onToggleWeb={handleToggleWebFallback}
            generationProvider={settings.generation_provider ?? null}
            generationModel={settings.generation_model ?? null}
            onGenerationProviderChange={(provider) =>
              updateSetting("generation_provider", provider)
            }
            onGenerationModelChange={(model) =>
              updateSetting("generation_model", model)
            }
            contextChangedSinceLastRun={contextChangedSinceLastRun}
            scopeChangeDetails={scopeChangeDetails}
            sourceHealth={sourceHealth}
            onRefreshSourceHealth={refreshSourceHealth}
            onOpenSettings={handleOpenSettingsFromScopePanel}
          />
        </Modal>
      ) : null}

      {/* Mode toggle + promotion toast + help link */}
      <div className="fixed bottom-4 right-4 z-20 flex flex-col items-end gap-2">
        {showPromotionToast && !isMobile && (
          <div className="rounded-lg border border-border bg-surface px-4 py-3 shadow-lg animate-in fade-in slide-in-from-bottom-2 duration-300">
            <p className="text-sm font-medium text-text">Switch to detailed view?</p>
            <p className="mt-0.5 text-xs text-text-muted">
              Get a detailed layout with history sidebar and evidence panel.
            </p>
            <div className="mt-2 flex items-center gap-2">
              <button
                type="button"
                onClick={acceptPromotion}
                className="rounded-md bg-primary px-3 py-1 text-xs font-medium text-white hover:bg-primaryStrong transition-colors"
              >
                Switch to detailed view
              </button>
              <button
                type="button"
                onClick={dismissPromotion}
                className="rounded-md border border-border px-3 py-1 text-xs text-text-muted hover:bg-hover transition-colors"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        {!isMobile && (
          <button
            type="button"
            onClick={() => setLayoutMode(isSimple ? "research" : "simple")}
            className="rounded-lg border border-border bg-surface p-2 shadow-sm hover:bg-hover transition-colors"
            title={isSimple ? "Switch to detailed view" : "Switch to simple view"}
            aria-label={isSimple ? "Switch to detailed view" : "Switch to simple view"}
          >
            {isSimple ? (
              <PanelLeftOpen className="h-4 w-4 text-text-muted" />
            ) : (
              <PanelLeftClose className="h-4 w-4 text-text-muted" />
            )}
          </button>
        )}

        <a
          href="https://github.com/rmusser01/tldw_server2#readme"
          target="_blank"
          rel="noreferrer"
          className="text-xs text-text-muted hover:text-primary transition-colors"
        >
          Help &amp; Documentation
        </a>
      </div>
    </div>
  )
}
