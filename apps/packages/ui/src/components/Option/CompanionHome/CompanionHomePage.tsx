import React, { useEffect } from "react"
import { Link } from "react-router-dom"
import { Plus, RefreshCw, SlidersHorizontal, Upload } from "lucide-react"

import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { useHomeMilestoneScope } from "@/hooks/useHomeMilestoneScope"
import { useIsConnected } from "@/hooks/useConnectionState"
import { DESIGN_SYSTEM_STATES, getDesignSystemState } from "@/design-system"
import { useMilestoneStore } from "@/store/milestones"
import { requestQuickIngestOpen } from "@/utils/quick-ingest-open"
import {
  type CompanionHomeSnapshot,
  type CompanionHomeSurface
} from "@/services/companion-home"
import {
  DEFAULT_COMPANION_HOME_LAYOUT,
  DEFAULT_WEB_HOME_LAYOUT,
  type CompanionHomeLayoutCard,
  type WebHomeZoneCard
} from "@/store/companion-home-layout"

import {
  createEmptySnapshot,
  useCompanionHomeData,
  useCompanionHomeLayout,
  useHomeRecentChats,
  useScheduledTaskHomeSignals,
  useWebHomeLayout
} from "./hooks"
import { useHomeCompanions } from "./hooks/useHomeCompanions"
import { useHomeTriageStream } from "./hooks/useHomeTriageStream"
import { ActionCenterPanel } from "./ActionCenterPanel"
import { CompanionsPanel } from "./CompanionsPanel"
import { ContinueWorkingPanel } from "./ContinueWorkingPanel"
import { CustomizeHomeDrawer } from "./CustomizeHomeDrawer"
import { GettingStartedSection } from "./GettingStartedSection"
import { HomeSkeleton } from "./HomeSkeleton"
import {
  PriorityAdvisorySlot,
  type PriorityAdvisoryItem
} from "./PriorityAdvisorySlot"
import { SystemHealthPanel } from "./SystemHealthPanel"
import { WorkspaceHubPanel } from "./WorkspaceHubPanel"
import { AutomationInboxCard } from "./cards/AutomationInboxCard"
import { GoalsFocusCard } from "./cards/GoalsFocusCard"
import { InboxPreviewCard } from "./cards/InboxPreviewCard"
import { NeedsAttentionCard } from "./cards/NeedsAttentionCard"
import { ReadingQueueCard } from "./cards/ReadingQueueCard"
import { RecentActivityCard } from "./cards/RecentActivityCard"
import { ResumeWorkCard } from "./cards/ResumeWorkCard"
import { COMPANION_HOME_CARD_CONFIG } from "./cards/factory"
import type { CompanionHomeCardState } from "./cards/CardShell"
import { formatRelativeHomeTimestamp } from "./utils/time"

type CompanionHomePageProps = {
  surface: CompanionHomeSurface
  onPersonalizationEnabled?: () => void
  advisorySlot?: React.ReactNode
  modelCount?: number | null
}

const SETUP_REQUIRED_LABEL =
  getDesignSystemState("setup_required")?.label ??
  DESIGN_SYSTEM_STATES.setup_required?.label ??
  ["Setup", "required"].join(" ")

const formatDegradedSources = (
  sources: CompanionHomeSnapshot["degradedSources"]
): string =>
  sources
    .map((source) => {
      if (source === "workspace") return "companion workspace"
      if (source === "reading") return "reading queue"
      return "notes"
    })
    .join(", ")

export function CompanionHomePage({
  surface,
  onPersonalizationEnabled,
  advisorySlot,
  modelCount = null
}: CompanionHomePageProps) {
  const {
    capabilities,
    loading: capsLoading,
    refresh: refreshCapabilities
  } = useServerCapabilities()
  const [customizeOpen, setCustomizeOpen] = React.useState(false)
  const [lastSyncedAt, setLastSyncedAt] = React.useState<string | null>(null)

  const isConnected = useIsConnected()
  const homeScope = useHomeMilestoneScope()
  const markScopedMilestone = useMilestoneStore((s) => s.markScopedMilestone)
  useEffect(() => {
    if (isConnected && homeScope) {
      markScopedMilestone(homeScope, "first_connection")
    }
  }, [isConnected, homeScope, markScopedMilestone])

  const hasPersonalization = Boolean(capabilities?.hasPersonalization)
  const hasCompanion = Boolean(capabilities?.hasCompanion)

  const isWebSurface = surface === "options"
  const { layout: sidepanelLayout, updateLayout: updateSidepanelLayout } =
    useCompanionHomeLayout(surface)
  const {
    layout: webLayout,
    updateLayout: updateWebLayout,
    resetLayout: resetWebLayout
  } = useWebHomeLayout(homeScope)

  const {
    snapshot,
    profile,
    profileLoaded,
    loading,
    error,
    enablingCompanion,
    refresh,
    enableCompanion
  } = useCompanionHomeData({
    surface,
    capsLoading,
    hasPersonalization,
    hasCompanion,
    isConnected,
    onPersonalizationEnabled
  })

  const {
    items: scheduledTaskSignalItems,
    notifications: rawNotifications,
    loading: scheduledTaskSignalsLoading,
    partial: scheduledTaskSignalsPartial,
    error: scheduledTaskSignalsError,
    sourceStates: scheduledTaskSourceStates,
    refresh: refreshScheduledTaskSignals
  } = useScheduledTaskHomeSignals({
    enabled: !capsLoading && isConnected
  })

  const { chats: recentChats, refresh: refreshChats } = useHomeRecentChats({
    enabled: isWebSurface && !capsLoading && isConnected
  })

  const isRefreshing = loading || scheduledTaskSignalsLoading

  useEffect(() => {
    if (!capsLoading && !loading && !scheduledTaskSignalsLoading) {
      setLastSyncedAt(new Date().toISOString())
    }
  }, [capsLoading, loading, scheduledTaskSignalsLoading, snapshot])

  const refreshHome = React.useCallback(() => {
    void refreshCapabilities()
    refresh()
    refreshScheduledTaskSignals()
    if (isWebSurface) {
      refreshChats()
    }
  }, [
    isWebSurface,
    refresh,
    refreshCapabilities,
    refreshChats,
    refreshScheduledTaskSignals
  ])

  const resolvedSnapshot = snapshot ?? createEmptySnapshot(surface)

  const triage = useHomeTriageStream({
    notifications: rawNotifications,
    automationItems: scheduledTaskSignalItems,
    companionInbox: resolvedSnapshot.inbox,
    needsAttention: resolvedSnapshot.needsAttention,
    onRefresh: refreshHome
  })

  const nudgeCountsByPersonaId = React.useMemo(() => {
    const map: Record<string, number> = {}
    for (const item of triage.allItems) {
      if (item.personaId && item.unread) {
        map[item.personaId] = (map[item.personaId] ?? 0) + 1
      }
    }
    return map
  }, [triage.allItems])

  const companions = useHomeCompanions({
    enabled: isWebSurface && !capsLoading && isConnected,
    scope: homeScope,
    nudgeCountsByPersonaId
  })

  const refreshHomeFull = React.useCallback(() => {
    refreshHome()
    if (isWebSurface) {
      companions.refresh()
    }
  }, [companions, isWebSurface, refreshHome])

  if (capsLoading || (loading && !snapshot)) {
    return <HomeSkeleton surface={surface} />
  }

  const personalizationActive =
    hasPersonalization && hasCompanion && profileLoaded && Boolean(profile?.enabled)
  const canEnablePersonalization =
    hasPersonalization && hasCompanion && profileLoaded && !profile?.enabled

  const workspaceUnavailable = resolvedSnapshot.degradedSources.includes("workspace")
  const readingUnavailable = resolvedSnapshot.degradedSources.includes("reading")
  const notesUnavailable = resolvedSnapshot.degradedSources.includes("notes")
  const lastSynced = lastSyncedAt
    ? formatRelativeHomeTimestamp(lastSyncedAt)
    : null

  // =========================================================================
  // FULL-SCREEN WEBUI CONTROL CENTER (surface === "options")
  // Intentionally diverges from the browser extension sidepanel layout (ADR-137).
  // =========================================================================
  if (isWebSurface) {
    const activeWebLayout = webLayout ?? DEFAULT_WEB_HOME_LAYOUT
    const visibleDegradedSources = resolvedSnapshot.degradedSources.filter(
      (source) => source !== "workspace" || personalizationActive
    )

    const webAdvisories: PriorityAdvisoryItem[] = []
    if (error) {
      webAdvisories.push({
        id: "home-error",
        priority: 1,
        node: (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/45 bg-danger/10 px-4 py-3 text-sm text-text"
          >
            <span>{error}</span>
            <button
              type="button"
              onClick={refreshHome}
              className="shrink-0 rounded-md border border-danger/35 bg-surface px-3 py-1 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Retry
            </button>
          </div>
        )
      })
    }
    if (visibleDegradedSources.length > 0) {
      webAdvisories.push({
        id: "home-degraded",
        priority: 2,
        node: (
          <div
            role="status"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-warn/35 bg-warn/10 px-4 py-3 text-sm text-text"
          >
            <div className="min-w-0">
              <p className="m-0 font-medium text-text">
                Some Home sources are temporarily unavailable
              </p>
              <p className="mb-0 mt-0.5 text-xs text-text-muted">
                Still showing available sections while{" "}
                {formatDegradedSources(visibleDegradedSources)}{" "}
                {visibleDegradedSources.length === 1 ? "reloads" : "reload"}.
              </p>
            </div>
            <button
              type="button"
              onClick={refreshHome}
              disabled={isRefreshing}
              className="shrink-0 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text hover:bg-surface2 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Retry
            </button>
          </div>
        )
      })
    }
    if (advisorySlot) {
      webAdvisories.push({
        id: "first-source-milestone",
        priority: 3,
        node: advisorySlot
      })
    }

    const automationErrorCount = scheduledTaskSignalItems.filter(
      (item) => item.severity === "error"
    ).length

    const renderWebZone = (zone: WebHomeZoneCard): React.ReactNode => {
      if (!zone.visible) return null

      if (zone.id === "action-center") {
        const filteredPersonaName = triage.personaFilterId
          ? companions.roster.allEntries.find((e) => e.id === triage.personaFilterId)
              ?.name ?? triage.personaFilterId
          : null
        return (
          <ActionCenterPanel
            key={zone.id}
            items={triage.visibleItems}
            filter={triage.filter}
            onFilterChange={triage.setFilter}
            counts={triage.counts}
            personaFilterLabel={filteredPersonaName}
            onClearPersonaFilter={() => triage.setPersonaFilterId(null)}
            hasMore={triage.hasMore}
            remainingCount={triage.remainingCount}
            onLoadMore={triage.loadMore}
            loading={scheduledTaskSignalsLoading}
            degradedMessage={scheduledTaskSignalsError}
            onRetryLoad={refreshScheduledTaskSignals}
            busyIds={triage.busyIds}
            actionError={triage.actionError}
            onClearActionError={triage.clearActionError}
            statusNotice={triage.statusNotice}
            onClearStatusNotice={triage.clearStatusNotice}
            pendingUndo={triage.pendingUndo}
            onUndo={() => void triage.undoLastAction()}
            onMarkRead={(item) => void triage.markRead(item)}
            onMarkAllRead={() => void triage.markAllRead()}
            onSnooze={(item, preset) => void triage.snooze(item, preset)}
            onDismiss={(item) => void triage.dismiss(item)}
            onRetryAutomation={(item) => void triage.retryAutomation(item)}
            onMarkAutomationReviewed={(item) => void triage.markAutomationReviewed(item)}
            onResolveApproval={(item, decision) =>
              void triage.resolveApproval(item, decision)
            }
            personalizationEnabled={personalizationActive}
            canEnablePersonalization={canEnablePersonalization}
            enablingPersonalization={enablingCompanion}
            onEnablePersonalization={() => void enableCompanion()}
          />
        )
      }

      if (zone.id === "continue-working") {
        return (
          <ContinueWorkingPanel
            key={zone.id}
            items={resolvedSnapshot.continueWorking ?? resolvedSnapshot.resumeWork}
            goals={resolvedSnapshot.goalsFocus}
            readingItems={resolvedSnapshot.readingQueue}
            recentChats={recentChats}
            degradedSources={resolvedSnapshot.degradedSources}
            personalizationEnabled={personalizationActive}
            canEnablePersonalization={canEnablePersonalization}
            enablingPersonalization={enablingCompanion}
            onEnablePersonalization={() => void enableCompanion()}
            onGoalMutated={refresh}
            onRetry={refreshHome}
          />
        )
      }

      if (zone.id === "companions") {
        return (
          <CompanionsPanel
            key={zone.id}
            roster={companions.roster}
            loading={companions.loading}
            busyPersonaId={companions.busyPersonaId}
            ownerScope={homeScope}
            activeBuddyName={companions.activeBuddyName}
            error={companions.error}
            statusMessage={companions.statusMessage}
            onSetGlobalDefault={companions.setGlobalDefault}
            onTogglePinned={companions.togglePinned}
            onToggleFloatingBuddy={(entry) =>
              void companions.toggleFloatingBuddy(entry)
            }
            onOpenBuddyManager={companions.openBuddyManager}
            onFilterByPersonaNudges={(personaId) => {
              triage.setPersonaFilterId(personaId)
              triage.setFilter("all")
            }}
          />
        )
      }

      if (zone.id === "workspace-hub") {
        return <WorkspaceHubPanel key={zone.id} ownerScope={homeScope} />
      }

      if (zone.id === "system-health") {
        return (
          <SystemHealthPanel
            key={zone.id}
            isConnected={isConnected}
            modelCount={modelCount}
            automationErrorCount={automationErrorCount}
            automationDegraded={
              Boolean(scheduledTaskSignalsError) || scheduledTaskSignalsPartial
            }
            personalizationEnabled={personalizationActive}
            hasPersonalization={hasPersonalization}
            activeBuddyName={companions.activeBuddyName}
            onManageBuddy={companions.openBuddyManager}
          />
        )
      }

      return null
    }

    const primaryZones = activeWebLayout.filter(
      (zone) => zone.column === "primary" && zone.visible
    )
    const secondaryZones = activeWebLayout.filter(
      (zone) => zone.column === "secondary" && zone.visible
    )

    return (
      <div className="flex flex-col gap-4" data-testid="companion-home-page">
        {/* Compact Top Command Strip (~52px) */}
        <header
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-surface px-4 py-2.5"
          data-testid="home-command-strip"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <h1 className="m-0 text-xl font-semibold tracking-tight text-text">
              Home
            </h1>
            <div
              className="flex flex-wrap items-center gap-1.5 text-xs"
              data-testid="home-status-summary"
            >
              {triage.counts.urgent > 0 ? (
                <button
                  type="button"
                  onClick={() => triage.setFilter("urgent")}
                  className="inline-flex items-center gap-1.5 rounded-md border border-danger/45 bg-danger/10 px-2 py-0.5 font-medium text-text hover:bg-danger/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <span className="size-1.5 rounded-full bg-danger" aria-hidden="true" />
                  <span>{triage.counts.urgent} urgent</span>
                </button>
              ) : null}
              {triage.counts.unread > 0 ? (
                <button
                  type="button"
                  onClick={() => triage.setFilter("all")}
                  className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-2 py-0.5 font-medium text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <span>{triage.counts.unread} unread</span>
                </button>
              ) : triage.counts.urgent === 0 ? (
                <span className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-2 py-0.5 text-text-muted">
                  <span className="size-1.5 rounded-full bg-success" aria-hidden="true" />
                  <span>All clear</span>
                </span>
              ) : null}
            </div>
            {lastSynced ? (
              <time
                dateTime={lastSynced.dateTime}
                title={lastSynced.title}
                className="hidden text-xs text-text-subtle sm:inline"
                data-testid="companion-home-last-synced"
              >
                Synced {lastSynced.label}
              </time>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-2.5 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              onClick={() => setCustomizeOpen(true)}
              type="button"
            >
              <SlidersHorizontal className="size-3.5" aria-hidden="true" />
              <span>Customize Home</span>
            </button>
            <button
              className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-2.5 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              onClick={refreshHomeFull}
              disabled={isRefreshing}
              aria-label="Refresh"
              title="Refresh"
              type="button"
            >
              <RefreshCw
                className={`size-3.5 ${isRefreshing ? "motion-safe:animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span className="hidden sm:inline">Refresh</span>
            </button>
            <button
              type="button"
              onClick={() =>
                requestQuickIngestOpen(
                  homeScope ? { source: "home_strip", ownerScope: homeScope } : { source: "home_strip" },
                  { focusTrigger: true }
                )
              }
              className="hidden items-center gap-1.5 rounded-md border border-border bg-bg px-2.5 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 md:inline-flex focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Upload className="size-3.5" aria-hidden="true" />
              <span>Ingest</span>
            </button>
            <Link
              to="/chat"
              className="inline-flex items-center gap-1.5 rounded-md !bg-primaryStrong px-3 py-1.5 text-xs font-medium !text-primary-strong-foreground no-underline transition-opacity hover:opacity-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              data-testid="home-primary-new-chat"
            >
              <Plus className="size-3.5" aria-hidden="true" />
              <span>New Chat</span>
            </Link>
          </div>
        </header>

        {/* Single Priority Advisory Slot (max 1 visible inline) */}
        <PriorityAdvisorySlot
          advisories={webAdvisories}
          testId="companion-home-page-advisories"
        />

        {/* Onboarding missions (auto-hides once complete) */}
        <GettingStartedSection />

        {/* Asymmetric 2-Column WebUI Control Center Grid */}
        <div
          className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_360px]"
          data-testid="home-control-center-grid"
        >
          <div className="flex min-w-0 flex-col gap-4" data-testid="home-primary-column">
            {primaryZones.map((zone) => renderWebZone(zone))}
          </div>
          {secondaryZones.length > 0 ? (
            <div className="flex min-w-0 flex-col gap-4" data-testid="home-secondary-column">
              {secondaryZones.map((zone) => renderWebZone(zone))}
            </div>
          ) : null}
        </div>

        <CustomizeHomeDrawer
          open={customizeOpen}
          layout={activeWebLayout}
          onClose={() => setCustomizeOpen(false)}
          onLayoutChange={updateWebLayout}
          onResetToDefault={resetWebLayout}
        />
      </div>
    )
  }

  // =========================================================================
  // EXTENSION SIDEPANEL LAYOUT (surface === "sidepanel")
  // Compact single-column capture/triage flow sharing headless data hooks.
  // =========================================================================
  const hasConversationRoute =
    Boolean(capabilities?.hasPersonalization) &&
    Boolean(capabilities?.hasPersona) &&
    hasCompanion &&
    profileLoaded &&
    Boolean(profile?.enabled)

  const resolvePersonalizedCardState = (
    itemsLength: number,
    setupDescription: string,
    unavailableDescription: string
  ): CompanionHomeCardState | undefined => {
    if (itemsLength > 0) return undefined
    if (!hasPersonalization) {
      return {
        label: SETUP_REQUIRED_LABEL,
        description:
          "Connect your tldw server and enable personalization to unlock this feature. " +
          setupDescription
      }
    }
    if (!hasCompanion) {
      return {
        label: "Companion unavailable",
        description: "Enable Companion in the server configuration, then refresh."
      }
    }
    if (profileLoaded && !profile?.enabled) {
      return {
        label: "Enable Companion",
        description:
          "Turn on personalized recommendations and goal tracking to populate this card. " +
          setupDescription
      }
    }
    if (workspaceUnavailable) {
      return {
        label: "Temporarily unavailable",
        description: unavailableDescription
      }
    }
    return undefined
  }

  const inboxState = resolvePersonalizedCardState(
    resolvedSnapshot.inbox.length,
    "Companion inbox items unlock once personalization is available for this workspace.",
    "Companion inbox data is temporarily unavailable."
  )
  const goalsState = resolvePersonalizedCardState(
    resolvedSnapshot.goalsFocus.length,
    "Enable Companion to turn goals and focus prompts into a live dashboard block.",
    "Goal focus data is temporarily unavailable."
  )
  const recentActivityState = resolvePersonalizedCardState(
    resolvedSnapshot.recentActivity.length,
    "Enable Companion to review recent activity and capture trails here.",
    "Recent activity is temporarily unavailable."
  )
  const needsAttentionState =
    resolvedSnapshot.needsAttention.length > 0
      ? undefined
      : workspaceUnavailable || readingUnavailable
        ? {
            label: "Temporarily unavailable",
            description:
              "Needs-attention signals are limited until companion and reading sources come back."
          }
        : undefined
  const resumeWorkState =
    resolvedSnapshot.resumeWork.length > 0
      ? undefined
      : readingUnavailable || notesUnavailable
        ? {
            label: "Temporarily unavailable",
            description:
              "Resume suggestions are limited until reading and note sources are available."
          }
        : undefined
  const readingState =
    resolvedSnapshot.readingQueue.length > 0
      ? undefined
      : readingUnavailable
        ? {
            label: "Temporarily unavailable",
            description: "Reading queue data is temporarily unavailable."
          }
        : undefined

  const setupBlocked = !hasPersonalization || (profileLoaded && !profile?.enabled)
  const isWaitingOnSetup = (itemsLength: number) => setupBlocked && itemsLength === 0
  const sidepanelPersonalizedCoreCards: Partial<
    Record<CompanionHomeLayoutCard["id"], { title: string; itemsLength: number }>
  > = {
    "goals-focus": {
      title: COMPANION_HOME_CARD_CONFIG.goalsFocus.title,
      itemsLength: resolvedSnapshot.goalsFocus.length
    },
    "recent-activity": {
      title: COMPANION_HOME_CARD_CONFIG.recentActivity.title,
      itemsLength: resolvedSnapshot.recentActivity.length
    }
  }
  const isCoreCardWaitingOnSetup = (cardId: CompanionHomeLayoutCard["id"]) => {
    const card = sidepanelPersonalizedCoreCards[cardId]
    return Boolean(card && isWaitingOnSetup(card.itemsLength))
  }

  const renderSidepanelCoreCard = (
    cardId: CompanionHomeLayoutCard["id"]
  ): React.ReactNode => {
    if (isCoreCardWaitingOnSetup(cardId)) return null
    if (cardId === "resume-work") {
      return (
        <ResumeWorkCard
          items={resolvedSnapshot.resumeWork}
          state={resumeWorkState}
          onRetry={readingUnavailable || notesUnavailable ? refreshHome : undefined}
        />
      )
    }
    if (cardId === "goals-focus") {
      return (
        <GoalsFocusCard
          items={resolvedSnapshot.goalsFocus}
          state={goalsState}
          onRetry={workspaceUnavailable ? refreshHome : undefined}
        />
      )
    }
    if (cardId === "recent-activity") {
      return (
        <RecentActivityCard
          items={resolvedSnapshot.recentActivity}
          state={recentActivityState}
          onRetry={workspaceUnavailable ? refreshHome : undefined}
        />
      )
    }
    if (cardId === "reading-queue") {
      return (
        <ReadingQueueCard
          items={resolvedSnapshot.readingQueue}
          state={readingState}
          onRetry={readingUnavailable ? refreshHome : undefined}
        />
      )
    }
    return null
  }

  const orderedVisibleSidepanelCards = (sidepanelLayout ?? [])
    .filter((card) => card.kind === "core" && card.visible)
    .map((card) => ({ id: card.id, node: renderSidepanelCoreCard(card.id) }))
    .filter(
      (entry): entry is { id: CompanionHomeLayoutCard["id"]; node: React.ReactNode } =>
        entry.node != null
    )

  return (
    <div className="flex flex-col gap-4" data-testid="companion-home-page">
      <header className="rounded-xl border border-border bg-surface p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-baseline gap-2">
            <h1 className="m-0 text-xl font-semibold text-text">Companion</h1>
            {lastSynced ? (
              <time
                dateTime={lastSynced.dateTime}
                title={lastSynced.title}
                className="text-xs text-text-subtle"
              >
                Synced {lastSynced.label}
              </time>
            ) : null}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              className="rounded-md border border-border bg-bg px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2"
              onClick={() => setCustomizeOpen(true)}
              type="button"
            >
              Customize Home
            </button>
            <button
              className="rounded-md border border-border bg-bg px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 disabled:opacity-60"
              onClick={refreshHome}
              disabled={isRefreshing}
              type="button"
            >
              Refresh
            </button>
            {hasConversationRoute ? (
              <Link
                className="rounded-md !bg-primaryStrong px-2.5 py-1 text-xs font-medium !text-primary-strong-foreground no-underline"
                to="/companion/conversation"
              >
                Open conversation
              </Link>
            ) : null}
          </div>
        </div>
      </header>

      <AutomationInboxCard
        sourceStates={scheduledTaskSourceStates}
        items={scheduledTaskSignalItems}
        loading={scheduledTaskSignalsLoading}
        partial={scheduledTaskSignalsPartial}
        error={scheduledTaskSignalsError}
        onRetry={refreshScheduledTaskSignals}
      />

      {!isWaitingOnSetup(resolvedSnapshot.inbox.length) ? (
        <InboxPreviewCard
          items={resolvedSnapshot.inbox}
          state={inboxState}
          onRetry={workspaceUnavailable ? refreshHome : undefined}
        />
      ) : null}

      <NeedsAttentionCard
        items={resolvedSnapshot.needsAttention}
        state={needsAttentionState}
        onRetry={workspaceUnavailable || readingUnavailable ? refreshHome : undefined}
      />

      <div className="flex flex-col gap-4">
        {sidepanelLayout == null ? (
          <div
            className="rounded-xl border border-dashed border-border bg-bg px-4 py-5 text-sm text-text-muted"
            data-testid="companion-home-core-layout-loading"
          >
            Loading your home layout.
          </div>
        ) : (
          orderedVisibleSidepanelCards.map((entry) => (
            <React.Fragment key={entry.id}>{entry.node}</React.Fragment>
          ))
        )}
      </div>

      <CustomizeHomeDrawer
        open={customizeOpen}
        layout={sidepanelLayout ?? DEFAULT_COMPANION_HOME_LAYOUT}
        onClose={() => setCustomizeOpen(false)}
        onLayoutChange={updateSidepanelLayout}
      />
    </div>
  )
}
