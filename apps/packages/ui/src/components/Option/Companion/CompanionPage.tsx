import React from "react"
import { Link, useLocation, useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { ArrowLeft, RefreshCw } from "lucide-react"

import { smoothScrollBehavior } from "@/utils/reduced-motion"
import FeatureEmptyState from "@/components/Common/FeatureEmptyState"
import { useConnectionUxState } from "@/hooks/useConnectionState"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { useServerOnline } from "@/hooks/useServerOnline"
import {
  createCompanionGoal,
  fetchCompanionKnowledgeDetail,
  fetchCompanionReflectionDetail,
  fetchPersonalizationProfile,
  fetchCompanionWorkspaceSnapshot,
  purgeCompanionScope,
  queueCompanionRebuild,
  recordCompanionCheckIn,
  setCompanionGoalStatus,
  type CompanionActivityItem,
  type CompanionGoal,
  type CompanionKnowledgeDetail,
  type CompanionLifecycleResponse,
  type CompanionLifecycleScope,
  type PersonalizationProfile,
  type CompanionReflection,
  type CompanionReflectionDetail,
  type CompanionWorkspaceSnapshot,
  updateCompanionPreferences,
  updatePersonalizationOptIn
} from "@/services/companion"

const formatTimestamp = (value: string): string => {
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  return parsed.toLocaleString()
}

const titleCase = (value: string): string =>
  value
    .split(/[_./:-]+/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ")

const describeActivity = (item: CompanionActivityItem): string => {
  const rawTitle = item.metadata?.title
  if (typeof rawTitle === "string" && rawTitle.trim().length > 0) {
    return rawTitle.trim()
  }
  const rawSummary = item.metadata?.summary
  if (typeof rawSummary === "string" && rawSummary.trim().length > 0) {
    return rawSummary.trim()
  }
  return titleCase(item.event_type)
}

const parseTagInput = (value: string): string[] =>
  value
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)

const summarizeProgress = (goal: CompanionGoal): string => {
  const completed = Number(goal.progress?.completed_count)
  const target =
    Number(goal.config?.target_count) ||
    Number(goal.progress?.target_count) ||
    Number(goal.progress?.target)
  if (Number.isFinite(completed) && Number.isFinite(target) && target > 0) {
    return `${completed} / ${target} complete`
  }
  if (Number.isFinite(completed)) {
    return `${completed} completed`
  }
  return "Progress tracked from explicit activity."
}

const lifecycleScopeLabel = (scope: CompanionLifecycleScope): string => {
  switch (scope) {
    case "knowledge":
      return "knowledge"
    case "reflections":
      return "reflections"
    case "derived_goals":
      return "derived goals"
    case "goal_progress":
      return "goal progress"
    default:
      return scope
  }
}

const reflectionInboxLabel = (
  reflection: CompanionReflection,
  snapshot: CompanionWorkspaceSnapshot
): string | null => {
  const linkedNotification = snapshot.reflectionNotifications.find(
    (item) => item.link_id === reflection.id
  )
  if (!linkedNotification) return null
  return linkedNotification.read_at ? "In inbox" : "New in inbox"
}

const normalizeFollowUpPrompts = (
  value: CompanionReflectionDetail["follow_up_prompts"]
): CompanionReflectionDetail["follow_up_prompts"] =>
  Array.isArray(value)
    ? value.filter(
        (item) =>
          item &&
          typeof item.prompt_text === "string" &&
          item.prompt_text.trim().length > 0
      )
    : []

type CompanionPageProps = {
  surface?: "options" | "sidepanel"
  onCompanionEnabled?: () => void
}

type CheckInFormState = {
  title: string
  summary: string
  tags: string
}

type GoalFormState = {
  title: string
  description: string
}

type ProvenanceState =
  | { kind: "knowledge"; detail: CompanionKnowledgeDetail }
  | { kind: "reflection"; detail: CompanionReflectionDetail }
  | null

type CompanionPreferenceToggleKey =
  | "proactive_enabled"
  | "companion_reflections_enabled"
  | "companion_daily_reflections_enabled"
  | "companion_weekly_reflections_enabled"

type PendingLifecycleAction =
  | {
      mode: "purge" | "rebuild"
      scope: CompanionLifecycleScope
    }
  | null

const INPUT_CLASS =
  "w-full rounded-md border border-border bg-bg px-3 py-2 text-sm text-text outline-none placeholder:text-text-subtle focus:border-primary focus:ring-2 focus:ring-focus"

const SECONDARY_BUTTON_CLASS =
  "inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text no-underline transition-colors hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"

const PRIMARY_BUTTON_CLASS =
  "inline-flex items-center gap-1.5 rounded-md !bg-primaryStrong px-3.5 py-1.5 text-xs font-medium !text-primary-strong-foreground no-underline transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"

export const CompanionPage = ({
  surface = "options",
  onCompanionEnabled
}: CompanionPageProps) => {
  const { t } = useTranslation(["option", "common"])
  const navigate = useNavigate()
  const location = useLocation()
  const isOnline = useServerOnline()
  const { uxState, hasCompletedFirstRun } = useConnectionUxState()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const settingsRoute = surface === "options" ? "/settings/tldw" : "/settings"
  const diagnosticsRoute =
    surface === "options" ? "/settings/health" : settingsRoute
  const settingsLabel = "Settings"
  const setupActionLabel =
    surface === "options" && !hasCompletedFirstRun ? "Finish Setup" : settingsLabel

  const deepLinkParams = React.useMemo(() => {
    const params = new URLSearchParams(location.search)
    return {
      section: params.get("section")?.trim().toLowerCase() || null,
      id: params.get("id")?.trim() || null
    }
  }, [location.search])

  const openSettings = () => navigate(settingsRoute)
  const openDiagnostics = () => navigate(diagnosticsRoute)
  const openSetup = () => {
    if (surface === "options" && !hasCompletedFirstRun) {
      navigate("/")
      return
    }
    openSettings()
  }

  const [snapshot, setSnapshot] = React.useState<CompanionWorkspaceSnapshot | null>(
    null
  )
  const [profile, setProfile] = React.useState<PersonalizationProfile | null>(null)
  const [loading, setLoading] = React.useState(true)
  const [error, setError] = React.useState<string | null>(null)
  const [reloadToken, setReloadToken] = React.useState(0)
  const [checkInForm, setCheckInForm] = React.useState<CheckInFormState>({
    title: "",
    summary: "",
    tags: ""
  })
  const [savingCheckIn, setSavingCheckIn] = React.useState(false)
  const [goalForm, setGoalForm] = React.useState<GoalFormState>({
    title: "",
    description: ""
  })
  const [creatingGoal, setCreatingGoal] = React.useState(false)
  const [updatingGoalId, setUpdatingGoalId] = React.useState<string | null>(null)
  const [enablingCompanion, setEnablingCompanion] = React.useState(false)
  const [savingPreferenceKey, setSavingPreferenceKey] =
    React.useState<CompanionPreferenceToggleKey | null>(null)
  const [provenance, setProvenance] = React.useState<ProvenanceState>(null)
  const [loadingProvenanceId, setLoadingProvenanceId] = React.useState<string | null>(
    null
  )
  const [pendingLifecycleAction, setPendingLifecycleAction] =
    React.useState<PendingLifecycleAction>(null)
  const [runningLifecycleAction, setRunningLifecycleAction] =
    React.useState<string | null>(null)
  const [lifecycleResult, setLifecycleResult] =
    React.useState<CompanionLifecycleResponse | null>(null)

  const deepLinkHandledRef = React.useRef<string | null>(null)

  const updateCheckInForm = (field: keyof CheckInFormState, value: string) => {
    setCheckInForm((current) => ({
      ...current,
      [field]: value
    }))
  }

  const updateGoalForm = (field: keyof GoalFormState, value: string) => {
    setGoalForm((current) => ({
      ...current,
      [field]: value
    }))
  }

  React.useEffect(() => {
    if (!isOnline || capsLoading) return
    if (!capabilities?.hasPersonalization) {
      setLoading(false)
      setSnapshot(null)
      setProfile(null)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)

    fetchPersonalizationProfile()
      .then(async (nextProfile) => {
        if (cancelled) return
        setProfile(nextProfile)
        if (!nextProfile.enabled) {
          setSnapshot(null)
          return
        }
        const nextSnapshot = await fetchCompanionWorkspaceSnapshot()
        if (cancelled) return
        setSnapshot(nextSnapshot)
      })
      .catch((nextError) => {
        if (cancelled) return
        setSnapshot(null)
        const message =
          nextError instanceof Error
            ? nextError.message
            : "Failed to load companion workspace."
        setError(message)
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [capabilities?.hasPersonalization, capsLoading, isOnline, reloadToken])

  const handleOpenKnowledgeProvenance = React.useCallback(async (cardId: string) => {
    setLoadingProvenanceId(cardId)
    setError(null)
    try {
      const detail = await fetchCompanionKnowledgeDetail(cardId)
      setProvenance({ kind: "knowledge", detail })
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to load knowledge provenance."
      )
    } finally {
      setLoadingProvenanceId(null)
    }
  }, [])

  const handleOpenReflectionProvenance = React.useCallback(
    async (reflectionId: string) => {
      setLoadingProvenanceId(reflectionId)
      setError(null)
      try {
        const detail = await fetchCompanionReflectionDetail(reflectionId)
        setProvenance({ kind: "reflection", detail })
      } catch (nextError) {
        setError(
          nextError instanceof Error
            ? nextError.message
            : "Failed to load reflection provenance."
        )
      } finally {
        setLoadingProvenanceId(null)
      }
    },
    []
  )

  // Deep-link handling for ?section=goals|reflections|knowledge|activity&id=<id>
  React.useEffect(() => {
    if (!snapshot || !deepLinkParams.section) return
    const key = `${deepLinkParams.section}:${deepLinkParams.id ?? ""}`
    if (deepLinkHandledRef.current === key) return
    deepLinkHandledRef.current = key

    if (
      deepLinkParams.section === "reflections" &&
      deepLinkParams.id &&
      snapshot.reflections.some((r) => r.id === deepLinkParams.id)
    ) {
      void handleOpenReflectionProvenance(deepLinkParams.id)
    } else if (
      deepLinkParams.section === "knowledge" &&
      deepLinkParams.id &&
      snapshot.knowledge.some((k) => k.id === deepLinkParams.id)
    ) {
      void handleOpenKnowledgeProvenance(deepLinkParams.id)
    }

    if (typeof document !== "undefined") {
      const target =
        (deepLinkParams.id
          ? document.querySelector<HTMLElement>(
              `[data-companion-entity-id="${CSS.escape(deepLinkParams.id)}"]`
            )
          : null) ??
        document.getElementById(`companion-section-${deepLinkParams.section}`)
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: smoothScrollBehavior(), block: "nearest" })
      }
    }
  }, [
    deepLinkParams.id,
    deepLinkParams.section,
    handleOpenKnowledgeProvenance,
    handleOpenReflectionProvenance,
    snapshot
  ])

  const handleRefresh = () => {
    setReloadToken((current) => current + 1)
  }

  const handleEnableCompanion = async () => {
    setEnablingCompanion(true)
    setError(null)
    try {
      const nextProfile = await updatePersonalizationOptIn(true)
      setProfile(nextProfile)
      onCompanionEnabled?.()
      handleRefresh()
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to enable companion."
      )
    } finally {
      setEnablingCompanion(false)
    }
  }

  const handlePreferenceToggle = async (
    key: CompanionPreferenceToggleKey,
    value: boolean
  ) => {
    setSavingPreferenceKey(key)
    setError(null)
    try {
      const nextProfile = await updateCompanionPreferences({ [key]: value })
      setProfile(nextProfile)
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to update companion settings."
      )
    } finally {
      setSavingPreferenceKey(null)
    }
  }

  const handleLifecycleRequest = (
    mode: "purge" | "rebuild",
    scope: CompanionLifecycleScope
  ) => {
    setPendingLifecycleAction({ mode, scope })
    setLifecycleResult(null)
    setError(null)
  }

  const handleConfirmLifecycleAction = async () => {
    if (!pendingLifecycleAction) return
    const actionKey = `${pendingLifecycleAction.mode}:${pendingLifecycleAction.scope}`
    setRunningLifecycleAction(actionKey)
    setError(null)
    try {
      const result =
        pendingLifecycleAction.mode === "purge"
          ? await purgeCompanionScope(pendingLifecycleAction.scope)
          : await queueCompanionRebuild(pendingLifecycleAction.scope)
      setLifecycleResult(result)
      setPendingLifecycleAction(null)
      if (pendingLifecycleAction.mode === "purge") {
        setProvenance(null)
        handleRefresh()
      }
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to update companion lifecycle state."
      )
    } finally {
      setRunningLifecycleAction(null)
    }
  }

  const handleCreateGoal = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmedTitle = goalForm.title.trim()
    const trimmedDescription = goalForm.description.trim()
    if (!trimmedTitle) return

    setCreatingGoal(true)
    setError(null)
    try {
      await createCompanionGoal({
        title: trimmedTitle,
        description: trimmedDescription || undefined,
        goal_type: "manual"
      })
      setGoalForm({ title: "", description: "" })
      handleRefresh()
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to create companion goal."
      )
    } finally {
      setCreatingGoal(false)
    }
  }

  const handleGoalStatus = async (goalId: string, status: string) => {
    setUpdatingGoalId(goalId)
    setError(null)
    try {
      await setCompanionGoalStatus(goalId, status)
      handleRefresh()
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to update companion goal."
      )
    } finally {
      setUpdatingGoalId(null)
    }
  }

  const handleCreateCheckIn = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmedTitle = checkInForm.title.trim()
    const trimmedSummary = checkInForm.summary.trim()
    if (!trimmedSummary) return

    setSavingCheckIn(true)
    setError(null)
    try {
      await recordCompanionCheckIn({
        title: trimmedTitle || undefined,
        summary: trimmedSummary,
        tags: parseTagInput(checkInForm.tags)
      })
      setCheckInForm({ title: "", summary: "", tags: "" })
      handleRefresh()
    } catch (nextError) {
      setError(
        nextError instanceof Error
          ? nextError.message
          : "Failed to save companion check-in."
      )
    } finally {
      setSavingCheckIn(false)
    }
  }

  if (uxState === "error_auth" || uxState === "configuring_auth") {
    return (
      <section
        className="mx-auto max-w-5xl px-4 py-8 sm:px-6"
        data-testid="companion-auth-required"
      >
        <FeatureEmptyState
          title="Add your credentials to use Companion Memory & Goals"
          description="Companion Memory & Goals needs a reachable tldw server plus valid credentials before it can load your activity, knowledge cards, goals, and reflections."
          primaryActionLabel={settingsLabel}
          onPrimaryAction={openSettings}
        />
      </section>
    )
  }

  if (uxState === "unconfigured" || uxState === "configuring_url") {
    return (
      <section
        className="mx-auto max-w-5xl px-4 py-8 sm:px-6"
        data-testid="companion-setup-required"
      >
        <FeatureEmptyState
          title="Finish setup to use Companion Memory & Goals"
          description="Companion Memory & Goals depends on a configured tldw server before this workspace can load."
          primaryActionLabel={setupActionLabel}
          onPrimaryAction={openSetup}
        />
      </section>
    )
  }

  if (uxState === "error_unreachable") {
    return (
      <section
        className="mx-auto max-w-5xl px-4 py-8 sm:px-6"
        data-testid="companion-unreachable"
      >
        <FeatureEmptyState
          title="Can't reach your tldw server right now"
          description="Companion Memory & Goals depends on a reachable tldw server. Review your server status and URL before trying again."
          primaryActionLabel={
            surface === "options" ? "Health & diagnostics" : settingsLabel
          }
          onPrimaryAction={
            surface === "options" ? openDiagnostics : openSettings
          }
          secondaryActionLabel={surface === "options" ? settingsLabel : undefined}
          onSecondaryAction={surface === "options" ? openSettings : undefined}
        />
      </section>
    )
  }

  if (!isOnline) {
    return (
      <section
        className="mx-auto max-w-5xl px-4 py-8 sm:px-6"
        data-testid="companion-offline"
      >
        <Link to="/" className={SECONDARY_BUTTON_CLASS}>
          <ArrowLeft className="size-3.5" aria-hidden="true" />
          <span>Back to Home</span>
        </Link>
        <h1 className="mt-4 text-2xl font-semibold text-text">
          Companion Memory &amp; Goals unavailable
        </h1>
        <p className="mt-2 max-w-2xl text-sm text-text-muted">
          Connect to your server to review explicit activity, derived knowledge,
          goals, and companion reflections.
        </p>
      </section>
    )
  }

  if (capsLoading || loading) {
    return (
      <section
        className="mx-auto max-w-7xl px-4 py-6 sm:px-6"
        data-testid="companion-loading"
        aria-busy="true"
      >
        <div className="rounded-xl border border-border bg-surface p-5">
          <h1 className="m-0 text-2xl font-semibold text-text">
            Companion Memory &amp; Goals
          </h1>
          <p className="mb-0 mt-2 text-sm text-text-muted">
            Loading your memory, goals, and reflection workspace.
          </p>
        </div>
      </section>
    )
  }

  if (!capabilities?.hasPersonalization) {
    return (
      <section
        className="mx-auto max-w-4xl px-4 py-8 sm:px-6"
        data-testid="companion-unavailable"
      >
        <div className="rounded-xl border border-border bg-surface p-6">
          <Link to="/" className={SECONDARY_BUTTON_CLASS}>
            <ArrowLeft className="size-3.5" aria-hidden="true" />
            <span>Back to Home</span>
          </Link>
          <h1 className="mt-4 text-2xl font-semibold text-text">
            Companion Memory &amp; Goals unavailable
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-text-muted">
            This spoke depends on the server personalization module to derive
            reflections, goals, and knowledge cards. Home triage, notifications,
            reading, notes, and Personas continue to work without it.
          </p>
        </div>
      </section>
    )
  }

  if (!profile?.enabled) {
    return (
      <section
        className="mx-auto max-w-4xl px-4 py-8 sm:px-6"
        data-testid="companion-consent-required"
      >
        <div className="rounded-xl border border-warn/35 bg-surface p-6">
          <Link to="/" className={SECONDARY_BUTTON_CLASS}>
            <ArrowLeft className="size-3.5" aria-hidden="true" />
            <span>Back to Home</span>
          </Link>
          <h1 className="mt-4 text-2xl font-semibold text-text">
            {t("option:header.companionMemoryGoals", "Companion Memory & Goals")}
          </h1>
          <p className="mt-2 text-sm font-medium text-text">
            Enable Personalization to use Companion Memory &amp; Goals.
          </p>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-text-muted">
            Personalization is scoped to derived Companion features: Reflections,
            Derived Goals, Knowledge Cards, and Proactive Nudges. Your Home
            Action Center, Notifications, Automations, Reading Lists, Notes, and
            Persona Roster work independently without opting in.
          </p>
          {error ? (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-danger/45 bg-danger/10 px-4 py-3 text-sm text-text"
            >
              {error}
            </div>
          ) : null}
          <div className="mt-5 flex flex-wrap gap-2">
            <button
              className={PRIMARY_BUTTON_CLASS}
              disabled={enablingCompanion}
              onClick={handleEnableCompanion}
              type="button"
            >
              {enablingCompanion ? "Enabling..." : "Enable Personalization"}
            </button>
          </div>
        </div>
      </section>
    )
  }

  const activity = snapshot?.activity ?? []
  const knowledge = snapshot?.knowledge ?? []
  const goals = snapshot?.goals ?? []
  const reflections = snapshot?.reflections ?? []
  const showAdjacentLinks = surface === "options"
  const showLifecycleControls = surface === "options"

  return (
    <section
      className="mx-auto flex w-full max-w-7xl flex-col gap-5 px-4 py-5 sm:px-6"
      data-testid="companion-page"
    >
      <header className="rounded-xl border border-border bg-surface p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
          <div className="max-w-3xl">
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-text-muted no-underline hover:text-text hover:underline"
            >
              <ArrowLeft className="size-3.5" aria-hidden="true" />
              <span>Back to Home</span>
            </Link>
            <h1 className="mb-0 mt-2 text-2xl font-semibold tracking-tight text-text">
              {t("option:header.companionMemoryGoals", "Companion Memory & Goals")}
            </h1>
            <p className="mb-0 mt-1.5 text-sm leading-6 text-text-muted">
              Manage your explicit check-ins, goals, derived knowledge cards,
              reflections, and provenance ledgers.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              className={SECONDARY_BUTTON_CLASS}
              onClick={handleRefresh}
              type="button"
            >
              <RefreshCw className="size-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </button>
            {showAdjacentLinks ? (
              <Link className={SECONDARY_BUTTON_CLASS} to="/collections">
                Open collections
              </Link>
            ) : null}
            {showAdjacentLinks ? (
              <Link className={SECONDARY_BUTTON_CLASS} to="/persona">
                Persona Garden
              </Link>
            ) : null}
            {capabilities?.hasPersona ? (
              <Link className={PRIMARY_BUTTON_CLASS} to="/companion/conversation">
                Open conversation
              </Link>
            ) : null}
          </div>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              label: "Activity",
              value: snapshot?.activityTotal ?? 0,
              note: "Explicit events captured"
            },
            {
              label: "Knowledge",
              value: snapshot?.knowledgeTotal ?? 0,
              note: "Derived evidence-backed cards"
            },
            {
              label: "Active goals",
              value: snapshot?.activeGoalCount ?? 0,
              note: "Manual and derived goals"
            },
            {
              label: "Reflections",
              value: reflections.length,
              note: `${snapshot?.reflectionNotifications.length ?? 0} linked in inbox`
            }
          ].map((metric) => (
            <div
              key={metric.label}
              className="rounded-lg border border-border bg-bg p-3"
            >
              <p className="m-0 text-xs font-medium text-text-muted">
                {metric.label}
              </p>
              <p className="mb-0 mt-1 text-xl font-semibold tabular-nums text-text">
                {metric.value}
              </p>
              <p className="mb-0 mt-0.5 text-xs text-text-subtle">
                {metric.note}
              </p>
            </div>
          ))}
        </div>
      </header>

      {error ? (
        <div
          role="alert"
          className="rounded-xl border border-danger/45 bg-danger/10 px-4 py-3 text-sm text-text"
        >
          {error}
        </div>
      ) : null}

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
        <div className="flex min-w-0 flex-col gap-5">
          {/* Goals section promoted near top of left column for quick action */}
          <section
            id="companion-section-goals"
            className="rounded-xl border border-border bg-surface p-5"
          >
            <h2 className="m-0 text-base font-semibold text-text">Goals</h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Track intent explicitly and update progress from here or Home.
            </p>

            <form className="mt-4 space-y-3" onSubmit={handleCreateGoal}>
              <div>
                <label
                  htmlFor="companion-goal-title"
                  className="mb-1 block text-xs font-medium text-text-muted"
                >
                  Goal title
                </label>
                <input
                  id="companion-goal-title"
                  className={INPUT_CLASS}
                  onChange={(event) => updateGoalForm("title", event.target.value)}
                  placeholder="Capture a weekly review"
                  value={goalForm.title}
                />
              </div>
              <div>
                <label
                  htmlFor="companion-goal-desc"
                  className="mb-1 block text-xs font-medium text-text-muted"
                >
                  Description
                </label>
                <textarea
                  id="companion-goal-desc"
                  className={`${INPUT_CLASS} min-h-[76px]`}
                  onChange={(event) =>
                    updateGoalForm("description", event.target.value)
                  }
                  placeholder="Keep the explicit companion loop active every Friday."
                  value={goalForm.description}
                />
              </div>
              <button
                className={PRIMARY_BUTTON_CLASS}
                disabled={creatingGoal || !goalForm.title.trim()}
                type="submit"
              >
                {creatingGoal ? "Creating..." : "Create goal"}
              </button>
            </form>

            <div className="mt-4 space-y-3">
              {goals.length ? (
                goals.map((goal) => {
                  const isUpdating = updatingGoalId === goal.id
                  const nextStatus = goal.status === "active" ? "paused" : "active"
                  const nextLabel = goal.status === "active" ? "Pause" : "Resume"
                  const isSelected =
                    deepLinkParams.section === "goals" &&
                    deepLinkParams.id === goal.id

                  return (
                    <article
                      key={goal.id}
                      data-companion-entity-id={goal.id}
                      data-selected={isSelected ? "true" : undefined}
                      className={`rounded-lg border bg-bg p-3.5 ${
                        isSelected
                          ? "border-primary ring-1 ring-primary/30"
                          : "border-border"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <h3 className="m-0 text-sm font-semibold text-text">
                            {goal.title}
                          </h3>
                          <p className="mb-0 mt-0.5 text-xs text-text-subtle">
                            {titleCase(goal.goal_type)}
                          </p>
                        </div>
                        <span className="shrink-0 rounded border border-primary/40 bg-primary/10 px-2 py-0.5 text-xs font-medium text-text">
                          {goal.status}
                        </span>
                      </div>
                      {goal.description ? (
                        <p className="mb-0 mt-2 text-xs leading-5 text-text-muted">
                          {goal.description}
                        </p>
                      ) : null}
                      <p className="mb-0 mt-2 text-xs text-text-subtle">
                        {summarizeProgress(goal)}
                      </p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        <button
                          className={SECONDARY_BUTTON_CLASS}
                          disabled={isUpdating}
                          onClick={() => handleGoalStatus(goal.id, nextStatus)}
                          type="button"
                        >
                          {nextLabel}
                        </button>
                        {goal.status !== "completed" ? (
                          <button
                            className="inline-flex items-center rounded-md border border-success/40 bg-success/15 px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-success/20 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                            disabled={isUpdating}
                            onClick={() => handleGoalStatus(goal.id, "completed")}
                            type="button"
                          >
                            Complete
                          </button>
                        ) : null}
                      </div>
                    </article>
                  )
                })
              ) : (
                <p className="m-0 rounded-lg border border-dashed border-border px-4 py-5 text-xs text-text-muted">
                  No goals yet. Create one here or let future companion workflows
                  propose them from your explicit activity patterns.
                </p>
              )}
            </div>
          </section>

          <section
            id="companion-section-knowledge"
            className="rounded-xl border border-border bg-surface p-5"
          >
            <h2 className="m-0 text-base font-semibold text-text">
              Knowledge cards
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Themes the companion can defend with linked evidence events.
            </p>
            <div className="mt-4 grid gap-3 md:grid-cols-2">
              {knowledge.length ? (
                knowledge.map((card) => {
                  const isSelected =
                    deepLinkParams.section === "knowledge" &&
                    deepLinkParams.id === card.id
                  return (
                    <article
                      key={card.id}
                      data-companion-entity-id={card.id}
                      data-selected={isSelected ? "true" : undefined}
                      className={`rounded-lg border bg-bg p-3.5 ${
                        isSelected
                          ? "border-primary ring-1 ring-primary/30"
                          : "border-border"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <h3 className="m-0 text-sm font-semibold text-text">
                            {card.title}
                          </h3>
                          <p className="mb-0 mt-0.5 text-xs text-text-subtle">
                            {titleCase(card.card_type)}
                          </p>
                        </div>
                        <span className="shrink-0 rounded border border-success/40 bg-success/15 px-2 py-0.5 text-xs font-medium text-text">
                          {card.status}
                        </span>
                      </div>
                      <p className="mb-0 mt-2 text-xs leading-5 text-text-muted">
                        {card.summary}
                      </p>
                      <p className="mb-0 mt-2 text-[11px] text-text-subtle">
                        Evidence: {card.evidence.length} · Updated{" "}
                        {formatTimestamp(card.updated_at)}
                      </p>
                      <div className="mt-3">
                        <button
                          className={SECONDARY_BUTTON_CLASS}
                          disabled={loadingProvenanceId === card.id}
                          onClick={() =>
                            void handleOpenKnowledgeProvenance(card.id)
                          }
                          type="button"
                        >
                          View knowledge provenance
                        </button>
                      </div>
                    </article>
                  )
                })
              ) : (
                <p className="m-0 rounded-lg border border-dashed border-border px-4 py-5 text-xs text-text-muted md:col-span-2">
                  Knowledge cards will appear here after enough explicit activity
                  is available to derive stable themes.
                </p>
              )}
            </div>
          </section>

          <section
            id="companion-section-activity"
            className="rounded-xl border border-border bg-surface p-5"
          >
            <h2 className="m-0 text-base font-semibold text-text">
              Recent activity
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Timeline entries anchored to explicit captures and check-ins.
            </p>
            <div className="mt-4 space-y-2.5">
              {activity.length ? (
                activity.map((item) => (
                  <article
                    className="rounded-lg border border-border bg-bg p-3.5"
                    key={item.id}
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h3 className="m-0 text-sm font-semibold text-text">
                          {describeActivity(item)}
                        </h3>
                        <p className="mb-0 mt-0.5 text-xs text-text-subtle">
                          {titleCase(item.event_type)} · {item.surface}
                        </p>
                      </div>
                      <p className="m-0 text-[11px] text-text-subtle">
                        {formatTimestamp(item.created_at)}
                      </p>
                    </div>
                    <p className="mb-0 mt-2 text-xs text-text-muted">
                      Source: {item.source_type} #{item.source_id}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {item.tags.map((tag) => (
                        <span
                          className="rounded border border-border bg-surface px-2 py-0.5 text-[11px] text-text-muted"
                          key={`${item.id}:${tag}`}
                        >
                          {tag}
                        </span>
                      ))}
                      {typeof item.provenance.capture_mode === "string" ? (
                        <span className="rounded bg-warn/15 px-2 py-0.5 text-[11px] font-medium text-text">
                          {String(item.provenance.capture_mode)}
                        </span>
                      ) : null}
                    </div>
                  </article>
                ))
              ) : (
                <p className="m-0 rounded-lg border border-dashed border-border px-4 py-5 text-xs text-text-muted">
                  No activity yet. Save reading items, update notes, or record a
                  manual check-in to start building the ledger.
                </p>
              )}
            </div>
          </section>
        </div>

        <div className="flex min-w-0 flex-col gap-5">
          <section
            id="companion-section-reflections"
            className="rounded-xl border border-border bg-surface p-5"
          >
            <h2 className="m-0 text-base font-semibold text-text">
              Reflections
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Daily and weekly outputs stay inspectable with provenance and inbox
              linkage.
            </p>
            <div className="mt-4 space-y-3">
              {reflections.length ? (
                reflections.map((reflection) => {
                  const inboxLabel = snapshot
                    ? reflectionInboxLabel(reflection, snapshot)
                    : null
                  const isSelected =
                    deepLinkParams.section === "reflections" &&
                    deepLinkParams.id === reflection.id
                  return (
                    <article
                      key={reflection.id}
                      data-companion-entity-id={reflection.id}
                      data-selected={isSelected ? "true" : undefined}
                      className={`rounded-lg border bg-bg p-3.5 ${
                        isSelected
                          ? "border-primary ring-1 ring-primary/30"
                          : "border-border"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <h3 className="m-0 text-sm font-semibold text-text">
                            {reflection.title || "Companion reflection"}
                          </h3>
                          <p className="mb-0 mt-0.5 text-xs text-text-subtle">
                            {reflection.cadence
                              ? `${reflection.cadence} cadence`
                              : "Derived reflection"}
                          </p>
                        </div>
                        <p className="m-0 shrink-0 text-[11px] text-text-subtle">
                          {formatTimestamp(reflection.created_at)}
                        </p>
                      </div>
                      <p className="mb-0 mt-2 text-xs leading-5 text-text-muted">
                        {reflection.summary}
                      </p>
                      <div className="mt-2.5 flex flex-wrap gap-1.5">
                        <span className="rounded border border-border bg-surface px-2 py-0.5 text-[11px] text-text-muted">
                          Evidence: {reflection.evidence.length}
                        </span>
                        {inboxLabel ? (
                          <span className="rounded bg-warn/15 px-2 py-0.5 text-[11px] font-medium text-text">
                            {inboxLabel}
                          </span>
                        ) : null}
                      </div>
                      <div className="mt-3">
                        <button
                          className={SECONDARY_BUTTON_CLASS}
                          disabled={loadingProvenanceId === reflection.id}
                          onClick={() =>
                            void handleOpenReflectionProvenance(reflection.id)
                          }
                          type="button"
                        >
                          View reflection provenance
                        </button>
                      </div>
                    </article>
                  )
                })
              ) : (
                <p className="m-0 rounded-lg border border-dashed border-border px-4 py-5 text-xs text-text-muted">
                  Reflections will appear here after the companion cadence has
                  enough activity to summarize.
                </p>
              )}
            </div>
          </section>

          <section
            className="rounded-xl border border-border bg-surface p-5"
            data-testid="companion-provenance"
          >
            <h2 className="m-0 text-base font-semibold text-text">Provenance</h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Inspect the exact source IDs and linked records behind a knowledge
              card or reflection.
            </p>
            <div className="mt-4">
              {!provenance ? (
                <p className="m-0 rounded-lg border border-dashed border-border px-4 py-5 text-xs text-text-muted">
                  Choose “View provenance” on a knowledge card or reflection to
                  inspect its source event IDs, linked cards, and goals.
                </p>
              ) : provenance.kind === "reflection" ? (
                <div className="space-y-4">
                  <div>
                    <p className="m-0 text-xs font-medium text-text-subtle">
                      Reflection detail
                    </p>
                    <h3 className="mb-0 mt-1 text-sm font-semibold text-text">
                      {provenance.detail.title}
                    </h3>
                    <p className="mb-0 mt-1.5 text-xs leading-5 text-text-muted">
                      {provenance.detail.summary}
                    </p>
                  </div>
                  {normalizeFollowUpPrompts(provenance.detail.follow_up_prompts)
                    .length ? (
                    <div>
                      <p className="m-0 text-xs font-medium text-text-subtle">
                        Follow-up prompts
                      </p>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {normalizeFollowUpPrompts(
                          provenance.detail.follow_up_prompts
                        ).map((prompt) => (
                          <button
                            className="rounded-md border border-primary/40 bg-primary/10 px-2.5 py-1 text-xs font-medium text-text"
                            key={prompt.prompt_id}
                            type="button"
                          >
                            {prompt.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : null}
                  <div>
                    <p className="m-0 text-xs font-medium text-text-subtle">
                      Source event IDs
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {(Array.isArray(
                        provenance.detail.provenance.source_event_ids
                      )
                        ? provenance.detail.provenance.source_event_ids
                        : []
                      ).map((item) => (
                        <span
                          className="rounded border border-border bg-bg px-2 py-0.5 text-xs text-text-muted"
                          key={String(item)}
                        >
                          {String(item)}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="grid gap-3 md:grid-cols-2">
                    <div>
                      <p className="m-0 text-xs font-medium text-text-subtle">
                        Knowledge cards
                      </p>
                      <div className="mt-2 space-y-2">
                        {provenance.detail.knowledge_cards.map((card) => (
                          <div
                            className="rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text"
                            key={card.id}
                          >
                            <span className="font-medium">{card.id}</span>
                            <div className="mt-0.5 text-text-muted">
                              {card.title}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div>
                      <p className="m-0 text-xs font-medium text-text-subtle">
                        Goals
                      </p>
                      <div className="mt-2 space-y-2">
                        {provenance.detail.goals.map((goal) => (
                          <div
                            className="rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text"
                            key={goal.id}
                          >
                            <span className="font-medium">{goal.id}</span>
                            <div className="mt-0.5 text-text-muted">
                              {goal.title}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="space-y-4">
                  <div>
                    <p className="m-0 text-xs font-medium text-text-subtle">
                      Knowledge detail
                    </p>
                    <h3 className="mb-0 mt-1 text-sm font-semibold text-text">
                      {provenance.detail.title}
                    </h3>
                    <p className="mb-0 mt-1.5 text-xs leading-5 text-text-muted">
                      {provenance.detail.summary}
                    </p>
                  </div>
                  <div>
                    <p className="m-0 text-xs font-medium text-text-subtle">
                      Source event IDs
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {provenance.detail.evidence_events.map((item) => (
                        <span
                          className="rounded border border-border bg-bg px-2 py-0.5 text-xs text-text-muted"
                          key={item.id}
                        >
                          {item.id}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="grid gap-3 md:grid-cols-2">
                    <div>
                      <p className="m-0 text-xs font-medium text-text-subtle">
                        Evidence events
                      </p>
                      <div className="mt-2 space-y-2">
                        {provenance.detail.evidence_events.map((item) => (
                          <div
                            className="rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text"
                            key={item.id}
                          >
                            <span className="font-medium">{item.id}</span>
                            <div className="mt-0.5 text-text-muted">
                              {describeActivity(item)}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div>
                      <p className="m-0 text-xs font-medium text-text-subtle">
                        Evidence goals
                      </p>
                      <div className="mt-2 space-y-2">
                        {provenance.detail.evidence_goals.map((goal) => (
                          <div
                            className="rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text"
                            key={goal.id}
                          >
                            <span className="font-medium">{goal.id}</span>
                            <div className="mt-0.5 text-text-muted">
                              {goal.title}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>

          <section className="rounded-xl border border-border bg-surface p-5">
            <h2 className="m-0 text-base font-semibold text-text">
              Manual check-in
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Capture an intentional update so the companion has a durable,
              explicit state change to reference later.
            </p>

            <form className="mt-4 space-y-3" onSubmit={handleCreateCheckIn}>
              <div>
                <label
                  htmlFor="companion-checkin-title"
                  className="mb-1 block text-xs font-medium text-text-muted"
                >
                  Check-in title
                </label>
                <input
                  id="companion-checkin-title"
                  aria-label="Check-in title"
                  className={INPUT_CLASS}
                  onChange={(event) =>
                    updateCheckInForm("title", event.target.value)
                  }
                  placeholder="Morning reset"
                  value={checkInForm.title}
                />
              </div>
              <div>
                <label
                  htmlFor="companion-checkin-summary"
                  className="mb-1 block text-xs font-medium text-text-muted"
                >
                  Summary
                </label>
                <textarea
                  id="companion-checkin-summary"
                  aria-label="Summary"
                  className={`${INPUT_CLASS} min-h-[88px]`}
                  onChange={(event) =>
                    updateCheckInForm("summary", event.target.value)
                  }
                  placeholder="Re-focused on the research backlog before lunch."
                  value={checkInForm.summary}
                />
              </div>
              <div>
                <label
                  htmlFor="companion-checkin-tags"
                  className="mb-1 block text-xs font-medium text-text-muted"
                >
                  Tags
                </label>
                <input
                  id="companion-checkin-tags"
                  aria-label="Tags"
                  className={INPUT_CLASS}
                  onChange={(event) =>
                    updateCheckInForm("tags", event.target.value)
                  }
                  placeholder="planning, focus"
                  value={checkInForm.tags}
                />
              </div>
              <button
                className={PRIMARY_BUTTON_CLASS}
                disabled={savingCheckIn || !checkInForm.summary.trim()}
                type="submit"
              >
                {savingCheckIn ? "Saving..." : "Save check-in"}
              </button>
            </form>
          </section>

          <section className="rounded-xl border border-border bg-surface p-5">
            <h2 className="m-0 text-base font-semibold text-text">
              Reflection settings
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Decide whether companion reflections are active before anything is
              queued or surfaced back to you.
            </p>
            <div className="mt-4 space-y-2.5">
              {(
                [
                  {
                    key: "companion_reflections_enabled",
                    title: "Companion reflections",
                    desc: "Master switch for daily and weekly companion reflection jobs.",
                    checked: profile?.companion_reflections_enabled !== false,
                    disabled:
                      savingPreferenceKey === "companion_reflections_enabled"
                  },
                  {
                    key: "companion_daily_reflections_enabled",
                    title: "Daily reflections",
                    desc: "Allow the daily reflection cadence to enqueue when activity is present.",
                    checked:
                      profile?.companion_daily_reflections_enabled !== false,
                    disabled:
                      profile?.companion_reflections_enabled === false ||
                      savingPreferenceKey ===
                        "companion_daily_reflections_enabled"
                  },
                  {
                    key: "companion_weekly_reflections_enabled",
                    title: "Weekly reflections",
                    desc: "Keep weekly synthesis available for longer-running focus shifts.",
                    checked:
                      profile?.companion_weekly_reflections_enabled !== false,
                    disabled:
                      profile?.companion_reflections_enabled === false ||
                      savingPreferenceKey ===
                        "companion_weekly_reflections_enabled"
                  },
                  {
                    key: "proactive_enabled",
                    title: "Proactive delivery",
                    desc: "Control whether companion reflections surface in your inbox.",
                    checked: profile?.proactive_enabled !== false,
                    disabled: savingPreferenceKey === "proactive_enabled"
                  }
                ] as const
              ).map((pref) => (
                <label
                  key={pref.key}
                  className="flex items-center justify-between gap-4 rounded-lg border border-border bg-bg px-3.5 py-2.5"
                >
                  <div>
                    <p className="m-0 text-sm font-medium text-text">
                      {pref.title}
                    </p>
                    <p className="mb-0 mt-0.5 text-xs text-text-muted">
                      {pref.desc}
                    </p>
                  </div>
                  <input
                    aria-label={pref.title}
                    checked={pref.checked}
                    disabled={pref.disabled}
                    onChange={(event) =>
                      handlePreferenceToggle(pref.key, event.target.checked)
                    }
                    type="checkbox"
                  />
                </label>
              ))}
            </div>
          </section>

          {showLifecycleControls ? (
            <section className="rounded-xl border border-border bg-surface p-5">
              <h2 className="m-0 text-base font-semibold text-text">
                Lifecycle controls
              </h2>
              <p className="mb-0 mt-1 text-xs text-text-muted">
                Purge or rebuild only derived companion state. Explicit activity
                remains intact.
              </p>
              <div className="mt-4 grid gap-2.5">
                {(
                  [
                    "knowledge",
                    "reflections",
                    "derived_goals",
                    "goal_progress"
                  ] as CompanionLifecycleScope[]
                ).map((scope) => (
                  <div
                    className="rounded-lg border border-border bg-bg px-3.5 py-2.5"
                    key={scope}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="m-0 text-sm font-medium text-text">
                          {titleCase(lifecycleScopeLabel(scope))}
                        </p>
                        <p className="mb-0 mt-0.5 text-xs text-text-muted">
                          Scoped action only for {lifecycleScopeLabel(scope)}.
                        </p>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          className="rounded-md border border-danger/45 bg-danger/10 px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-danger/15 disabled:cursor-not-allowed disabled:opacity-60"
                          disabled={runningLifecycleAction !== null}
                          onClick={() => handleLifecycleRequest("purge", scope)}
                          type="button"
                        >
                          {`Purge ${lifecycleScopeLabel(scope)}`}
                        </button>
                        <button
                          className={SECONDARY_BUTTON_CLASS}
                          disabled={runningLifecycleAction !== null}
                          onClick={() =>
                            handleLifecycleRequest("rebuild", scope)
                          }
                          type="button"
                        >
                          {`Rebuild ${lifecycleScopeLabel(scope)}`}
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
              {pendingLifecycleAction ? (
                <div className="mt-3 rounded-lg border border-warn/35 bg-warn/10 px-3.5 py-3">
                  <p className="m-0 text-sm font-medium text-text">
                    Confirm {pendingLifecycleAction.mode} for{" "}
                    {lifecycleScopeLabel(pendingLifecycleAction.scope)}?
                  </p>
                  <p className="mb-0 mt-1 text-xs text-text-muted">
                    This only affects derived companion data. Explicit captured
                    activity stays intact.
                  </p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      className={PRIMARY_BUTTON_CLASS}
                      disabled={runningLifecycleAction !== null}
                      onClick={handleConfirmLifecycleAction}
                      type="button"
                    >
                      {`Confirm ${pendingLifecycleAction.mode} ${lifecycleScopeLabel(
                        pendingLifecycleAction.scope
                      )}`}
                    </button>
                    <button
                      className={SECONDARY_BUTTON_CLASS}
                      onClick={() => setPendingLifecycleAction(null)}
                      type="button"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              ) : null}
              {lifecycleResult ? (
                <div className="mt-3 rounded-lg border border-success/35 bg-success/10 px-3.5 py-2.5 text-xs text-text">
                  {lifecycleResult.status === "queued"
                    ? `Rebuild queued for ${lifecycleScopeLabel(lifecycleResult.scope)}${lifecycleResult.job_id ? ` (job #${lifecycleResult.job_id})` : ""}.`
                    : `${titleCase(lifecycleResult.status)} ${lifecycleScopeLabel(
                        lifecycleResult.scope
                      )}.`}
                </div>
              ) : null}
            </section>
          ) : null}
        </div>
      </div>
    </section>
  )
}

export default CompanionPage
