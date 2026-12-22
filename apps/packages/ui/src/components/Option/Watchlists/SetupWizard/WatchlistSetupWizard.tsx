import React, { useCallback, useEffect, useRef, useState } from "react"
import { AcademicMonitorAction } from "./AcademicMonitorEditor"
import { Button, Input, Modal, Select } from "antd"
import { useTranslation } from "react-i18next"
import { useAssertCurrentWatchlistsAccount } from "@/hooks/useWatchlistsQuery"
import { Alert } from "@/components/ui/primitives"
import { buildWatchlistsModalChrome, useWatchlistsViewport } from "../shared"
import { useRestoreFocusOnClose } from "../shared/focus-management"
import {
  getWatchlistRunBriefing,
  previewWatchlistSchedule,
  triggerWatchlistRun
} from "@/services/watchlists"
import type {
  StarterListApplyResponse,
  WatchlistContainer,
  WatchlistCreate,
  WatchlistJob,
  WatchlistJobCreate,
  WatchlistJobUpdate,
  WatchlistSource,
  WatchlistSourceCreate,
  WatchlistSourceUpdate
} from "@/types/watchlists"
import { StarterListsBrowser } from "../StarterLists/StarterListsBrowser"
import {
  PipelineWizard,
  type PipelineWizardTestOptions
} from "../OverviewTab/PipelineWizard"
import {
  buildPipelineWizardSchedule,
  toBriefingPipelineDraft,
  getPipelineWizardBriefingOutcome,
  waitForPipelineWizardBriefing,
  type PipelineWizardSourceBinding,
  type PipelineWizardDraft
} from "../OverviewTab/pipeline-wizard-state"
import {
  syncPipelineWizardSources,
  testPipelineWizardSources,
  type RecordCreatedSource
} from "../OverviewTab/pipeline-wizard-sources"
import {
  toPipelineJobCreatePayload,
  toPipelineTestJobCreatePayload
} from "../OverviewTab/pipeline-contract"
import {
  applyWatchlistSetupPreset,
  buildWatchlistSetupPlan,
  type WatchlistSetupDestination,
  type WatchlistSetupPreset,
  type WatchlistSetupValues
} from "./watchlist-setup-model"

export interface WatchlistSetupCompleteResult {
  destination: WatchlistSetupDestination
  watchlist: WatchlistContainer
  sourceIds: number[]
  job?: WatchlistJob
  openOpmlImport?: boolean
  suppressCreatedNotification?: boolean
}

export interface WatchlistSetupWizardProps {
  open: boolean
  submitting?: boolean
  sources?: WatchlistSource[]
  initialPreset?: WatchlistSetupPreset
  initialIncludeAudio?: boolean
  initialImportOpml?: boolean
  onCancel: () => void
  onCreateWatchlist: (payload: WatchlistCreate) => Promise<WatchlistContainer>
  onCreateSources: (
    watchlistId: number,
    newSources: WatchlistSourceCreate[],
    recordCreated: RecordCreatedSource
  ) => Promise<number[]>
  onUpdateSource: (sourceId: number, source: WatchlistSourceUpdate) => Promise<WatchlistSource>
  onCreateJob: (watchlistId: number, job: WatchlistJobCreate) => Promise<WatchlistJob>
  onUpdateJob: (jobId: number, job: WatchlistJobUpdate) => Promise<WatchlistJob>
  onComplete: (result: WatchlistSetupCompleteResult) => void
}

const initialValues = (
  preset: WatchlistSetupPreset = "general",
  includeAudioBriefing = false
): WatchlistSetupValues => ({
  preset,
  startMode: "sources",
  name: "",
  objective: "",
  trackedScopeText: "",
  sourceUrlsText: "",
  sourceName: "",
  sourceType: "rss",
  monitorName: "",
  reportGoal: "",
  includeAudioBriefing,
  schedulePreset: "daily"
})

export const WatchlistSetupWizard: React.FC<WatchlistSetupWizardProps> = ({
  open,
  submitting = false,
  sources = [],
  initialPreset = "general",
  initialIncludeAudio = false,
  initialImportOpml = false,
  onCancel,
  onCreateWatchlist,
  onCreateSources,
  onUpdateSource,
  onCreateJob,
  onUpdateJob,
  onComplete
}) => {
  const { t } = useTranslation("watchlists")
  useRestoreFocusOnClose(open)
  const { isConstrained } = useWatchlistsViewport()
  const assertCurrentAccount = useAssertCurrentWatchlistsAccount()
  const [values, setValues] = useState<WatchlistSetupValues>(() => initialValues(initialPreset, initialIncludeAudio))
  const [wizardStartView, setWizardStartView] = useState<"custom" | "starter_pack">("custom")
  const [pipelineDraft, setPipelineDraft] = useState<Partial<PipelineWizardDraft>>()
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const watchlistRef = useRef<WatchlistContainer | null>(null)
  const sourceBindingRef = useRef<PipelineWizardSourceBinding | null>(null)
  const jobRef = useRef<WatchlistJob | null>(null)

  useEffect(() => {
    if (!open) return
    setValues(initialValues(initialPreset, initialIncludeAudio))
    setWizardStartView("custom")
    watchlistRef.current = null
    setPipelineDraft(undefined)
    setError(null)
    setBusy(false)
    sourceBindingRef.current = null
    jobRef.current = null
  }, [initialIncludeAudio, initialPreset, open])

  const handleStarterPackApplied = useCallback(
    (response: StarterListApplyResponse) => {
      onComplete({
        destination: response.monitor_job ? "jobs" : "sources",
        watchlist: response.watchlist,
        sourceIds: response.sources.map((s) => s.id),
        ...(response.monitor_job ? { job: response.monitor_job } : {}),
        suppressCreatedNotification: true
      })
    },
    [onComplete]
  )

  const updateValue = <Key extends keyof WatchlistSetupValues>(
    key: Key,
    value: WatchlistSetupValues[Key]
  ) => {
    setValues((current) => ({ ...current, [key]: value }))
    setError(null)
  }

  const hasName = (): boolean => {
    if (values.name.trim()) return true
    setError(t("watchlists:setupWizard.validation.nameRequired", "Add a Watchlist name."))
    return false
  }

  const createWithoutBriefing = async () => {
    if (!hasName()) return
    setBusy(true)
    setError(null)
    try {
      assertCurrentAccount()
      const watchlist = await ensureWatchlist()
      assertCurrentAccount()
      onComplete({
        destination: "sources",
        watchlist,
        sourceIds: [],
        ...(initialImportOpml ? { openOpmlImport: true } : {})
      })
    } catch (cause) {
      setError(
        cause instanceof Error && cause.message
          ? cause.message
          : t("watchlists:setupWizard.errors.createFailed", "Could not create the Watchlist.")
      )
    } finally {
      setBusy(false)
    }
  }

  const continueToSources = () => {
    if (!hasName()) return
    setPipelineDraft({
      sourceMode: "new",
      monitorName: `${values.name.trim()} monitor`,
      templateName: "briefing_markdown",
      audioEnabled: Boolean(values.includeAudioBriefing)
    })
  }

  // Nothing is saved until the first test or activation, so cancelling leaves nothing behind.
  const ensureWatchlist = async (): Promise<WatchlistContainer> => {
    if (!watchlistRef.current) {
      watchlistRef.current = await onCreateWatchlist(buildWatchlistSetupPlan(values).watchlist)
    }
    return watchlistRef.current
  }

  const persistInactive = async (
    draft: PipelineWizardDraft,
    requestedJobId?: number,
    testOptions?: PipelineWizardTestOptions
  ) => {
    assertCurrentAccount(testOptions?.signal)
    const watchlist = await ensureWatchlist()
    assertCurrentAccount(testOptions?.signal)
    const binding = await syncPipelineWizardSources({
      draft,
      watchlistId: watchlist.id,
      sessionKey: watchlist.id,
      binding: sourceBindingRef.current,
      create: (payloads, recordCreated) => onCreateSources(watchlist.id, payloads, recordCreated),
      update: onUpdateSource,
      savePartial: (partial) => { sourceBindingRef.current = partial }
    })
    sourceBindingRef.current = binding
    assertCurrentAccount(testOptions?.signal)
    const pipeline = toBriefingPipelineDraft(draft, binding.ids)
    const jobPayload = testOptions
      ? toPipelineTestJobCreatePayload(pipeline, testOptions)
      : toPipelineJobCreatePayload({ ...pipeline, active: false })
    const payload: WatchlistJobCreate = {
      ...jobPayload,
      active: false,
      watchlist_id: watchlist.id
    }
    const existingJobId = requestedJobId || jobRef.current?.id
    jobRef.current = existingJobId
      ? await onUpdateJob(existingJobId, { ...payload, schedule_expr: payload.schedule_expr ?? null })
      : await onCreateJob(watchlist.id, payload)
    return { job: jobRef.current, pipeline, watchlist }
  }

  const testPipeline = async (
    draft: PipelineWizardDraft,
    options: PipelineWizardTestOptions,
    onProgress: Parameters<typeof waitForPipelineWizardBriefing>[2]
  ) => {
    const persisted = await persistInactive(draft, options.jobId, options)
    assertCurrentAccount(options.signal)
    const run = await triggerWatchlistRun(persisted.job.id)
    const briefing = await waitForPipelineWizardBriefing(
      run.id,
      getWatchlistRunBriefing,
      onProgress,
      { waitForDelivery: options.externalDelivery, signal: options.signal }
    )
    const outcome = getPipelineWizardBriefingOutcome(briefing, options.externalDelivery)
    return {
      jobId: persisted.job.id,
      runId: run.id,
      status: outcome.status,
      briefing
    }
  }

  const previewPipelineSchedule = useCallback(async (
    draft: PipelineWizardDraft,
    options: { signal: AbortSignal }
  ) => {
    const schedule = buildPipelineWizardSchedule(draft)
    if (!schedule.schedule_expr) return {}
    const preview = await previewWatchlistSchedule({
      schedule_expr: schedule.schedule_expr,
      timezone: schedule.timezone || "UTC"
    }, options.signal)
    return {
      ...(preview.next_run_at ? { nextRunAt: preview.next_run_at } : {}),
      ...(preview.following_run_at ? { followingRunAt: preview.following_run_at } : {})
    }
  }, [])

  const activatePipeline = async (draft: PipelineWizardDraft, options: { jobId?: number }) => {
    const { job, watchlist } = await persistInactive(draft, options.jobId)
    assertCurrentAccount()
    const activeJob = await onUpdateJob(job.id, { active: true })
    assertCurrentAccount()
    jobRef.current = activeJob
    onComplete({
      destination: "jobs",
      watchlist,
      sourceIds: sourceBindingRef.current?.ids || [],
      job: activeJob
    })
    return { jobId: activeJob.id, status: "active" as const }
  }

  if (pipelineDraft) {
    return (
      <PipelineWizard
        open={open}
        sessionKey="new-watchlist"
        initialStep="sources"
        initialDraft={pipelineDraft}
        sources={sources}
        sourcesLoading={false}
        submitting={submitting}
        submitError={null}
        onCancel={() => {
          const saved = watchlistRef.current
          if (saved) {
            onComplete({ destination: "sources", watchlist: saved, sourceIds: sourceBindingRef.current?.ids || [] })
          }
          onCancel()
        }}
        onBackFromFirstStep={() => setPipelineDraft(undefined)}
        onSaveDraft={setPipelineDraft}
        onTest={testPipeline}
        onActivate={activatePipeline}
        onTestSource={(draft) => testPipelineWizardSources(draft, sources)}
        onPreviewSchedule={previewPipelineSchedule}
      />
    )
  }

  const preset = applyWatchlistSetupPreset(values.preset)
  const modalChrome = buildWatchlistsModalChrome(
    isConstrained,
    wizardStartView === "starter_pack" ? 760 : 640
  )
  return (
    <Modal
      rootClassName="watchlists-portal"
      open={open}
      title={t("watchlists:setupWizard.containerTitle", "Create Watchlist")}
      onCancel={onCancel}
      destroyOnHidden
      data-testid="watchlist-setup-wizard-modal"
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
      footer={
        wizardStartView === "starter_pack"
          ? null
          : [
              <Button key="cancel" className="min-h-11" onClick={onCancel}>
                {t("common:cancel", "Cancel")}
              </Button>,
              <Button
                key="create-only"
                type={initialImportOpml ? "primary" : "default"}
                className="min-h-11"
                onClick={() => void createWithoutBriefing()}
                loading={busy}
              >
                {initialImportOpml
                  ? t("watchlists:overview.firstRun.importFeeds", "Import feeds")
                  : t("watchlists:setupWizard.actions.createOnly", "Create without a briefing")}
              </Button>,
              !initialImportOpml ? (
                <Button key="continue" type="primary" className="min-h-11" onClick={continueToSources}>
                  {t("watchlists:setupWizard.actions.continue", "Continue to feeds")}
                </Button>
              ) : null
            ]
      }
    >
      <div className="space-y-4">
        <div
          className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-border bg-surface2 p-1"
          role="group"
          aria-label={t("watchlists:setupWizard.containerTitle", "Create Watchlist")}
          data-testid="setup-wizard-start-mode"
        >
          <button
            type="button"
            aria-pressed={wizardStartView === "custom"}
            onClick={() => setWizardStartView("custom")}
            data-testid="setup-wizard-mode-custom"
            className={`min-h-9 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
              wizardStartView === "custom"
                ? "bg-surface text-text shadow-sm"
                : "text-text-muted hover:text-text"
            }`}
          >
            {t("watchlists:setupWizard.startModes.custom", "Custom Watchlist")}
          </button>
          <button
            type="button"
            aria-pressed={wizardStartView === "starter_pack"}
            onClick={() => setWizardStartView("starter_pack")}
            data-testid="setup-wizard-mode-starter-pack"
            className={`min-h-9 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
              wizardStartView === "starter_pack"
                ? "bg-surface text-text shadow-sm"
                : "text-text-muted hover:text-text"
            }`}
          >
            {t("watchlists:setupWizard.startModes.starterPack", "Start from a Starter Pack")}
          </button>
        </div>
        {wizardStartView === "starter_pack" ? (
          <StarterListsBrowser
            activeWatchlist={null}
            defaultTargetMode="create"
            allowCurrentWatchlistTarget={false}
            onCancel={onCancel}
            onApplied={handleStarterPackApplied}
          />
        ) : (
          <>
            {error && <Alert title={error} variant="error" />}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface2/50 px-3 py-2">
              <p className="m-0 text-sm text-text-muted">
                {t("watchlists:setupWizard.containerHelp", "Name it, then choose feeds, schedule, format and delivery. Nothing is saved until you test or activate.")}
              </p>
              <Button size="small" onClick={() => {
                const name = values.name.trim() || t("watchlists:setupWizard.dailyName", "Daily briefing")
                updateValue("name", name)
                setPipelineDraft({ sourceMode: "new", monitorName: name, scheduleMode: "daily", templateName: "briefing_markdown" })
              }}>
                {t("watchlists:setupWizard.startDaily", "Start a daily briefing")}
              </Button>
            </div>
            {!initialImportOpml && (
              <AcademicMonitorAction
                label={t("watchlists:radar.add", "Watch academic papers")}
                beforeOpen={hasName}
                target={{ name: values.name.trim(), create: async () => (await ensureWatchlist()).id }}
                onSaved={() => {
                  if (watchlistRef.current) onComplete({ destination: "jobs", watchlist: watchlistRef.current, sourceIds: [] })
                }}
              />
            )}
            <label className="block text-sm font-medium" htmlFor="watchlist-setup-name">
              {t("watchlists:setupWizard.fields.name", "Watchlist name")}
            </label>
            <Input
              id="watchlist-setup-name"
              aria-label={t("watchlists:setupWizard.fields.name", "Watchlist name")}
              value={values.name}
              onChange={(event) => updateValue("name", event.target.value)}
            />
            <label className="block text-sm font-medium" htmlFor="watchlist-setup-preset">
              {t("watchlists:setupWizard.sections.preset", "Domain preset")}
            </label>
            <Select
              id="watchlist-setup-preset"
              aria-label={t("watchlists:setupWizard.sections.preset", "Domain preset")}
              className="w-full"
              value={values.preset}
              options={[
                { value: "general", label: t("watchlists:setupWizard.presets.general.label", "General") },
                { value: "news", label: t("watchlists:setupWizard.presets.news.label", "News") },
                { value: "cti_osint", label: t("watchlists:setupWizard.presets.cti_osint.label", "CTI / OSINT") },
                { value: "blank", label: t("watchlists:setupWizard.presets.blank.label", "Blank") }
              ]}
              onChange={(value) => updateValue("preset", value as WatchlistSetupPreset)}
            />
            <label className="block text-sm font-medium" htmlFor="watchlist-setup-objective">
              {t("watchlists:setupWizard.fields.objective", "Objective")}
            </label>
            <Input.TextArea
              id="watchlist-setup-objective"
              aria-label={t("watchlists:setupWizard.fields.objective", "Objective")}
              value={values.objective}
              placeholder={preset.objectivePlaceholder}
              rows={3}
              onChange={(event) => updateValue("objective", event.target.value)}
            />
          </>
        )}
      </div>
    </Modal>
  )
}
