import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Button, Collapse, Drawer, Form, Input, Radio, Switch } from "antd"
import { Alert } from "@/components/ui/primitives/Alert"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import { useTranslation } from "react-i18next"
import {
  applyWatchlistOutputPreset,
  createWatchlistOutputPreset,
  createWatchlistJob,
  deleteWatchlistOutputPreset,
  fetchClaimClusters,
  fetchJobClaimClusters,
  fetchWatchlistGroups,
  fetchJobOutputTemplates,
  fetchWatchlistOutputPresets,
  fetchWatchlistTemplates,
  previewWatchlistJob,
  subscribeJobToCluster,
  testWatchlistAudioSettings,
  unsubscribeJobFromCluster,
  updateWatchlistJob,
  updateWatchlistOutputPreset
} from "@/services/watchlists"
import * as watchlistsService from "@/services/watchlists"
import type {
  ClaimCluster,
  JobOutputPrefs,
  JobScope,
  PreviewItem,
  WatchlistOutputPreset,
  WatchlistFilter,
  WatchlistJob,
  WatchlistJobCreate,
  WatchlistSettings
} from "@/types/watchlists"
import { useWatchlistsViewport } from "../shared"
import { mapWatchlistsError } from "../shared/watchlists-error"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import {
  buildScopeTooltipLines,
  summarizeScopeCounts
} from "./job-summaries"
import { evaluatePreviewItems } from "./filter-preview"
import { ScopeSelector } from "./ScopeSelector"
import { useScopeSources } from "./useScopeSources"
import { useInvalidateWatchlists, useIsCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { FilterBuilder } from "./FilterBuilder"
import { SchedulePicker } from "./SchedulePicker"
import { MonitorTrackedTopicsSection } from "./MonitorAdvancedSection"
import { MonitorDeliveryStep } from "./MonitorDeliveryStep"
import {
  MonitorBasicStepper,
  MonitorConfidencePanel,
  MonitorLiveSummaryCard
} from "./MonitorScheduleStep"

const getDefaultBrowserTimezone = (): string => {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"
  } catch {
    return "UTC"
  }
}
import { findInvalidEmailRecipients } from "./email-utils"
import { analyzeScheduleFrequency, MIN_SCHEDULE_INTERVAL_MINUTES } from "./schedule-frequency"
import {
  durationToSeconds,
  secondsToDurationInput,
  type DurationInputValue,
  type DurationUnit
} from "./duration-utils"
import {
  trackWatchlistsPreventionTelemetry,
  type WatchlistsPreventionRule
} from "@/utils/watchlists-prevention-telemetry"
import { applyOutputPresetToPrefs } from "./output-presets"
import {
  normalizeLegacyBriefingContract,
  toCanonicalWatchlistJobPayload
} from "../shared/briefing-contract"
import { findActiveSourceUsage } from "../SourcesTab/source-usage"

interface JobFormModalProps {
  open: boolean
  onClose: () => void
  onSuccess: () => void
  initialValues?: WatchlistJob
  watchlistId?: number | null
}

interface FormValues {
  name: string
  description: string
  active: boolean
}

type AuthoringMode = "basic" | "advanced"
type EmailBodyFormat = "auto" | "text" | "html"
type OutputFormat = "md" | "html"
type OutputPresetId = "briefing_md" | "newsletter_html" | "mece_md"
type BasicStepId = "scope" | "schedule" | "output" | "review"
const DEFAULT_AUDIO_VOICE = "alloy"
const DEFAULT_AUDIO_SPEED = 1
const DEFAULT_AUDIO_TARGET_MINUTES = 8
const AUDIO_SPEED_MIN = 0.25
const AUDIO_SPEED_MAX = 4
const AUDIO_TARGET_MINUTES_MIN = 1
const AUDIO_TARGET_MINUTES_MAX = 60
const AUDIO_TEST_SAMPLE_TEXT =
  "Top stories briefing sample. This is a quick audio check before saving your monitor."
const RETENTION_UNITS: DurationUnit[] = ["minutes", "hours", "days", "weeks", "seconds"]
const JOB_PREVIEW_LIMIT = 60
const JOB_PREVIEW_PER_SOURCE = 12
const GROUP_CATALOG_PARAMS = { page: 1, size: 200 }
const OUTPUT_TEMPLATE_PARAMS = { limit: 200, offset: 0 }
const EMPTY_PRESETS: WatchlistOutputPreset[] = []
const EMPTY_PREVIEW_ITEMS: PreviewItem[] = []
const BASIC_STEPS: BasicStepId[] = ["scope", "schedule", "output", "review"]

type ConfidenceRiskLevel = "blocking" | "warning"

interface ConfidenceRisk {
  id: string
  level: ConfidenceRiskLevel
  message: string
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const recordOrEmpty = (value: unknown): Record<string, unknown> =>
  isRecord(value) ? value : {}

type WatchlistsValidationErrorDetail = {
  code?: string
  rule?: string
  message_key?: string
  message?: string
  remediation_key?: string
  remediation?: string
  meta?: Record<string, unknown>
}

const KNOWN_PREVENTION_RULES = new Set<WatchlistsPreventionRule>([
  "scope_required",
  "schedule_too_frequent",
  "invalid_email_recipients",
  "group_cycle_parent"
])

const asWatchlistsValidationErrorDetail = (
  candidate: unknown
): WatchlistsValidationErrorDetail | null => {
  if (!isRecord(candidate)) return null
  const detailCandidate = isRecord(candidate.detail) ? candidate.detail : candidate
  if (!isRecord(detailCandidate)) return null
  if (detailCandidate.code !== "watchlists_validation_error") return null
  return detailCandidate as WatchlistsValidationErrorDetail
}

const extractWatchlistsValidationErrorDetail = (
  error: unknown
): WatchlistsValidationErrorDetail | null => {
  const direct = asWatchlistsValidationErrorDetail(error)
  if (direct) return direct
  if (!isRecord(error)) return null
  const fromDetails = asWatchlistsValidationErrorDetail(error.details)
  if (fromDetails) return fromDetails
  const fromCause = asWatchlistsValidationErrorDetail(error.cause)
  if (fromCause) return fromCause
  if (isRecord(error.cause)) {
    return asWatchlistsValidationErrorDetail(error.cause.details)
  }
  return null
}

const toKnownPreventionRule = (
  rule: string | undefined
): WatchlistsPreventionRule | null => {
  if (!rule) return null
  return KNOWN_PREVENTION_RULES.has(rule as WatchlistsPreventionRule)
    ? (rule as WatchlistsPreventionRule)
    : null
}

const toOptionalNumber = (value: unknown): number | null => {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

const clampNumber = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value))

const normalizeAudioSpeed = (value: unknown): number => {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return DEFAULT_AUDIO_SPEED
  return clampNumber(parsed, AUDIO_SPEED_MIN, AUDIO_SPEED_MAX)
}

const normalizeAudioTargetMinutes = (value: unknown): number => {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return DEFAULT_AUDIO_TARGET_MINUTES
  return Math.floor(
    clampNumber(parsed, AUDIO_TARGET_MINUTES_MIN, AUDIO_TARGET_MINUTES_MAX)
  )
}

const isValidBackgroundAudioUri = (value: string): boolean => {
  const trimmedValue = value.trim()
  if (trimmedValue.length === 0) return true
  try {
    const parsed = new URL(trimmedValue)
    return parsed.protocol === "https:" || parsed.protocol === "http:" || parsed.protocol === "file:"
  } catch {
    return false
  }
}

const normalizeAudioVoiceMap = (
  value: unknown
): { value: Record<string, string> | null; valid: boolean } => {
  if (!isRecord(value)) return { value: null, valid: false }
  const entries = Object.entries(value)
    .map(([marker, voice]) => [marker.trim(), String(voice || "").trim()] as const)
    .filter(([marker, voice]) => marker.length > 0 && voice.length > 0)
  if (entries.length === 0) {
    return { value: null, valid: true }
  }
  return {
    value: Object.fromEntries(entries),
    valid: true
  }
}

const cloneRecord = (value: Record<string, unknown>): Record<string, unknown> => {
  try {
    return JSON.parse(JSON.stringify(value)) as Record<string, unknown>
  } catch {
    return { ...value }
  }
}

const isEmailBodyFormat = (value: unknown): value is EmailBodyFormat =>
  value === "auto" || value === "text" || value === "html"

const isOutputFormat = (value: unknown): value is OutputFormat =>
  value === "md" || value === "html"

const OUTPUT_PRESETS: Record<
  OutputPresetId,
  {
    templateName: string
    format: OutputFormat
    emailEnabled: boolean
    emailBodyFormat: EmailBodyFormat
  }
> = {
  briefing_md: {
    templateName: "briefing_markdown",
    format: "md",
    emailEnabled: false,
    emailBodyFormat: "auto",
  },
  newsletter_html: {
    templateName: "newsletter_html",
    format: "html",
    emailEnabled: true,
    emailBodyFormat: "html",
  },
  mece_md: {
    templateName: "mece_markdown",
    format: "md",
    emailEnabled: false,
    emailBodyFormat: "auto",
  },
}

export const JobFormModal: React.FC<JobFormModalProps> = ({
  open,
  onClose,
  onSuccess,
  initialValues,
  watchlistId
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const [form] = Form.useForm<FormValues>()
  const [submitting, setSubmitting] = useState(false)

  const isEditing = !!initialValues
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const { isConstrained } = useWatchlistsViewport()
  const [showBasicFilters, setShowBasicFilters] = useState(false)

  const fetchSettingsFn = useMemo(() => {
    try {
      const candidate = (watchlistsService as { getWatchlistSettings?: typeof watchlistsService.getWatchlistSettings })
        .getWatchlistSettings
      return typeof candidate === "function" ? candidate : null
    } catch {
      return null
    }
  }, [])
  const settingsQuery = useWatchlistsQuery<Partial<WatchlistSettings>>(
    "settings",
    {},
    ({ signal }) => (fetchSettingsFn ? fetchSettingsFn(signal) : Promise.resolve({})),
    { enabled: open && Boolean(fetchSettingsFn) }
  )
  const inheritedRequireInclude =
    typeof settingsQuery.data?.require_include_default === "boolean"
      ? settingsQuery.data.require_include_default
      : null

  useLayoutEffect(() => {
    if (open) {
      setHasUnsavedChanges(false)
      if (!wasOpenRef.current) {
        restoreFocusTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }

    if (wasOpenRef.current) {
      wasOpenRef.current = false
      restoreFocusToElement(restoreFocusTargetRef.current)
    }
  }, [open])

  // Managed state for complex fields
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false)
  const [baselineSyncToken, setBaselineSyncToken] = useState(0)
  const configBaselineRef = useRef<string | null>(null)
  const [scope, setScope] = useState<JobScope>({})
  const [authoringMode, setAuthoringMode] = useState<AuthoringMode>("basic")
  const [basicStep, setBasicStep] = useState<BasicStepId>("scope")
  const [filters, setFilters] = useState<WatchlistFilter[]>([])
  const [requireInclude, setRequireInclude] = useState<boolean | null>(null)
  const [schedule, setSchedule] = useState<string | null>(null)
  const [timezone, setTimezone] = useState<string>(() => getDefaultBrowserTimezone())
  const [pendingClusterIds, setPendingClusterIds] = useState<number[]>([])
  const [clusterMutatingIds, setClusterMutatingIds] = useState<number[]>([])
  const [outputPreset, setOutputPreset] = useState<OutputPresetId | undefined>(undefined)
  const [outputPrefsBase, setOutputPrefsBase] = useState<JobOutputPrefs>({})
  const [presetMutationError, setPresetMutationError] = useState<string | null>(null)
  const [selectedOutputPresetId, setSelectedOutputPresetId] = useState<number | undefined>(undefined)
  const [outputPresetName, setOutputPresetName] = useState("")
  const [outputPresetBusy, setOutputPresetBusy] = useState<"save" | "update" | "apply" | "delete" | null>(null)
  const [outputTemplateName, setOutputTemplateName] = useState<string | undefined>(undefined)
  const [outputTemplateVersion, setOutputTemplateVersion] = useState<number | null>(null)
  const [outputTemplateFormat, setOutputTemplateFormat] = useState<OutputFormat | undefined>(undefined)
  const [retentionDefaultDuration, setRetentionDefaultDuration] = useState<DurationInputValue>({
    value: null,
    unit: "days"
  })
  const [retentionTemporaryDuration, setRetentionTemporaryDuration] = useState<DurationInputValue>({
    value: null,
    unit: "days"
  })
  const [deliveryEmailEnabled, setDeliveryEmailEnabled] = useState(false)
  const [deliveryEmailRecipients, setDeliveryEmailRecipients] = useState<string[]>([])
  const [deliveryEmailSubject, setDeliveryEmailSubject] = useState("")
  const [deliveryEmailAttachFile, setDeliveryEmailAttachFile] = useState(true)
  const [deliveryEmailBodyFormat, setDeliveryEmailBodyFormat] = useState<EmailBodyFormat>("auto")
  const [deliveryChatbookEnabled, setDeliveryChatbookEnabled] = useState(false)
  const [deliveryChatbookTitle, setDeliveryChatbookTitle] = useState("")
  const [deliveryChatbookDescription, setDeliveryChatbookDescription] = useState("")
  const [deliveryChatbookConversationId, setDeliveryChatbookConversationId] = useState<number | null>(null)
  const [audioBriefingEnabled, setAudioBriefingEnabled] = useState(false)
  const [audioVoice, setAudioVoice] = useState(DEFAULT_AUDIO_VOICE)
  const [audioSpeed, setAudioSpeed] = useState<number>(DEFAULT_AUDIO_SPEED)
  const [audioTargetMinutes, setAudioTargetMinutes] = useState<number>(DEFAULT_AUDIO_TARGET_MINUTES)
  const [showAdvancedAudioOptions, setShowAdvancedAudioOptions] = useState(false)
  const [audioBackgroundUri, setAudioBackgroundUri] = useState("")
  const [audioVoiceMapText, setAudioVoiceMapText] = useState("")
  const [audioTestLoading, setAudioTestLoading] = useState(false)
  const [audioTestError, setAudioTestError] = useState<string | null>(null)
  const [audioTestUrl, setAudioTestUrl] = useState<string | null>(null)
  const authoringContext = isEditing ? "edit" : "create"

  const invalidateWatchlists = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const { sources: scopeSources } = useScopeSources(watchlistId, open)
  const { data: scopeGroups } = useWatchlistsQuery("groups", GROUP_CATALOG_PARAMS, ({ signal }) =>
    fetchWatchlistGroups(GROUP_CATALOG_PARAMS, signal), { enabled: open }
  )
  const scopeSourceNamesById = useMemo(
    () => Object.fromEntries(scopeSources.map((source) => [source.id, source.name])),
    [scopeSources]
  )
  const scopeGroupNamesById = useMemo(
    () => Object.fromEntries(scopeGroups?.items?.map((group) => [group.id, group.name]) ?? []),
    [scopeGroups]
  )

  const savedOutputPresetsQuery = useWatchlistsQuery("output-presets", null, ({ signal }) =>
    fetchWatchlistOutputPresets(signal), { enabled: open }
  )
  const savedOutputPresets = savedOutputPresetsQuery.data?.items ?? EMPTY_PRESETS
  const savedOutputPresetsLoading = savedOutputPresetsQuery.isFetching
  const presetLoadError = savedOutputPresetsQuery.error ? mapWatchlistsError(savedOutputPresetsQuery.error, {
    t,
    context: t("watchlists:jobs.form.outputPresetsContext", "output presets"),
    fallbackMessage: t("watchlists:jobs.form.outputPresetsLoadError", "Could not load saved output presets."),
    operationLabel: t("watchlists:errors.operation.load", "load")
  }) : null
  const savedOutputPresetsError = presetMutationError ?? (
    presetLoadError && `${presetLoadError.title} ${presetLoadError.description}`.trim()
  )

  const jobId = initialValues?.id
  const claimClustersQuery = useWatchlistsQuery<ClaimCluster[]>(
    "claim-clusters",
    { limit: 100 },
    ({ signal }) =>
      typeof fetchClaimClusters === "function"
        ? fetchClaimClusters({ limit: 100 }, signal).catch(() => [])
        : Promise.resolve([]),
    { enabled: open }
  )
  const availableClaimClusters = Array.isArray(claimClustersQuery.data)
    ? claimClustersQuery.data
    : []
  const jobClustersQuery = useWatchlistsQuery(
    "job-claim-clusters",
    { jobId },
    ({ signal }) =>
      jobId != null && typeof fetchJobClaimClusters === "function"
        ? fetchJobClaimClusters(jobId, signal).catch(() => [])
        : Promise.resolve([]),
    { enabled: open && Boolean(jobId) }
  )
  const subscribedClusterIds = useMemo(() => {
    if (jobId != null) {
      return (jobClustersQuery.data ?? []).map((sub) => sub.cluster_id)
    }
    return pendingClusterIds
  }, [jobId, jobClustersQuery.data, pendingClusterIds])

  const handleToggleClusterSubscription = async (clusterId: number, subscribe: boolean) => {
    if (jobId == null) {
      setPendingClusterIds((prev) =>
        subscribe
          ? Array.from(new Set([...prev, clusterId]))
          : prev.filter((id) => id !== clusterId)
      )
      return
    }
    if (
      clusterMutatingIds.includes(clusterId) ||
      typeof subscribeJobToCluster !== "function" ||
      typeof unsubscribeJobFromCluster !== "function"
    ) {
      return
    }
    setClusterMutatingIds((prev) => [...prev, clusterId])
    try {
      if (subscribe) {
        await subscribeJobToCluster(jobId, clusterId)
      } else {
        await unsubscribeJobFromCluster(jobId, clusterId)
      }
      await invalidateWatchlists("job-claim-clusters")
      message.success(
        subscribe ? "Subscribed monitor to topic cluster" : "Unsubscribed monitor from topic cluster"
      )
    } catch (err) {
      console.error("Failed to update cluster subscription:", err)
      message.error(
        t("watchlists:jobs.form.topicSubscriptionError", "Failed to update tracked topic subscription")
      )
    } finally {
      setClusterMutatingIds((prev) => prev.filter((id) => id !== clusterId))
    }
  }

  const previewParams = { limit: JOB_PREVIEW_LIMIT, per_source: JOB_PREVIEW_PER_SOURCE }
  const previewQuery = useWatchlistsQuery("job-preview", { jobId, ...previewParams }, ({ signal }) =>
    jobId == null ? Promise.resolve(null) : previewWatchlistJob(jobId, previewParams, signal),
    { enabled: open && Boolean(jobId) }
  )
  const previewCandidates = previewQuery.data?.items ?? EMPTY_PREVIEW_ITEMS
  const previewLoading = previewQuery.isFetching
  const previewLoadError = previewQuery.error ? mapWatchlistsError(previewQuery.error, {
    t,
    context: t("watchlists:jobs.form.previewContext", "monitor preview"),
    fallbackMessage: t("watchlists:jobs.form.previewLoadError", "Could not load sample candidates for this monitor."),
    operationLabel: t("watchlists:errors.operation.load", "load")
  }) : null
  const previewError = previewLoadError && `${previewLoadError.title} ${previewLoadError.description}`.trim()

  const { data: outputTemplates } = useWatchlistsQuery("output-templates", OUTPUT_TEMPLATE_PARAMS, ({ signal }) =>
    fetchJobOutputTemplates(OUTPUT_TEMPLATE_PARAMS, signal), { enabled: open }
  )
  const { data: legacyTemplates } = useWatchlistsQuery("templates", null, ({ signal }) =>
    fetchWatchlistTemplates(signal), { enabled: open }
  )
  const templateOptions = useMemo(() => {
    const optionsByName = new Map<string, { label: string; value: string }>()
    for (const item of outputTemplates?.items ?? []) {
      const name = item.name.trim()
      if (!name) continue
      const formatSuffix = item.format ? ` (${String(item.format).toUpperCase()})` : ""
      optionsByName.set(name, {
        label: `${name}${formatSuffix} · ${t("watchlists:jobs.form.templateSource.outputs", "Reports template")}`,
        value: name
      })
    }
    for (const item of legacyTemplates?.items ?? []) {
      const name = item.name.trim()
      if (!name || optionsByName.has(name)) continue
      optionsByName.set(name, {
        label: `${name} · ${t("watchlists:jobs.form.templateSource.legacy", "Legacy watchlists template")}`,
        value: name
      })
    }
    const options = Array.from(optionsByName.values()).sort((a, b) => a.label.localeCompare(b.label))
    const currentName = outputTemplateName?.trim()
    if (currentName && !optionsByName.has(currentName)) {
      options.push({
        label: `${currentName} · ${t("watchlists:jobs.form.templateSource.current", "Current selection")}`,
        value: currentName
      })
    }
    return options
  }, [legacyTemplates, outputTemplateName, outputTemplates, t])

  const watchedName = Form.useWatch("name", form)

  const applyOutputPrefsState = useCallback((
    prefs: JobOutputPrefs | null | undefined,
    options?: { updateBase?: boolean; scheduled?: boolean }
  ) => {
    const normalized = normalizeLegacyBriefingContract(prefs, {
      scheduled: Boolean(options?.scheduled)
    })
    const prefsRecord = normalized.outputPrefs
    const contract = normalized.contract
    if (options?.updateBase) {
      setOutputPrefsBase(cloneRecord(prefsRecord) as JobOutputPrefs)
    }
    const templateRecord = recordOrEmpty(contract.text)
    const retentionRecord = isRecord(prefsRecord.retention) ? prefsRecord.retention : {}
    const deliveriesRecord = recordOrEmpty(contract.delivery)
    const emailRecord = isRecord(deliveriesRecord.email) ? deliveriesRecord.email : null
    const chatbookRecord = isRecord(deliveriesRecord.chatbook) ? deliveriesRecord.chatbook : null
    const audioRecord = recordOrEmpty(contract.audio)

    setOutputTemplateName(
      typeof templateRecord.template_name === "string" && templateRecord.template_name.trim().length > 0
        ? templateRecord.template_name
        : undefined
    )

    const parsedTemplateVersion = Number(templateRecord.template_version)
    setOutputTemplateVersion(
      Number.isFinite(parsedTemplateVersion) && parsedTemplateVersion > 0
        ? Math.floor(parsedTemplateVersion)
        : null
    )
    setOutputTemplateFormat(
      isOutputFormat(templateRecord.format) ? templateRecord.format : undefined
    )
    const parsedDefaultRetention = Number(retentionRecord.default_seconds)
    setRetentionDefaultDuration(
      secondsToDurationInput(
        Number.isFinite(parsedDefaultRetention) && parsedDefaultRetention >= 0
          ? Math.floor(parsedDefaultRetention)
          : null
      )
    )
    const parsedTemporaryRetention = Number(retentionRecord.temporary_seconds)
    setRetentionTemporaryDuration(
      secondsToDurationInput(
        Number.isFinite(parsedTemporaryRetention) && parsedTemporaryRetention >= 0
          ? Math.floor(parsedTemporaryRetention)
          : null
      )
    )

    setDeliveryEmailEnabled(Boolean(emailRecord) && emailRecord.enabled !== false)
    setDeliveryEmailRecipients(
      Array.isArray(emailRecord?.recipients)
        ? emailRecord.recipients
          .filter((entry): entry is string => typeof entry === "string")
          .map((entry) => entry.trim())
          .filter((entry) => entry.length > 0)
        : []
    )
    setDeliveryEmailSubject(
      typeof emailRecord?.subject === "string" ? emailRecord.subject : ""
    )
    setDeliveryEmailAttachFile(
      emailRecord?.attach_file === undefined ? true : Boolean(emailRecord.attach_file)
    )
    setDeliveryEmailBodyFormat(
      isEmailBodyFormat(emailRecord?.body_format) ? emailRecord.body_format : "auto"
    )

    setDeliveryChatbookEnabled(Boolean(chatbookRecord) && chatbookRecord.enabled !== false)
    setDeliveryChatbookTitle(
      typeof chatbookRecord?.title === "string" ? chatbookRecord.title : ""
    )
    setDeliveryChatbookDescription(
      typeof chatbookRecord?.description === "string" ? chatbookRecord.description : ""
    )
    const parsedConversationId = Number(chatbookRecord?.conversation_id)
    setDeliveryChatbookConversationId(
      Number.isFinite(parsedConversationId) && parsedConversationId > 0
        ? Math.floor(parsedConversationId)
        : null
    )

    setAudioBriefingEnabled(Boolean(audioRecord.enabled))
    setAudioVoice(
      typeof audioRecord.voice === "string" && audioRecord.voice.trim().length > 0
        ? audioRecord.voice.trim()
        : DEFAULT_AUDIO_VOICE
    )
    setAudioSpeed(normalizeAudioSpeed(audioRecord.speed))
    setAudioTargetMinutes(normalizeAudioTargetMinutes(audioRecord.target_minutes))
    const normalizedBackgroundUri =
      typeof audioRecord.background_audio_uri === "string"
        ? audioRecord.background_audio_uri.trim()
        : ""
    setAudioBackgroundUri(normalizedBackgroundUri)
    const voiceMapNormalization = normalizeAudioVoiceMap(audioRecord.voice_map)
    setAudioVoiceMapText(
      voiceMapNormalization.value
        ? JSON.stringify(voiceMapNormalization.value, null, 2)
        : ""
    )
    setShowAdvancedAudioOptions(
      normalizedBackgroundUri.length > 0 || Boolean(voiceMapNormalization.value)
    )
  }, [])

  const buildOutputPrefs = (
    options?: { audioVoiceMap?: Record<string, string> | null; forPreset?: boolean }
  ): JobOutputPrefs => {
    const normalizedBase = normalizeLegacyBriefingContract(outputPrefsBase, {
      scheduled: Boolean(schedule?.trim()) || Boolean(options?.forPreset)
    })
    const basePrefs = cloneRecord(normalizedBase.outputPrefs) as JobOutputPrefs

    const retentionPrefs = isRecord(basePrefs.retention) ? { ...basePrefs.retention } : {}
    const defaultRetentionSeconds = durationToSeconds(retentionDefaultDuration)
    if (typeof defaultRetentionSeconds === "number" && defaultRetentionSeconds >= 0) {
      retentionPrefs.default_seconds = defaultRetentionSeconds
    } else {
      delete retentionPrefs.default_seconds
    }
    const temporaryRetentionSeconds = durationToSeconds(retentionTemporaryDuration)
    if (typeof temporaryRetentionSeconds === "number" && temporaryRetentionSeconds >= 0) {
      retentionPrefs.temporary_seconds = temporaryRetentionSeconds
    } else {
      delete retentionPrefs.temporary_seconds
    }
    if (Object.keys(retentionPrefs).length > 0) {
      basePrefs.retention = retentionPrefs
    } else {
      delete basePrefs.retention
    }

    const contract = isRecord(basePrefs.briefing_pipeline)
      ? cloneRecord(basePrefs.briefing_pipeline)
      : {}
    const deliveriesPrefs = isRecord(contract.delivery) ? { ...contract.delivery } : {}

    const normalizedEmailSubject = deliveryEmailSubject.trim()
    const shouldPersistEmail = (
      deliveryEmailEnabled ||
      deliveryEmailRecipients.length > 0 ||
      normalizedEmailSubject.length > 0
    )
    if (shouldPersistEmail) {
      const emailPrefs = isRecord(deliveriesPrefs.email) ? { ...deliveriesPrefs.email } : {}
      emailPrefs.enabled = deliveryEmailEnabled
      if (deliveryEmailRecipients.length > 0) {
        emailPrefs.recipients = deliveryEmailRecipients
      } else {
        delete emailPrefs.recipients
      }
      if (
        Object.prototype.hasOwnProperty.call(emailPrefs, "attach_file") ||
        !deliveryEmailAttachFile
      ) {
        emailPrefs.attach_file = deliveryEmailAttachFile
      } else {
        delete emailPrefs.attach_file
      }
      if (
        Object.prototype.hasOwnProperty.call(emailPrefs, "body_format") ||
        deliveryEmailBodyFormat !== "auto"
      ) {
        emailPrefs.body_format = deliveryEmailBodyFormat
      } else {
        delete emailPrefs.body_format
      }
      if (normalizedEmailSubject.length > 0) {
        emailPrefs.subject = normalizedEmailSubject
      } else {
        delete emailPrefs.subject
      }
      deliveriesPrefs.email = emailPrefs
    } else {
      deliveriesPrefs.email = {
        ...recordOrEmpty(deliveriesPrefs.email),
        enabled: false,
        recipients: []
      }
    }

    const shouldPersistChatbook = (
      deliveryChatbookEnabled ||
      deliveryChatbookTitle.trim().length > 0 ||
      deliveryChatbookDescription.trim().length > 0 ||
      deliveryChatbookConversationId !== null
    )
    if (shouldPersistChatbook) {
      const chatbookPrefs = isRecord(deliveriesPrefs.chatbook) ? { ...deliveriesPrefs.chatbook } : {}
      chatbookPrefs.enabled = deliveryChatbookEnabled
      if (deliveryChatbookTitle.trim().length > 0) {
        chatbookPrefs.title = deliveryChatbookTitle.trim()
      } else {
        delete chatbookPrefs.title
      }
      if (deliveryChatbookDescription.trim().length > 0) {
        chatbookPrefs.description = deliveryChatbookDescription.trim()
      } else {
        delete chatbookPrefs.description
      }
      if (typeof deliveryChatbookConversationId === "number" && deliveryChatbookConversationId > 0) {
        chatbookPrefs.conversation_id = Math.floor(deliveryChatbookConversationId)
      } else {
        delete chatbookPrefs.conversation_id
      }
      deliveriesPrefs.chatbook = chatbookPrefs
    } else {
      deliveriesPrefs.chatbook = {
        ...recordOrEmpty(deliveriesPrefs.chatbook),
        enabled: false
      }
    }

    deliveriesPrefs.reports = {
      ...recordOrEmpty(deliveriesPrefs.reports),
      enabled: true
    }
    contract.delivery = deliveriesPrefs

    const audioPrefs = isRecord(contract.audio) ? { ...contract.audio } : {}
    if (audioBriefingEnabled) {
      audioPrefs.enabled = true
      audioPrefs.voice = audioVoice.trim() || DEFAULT_AUDIO_VOICE
      const normalizedSpeed = normalizeAudioSpeed(audioSpeed)
      if (
        Object.prototype.hasOwnProperty.call(audioPrefs, "speed") ||
        normalizedSpeed !== DEFAULT_AUDIO_SPEED
      ) {
        audioPrefs.speed = normalizedSpeed
      } else {
        delete audioPrefs.speed
      }
      audioPrefs.target_minutes = normalizeAudioTargetMinutes(audioTargetMinutes)
      if (audioBackgroundUri.trim().length > 0) {
        audioPrefs.background_audio_uri = audioBackgroundUri.trim()
      } else {
        delete audioPrefs.background_audio_uri
      }
      if (options?.audioVoiceMap && Object.keys(options.audioVoiceMap).length > 0) {
        audioPrefs.voice_map = options.audioVoiceMap
      } else {
        delete audioPrefs.voice_map
      }
    } else {
      audioPrefs.enabled = false
      delete audioPrefs.voice
      delete audioPrefs.speed
      delete audioPrefs.target_minutes
      delete audioPrefs.background_audio_uri
      delete audioPrefs.voice_map
    }
    contract.audio = audioPrefs
    basePrefs.briefing_pipeline = contract as unknown as JobOutputPrefs["briefing_pipeline"]

    return toCanonicalWatchlistJobPayload({
      monitorName: String(form.getFieldValue("name") || initialValues?.name || ""),
      scope,
      active: form.getFieldValue("active") !== false,
      scheduleExpr: schedule,
      timezone,
      templateName: outputTemplateName?.trim() || "",
      templateFormat: outputTemplateFormat,
      templateVersion: outputTemplateVersion || undefined,
      audioEnabled: audioBriefingEnabled,
      audioVoice: audioBriefingEnabled ? audioVoice : undefined,
      targetAudioMinutes: audioBriefingEnabled ? audioTargetMinutes : undefined,
      voiceMap: options?.audioVoiceMap || undefined,
      emailEnabled: deliveryEmailEnabled,
      emailRecipients: deliveryEmailRecipients,
      chatbookEnabled: deliveryChatbookEnabled,
      chatbookTitle: deliveryChatbookTitle,
      preservedOutputPrefs: basePrefs
    }).output_prefs || {}
  }

  const applyPreset = (presetId: OutputPresetId | undefined) => {
    if (!presetId) return
    const preset = OUTPUT_PRESETS[presetId]
    if (!preset) return
    setOutputTemplateName(preset.templateName)
    setOutputTemplateVersion(null)
    setOutputTemplateFormat(preset.format)
    setDeliveryEmailEnabled(preset.emailEnabled)
    setDeliveryEmailBodyFormat(preset.emailBodyFormat)
    setOutputPreset(presetId)
    message.success(t("watchlists:jobs.form.presetApplied", "Preset applied"))
  }

  const clearAudioTestPreview = () => {
    setAudioTestError(null)
    setAudioTestLoading(false)
    setAudioTestUrl((previous) => {
      if (previous && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previous)
      }
      return null
    })
  }

  const parseAudioVoiceMapForValidation = (): Record<string, string> | null | undefined => {
    const trimmedAudioVoiceMap = audioVoiceMapText.trim()
    if (trimmedAudioVoiceMap.length === 0) return null
    try {
      const parsedVoiceMap = JSON.parse(trimmedAudioVoiceMap)
      const normalized = normalizeAudioVoiceMap(parsedVoiceMap)
      if (!normalized.valid) {
        message.error(
          t(
            "watchlists:jobs.form.audioVoiceMapInvalid",
            "Voice map must be valid JSON with marker-to-voice string pairs."
          )
        )
        return undefined
      }
      return normalized.value
    } catch {
      message.error(
        t(
          "watchlists:jobs.form.audioVoiceMapInvalid",
          "Voice map must be valid JSON with marker-to-voice string pairs."
        )
      )
      return undefined
    }
  }

  const buildOutputPrefsForPresetSave = (): JobOutputPrefs | null => {
    if (audioBriefingEnabled && !isValidBackgroundAudioUri(audioBackgroundUri)) {
      message.error(
        t(
          "watchlists:jobs.form.audioBackgroundTrackInvalid",
          "Background track must start with https://, http://, or file://."
        )
      )
      return null
    }

    let parsedAudioVoiceMap: Record<string, string> | null = null
    if (audioBriefingEnabled) {
      const parsedAudioVoiceMapResult = parseAudioVoiceMapForValidation()
      if (parsedAudioVoiceMapResult === undefined) return null
      parsedAudioVoiceMap = parsedAudioVoiceMapResult
    }

    return buildOutputPrefs({
      audioVoiceMap: parsedAudioVoiceMap,
      forPreset: true
    }) || {}
  }

  const selectedSavedOutputPreset = savedOutputPresets.find(
    (preset) => preset.id === selectedOutputPresetId
  )

  const handleSavedOutputPresetSelect = (presetId: number | undefined) => {
    setSelectedOutputPresetId(presetId)
    const preset = savedOutputPresets.find((candidate) => candidate.id === presetId)
    setOutputPresetName(preset?.name || "")
  }

  const handleSaveOutputPreset = async () => {
    const name = outputPresetName.trim()
    if (!name) {
      message.error(
        t("watchlists:jobs.form.outputPresetNameRequired", "Enter a preset name before saving.")
      )
      return
    }
    const outputPrefs = buildOutputPrefsForPresetSave()
    if (!outputPrefs) return

    setOutputPresetBusy("save")
    setPresetMutationError(null)
    try {
      const created = await createWatchlistOutputPreset({
        name,
        output_prefs: outputPrefs
      })
      await invalidateWatchlists("output-presets")
      setSelectedOutputPresetId(created.id)
      setOutputPresetName(created.name)
      message.success(t("watchlists:jobs.form.outputPresetSaved", "Output preset saved"))
    } catch (err) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.outputPresetsContext", "output presets"),
        fallbackMessage: t(
          "watchlists:jobs.form.outputPresetSaveError",
          "Could not save output preset."
        ),
        operationLabel: t("watchlists:errors.operation.save", "save")
      })
      setPresetMutationError(`${mapped.title} ${mapped.description}`.trim())
      message.error(mapped.title)
    } finally {
      setOutputPresetBusy(null)
    }
  }

  const handleUpdateOutputPreset = async () => {
    if (!selectedSavedOutputPreset) return
    const name = outputPresetName.trim() || selectedSavedOutputPreset.name
    const outputPrefs = buildOutputPrefsForPresetSave()
    if (!outputPrefs) return

    setOutputPresetBusy("update")
    setPresetMutationError(null)
    try {
      const updated = await updateWatchlistOutputPreset(selectedSavedOutputPreset.id, {
        name,
        output_prefs: outputPrefs
      })
      await invalidateWatchlists("output-presets")
      setOutputPresetName(updated.name)
      message.success(t("watchlists:jobs.form.outputPresetUpdated", "Output preset updated"))
    } catch (err) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.outputPresetsContext", "output presets"),
        fallbackMessage: t(
          "watchlists:jobs.form.outputPresetUpdateError",
          "Could not update output preset."
        ),
        operationLabel: t("watchlists:errors.operation.save", "save")
      })
      setPresetMutationError(`${mapped.title} ${mapped.description}`.trim())
      message.error(mapped.title)
    } finally {
      setOutputPresetBusy(null)
    }
  }

  const handleApplySavedOutputPreset = async () => {
    if (!selectedSavedOutputPreset) return
    setOutputPresetBusy("apply")
    setPresetMutationError(null)
    try {
      const response = await applyWatchlistOutputPreset(selectedSavedOutputPreset.id, {
        base_output_prefs: outputPrefsBase
      })
      const outputPrefs = response.output_prefs || applyOutputPresetToPrefs({
        baseOutputPrefs: outputPrefsBase,
        presetOutputPrefs: selectedSavedOutputPreset.output_prefs
      })
      applyOutputPrefsState(outputPrefs, {
        updateBase: true,
        scheduled: Boolean(schedule?.trim())
      })
      setOutputPresetName(selectedSavedOutputPreset.name)
      message.success(t("watchlists:jobs.form.outputPresetApplied", "Saved preset applied"))
    } catch (err) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.outputPresetsContext", "output presets"),
        fallbackMessage: t(
          "watchlists:jobs.form.outputPresetApplyError",
          "Could not apply output preset."
        ),
        operationLabel: t("watchlists:errors.operation.apply", "apply")
      })
      setPresetMutationError(`${mapped.title} ${mapped.description}`.trim())
      message.error(mapped.title)
    } finally {
      setOutputPresetBusy(null)
    }
  }

  const handleDeleteOutputPreset = async () => {
    if (!selectedSavedOutputPreset) return
    const confirmed = await new Promise<boolean>((resolve) => {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t("watchlists:jobs.form.deleteOutputPresetTitle", "Delete output preset?"),
        content: t(
          "watchlists:jobs.form.deleteOutputPresetDescription",
          "This removes {{name}} for future monitors. Existing monitor settings will not change.",
          { name: selectedSavedOutputPreset.name }
        ),
        okText: t("common:delete", "Delete"),
        okButtonProps: { danger: true },
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => resolve(true),
        onCancel: () => resolve(false)
      })
    })
    if (!confirmed || !isCurrentAccount()) return
    setOutputPresetBusy("delete")
    setPresetMutationError(null)
    try {
      await deleteWatchlistOutputPreset(selectedSavedOutputPreset.id)
      await invalidateWatchlists("output-presets")
      setSelectedOutputPresetId(undefined)
      setOutputPresetName("")
      message.success(t("watchlists:jobs.form.outputPresetDeleted", "Output preset deleted"))
    } catch (err) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.outputPresetsContext", "output presets"),
        fallbackMessage: t(
          "watchlists:jobs.form.outputPresetDeleteError",
          "Could not delete output preset."
        ),
        operationLabel: t("watchlists:errors.operation.delete", "delete")
      })
      setPresetMutationError(`${mapped.title} ${mapped.description}`.trim())
      message.error(mapped.title)
    } finally {
      setOutputPresetBusy(null)
    }
  }

  const handleAudioBriefingToggle = (enabled: boolean) => {
    setAudioBriefingEnabled(enabled)
    if (!enabled) {
      clearAudioTestPreview()
    } else {
      setAudioTestError(null)
    }
  }

  const handleTestAudioSettings = async () => {
    if (!audioBriefingEnabled) return

    const trimmedBackgroundUri = audioBackgroundUri.trim()
    if (!isValidBackgroundAudioUri(trimmedBackgroundUri)) {
      message.error(
        t(
          "watchlists:jobs.form.audioBackgroundTrackInvalid",
          "Background track must start with https://, http://, or file://."
        )
      )
      return
    }

    const parsedVoiceMap = parseAudioVoiceMapForValidation()
    if (parsedVoiceMap === undefined) return

    setAudioTestLoading(true)
    setAudioTestError(null)

    try {
      const audioBuffer = await testWatchlistAudioSettings({
        text: t("watchlists:jobs.form.audioTestSampleText", AUDIO_TEST_SAMPLE_TEXT),
        voice: audioVoice.trim() || DEFAULT_AUDIO_VOICE,
        speed: normalizeAudioSpeed(audioSpeed),
        response_format: "mp3"
      })
      if (!(audioBuffer instanceof ArrayBuffer) || audioBuffer.byteLength === 0) {
        throw new Error("Audio preview did not return playable data.")
      }
      if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
        throw new Error("Audio preview playback is unavailable in this environment.")
      }
      const audioBlob = new Blob([audioBuffer], { type: "audio/mpeg" })
      const nextUrl = URL.createObjectURL(audioBlob)
      setAudioTestUrl((previous) => {
        if (previous && typeof URL.revokeObjectURL === "function") {
          URL.revokeObjectURL(previous)
        }
        return nextUrl
      })
      if (parsedVoiceMap && Object.keys(parsedVoiceMap).length > 0) {
        setShowAdvancedAudioOptions(true)
      }
    } catch (err) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.audioTestContext", "audio sample"),
        fallbackMessage: t(
          "watchlists:jobs.form.audioTestError",
          "Could not generate audio sample. Check voice/speed settings and try again."
        ),
        operationLabel: "generate"
      })
      setAudioTestError(`${mapped.title} ${mapped.description}`.trim())
      setAudioTestUrl((previous) => {
        if (previous && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
          URL.revokeObjectURL(previous)
        }
        return null
      })
    } finally {
      setAudioTestLoading(false)
    }
  }

  const monitorConfigSnapshot = useMemo(
    () =>
      JSON.stringify({
        scope,
        filters,
        requireInclude,
        pendingClusterIds,
        schedule,
        timezone,
        outputTemplateName: outputTemplateName ?? null,
        outputTemplateVersion,
        outputTemplateFormat: outputTemplateFormat ?? null,
        retentionDefaultDuration,
        retentionTemporaryDuration,
        deliveryEmailEnabled,
        deliveryEmailRecipients,
        deliveryEmailSubject,
        deliveryEmailAttachFile,
        deliveryEmailBodyFormat,
        deliveryChatbookEnabled,
        deliveryChatbookTitle,
        deliveryChatbookDescription,
        deliveryChatbookConversationId,
        audioBriefingEnabled,
        audioVoice,
        audioSpeed,
        audioTargetMinutes,
        audioBackgroundUri,
        audioVoiceMapText
      }),
    [
      scope,
      filters,
      requireInclude,
      pendingClusterIds,
      schedule,
      timezone,
      outputTemplateName,
      outputTemplateVersion,
      outputTemplateFormat,
      retentionDefaultDuration,
      retentionTemporaryDuration,
      deliveryEmailEnabled,
      deliveryEmailRecipients,
      deliveryEmailSubject,
      deliveryEmailAttachFile,
      deliveryEmailBodyFormat,
      deliveryChatbookEnabled,
      deliveryChatbookTitle,
      deliveryChatbookDescription,
      deliveryChatbookConversationId,
      audioBriefingEnabled,
      audioVoice,
      audioSpeed,
      audioTargetMinutes,
      audioBackgroundUri,
      audioVoiceMapText
    ]
  )

  // Reset form when modal opens/closes or initialValues change
  useEffect(() => {
    if (open) {
      configBaselineRef.current = null
      setHasUnsavedChanges(false)
      setBaselineSyncToken((token) => token + 1)
      setPresetMutationError(null)
      setAudioTestError(null)
      setAudioTestLoading(false)
      setShowBasicFilters(false)
      setAudioTestUrl((previous) => {
        if (previous && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
          URL.revokeObjectURL(previous)
        }
        return null
      })
      if (initialValues) {
        form.setFieldsValue({
          name: initialValues.name,
          description: initialValues.description || "",
          active: initialValues.active
        })
        setBasicStep("scope")
        setAuthoringMode("advanced")
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_authoring_started",
          surface: "job_form",
          mode: "advanced",
          context: "edit"
        })
        setScope(initialValues.scope || {})
        setFilters(initialValues.job_filters?.filters || [])
        setRequireInclude(
          typeof initialValues.job_filters?.require_include === "boolean"
            ? initialValues.job_filters.require_include
            : null
        )
        setPendingClusterIds([])
        setSchedule(initialValues.schedule_expr || null)
        setTimezone(initialValues.timezone || getDefaultBrowserTimezone())
        setOutputPreset(undefined)
        setSelectedOutputPresetId(undefined)
        setOutputPresetName("")
        applyOutputPrefsState(initialValues.output_prefs, {
          updateBase: true,
          scheduled: Boolean(initialValues.schedule_expr?.trim())
        })
      } else {
        form.resetFields()
        form.setFieldsValue({
          name: "",
          description: "",
          active: true
        })
        setBasicStep("scope")
        setAuthoringMode("basic")
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_authoring_started",
          surface: "job_form",
          mode: "basic",
          context: "create"
        })
        setScope(watchlistId != null ? { all_watchlist_sources: true } : {})
        setFilters([])
        setRequireInclude(null)
        setPendingClusterIds([])
        setSchedule(null)
        setTimezone(getDefaultBrowserTimezone())
        setOutputPreset(undefined)
        setSelectedOutputPresetId(undefined)
        setOutputPresetName("")
        applyOutputPrefsState(null, { updateBase: true, scheduled: false })
      }
    }
  }, [open, initialValues, watchlistId, form, applyOutputPrefsState])

  useEffect(() => {
    if (!open) {
      configBaselineRef.current = null
      return
    }
    if (baselineSyncToken > 0) {
      configBaselineRef.current = monitorConfigSnapshot
    }
    // Capture the hydrated snapshot whenever the hydration effect increments baselineSyncToken.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, baselineSyncToken])

  useEffect(() => {
    return () => {
      if (audioTestUrl && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(audioTestUrl)
      }
    }
  }, [audioTestUrl])

  const handleSubmit = async () => {
    try {
      const values = await form.validateFields()

      // Validate scope
      const hasScope =
        Boolean(scope.all_watchlist_sources) ||
        (scope.sources?.length ?? 0) > 0 ||
        (scope.groups?.length ?? 0) > 0 ||
        (scope.tags?.length ?? 0) > 0

      if (!hasScope) {
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_validation_blocked",
          surface: "job_form",
          rule: "scope_required",
          remediation: "select_scope"
        })
        message.error(t("watchlists:jobs.form.scopeRequired", "Please select at least one feed, group, or tag"))
        return
      }

      const scheduleFrequency = analyzeScheduleFrequency(schedule, MIN_SCHEDULE_INTERVAL_MINUTES)
      if (scheduleFrequency.tooFrequent) {
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_validation_blocked",
          surface: "job_form",
          rule: "schedule_too_frequent",
          remediation: "increase_interval",
          minutes: MIN_SCHEDULE_INTERVAL_MINUTES
        })
        message.error(
          t(
            "watchlists:jobs.form.scheduleTooFrequent",
            "Schedule is too frequent. Minimum interval is every {{minutes}} minutes.",
            { minutes: MIN_SCHEDULE_INTERVAL_MINUTES }
          )
        )
        return
      }

      if (invalidEmailRecipients.length > 0) {
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_validation_blocked",
          surface: "job_form",
          rule: "invalid_email_recipients",
          remediation: "fix_recipients",
          count: invalidEmailRecipients.length
        })
        message.error(
          t(
            "watchlists:jobs.form.emailRecipientsInvalidSubmit",
            "Fix invalid email recipients before saving."
          )
        )
        return
      }

      if (audioBriefingEnabled && !isValidBackgroundAudioUri(audioBackgroundUri)) {
        message.error(
          t(
            "watchlists:jobs.form.audioBackgroundTrackInvalid",
            "Background track must start with https://, http://, or file://."
          )
        )
        return
      }

      let parsedAudioVoiceMap: Record<string, string> | null = null
      if (audioBriefingEnabled) {
        const parsedAudioVoiceMapResult = parseAudioVoiceMapForValidation()
        if (parsedAudioVoiceMapResult === undefined) {
          return
        }
        parsedAudioVoiceMap = parsedAudioVoiceMapResult
      }

      const outputPrefs = buildOutputPrefs({ audioVoiceMap: parsedAudioVoiceMap })

      const jobData: WatchlistJobCreate = toCanonicalWatchlistJobPayload({
        monitorName: values.name,
        description: values.description || undefined,
        active: values.active,
        scope,
        scheduleExpr: schedule,
        timezone,
        templateName: outputTemplateName?.trim() || "",
        templateFormat: outputTemplateFormat,
        templateVersion: outputTemplateVersion || undefined,
        audioEnabled: audioBriefingEnabled,
        audioVoice: audioBriefingEnabled ? audioVoice : undefined,
        targetAudioMinutes: audioBriefingEnabled ? audioTargetMinutes : undefined,
        voiceMap: parsedAudioVoiceMap || undefined,
        emailEnabled: deliveryEmailEnabled,
        emailRecipients: deliveryEmailRecipients,
        chatbookEnabled: deliveryChatbookEnabled,
        chatbookTitle: deliveryChatbookTitle,
        preservedOutputPrefs: outputPrefs,
        jobFilters:
          filters.length > 0 || initialValues?.job_filters || requireInclude !== null
            ? {
                filters,
                ...(requireInclude !== null ? { require_include: requireInclude } : {})
              }
            : undefined,
        watchlistId
      })

      const confirmationItems: string[] = []
      if (deliveryEmailEnabled) {
        confirmationItems.push(
          t(
            "watchlists:jobs.form.confirmationEmail",
            "Email delivery will send each run to {{count}} recipients.",
            {
              count: deliveryEmailRecipients.length
            }
          )
        )
      }
      if (deliveryChatbookEnabled) {
        confirmationItems.push(
          t(
            "watchlists:jobs.form.confirmationChatbook",
            "Chatbook delivery will publish output artifacts on each run."
          )
        )
      }
      if (audioBriefingEnabled) {
        confirmationItems.push(
          t(
            "watchlists:jobs.form.confirmationAudio",
            "Audio briefing will generate on each run ({{voice}}, {{minutes}} min target).",
            {
              voice: audioVoice,
              minutes: audioTargetMinutes
            }
          )
        )
      }

      if (confirmationItems.length > 0) {
        const confirmed = await new Promise<boolean>((resolve) => {
          modal.confirm({
            rootClassName: "watchlists-portal",
            title: t(
              "watchlists:jobs.form.confirmationTitle",
              "Confirm recurring delivery settings"
            ),
            content: (
              <div className="space-y-2">
                <div className="text-sm text-text-muted">
                  {t(
                    "watchlists:jobs.form.confirmationDescription",
                    "Review these recurring actions before saving this monitor."
                  )}
                </div>
                <ul className="list-disc pl-5 space-y-1">
                  {confirmationItems.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ),
            okText: isEditing ? t("common:save", "Save") : t("common:create", "Create"),
            cancelText: t("common:cancel", "Cancel"),
            onOk: () => resolve(true),
            onCancel: () => resolve(false)
          })
        })
        if (!confirmed) return
      }

      if (!isCurrentAccount()) return
      setSubmitting(true)

      if (isEditing && initialValues) {
        await updateWatchlistJob(initialValues.id, {
          ...jobData,
          schedule_expr: jobData.schedule_expr ?? (initialValues.schedule_expr ? null : undefined)
        })
        message.success(t("watchlists:jobs.updated", "Monitor updated"))
      } else {
        const createdJob = await createWatchlistJob(jobData)
        if (
          createdJob?.id != null &&
          pendingClusterIds.length > 0 &&
          typeof subscribeJobToCluster === "function"
        ) {
          await Promise.allSettled(
            pendingClusterIds.map((clusterId) =>
              subscribeJobToCluster(createdJob.id, clusterId)
            )
          )
        }
        message.success(t("watchlists:jobs.created", "Monitor created"))
      }
      if (authoringMode === "basic") {
        void trackWatchlistsPreventionTelemetry({
          type: "watchlists_basic_step_completed",
          surface: "job_form",
          step: "review"
        })
      }
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_authoring_saved",
        surface: "job_form",
        mode: authoringMode,
        context: authoringContext
      })

      if (isCurrentAccount()) {
        configBaselineRef.current = null
        setHasUnsavedChanges(false)
        onSuccess()
      }
    } catch (err) {
      if (err && typeof err === "object" && "errorFields" in err) {
        // Validation error - handled by form
        return
      }
      const validationDetail = extractWatchlistsValidationErrorDetail(err)
      if (validationDetail) {
        const meta = isRecord(validationDetail.meta) ? validationDetail.meta : {}
        const minimumMinutes = toOptionalNumber(meta.minimum_minutes)
        const tValues =
          minimumMinutes != null
            ? { minutes: Math.max(1, Math.round(minimumMinutes)) }
            : undefined
        const localizedMessage = validationDetail.message_key
          ? t(
            validationDetail.message_key,
            validationDetail.message || "Validation failed.",
            tValues
          )
          : validationDetail.message || t("watchlists:jobs.saveError", "Failed to save monitor")
        const localizedRemediation = validationDetail.remediation_key
          ? t(validationDetail.remediation_key, validationDetail.remediation || "", tValues)
          : validationDetail.remediation || ""
        const knownRule = toKnownPreventionRule(validationDetail.rule)
        if (knownRule) {
          void trackWatchlistsPreventionTelemetry({
            type: "watchlists_validation_blocked",
            surface: "job_form",
            rule: knownRule,
            remediation: "server_validation_error"
          })
        }
        const combinedMessage = [localizedMessage, localizedRemediation]
          .map((part) => String(part || "").trim())
          .filter((part) => part.length > 0)
          .join(" ")
        message.error(combinedMessage || t("watchlists:jobs.saveError", "Failed to save monitor"))
        return
      }
      console.error("Form submit error:", err)
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:jobs.form.saveContext", "monitor"),
        fallbackMessage: t("watchlists:jobs.saveError", "Failed to save monitor"),
        operationLabel: t("watchlists:errors.operation.save", "save")
      })
      message.error(`${mapped.title} ${mapped.description}`.trim())
    } finally {
      setSubmitting(false)
    }
  }

  const handleCancel = () => {
    const finishClose = () => {
      configBaselineRef.current = null
      setHasUnsavedChanges(false)
      form.resetFields()
      onClose()
    }
    const isMonitorDirty =
      hasUnsavedChanges ||
      (configBaselineRef.current !== null &&
        monitorConfigSnapshot !== configBaselineRef.current)
    if (isMonitorDirty && typeof modal?.confirm === "function") {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t("watchlists:forms.discardTitle", "Discard unsaved changes?"),
        content: t(
          "watchlists:forms.discardBody",
          "You have unsaved edits in this form. Closing now will discard them."
        ),
        okText: t("watchlists:forms.discardAction", "Discard changes"),
        okButtonProps: { danger: true },
        cancelText: t("watchlists:forms.keepEditing", "Keep editing"),
        onOk: finishClose
      })
      return
    }
    finishClose()
  }

  const retentionUnitOptions = RETENTION_UNITS.map((unit) => ({
    value: unit,
    label: t(
      `watchlists:jobs.form.retentionUnit.${unit}`,
      unit.charAt(0).toUpperCase() + unit.slice(1)
    )
  }))

  const retentionDefaultSeconds = durationToSeconds(retentionDefaultDuration)
  const retentionTemporarySeconds = durationToSeconds(retentionTemporaryDuration)
  const invalidEmailRecipients = findInvalidEmailRecipients(deliveryEmailRecipients)
  const hasAdvancedConfiguration =
    filters.length > 0 ||
    retentionDefaultDuration.value !== null ||
    retentionTemporaryDuration.value !== null ||
    deliveryEmailEnabled ||
    deliveryEmailRecipients.length > 0 ||
    deliveryEmailSubject.trim().length > 0 ||
    deliveryEmailAttachFile !== true ||
    deliveryEmailBodyFormat !== "auto" ||
    deliveryChatbookEnabled ||
    deliveryChatbookTitle.trim().length > 0 ||
    deliveryChatbookDescription.trim().length > 0 ||
    deliveryChatbookConversationId !== null ||
    audioBackgroundUri.trim().length > 0 ||
    audioVoiceMapText.trim().length > 0
  const hasScopeSelection =
    Boolean(scope.all_watchlist_sources) ||
    (scope.sources?.length ?? 0) > 0 ||
    (scope.groups?.length ?? 0) > 0 ||
    (scope.tags?.length ?? 0) > 0
  const hasScheduleSelection = Boolean(schedule && schedule.trim().length > 0)
  const basicStepIndex = Math.max(0, BASIC_STEPS.indexOf(basicStep))
  const watchedNameValue = String(watchedName || "").trim()

  const confidenceChecks = [
    {
      id: "name",
      passed: watchedNameValue.length > 0,
    },
    {
      id: "scope",
      passed: hasScopeSelection,
    },
    {
      id: "schedule",
      passed: hasScheduleSelection,
    },
    {
      id: "delivery",
      passed: invalidEmailRecipients.length === 0,
    },
  ]
  const confidenceCompletedChecks = confidenceChecks.filter((check) => check.passed).length
  const confidenceRisks: ConfidenceRisk[] = []

  if (watchedNameValue.length === 0) {
    confidenceRisks.push({
      id: "name",
      level: "blocking",
      message: t("watchlists:jobs.form.confidenceRiskName", "Add a monitor name.")
    })
  }

  if (!hasScopeSelection) {
    confidenceRisks.push({
      id: "scope",
      level: "blocking",
      message: t(
        "watchlists:jobs.form.confidenceRiskScope",
        "Select at least one feed, group, or tag."
      )
    })
  }

  if (!hasScheduleSelection) {
    confidenceRisks.push({
      id: "schedule",
      level: "warning",
      message: t(
        "watchlists:jobs.form.confidenceRiskSchedule",
        "Schedule is not set; this monitor will only run manually."
      )
    })
  }

  if (invalidEmailRecipients.length > 0) {
    confidenceRisks.push({
      id: "email",
      level: "blocking",
      message: t(
        "watchlists:jobs.form.confidenceRiskEmail",
        "Fix invalid email recipients before saving."
      )
    })
  }

  if (authoringMode === "basic" && hasAdvancedConfiguration) {
    confidenceRisks.push({
      id: "hidden-advanced",
      level: "warning",
      message: t(
        "watchlists:jobs.form.confidenceRiskHiddenAdvanced",
        "Advanced settings are preserved and hidden in Basic mode."
      )
    })
  }

  const confidenceHasBlockingRisk = confidenceRisks.some((risk) => risk.level === "blocking")
  const confidenceStatusLabel = confidenceHasBlockingRisk
    ? t("watchlists:jobs.form.confidenceNeedsAttention", "Needs attention")
    : t("watchlists:jobs.form.confidenceReady", "Ready to save")
  const confidenceStatusColor = confidenceHasBlockingRisk ? "orange" : "green"
  const outputScheduleSummaryText = hasScheduleSelection
    ? t(
      "watchlists:jobs.form.liveSummary.scheduledOutput",
      "Save a text report after each scheduled run"
    )
    : t(
      "watchlists:jobs.form.liveSummary.manualOutput",
      "Save a text report after each manual or test run"
    )
  const deliverySummaryParts: string[] = [
    t("watchlists:jobs.form.liveSummary.deliveryReportsOnly", "Reports (required)")
  ]
  if (deliveryEmailEnabled) {
    deliverySummaryParts.push(
      t(
        "watchlists:jobs.form.liveSummary.deliveryEmail",
        "Deliver by email ({{count}} recipients)",
        {
          count: deliveryEmailRecipients.length
        }
      )
    )
  }
  if (deliveryChatbookEnabled) {
    deliverySummaryParts.push(
      t("watchlists:jobs.form.liveSummary.deliveryChatbook", "Save to Chatbook")
    )
  }
  const deliverySummaryText = deliverySummaryParts.join(" + ")
  const audioSummaryText = audioBriefingEnabled
    ? t(
      "watchlists:jobs.form.liveSummary.audioEnabled",
      "Audio briefing targeting {{minutes}} minutes ({{voice}})",
      {
        voice: audioVoice,
        minutes: audioTargetMinutes
      }
    )
    : t("watchlists:jobs.form.liveSummary.audioDisabled", "Text report only")
  const hasHiddenAdvancedInBasic = authoringMode === "basic" && hasAdvancedConfiguration

  const handleAuthoringModeChange = (nextMode: AuthoringMode) => {
    if (nextMode === authoringMode) return
    if (nextMode === "basic" && hasAdvancedConfiguration) {
      message.info(
        t(
          "watchlists:jobs.form.modeHiddenSettingsNotice",
          "Advanced settings are preserved and will still apply, but they are hidden in Basic mode."
        )
      )
    }
    if (nextMode === "basic") {
      setBasicStep("scope")
    }
    void trackWatchlistsPreventionTelemetry({
      type: "watchlists_authoring_mode_changed",
      surface: "job_form",
      from_mode: authoringMode,
      to_mode: nextMode,
      context: authoringContext
    })
    setAuthoringMode(nextMode)
  }

  const goToBasicStep = (stepId: BasicStepId) => {
    setBasicStep(stepId)
  }

  const handleBasicNext = () => {
    if (basicStep === "scope" && !hasScopeSelection) {
      message.error(
        t("watchlists:jobs.form.scopeRequired", "Please select at least one feed, group, or tag")
      )
      return
    }
    const nextStep = BASIC_STEPS[basicStepIndex + 1]
    if (nextStep) {
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_basic_step_completed",
        surface: "job_form",
        step: basicStep
      })
      setBasicStep(nextStep)
    }
  }

  const handleBasicBack = () => {
    const prevStep = BASIC_STEPS[basicStepIndex - 1]
    if (prevStep) {
      setBasicStep(prevStep)
    }
  }

  const scopeSummary = summarizeScopeCounts(scope, t)
  const scopeSummaryLines = buildScopeTooltipLines(
    scope,
    {
      sources: scopeSourceNamesById,
      groups: scopeGroupNamesById
    },
    t,
    4
  )

  const unmonitoredActiveCount = useMemo(() => {
    if (!isEditing || watchlistId == null || scope.all_watchlist_sources || !scope.sources?.length) {
      return 0
    }
    const draftMonitor = {
      id: initialValues?.id ?? 0,
      name: "",
      active: true,
      scope,
      watchlist_id: watchlistId
    }
    return scopeSources.filter(
      (source) => source.active && findActiveSourceUsage([draftMonitor], source).length === 0
    ).length
  }, [initialValues?.id, isEditing, watchlistId, scope, scopeSources])

  const scopedPreviewCandidates = useMemo(() => {
    if (scope.all_watchlist_sources) return previewCandidates
    const selectedSourceIds = Array.isArray(scope.sources) ? scope.sources : []
    if (selectedSourceIds.length === 0) return previewCandidates
    const allowedSourceIds = new Set(selectedSourceIds)
    return previewCandidates.filter((item) => allowedSourceIds.has(item.source_id))
  }, [previewCandidates, scope.all_watchlist_sources, scope.sources])

  const effectiveRequireInclude =
    requireInclude !== null ? requireInclude : inheritedRequireInclude

  const filterPreviewOutcome = useMemo(
    () =>
      evaluatePreviewItems(scopedPreviewCandidates, filters, {
        requireInclude: effectiveRequireInclude
      }),
    [effectiveRequireInclude, filters, scopedPreviewCandidates]
  )

  const filterPreviewUnavailableReason = useMemo(() => {
    if (previewLoading) return null
    if (!isEditing) {
      return t(
        "watchlists:jobs.form.previewCreateHint",
        "Save this monitor once to load sample candidates for live filter preview."
      )
    }
    if (previewError) return previewError
    return null
  }, [isEditing, previewError, previewLoading, t])

  const filterPreviewSummaryText = useMemo(() => {
    if (previewLoading) {
      return t("watchlists:filters.preview.loading", "Loading sample candidates...")
    }
    if (filterPreviewUnavailableReason) {
      return filterPreviewUnavailableReason
    }
    if (filterPreviewOutcome.dependent) {
      return t("watchlists:filters.dependent", "{{count}} samples depend on the inherited include policy. Choose a policy in Filters to resolve them.", { count: filterPreviewOutcome.dependent })
    }
    return t(
      "watchlists:jobs.form.previewSummary",
      "{{ingestable}} ingestable, {{filtered}} filtered from {{total}} sample items.",
      {
        ingestable: filterPreviewOutcome.ingestable,
        filtered: filterPreviewOutcome.filtered,
        total: filterPreviewOutcome.total
      }
    )
  }, [
    filterPreviewOutcome.dependent,
    filterPreviewOutcome.filtered,
    filterPreviewOutcome.ingestable,
    filterPreviewOutcome.total,
    filterPreviewUnavailableReason,
    previewLoading,
    t
  ])

  const collapseItems = [
    {
      key: "scope",
      label: (
        <span className="font-medium">
          {t("watchlists:jobs.form.scope", "Feeds to Include")}
          <span className="text-danger ml-1">*</span>
        </span>
      ),
      children: (
        <div className="space-y-2">
          {unmonitoredActiveCount > 0 && (
            <Alert
              variant="info"
              data-testid="job-form-unmonitored-feeds-banner"
              action={{
                label: t(
                  "watchlists:jobs.form.switchToAllWatchlistFeeds",
                  "Switch to all feeds in this Watchlist"
                ),
                onClick: () => setScope({ all_watchlist_sources: true }),
                "data-testid": "job-form-switch-to-all-feeds"
              }}
            >
              {t(
                "watchlists:jobs.form.unmonitoredFeedsNotice",
                "{{count}} active feed(s) in this Watchlist are not included in this monitor.",
                { count: unmonitoredActiveCount }
              )}
            </Alert>
          )}
          <ScopeSelector value={scope} onChange={setScope} watchlistId={watchlistId} />
        </div>
      ),
      forceRender: true
    },
    {
      key: "schedule",
      label: (
        <span className="font-medium">
          {t("watchlists:jobs.form.schedule", "Schedule")}
        </span>
      ),
      children: (
        <SchedulePicker
          value={schedule}
          onChange={setSchedule}
          timezone={timezone}
          onTimezoneChange={setTimezone}
        />
      )
    },
    ...(authoringMode === "advanced"
      ? [{
        key: "filters",
        label: (
          <span className="font-medium">
            {t("watchlists:jobs.form.filters", "Filters")}
            {filters.length > 0 && (
              <span className="ml-2 text-text-muted">({filters.length})</span>
            )}
          </span>
        ),
        children: (
          <FilterBuilder
            value={filters}
            onChange={setFilters}
            requireInclude={requireInclude}
            inheritedRequireInclude={inheritedRequireInclude}
            onRequireIncludeChange={setRequireInclude}
            preview={{
              loading: previewLoading,
              unavailableReason: filterPreviewUnavailableReason,
              outcome: filterPreviewOutcome
            }}
          />
        )
      },
      {
        key: "tracked_topics",
        label: (
          <span className="font-medium">
            {t("watchlists:settings.clusters.trackedTopicsTitle", "Tracked topics")}
            {subscribedClusterIds.length > 0 && (
              <span className="ml-2 text-text-muted">({subscribedClusterIds.length})</span>
            )}
          </span>
        ),
        children: (
          <MonitorTrackedTopicsSection
            t={t}
            availableClaimClusters={availableClaimClusters}
            subscribedClusterIds={subscribedClusterIds}
            clusterMutatingIds={clusterMutatingIds}
            onToggleClusterSubscription={(clusterId, checked) =>
              void handleToggleClusterSubscription(clusterId, checked)
            }
          />
        )
      }]
      : []),
    {
      key: "output_prefs",
      label: (
        <span className="font-medium">
          {t("watchlists:jobs.form.outputPrefs", "Output & Delivery")}
        </span>
      ),
      children: (
        <MonitorDeliveryStep
          t={t}
          authoringMode={authoringMode}
          savedOutputPresets={savedOutputPresets}
          selectedSavedOutputPreset={selectedSavedOutputPreset}
          savedOutputPresetsLoading={savedOutputPresetsLoading}
          savedOutputPresetsError={savedOutputPresetsError}
          outputPresetName={outputPresetName}
          onOutputPresetNameChange={setOutputPresetName}
          outputPresetBusy={outputPresetBusy}
          onSavedOutputPresetSelect={handleSavedOutputPresetSelect}
          onApplySavedOutputPreset={handleApplySavedOutputPreset}
          onSaveOutputPreset={handleSaveOutputPreset}
          onUpdateOutputPreset={handleUpdateOutputPreset}
          onDeleteOutputPreset={handleDeleteOutputPreset}
          outputPreset={outputPreset}
          onOutputPresetChange={setOutputPreset}
          onApplyPreset={applyPreset}
          outputTemplateName={outputTemplateName}
          onOutputTemplateNameChange={(value) => {
            setOutputTemplateName(value)
            if (value !== outputTemplateName) setOutputTemplateVersion(null)
          }}
          templateOptions={templateOptions}
          outputTemplateFormat={outputTemplateFormat}
          onOutputTemplateFormatChange={setOutputTemplateFormat}
          retentionDefaultDuration={retentionDefaultDuration}
          onRetentionDefaultDurationChange={setRetentionDefaultDuration}
          retentionDefaultSeconds={retentionDefaultSeconds}
          retentionTemporaryDuration={retentionTemporaryDuration}
          onRetentionTemporaryDurationChange={setRetentionTemporaryDuration}
          retentionTemporarySeconds={retentionTemporarySeconds}
          retentionUnitOptions={retentionUnitOptions}
          deliveryEmailEnabled={deliveryEmailEnabled}
          onDeliveryEmailEnabledChange={setDeliveryEmailEnabled}
          deliveryEmailRecipients={deliveryEmailRecipients}
          onDeliveryEmailRecipientsChange={setDeliveryEmailRecipients}
          invalidEmailRecipients={invalidEmailRecipients}
          deliveryEmailSubject={deliveryEmailSubject}
          onDeliveryEmailSubjectChange={setDeliveryEmailSubject}
          deliveryEmailBodyFormat={deliveryEmailBodyFormat}
          onDeliveryEmailBodyFormatChange={setDeliveryEmailBodyFormat}
          deliveryEmailAttachFile={deliveryEmailAttachFile}
          onDeliveryEmailAttachFileChange={setDeliveryEmailAttachFile}
          deliveryChatbookEnabled={deliveryChatbookEnabled}
          onDeliveryChatbookEnabledChange={setDeliveryChatbookEnabled}
          deliveryChatbookTitle={deliveryChatbookTitle}
          onDeliveryChatbookTitleChange={setDeliveryChatbookTitle}
          deliveryChatbookConversationId={deliveryChatbookConversationId}
          onDeliveryChatbookConversationIdChange={setDeliveryChatbookConversationId}
          deliveryChatbookDescription={deliveryChatbookDescription}
          onDeliveryChatbookDescriptionChange={setDeliveryChatbookDescription}
          audioBriefingEnabled={audioBriefingEnabled}
          onAudioBriefingToggle={handleAudioBriefingToggle}
          audioVoice={audioVoice}
          onAudioVoiceChange={setAudioVoice}
          audioSpeed={audioSpeed}
          onAudioSpeedChange={(value) => setAudioSpeed(normalizeAudioSpeed(value))}
          audioSpeedMin={AUDIO_SPEED_MIN}
          audioSpeedMax={AUDIO_SPEED_MAX}
          audioTargetMinutes={audioTargetMinutes}
          onAudioTargetMinutesChange={(value) =>
            setAudioTargetMinutes(normalizeAudioTargetMinutes(value))
          }
          audioTargetMinutesMin={AUDIO_TARGET_MINUTES_MIN}
          audioTargetMinutesMax={AUDIO_TARGET_MINUTES_MAX}
          audioTestLoading={audioTestLoading}
          audioTestError={audioTestError}
          audioTestUrl={audioTestUrl}
          onTestAudioSettings={handleTestAudioSettings}
          showAdvancedAudioOptions={showAdvancedAudioOptions}
          onToggleAdvancedAudioOptions={() => setShowAdvancedAudioOptions((previous) => !previous)}
          audioBackgroundUri={audioBackgroundUri}
          onAudioBackgroundUriChange={setAudioBackgroundUri}
          audioVoiceMapText={audioVoiceMapText}
          onAudioVoiceMapTextChange={setAudioVoiceMapText}
          defaultAudioVoice={DEFAULT_AUDIO_VOICE}
        />
      )
    }
  ]

  const basicStepOptions: Array<{ id: BasicStepId; label: string }> = [
    { id: "scope", label: t("watchlists:jobs.form.steps.scope", "Scope") },
    { id: "schedule", label: t("watchlists:jobs.form.steps.schedule", "Schedule") },
    { id: "output", label: t("watchlists:jobs.form.steps.output", "Output") },
    { id: "review", label: t("watchlists:jobs.form.steps.review", "Review") }
  ]

  const basicStepToCollapseKey: Record<Exclude<BasicStepId, "review">, string> = {
    scope: "scope",
    schedule: "schedule",
    output: "output_prefs"
  }
  const activeBasicCollapseItem =
    basicStep === "review"
      ? null
      : collapseItems.find((item) => item.key === basicStepToCollapseKey[basicStep])

  return (
    <Drawer
      rootClassName="watchlists-portal"
      title={
        isEditing
          ? t("watchlists:jobs.editJob", "Edit Monitor")
          : t("watchlists:jobs.addJob", "Add Monitor")
      }
      open={open}
      onClose={handleCancel}
      size={isConstrained ? "100%" : 880}
      destroyOnHidden
      data-testid="job-form-modal"
      footer={
        <div className="flex items-center justify-end gap-2">
          <Button onClick={handleCancel}>
            {t("common:cancel", "Cancel")}
          </Button>
          <Button
            type="primary"
            loading={submitting}
            onClick={() => void handleSubmit()}
          >
            {isEditing ? t("common:save", "Save") : t("common:create", "Create")}
          </Button>
        </div>
      }
    >
      <Form
        form={form}
        layout="vertical"
        className="mt-2"
        onValuesChange={() => setHasUnsavedChanges(true)}
      >
        <div className="mb-3 rounded-lg border border-border bg-surface2/40 px-3 py-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-xs font-medium text-text">
                {t("watchlists:jobs.form.modeLabel", "Setup mode")}
              </div>
              <div className="text-xs text-text-muted">
                {authoringMode === "basic"
                  ? t(
                    "watchlists:jobs.form.modeHelpBasic",
                    "Basic mode hides optional filters and delivery fine-tuning so you can set up a monitor faster."
                  )
                  : t(
                    "watchlists:jobs.form.modeHelpAdvanced",
                    "Advanced mode exposes all scheduling, filtering, retention, and delivery controls."
                  )}
              </div>
            </div>
            <Radio.Group
              value={authoringMode}
              onChange={(event) => handleAuthoringModeChange(event.target.value as AuthoringMode)}
              optionType="button"
              buttonStyle="solid"
              size="small"
            >
              <Radio.Button
                value="basic"
                data-testid="job-form-mode-basic"
                className={
                  authoringMode !== "basic"
                    ? "dark:!bg-surface2 dark:!text-text dark:!border-border"
                    : undefined
                }
              >
                {t("watchlists:jobs.form.modeBasic", "Basic")}
              </Radio.Button>
              <Radio.Button
                value="advanced"
                data-testid="job-form-mode-advanced"
                className={
                  authoringMode !== "advanced"
                    ? "dark:!bg-surface2 dark:!text-text dark:!border-border"
                    : undefined
                }
              >
                {t("watchlists:jobs.form.modeAdvanced", "Advanced")}
              </Radio.Button>
            </Radio.Group>
          </div>
          {authoringMode === "basic" && hasAdvancedConfiguration && (
            <div className="mt-1.5 text-xs text-text-muted">
              {t(
                "watchlists:jobs.form.modeHiddenSettingsNotice",
                "Advanced settings are preserved and will still apply, but they are hidden in Basic mode."
              )}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-x-4 sm:grid-cols-[1fr_auto]">
          <Form.Item
            name="name"
            label={t("watchlists:jobs.form.name", "Name")}
            rules={[
              {
                required: true,
                message: t("watchlists:jobs.form.nameRequired", "Please enter a name")
              },
              {
                max: 200,
                message: t("watchlists:jobs.form.nameTooLong", "Name must be less than 200 characters")
              }
            ]}
          >
            <Input
              placeholder={t("watchlists:jobs.form.namePlaceholder", "e.g., Daily Tech News")}
            />
          </Form.Item>

          <Form.Item
            name="active"
            label={t("watchlists:jobs.form.active", "Active")}
            valuePropName="checked"
          >
            <Switch />
          </Form.Item>
        </div>

        <Form.Item
          name="description"
          label={t("watchlists:jobs.form.description", "Description")}
        >
          <Input.TextArea
            placeholder={t(
              "watchlists:jobs.form.descriptionPlaceholder",
              "Optional description of what this monitor does"
            )}
            rows={2}
          />
        </Form.Item>
      </Form>

      <MonitorLiveSummaryCard
        t={t}
        watchedName={watchedName}
        scopeSummary={scopeSummary}
        schedule={schedule}
        filtersCount={filters.length}
        scopeSummaryLines={scopeSummaryLines}
        filterPreviewSummaryText={filterPreviewSummaryText}
        outputScheduleSummaryText={outputScheduleSummaryText}
        outputTemplateName={outputTemplateName}
        deliverySummaryText={deliverySummaryText}
        audioSummaryText={audioSummaryText}
        hasHiddenAdvancedInBasic={hasHiddenAdvancedInBasic}
      />

      <MonitorConfidencePanel
        t={t}
        confidenceStatusColor={confidenceStatusColor}
        confidenceStatusLabel={confidenceStatusLabel}
        confidenceCompletedChecks={confidenceCompletedChecks}
        totalConfidenceChecks={confidenceChecks.length}
        confidenceRisks={confidenceRisks}
      />

      {authoringMode === "advanced" ? (
        <Collapse
          items={collapseItems}
          defaultActiveKey={["scope"]}
          className="mt-4"
          expandIconPlacement="end"
        />
      ) : (
        <MonitorBasicStepper
          t={t}
          basicStep={basicStep}
          basicStepIndex={basicStepIndex}
          basicStepOptions={basicStepOptions}
          activeBasicCollapseItem={activeBasicCollapseItem ?? null}
          onGoToBasicStep={goToBasicStep}
          onBasicBack={handleBasicBack}
          onBasicNext={handleBasicNext}
          showBasicFilters={showBasicFilters}
          onToggleBasicFilters={() => setShowBasicFilters((prev) => !prev)}
          filters={filters}
          onFiltersChange={setFilters}
          requireInclude={requireInclude}
          inheritedRequireInclude={inheritedRequireInclude}
          onRequireIncludeChange={setRequireInclude}
          previewLoading={previewLoading}
          filterPreviewUnavailableReason={filterPreviewUnavailableReason}
          filterPreviewOutcome={filterPreviewOutcome}
          scopeSummary={scopeSummary}
          schedule={schedule}
          outputScheduleSummaryText={outputScheduleSummaryText}
          outputTemplateName={outputTemplateName}
          audioBriefingEnabled={audioBriefingEnabled}
          deliverySummaryText={deliverySummaryText}
          hasHiddenAdvancedInBasic={hasHiddenAdvancedInBasic}
        />
      )}
    </Drawer>
  )
}
