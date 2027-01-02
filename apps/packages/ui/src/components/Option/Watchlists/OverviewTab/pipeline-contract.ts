import type {
  JobScope,
  WatchlistAudioCast,
  WatchlistJobCreate,
  WatchlistOutputCreate
} from "@/types/watchlists"
import {
  resolveQuickSetupSchedule,
  type WatchlistCadenceDraft,
  type QuickSetupSchedulePreset
} from "./quick-setup"
import {
  formatScheduleTimeValue,
  normalizeWeekdayToken,
  type ScheduleIntervalUnit,
  type WeekdayToken
} from "../JobsTab/schedule-utils"
import { normalizeWatchlistTemplateName } from "../shared/templateNames"
import {
  toCanonicalWatchlistJobPayload,
  type BriefingSetupDraft,
  type WatchlistProgramFormat
} from "../shared/briefing-contract"

export {
  BRIEFING_PIPELINE_VERSION,
  DEFAULT_BRIEFING_AUDIO_TARGET_MINUTES,
  DEFAULT_BRIEFING_SELECTION_MAX_ITEMS,
  WATCHLIST_PROGRAM_FORMATS,
  buildBriefingPipelineContract,
  normalizeLegacyBriefingContract,
  toCanonicalWatchlistJobPayload
} from "../shared/briefing-contract"
export type {
  BriefingPipelineContractV1,
  BriefingSetupDraft,
  NormalizedLegacyBriefingContract,
  WatchlistProgramFormat
} from "../shared/briefing-contract"

export interface BriefingPipelineDraft {
  monitorName: string
  sourceIds: number[]
  allWatchlistSources?: boolean
  availableSourceIds?: number[]
  active?: boolean
  schedulePreset: QuickSetupSchedulePreset
  scheduleCadence?: WatchlistCadenceDraft
  scheduleExpr?: string | null
  timezone?: string
  createScheduledOutput?: boolean
  templateName: string
  templateFormat?: "md" | "html"
  templateVersion?: number
  includeAudio: boolean
  audioVoice?: string
  audioCast?: WatchlistAudioCast
  voiceMap?: Record<string, string>
  targetAudioMinutes?: number
  emailRecipients?: string[]
  createChatbook?: boolean
  chatbookTitle?: string
  selectionMode?: BriefingSetupDraft["selectionMode"]
  maxItems?: number
  programFormat?: WatchlistProgramFormat
  outcomeNoun?: "briefing" | "episode"
  showName?: string
  premise?: string
  audience?: string
  tone?: string
  episodeTitlePattern?: string
  customInstructions?: string
  showNotes?: boolean
  audioLanguage?: string
  audioProvider?: string
  audioModel?: string
  preservedOutputPrefs?: BriefingSetupDraft["preservedOutputPrefs"]
}

export interface PipelineValidationResult {
  valid: boolean
  errors: string[]
}

export interface PipelineReviewSummary {
  scheduleLabel: string
  artifacts: string[]
  deliveries: string[]
}

export interface PipelineOutputTestOptions {
  externalDelivery: boolean
  audioSampleSeconds: 60 | null
}

export interface PipelineScheduleLabelCopy {
  manual?: string
  hourly?: string
  dailyPreset?: string
  weekdaysPreset?: string
  advanced?: (cron: string) => string
  interval?: (value: number, unit: ScheduleIntervalUnit) => string
  daily?: (time: string) => string
  weekdays?: (time: string) => string
  weekly?: (weekday: string, time: string) => string
  weekdayLabels?: Partial<Record<WeekdayToken, string>>
}

export interface PipelineReviewSummaryCopy {
  schedule?: PipelineScheduleLabelCopy
  textBriefing?: string
  audioBriefing?: string
  email?: string
  chatbook?: string
  inAppReports?: string
}

const SCHEDULE_LABELS: Record<QuickSetupSchedulePreset, string> = {
  none: "Manual only",
  hourly: "Hourly",
  daily: "Daily at 08:00",
  weekdays: "Weekdays at 08:00"
}

const WEEKDAY_LABELS: Record<WeekdayToken, string> = {
  SUN: "Sunday",
  MON: "Monday",
  TUE: "Tuesday",
  WED: "Wednesday",
  THU: "Thursday",
  FRI: "Friday",
  SAT: "Saturday"
}

const normalizeRecipients = (value: string[] | undefined): string[] => {
  if (!Array.isArray(value)) return []
  return value
    .map((entry) => String(entry || "").trim())
    .filter((entry) => entry.length > 0)
}

const formatPresetScheduleLabel = (
  preset: QuickSetupSchedulePreset,
  copy: PipelineScheduleLabelCopy = {}
): string => {
  if (preset === "none") return copy.manual || SCHEDULE_LABELS.none
  if (preset === "hourly") return copy.hourly || SCHEDULE_LABELS.hourly
  if (preset === "weekdays") return copy.weekdaysPreset || SCHEDULE_LABELS.weekdays
  return copy.dailyPreset || SCHEDULE_LABELS.daily
}

const formatCustomCronLabel = (
  cron: string,
  copy: PipelineScheduleLabelCopy = {}
): string => {
  if (copy.advanced) return copy.advanced(cron)
  return cron ? `Custom cron: ${cron}` : "Custom cron"
}

const formatScheduleCadenceLabel = (
  cadence: WatchlistCadenceDraft | undefined,
  fallback: QuickSetupSchedulePreset,
  copy: PipelineScheduleLabelCopy = {}
): string => {
  if (!cadence) return formatPresetScheduleLabel(fallback, copy)
  if (cadence.kind === "manual") return copy.manual || SCHEDULE_LABELS.none
  if (cadence.kind === "advanced") {
    const cron = String(cadence.cron || "").trim()
    return formatCustomCronLabel(cron, copy)
  }
  if (cadence.kind === "interval") {
    const value = Math.max(1, Math.floor(Number(cadence.every) || 1))
    const unit: ScheduleIntervalUnit =
      cadence.unit === "minute" || cadence.unit === "minutes" ? "minutes" : "hours"
    if (copy.interval) return copy.interval(value, unit)
    const unitLabel = unit === "minutes" ? "minute" : "hour"
    return `Every ${value} ${unitLabel}${value === 1 ? "" : "s"}`
  }
  const time = formatScheduleTimeValue("time" in cadence ? cadence.time : undefined)
  if (cadence.kind === "daily") return copy.daily ? copy.daily(time) : `Daily at ${time}`
  if (cadence.kind === "weekdays") {
    return copy.weekdays ? copy.weekdays(time) : `Weekdays at ${time}`
  }
  const weekday =
    copy.weekdayLabels?.[normalizeWeekdayToken(cadence.weekday)] ||
    WEEKDAY_LABELS[normalizeWeekdayToken(cadence.weekday)]
  return copy.weekly ? copy.weekly(weekday, time) : `Weekly on ${weekday} at ${time}`
}

const normalizeSourceIds = (ids: readonly number[] | undefined): number[] =>
  Array.from(
    new Set(
      (Array.isArray(ids) ? ids : [])
        .map((id) => Number(id))
        .filter((id) => Number.isFinite(id) && id > 0)
    )
  )

const resolvePipelineScope = (draft: BriefingPipelineDraft): JobScope => {
  if (draft.allWatchlistSources === true) {
    return { all_watchlist_sources: true }
  }
  if (draft.allWatchlistSources === false) {
    return { sources: draft.sourceIds }
  }
  const availableIds = normalizeSourceIds(draft.availableSourceIds)
  if (availableIds.length > 0) {
    const selectedIds = normalizeSourceIds(draft.sourceIds)
    const selectedSet = new Set(selectedIds)
    if (selectedSet.size === availableIds.length && availableIds.every((id) => selectedSet.has(id))) {
      return { all_watchlist_sources: true }
    }
  }
  return { sources: draft.sourceIds }
}

export const validateBriefingPipelineDraft = (
  draft: BriefingPipelineDraft
): PipelineValidationResult => {
  const errors: string[] = []
  if (String(draft.monitorName || "").trim().length === 0) {
    errors.push("monitorName")
  }
  if (
    !draft.allWatchlistSources &&
    (!Array.isArray(draft.sourceIds) || draft.sourceIds.length === 0)
  ) {
    errors.push("sourceIds")
  }
  if (String(draft.templateName || "").trim().length === 0) {
    errors.push("templateName")
  }
  if (draft.includeAudio && String(draft.audioVoice || "").trim().length === 0) {
    errors.push("audioVoice")
  }
  if (draft.includeAudio) {
    const minutes = Number(draft.targetAudioMinutes)
    if (!Number.isFinite(minutes) || minutes <= 0) {
      errors.push("targetAudioMinutes")
    }
  }
  return {
    valid: errors.length === 0,
    errors
  }
}

export const toPipelineJobCreatePayload = (
  draft: BriefingPipelineDraft
): WatchlistJobCreate => {
  const rawScheduleExpr = String(draft.scheduleExpr ?? "").trim()
  const schedule = draft.scheduleCadence
    ? resolveQuickSetupSchedule(draft.scheduleCadence)
    : rawScheduleExpr
      ? {
          schedule_expr: rawScheduleExpr,
          timezone: draft.timezone
        }
      : resolveQuickSetupSchedule(draft.schedulePreset)
  const recipients = normalizeRecipients(draft.emailRecipients)
  const templateVersionNum = Number(draft.templateVersion)
  const normalizedTemplateVersion =
    Number.isFinite(templateVersionNum) && templateVersionNum > 0
      ? templateVersionNum
      : undefined
  const templateFormat =
    draft.templateFormat === "html" || draft.templateFormat === "md"
      ? draft.templateFormat
      : undefined
  const normalizedAudioVoice = String(draft.audioVoice || "").trim() || undefined
  const templateName = normalizeWatchlistTemplateName(draft.templateName)

  return toCanonicalWatchlistJobPayload({
    monitorName: String(draft.monitorName || "").trim(),
    scope: resolvePipelineScope(draft),
    active: draft.active ?? true,
    scheduleExpr: schedule.schedule_expr,
    timezone: schedule.timezone,
    selectionMode: draft.selectionMode,
    maxItems: draft.maxItems,
    programFormat: draft.programFormat,
    outcomeNoun: draft.outcomeNoun,
    showName: draft.showName,
    premise: draft.premise,
    audience: draft.audience,
    tone: draft.tone,
    episodeTitlePattern: draft.episodeTitlePattern,
    customInstructions: draft.customInstructions,
    templateName,
    templateFormat,
    templateVersion: normalizedTemplateVersion,
    showNotes: draft.showNotes,
    audioEnabled: draft.includeAudio,
    audioVoice: draft.includeAudio ? normalizedAudioVoice : undefined,
    audioCast: draft.includeAudio ? draft.audioCast : undefined,
    voiceMap: draft.includeAudio ? draft.voiceMap : undefined,
    targetAudioMinutes: draft.includeAudio ? Number(draft.targetAudioMinutes) : undefined,
    audioLanguage: draft.audioLanguage,
    audioProvider: draft.audioProvider,
    audioModel: draft.audioModel,
    emailEnabled: recipients.length > 0,
    emailRecipients: recipients,
    chatbookEnabled: Boolean(draft.createChatbook),
    chatbookTitle: draft.createChatbook
      ? String(draft.chatbookTitle || "").trim() || "Watchlists Briefing"
      : undefined,
    preservedOutputPrefs: draft.preservedOutputPrefs
  })
}

export const toPipelineTestJobCreatePayload = (
  draft: BriefingPipelineDraft,
  options: PipelineOutputTestOptions
): WatchlistJobCreate => {
  const payload = toPipelineJobCreatePayload({ ...draft, active: false })
  const contract = payload.output_prefs?.briefing_pipeline
  if (!contract) return payload

  if (contract.audio.enabled && options.audioSampleSeconds) {
    contract.audio.target_minutes = Math.max(
      1,
      Math.ceil(options.audioSampleSeconds / 60)
    )
  }
  if (!options.externalDelivery) {
    contract.delivery.email = {
      ...contract.delivery.email,
      enabled: false,
      recipients: []
    }
    contract.delivery.chatbook = {
      ...contract.delivery.chatbook,
      enabled: false
    }
  }
  return payload
}

export const toPipelineOutputCreatePayload = (
  runId: number,
  draft: BriefingPipelineDraft,
  itemIds?: number[],
  testOptions?: PipelineOutputTestOptions
): WatchlistOutputCreate => {
  const recipients = normalizeRecipients(draft.emailRecipients)
  const templateFormat =
    draft.templateFormat === "html" || draft.templateFormat === "md"
      ? draft.templateFormat
      : undefined
  const templateName = normalizeWatchlistTemplateName(draft.templateName)
  const payload: WatchlistOutputCreate = {
    run_id: runId,
    item_ids: itemIds,
    type: "briefing_markdown",
    ...(templateFormat ? { format: templateFormat } : {}),
    template_name: templateName
  }

  if (Number.isFinite(Number(draft.templateVersion)) && Number(draft.templateVersion) > 0) {
    payload.template_version = Number(draft.templateVersion)
  }

  if (draft.includeAudio) {
    const normalizedAudioVoice = String(draft.audioVoice || "").trim() || undefined
    payload.generate_audio = true
    if (normalizedAudioVoice) payload.audio_voice = normalizedAudioVoice
    if (draft.audioCast) payload.audio_cast = draft.audioCast
    if (draft.voiceMap) payload.voice_map = draft.voiceMap
    const targetAudioMinutes = testOptions?.audioSampleSeconds
      ? Math.max(1, Math.ceil(testOptions.audioSampleSeconds / 60))
      : Number(draft.targetAudioMinutes)
    if (Number.isFinite(targetAudioMinutes) && targetAudioMinutes > 0) {
      payload.target_audio_minutes = targetAudioMinutes
    }
    payload.metadata = {
      audio: {
        enabled: true,
        voice: normalizedAudioVoice || null,
        ...(draft.audioCast ? { speaker_count: draft.audioCast.speaker_count } : {}),
        target_minutes: targetAudioMinutes
      },
      ...(testOptions ? { test: testOptions } : {})
    }
  }

  if (testOptions && !payload.metadata) {
    payload.metadata = { test: testOptions }
  }

  if (recipients.length > 0 || draft.createChatbook) {
    payload.deliveries = {
      email:
        recipients.length > 0
          ? {
              recipients
            }
          : undefined,
      chatbook: draft.createChatbook
        ? {
            enabled: true,
            title: String(draft.chatbookTitle || "").trim() || "Watchlists Briefing"
          }
        : undefined
    }
  }

  if (testOptions && !testOptions.externalDelivery) {
    delete payload.deliveries
  }

  return payload
}

export const buildPipelineReviewSummary = (
  draft: BriefingPipelineDraft,
  copy: PipelineReviewSummaryCopy = {}
): PipelineReviewSummary => {
  const rawScheduleExpr = String(draft.scheduleExpr ?? "").trim()
  const artifacts = [copy.textBriefing || "Text briefing"]
  if (draft.includeAudio) artifacts.push(copy.audioBriefing || "Audio briefing")

  const deliveries: string[] = []
  if (normalizeRecipients(draft.emailRecipients).length > 0) deliveries.push(copy.email || "Email")
  if (draft.createChatbook) deliveries.push(copy.chatbook || "Chatbook")
  if (deliveries.length === 0) deliveries.push(copy.inAppReports || "In-app reports")

  return {
    scheduleLabel: draft.scheduleCadence
      ? formatScheduleCadenceLabel(draft.scheduleCadence, draft.schedulePreset, copy.schedule)
      : rawScheduleExpr
        ? formatCustomCronLabel(rawScheduleExpr, copy.schedule)
        : formatPresetScheduleLabel(draft.schedulePreset, copy.schedule),
    artifacts,
    deliveries
  }
}
