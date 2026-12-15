import { PERSONA_VIDEO_MAX_BYTES, PersonaVisualAssetError } from "@/services/persona-visual-assets"
import { fetchPersonaVisualJson, PersonaVisualApiError } from "@/services/persona-visuals"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { PathOrUrl } from "@/services/tldw/openapi-guard"

export type PersonaVideoCreatorCapability = {
  creator_enabled: boolean
  blockers: string[]
}

export type PersonaVideoConversionSource = {
  source_id: string
  source_kind: "video" | "dsh_pet"
  sha256: string
  byte_size: number
  expires_at: string
}

export type PersonaVideoConversionControls = {
  key_color: string | null
  tolerance: number
  spill_suppression: number
  crop_x: number
  crop_y: number
  crop_width: number
  crop_height: number
  scale: number
  baseline: number
}

export type PersonaVideoConversionMedia = {
  width: number
  height: number
  duration_ms: number
  byte_size?: number
}

export type PersonaVideoMotionRange = {
  motion_start_ratio: number
  motion_end_ratio: number
}

type PersonaVideoArchiveReview = {
  warnings: string[]
  entries: {
    state: string
    source: string
    label?: string
    weight: number
    mirror_safe: boolean
    movement?: PersonaVideoMotionRange
    normalization?: PersonaVideoConversionMedia & { key_color: string | null }
  }[]
  clamps?: { state: string; requested: PersonaVideoMotionRange; applied: PersonaVideoMotionRange }[]
  ignored_fields?: string[]
  first_size_hint?: number | null
}

export type PersonaVideoAnalysisResult = {
  controls: PersonaVideoConversionControls
  confidence: number
  requires_manual_confirmation: boolean
  sample_timestamps_ms: number[]
  media: PersonaVideoConversionMedia
  archive?: PersonaVideoArchiveReview
}

export type PersonaVideoPreviewResult = {
  generation: number
  before_url: string
  after_url: string
  clip_url: string
  media: PersonaVideoConversionMedia
  warnings: string[]
  archive?: PersonaVideoArchiveReview
}

export type PersonaVideoPublishResult = {
  pack_id: string
  review_id: string
  fingerprint: string
  version: number
}

type ConversionResults = {
  analyze: PersonaVideoAnalysisResult
  preview: PersonaVideoPreviewResult
  publish: PersonaVideoPublishResult
}

export type PersonaVideoConversionOperation = keyof ConversionResults
export type PersonaVideoConversionJob = {
  [Operation in PersonaVideoConversionOperation]: {
    job_id: number
    status: string
    operation: Operation
    result?: ConversionResults[Operation] | null
    error_code?: string | null
  }
}[PersonaVideoConversionOperation]

type PersonaVideoReviewJob = {
  job_id: number
  status: string
  operation: "review"
  result?: PersonaVideoPublishResult | null
  error_code?: string | null
}

const activeJobStatuses = new Set(["queued", "processing", "running"])
const retryableJobStatuses = new Set(["failed", "cancelled", "quarantined"])
export const isPersonaVideoJobActive = (job: { status: string } | null) =>
  Boolean(job && activeJobStatuses.has(job.status))
export const isPersonaVideoJobRetryable = (job: { status: string } | null) =>
  Boolean(job && retryableJobStatuses.has(job.status))

export function waitForPersonaVideoJobPoll(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      window.clearTimeout(timer)
      signal.removeEventListener("abort", finish)
      resolve()
    }
    const timer = window.setTimeout(finish, 750)
    signal.addEventListener("abort", finish, { once: true })
    if (signal.aborted) finish()
  })
}

type PreviewParameters = {
  controls: PersonaVideoConversionControls
  generation: number
}

type PublishParameters = PreviewParameters & {
  title: string
  preview_job_id: number
  confirmed: boolean
  retain_source: boolean
}

export type PersonaVideoPreviewAsset = "before" | "after" | "clip"

const conversionPath = (personaId: string) =>
  "/api/v1/persona/profiles/" + encodeURIComponent(personaId) + "/visual-conversions"

const sourcePath = (personaId: string, sourceId: string) =>
  conversionPath(personaId) + "/sources/" + encodeURIComponent(sourceId)

const jobPath = (personaId: string, jobId: number) =>
  conversionPath(personaId) + "/jobs/" + jobId

export function getPersonaVideoCreatorCapability(signal: AbortSignal) {
  return fetchPersonaVisualJson<PersonaVideoCreatorCapability>("/api/v1/persona/visuals/video-capability", {
    signal,
    suppressBackendUnavailableEvent: true
  })
}

export function stagePersonaVideoSource(personaId: string, file: File, signal: AbortSignal) {
  const body = new FormData()
  body.append("file", file)
  return fetchPersonaVisualJson<PersonaVideoConversionSource>(conversionPath(personaId) + "/sources", {
    method: "POST",
    body,
    signal
  })
}

export function analyzePersonaVideoSource(personaId: string, sourceId: string, signal: AbortSignal) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(sourcePath(personaId, sourceId) + "/analyze", {
    method: "POST",
    signal
  })
}

export function previewPersonaVideoSource(
  personaId: string,
  sourceId: string,
  body: PreviewParameters,
  signal: AbortSignal
) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(sourcePath(personaId, sourceId) + "/previews", {
    method: "POST",
    body,
    signal
  })
}

export function publishPersonaVideoPack(
  personaId: string,
  sourceId: string,
  body: PublishParameters,
  signal: AbortSignal
) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(sourcePath(personaId, sourceId) + "/jobs", {
    method: "POST",
    body,
    signal
  })
}

export function getPersonaVideoJob(personaId: string, jobId: number, signal: AbortSignal) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(jobPath(personaId, jobId), { signal })
}

export function cancelPersonaVideoJob(personaId: string, jobId: number, signal?: AbortSignal) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(jobPath(personaId, jobId) + "/cancel", {
    method: "POST",
    signal
  })
}

export function retryPersonaVideoJob(personaId: string, jobId: number, signal: AbortSignal) {
  return fetchPersonaVisualJson<PersonaVideoConversionJob>(jobPath(personaId, jobId) + "/retry", {
    method: "POST",
    signal
  })
}

export async function reviewPersonaVideoPack(
  personaId: string, packId: string, expectedVersion: number, signal: AbortSignal
): Promise<PersonaVideoPublishResult> {
  const reviewPath = `/api/v1/persona/profiles/${encodeURIComponent(personaId)}/visual-packs/${encodeURIComponent(packId)}/video-review-jobs`
  const requireReviewJob = (job: PersonaVideoReviewJob, expectedJobId = job?.job_id) => {
    if (job?.operation !== "review" || job.job_id !== expectedJobId || !Number.isSafeInteger(job.job_id) || job.job_id < 1) {
      throw new PersonaVisualApiError("Invalid video review Job")
    }
    return job
  }
  let job = requireReviewJob(await fetchPersonaVisualJson<PersonaVideoReviewJob>(reviewPath, {
    method: "POST", body: { expected_version: expectedVersion }, signal
  }))
  if (isPersonaVideoJobRetryable(job)) {
    signal.throwIfAborted()
    job = requireReviewJob(await fetchPersonaVisualJson<PersonaVideoReviewJob>(jobPath(personaId, job.job_id) + "/retry", {
      method: "POST", signal
    }))
  }
  const jobId = job.job_id
  while (isPersonaVideoJobActive(job)) {
    await waitForPersonaVideoJobPoll(signal)
    signal.throwIfAborted()
    job = requireReviewJob(await fetchPersonaVisualJson<PersonaVideoReviewJob>(jobPath(personaId, jobId), { signal }), jobId)
  }
  const result = job.result
  if (job.status !== "completed" || result?.pack_id !== packId || result.version !== expectedVersion) {
    throw new PersonaVisualApiError("Video review failed", { detail: job.error_code })
  }
  return result
}

const PREVIEW_PNG_MAX_BYTES = 16 * 1024 * 1024
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const WEBM_SIGNATURE = [0x1a, 0x45, 0xdf, 0xa3]

export async function fetchPersonaVideoPreviewAsset(
  personaId: string,
  jobId: number,
  asset: PersonaVideoPreviewAsset,
  signal: AbortSignal
): Promise<Blob> {
  const clip = asset === "clip"
  const maxBytes = clip ? PERSONA_VIDEO_MAX_BYTES : PREVIEW_PNG_MAX_BYTES
  // Construct the scoped asset route so server-provided URLs never become browser sources.
  const path = jobPath(personaId, jobId) + "/assets/" + asset
  const response = await tldwClient.fetchWithAuth(path as PathOrUrl, {
    responseType: "arrayBuffer",
    maxResponseBytes: maxBytes,
    signal
  })
  signal.throwIfAborted()
  if (!response.ok || !(response.data instanceof ArrayBuffer)) {
    throw new PersonaVisualAssetError("asset_fetch_failed")
  }
  const bytes = response.data
  if (bytes.byteLength > maxBytes) throw new PersonaVisualAssetError("asset_too_large")
  const signature = clip ? WEBM_SIGNATURE : PNG_SIGNATURE
  const header = new Uint8Array(bytes, 0, Math.min(bytes.byteLength, signature.length))
  if (!signature.every((byte, index) => byte === header[index])) {
    throw new PersonaVisualAssetError("asset_mime_mismatch")
  }
  return new Blob([bytes], { type: clip ? "video/webm" : "image/png" })
}
