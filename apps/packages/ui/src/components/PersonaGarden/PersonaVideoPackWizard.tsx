import React from "react"
import { Alert, Button, Checkbox, Input, Modal } from "antd"
import { useTranslation } from "react-i18next"

import {
  analyzePersonaVideoSource,
  cancelPersonaVideoJob,
  getPersonaVideoCreatorCapability,
  getPersonaVideoJob,
  previewPersonaVideoSource,
  publishPersonaVideoPack,
  retryPersonaVideoJob,
  stagePersonaVideoSource,
  type PersonaVideoAnalysisResult,
  type PersonaVideoConversionControls,
  type PersonaVideoConversionJob,
  type PersonaVideoConversionMedia,
  type PersonaVideoConversionOperation,
  type PersonaVideoCreatorCapability,
  type PersonaVideoMotionRange,
  type PersonaVideoPublishResult
} from "@/services/persona-video-conversions"
import { PersonaVisualApiError } from "@/services/persona-visuals"
import { PERSONA_VISUAL_BUILTIN_STATES } from "@/types/persona-visuals"

import { PersonaVideoPreview } from "./PersonaVideoPreview"
import {
  hasValidPersonaVideoControls,
  initialPersonaVideoWizardState,
  reducePersonaVideoWizard
} from "./personaVideoWizardState"

type CreatorProps = {
  personaId: string
  onOpenDraft: (result: PersonaVideoPublishResult) => Promise<boolean>
}

const sourceAccept = ".webm,.mp4,.mov,.zip,.tgz,.tar.gz"
const sourceExtension = /\.(?:webm|mp4|mov|zip|tgz|tar\.gz)$/i
const pollIntervalMs = 750
const activeStatuses = new Set(["queued", "processing", "running"])
const isActiveJob = (job: PersonaVideoConversionJob | null) =>
  Boolean(job && activeStatuses.has(job.status))
const isRetryableJob = (job: PersonaVideoConversionJob | null) =>
  Boolean(job && ["failed", "cancelled", "quarantined"].includes(job.status))

const useCreatorCopy = () => {
  const { t } = useTranslation("sidepanel")
  return (key: string, defaultValue: string, values?: Record<string, string | number>) =>
    t("personaGarden.visuals.videoCreator." + key, { defaultValue, ...values })
}

function waitForJobPoll(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      window.clearTimeout(timer)
      signal.removeEventListener("abort", finish)
      resolve()
    }
    const timer = window.setTimeout(finish, pollIntervalMs)
    signal.addEventListener("abort", finish, { once: true })
    if (signal.aborted) finish()
  })
}

type NumericControl = Exclude<keyof PersonaVideoConversionControls, "key_color">
const cropControls: { name: NumericControl; label: string; min: number; max: number }[] = [
  { name: "crop_x", label: "Crop left", min: 0, max: 1 },
  { name: "crop_y", label: "Crop top", min: 0, max: 1 },
  { name: "crop_width", label: "Crop width", min: 0, max: 1 },
  { name: "crop_height", label: "Crop height", min: 0, max: 1 }
]
const otherControls: typeof cropControls = [
  { name: "tolerance", label: "Tolerance", min: 0, max: 1 },
  { name: "spill_suppression", label: "Spill suppression", min: 0, max: 1 },
  { name: "scale", label: "Scale", min: 0.1, max: 4 },
  { name: "baseline", label: "Baseline", min: 0, max: 1 }
]
const numericControls = [...otherControls, ...cropControls]

function VideoControls({ controls, disabled, onChange }: {
  controls: PersonaVideoConversionControls
  disabled: boolean
  onChange: (controls: PersonaVideoConversionControls) => void
}) {
  const copy = useCreatorCopy()
  const field = ({ name, label, min, max }: (typeof cropControls)[number]) => (
    <label key={name} className="block min-w-0 space-y-1 text-xs font-medium text-text">
      <span>{copy("controls." + name, label)}</span>
      <Input type="number" min={min} max={max} step={0.01}
        value={Number.isFinite(controls[name]) ? controls[name] : ""}
        onChange={(event) => onChange({
          ...controls,
          [name]: event.target.value === "" ? Number.NaN : event.target.valueAsNumber
        })} />
    </label>
  )
  return (
    <fieldset className="space-y-3" disabled={disabled}>
      <legend className="text-sm font-semibold text-text">
        {copy("adjustTitle", "Adjust transparency")}
      </legend>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <label className="block min-w-0 space-y-1 text-xs font-medium text-text">
          <span>{copy("controls.key_color", "Key color")}</span>
          <Input placeholder="#00FF00" value={controls.key_color ?? ""} maxLength={7}
            onChange={(event) => onChange({ ...controls, key_color: event.target.value || null })} />
        </label>
        {otherControls.map(field)}
      </div>
      <p className="text-xs text-text-muted">
        {copy("keyColorHelp", "Leave the key color blank to preserve existing transparency.")}
      </p>
      <fieldset className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <legend className="mb-1 text-xs font-medium text-text">
          {copy("cropLegend", "Crop as a fraction of the source")}
        </legend>
        {cropControls.map(field)}
      </fieldset>
    </fieldset>
  )
}

const stateLabels = {
  idle: "Idle",
  wake_armed: "Wake armed",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  tool_running: "Tool running",
  approval_needed: "Approval needed",
  error: "Error",
  offline: "Offline"
}

const percent = (value: number) => Math.round(value * 100) + "%"
const motionRange = (range: PersonaVideoMotionRange) =>
  percent(range.motion_start_ratio) + "–" + percent(range.motion_end_ratio)

function MappingReview({ archive, warnings }: {
  archive: PersonaVideoAnalysisResult["archive"]
  warnings: string[]
}) {
  const copy = useCreatorCopy()
  const archiveEntries = archive?.entries ?? []
  const omittedActions = [
    { prefix: "ambient.turn.", label: copy("actions.turn", "turn") },
    { prefix: "ambient.move.", label: copy("actions.move", "move") },
    { prefix: "reaction.click.", label: copy("actions.click", "click") },
    { prefix: "reaction.drag.", label: copy("actions.drag", "drag") }
  ].filter(({ prefix }) => !archiveEntries.some(({ state }) => state.startsWith(prefix)))
  const warningsToShow = Array.from(new Set([...(archive?.warnings ?? []), ...warnings]))
    .filter((warning) => warning !== "shared_static_fallback" &&
      warning !== "One checked PNG still is shared across all nine Buddy states.")
  return (
    <div className="space-y-2">
      <h4 className="text-sm font-semibold text-text">{copy("mappingTitle", "Fallback and action mapping")}</h4>
      <p className="text-xs text-warn">
        {copy("sharedFallback", "The idle fallback uses the same still for all nine states.")}
      </p>
      <ul className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs text-text sm:grid-cols-3"
        aria-label={copy("fallbackStates", "Fallback states")}>
        {PERSONA_VISUAL_BUILTIN_STATES.map((state) => (
          <li key={state}>{copy("states." + state, stateLabels[state])}</li>
        ))}
      </ul>
      {archiveEntries.length ? (
        <ul aria-label={copy("proposedActions", "Proposed video states and actions")}
          className="divide-y divide-border border-y border-border text-xs text-text">
          {archiveEntries.map((entry) => (
            <li key={entry.state + ":" + entry.source} className="flex flex-wrap gap-x-3 gap-y-1 py-2">
              <span className="break-all font-medium">{entry.label || entry.state}</span>
              {entry.label && entry.label !== entry.state ? (
                <span className="break-all text-text-muted">{entry.state}</span>
              ) : null}
              <span className="break-all text-text-muted">{entry.source}</span>
              <span>{copy("actionWeight", "Weight {{weight}}", { weight: entry.weight })}</span>
              <span>{entry.mirror_safe
                ? copy("mirroringAllowed", "Mirroring allowed")
                : copy("mirroringDisabled", "Mirroring disabled")}</span>
              {entry.movement ? <span>{copy("actionMotion", "Motion from {{start}} to {{end}} of the clip", {
                start: percent(entry.movement.motion_start_ratio),
                end: percent(entry.movement.motion_end_ratio)
              })}</span> : null}
              {entry.normalization ? <span>{copy("archiveClipDimensions", "{{width}} × {{height}} · {{duration}} s", {
                width: entry.normalization.width,
                height: entry.normalization.height,
                duration: (entry.normalization.duration_ms / 1000).toFixed(2)
              })} · {entry.normalization.key_color
                ? copy("archiveClipKey", "Key {{color}}", { color: entry.normalization.key_color })
                : copy("archiveClipAlpha", "Preserved source alpha")}</span> : null}
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-xs text-text-muted">{copy("idleClip", "Idle plays the converted clip.")}</p>
      )}
      {omittedActions.length === 4 ? (
        <p className="text-xs text-text-muted">
          {copy("allActionsOmitted", "No turn, move, click, or drag clips were included.")}
        </p>
      ) : omittedActions.length ? (
        <p className="text-xs text-text-muted">
          {copy("someActionsOmitted", "Actions without clips · {{actions}}", {
            actions: omittedActions.map(({ label }) => label).join(", ")
          })}
        </p>
      ) : null}
      {archive?.clamps?.length || warningsToShow.length ? (
        <ul aria-label={copy("warnings", "Conversion warnings")} className="space-y-1 text-xs text-warn">
          {archive?.clamps?.map(({ state, requested, applied }) => (
            <li key={state} className="break-words">{copy("motionClamp", "{{state}} motion adjusted from {{requested}} to {{applied}}.", {
              state, requested: motionRange(requested), applied: motionRange(applied)
            })}</li>
          ))}
          {warningsToShow.map((warning) => (
            <li key={warning} className="break-words">{warning === "native_calm_scheduling_applies"
              ? copy("nativeCalmScheduling", "Imported actions follow Buddy’s calm scheduling.")
              : warning}</li>
          ))}
        </ul>
      ) : null}
      {archive?.ignored_fields?.length ? (
        <p className="break-words text-xs text-text-muted">
          {copy("ignoredArchiveFields", "Ignored archive fields · {{fields}}", {
            fields: archive.ignored_fields.join(", ")
          })}
        </p>
      ) : null}
      {archive?.first_size_hint != null ? (
        <p className="text-xs text-text-muted">
          {copy("archiveSizeHint", "Imported size hint · {{size}}", { size: archive.first_size_hint })}
        </p>
      ) : null}
    </div>
  )
}

type RequestKind = "upload" | PersonaVideoConversionOperation | "cancel" | "retry" | "refresh"
type JobStart = (signal: AbortSignal) => Promise<PersonaVideoConversionJob>

function PersonaVideoPackWizard({ personaId, onOpenDraft, isOpen }: CreatorProps & { isOpen: boolean }) {
  const copy = useCreatorCopy()
  const [state, dispatch] = React.useReducer(reducePersonaVideoWizard, initialPersonaVideoWizardState)
  const [file, setFile] = React.useState<File | null>(null)
  const [title, setTitle] = React.useState("")
  const [job, setJob] = React.useState<PersonaVideoConversionJob | null>(null)
  const [request, setRequest] = React.useState<RequestKind | null>(null)
  const [error, setError] = React.useState<string | null>(null)
  const [stillJobId, setStillJobId] = React.useState<number | null>(null)
  const [openingDraft, setOpeningDraft] = React.useState(false)
  const fileInput = React.useRef<HTMLInputElement>(null)
  const requestRef = React.useRef<AbortController | null>(null)
  const { analysis, controls, preview, published, source } = state
  const sourceId = source?.source_id
  const activeJob = isActiveJob(job)
  const publishing = request === "publish" || Boolean(job?.operation === "publish" && activeJob)
  const busy = Boolean(request) || activeJob
  const stillsReady = Boolean(preview && preview.jobId === stillJobId)
  const controlsValid = Boolean(controls && hasValidPersonaVideoControls(controls))
  const requiresAdjustment = Boolean(analysis?.requires_manual_confirmation &&
    controls?.key_color?.toLowerCase() === analysis.controls.key_color?.toLowerCase() &&
    numericControls.every(({ name }) => controls?.[name] === analysis.controls[name]))
  const canPreview = controlsValid && !requiresAdjustment && !busy
  const canSave = canPreview && stillsReady && state.confirmed && Boolean(title.trim())

  React.useEffect(() => () => requestRef.current?.abort(), [])
  React.useEffect(() => {
    if (!isOpen) setStillJobId(null)
  }, [isOpen])

  function beginRequest(kind: RequestKind) {
    requestRef.current?.abort()
    const controller = new AbortController()
    requestRef.current = controller
    setRequest(kind)
    setError(null)
    return controller
  }

  function finishRequest(controller: AbortController) {
    if (requestRef.current !== controller || controller.signal.aborted) return
    requestRef.current = null
    setRequest(null)
  }

  function reportRequestError(reason: unknown) {
    const detail = reason instanceof PersonaVisualApiError ? reason : null
    const messages: Record<string, string> = {
      "413": copy("sourceTooLarge", "Choose a smaller video or archive. The server rejected this file size."),
      "429": copy("rateLimited", "The server is busy processing previews. Wait a moment, then try again."),
      video_source_not_found: copy("sourceExpired", "The staged source is unavailable. Choose the file again."),
      video_operation_in_progress: copy("operationBusy", "Another conversion job is still running. Wait a moment, then try again."),
      matching_completed_video_preview_required: copy("previewRequired", "Create and review a fresh preview before saving.")
    }
    const code = typeof detail?.detail === "string" ? detail.detail : ""
    const key = Object.hasOwn(messages, code) ? code : String(detail?.status)
    setError(messages[key] ?? copy("requestFailed", "The conversion request could not finish. Check the server connection and try again."))
  }

  function cancelInBackground(snapshot: PersonaVideoConversionJob | null) {
    if (snapshot && isActiveJob(snapshot)) {
      void cancelPersonaVideoJob(personaId, snapshot.job_id).catch(() => undefined)
    }
  }

  function discardJob() {
    requestRef.current?.abort()
    requestRef.current = null
    cancelInBackground(job)
    setJob(null)
    setRequest(null)
    setError(null)
    setStillJobId(null)
  }

  async function runJob(
    kind: Exclude<RequestKind, "upload">,
    operation: PersonaVideoConversionOperation,
    jobSourceId: string,
    generation: number,
    start: JobStart
  ) {
    const controller = beginRequest(kind)
    const { signal } = controller
    try {
      let snapshot = await start(signal)
      if (signal.aborted && (kind === "analyze" || kind === "preview")) cancelInBackground(snapshot)
      const jobId = snapshot.job_id
      while (!signal.aborted) {
        if (snapshot.operation !== operation || snapshot.job_id !== jobId || !Number.isSafeInteger(jobId) || jobId < 1) {
          throw new Error("Invalid conversion job")
        }
        setJob(snapshot)
        if (!isActiveJob(snapshot)) break
        await waitForJobPoll(signal)
        if (signal.aborted) return
        snapshot = await getPersonaVideoJob(personaId, jobId, signal)
      }
      if (signal.aborted || isRetryableJob(snapshot)) return
      if (snapshot.status !== "completed" || !snapshot.result) throw new Error("Missing conversion result")
      switch (snapshot.operation) {
        case "analyze":
          dispatch({ type: "analysisReady", sourceId: jobSourceId, result: snapshot.result })
          break
        case "preview":
          if (snapshot.result.generation !== generation) throw new Error("Outdated conversion preview")
          dispatch({ type: "previewReady", sourceId: jobSourceId, jobId, result: snapshot.result })
          break
        case "publish":
          dispatch({ type: "published", sourceId: jobSourceId, generation, result: snapshot.result })
          break
      }
    } catch (reason) {
      if (!signal.aborted) reportRequestError(reason)
    } finally {
      finishRequest(controller)
    }
  }

  function chooseFile(next: File | null) {
    discardJob()
    dispatch({ type: "startOver" })
    setFile(next)
    setTitle(next?.name.replace(sourceExtension, "").slice(0, 200) ?? "")
  }

  async function uploadAndAnalyze() {
    if (!file || busy) return
    if (!sourceExtension.test(file.name) || !file.size) {
      setError(copy("invalidFile", "Choose a nonempty WebM, MP4, MOV, ZIP, or TGZ file."))
      return
    }
    if (sourceId) {
      await runJob("analyze", "analyze", sourceId, state.generation, (signal) =>
        analyzePersonaVideoSource(personaId, sourceId, signal))
      return
    }
    const controller = beginRequest("upload")
    try {
      const staged = await stagePersonaVideoSource(personaId, file, controller.signal)
      if (controller.signal.aborted) return
      dispatch({ type: "sourceStaged", source: staged })
      await runJob("analyze", "analyze", staged.source_id, state.generation + 1, (signal) =>
        analyzePersonaVideoSource(personaId, staged.source_id, signal))
    } catch (reason) {
      if (!controller.signal.aborted) reportRequestError(reason)
    } finally {
      finishRequest(controller)
    }
  }

  function changeControls(next: PersonaVideoConversionControls) {
    discardJob()
    dispatch({ type: "controlsChanged", controls: next })
  }

  function createPreview() {
    if (!sourceId || !controls || !canPreview) return
    const generation = state.generation + 1
    dispatch({ type: "previewRequested", generation })
    setStillJobId(null)
    setJob(null)
    void runJob("preview", "preview", sourceId, generation, (signal) =>
      previewPersonaVideoSource(personaId, sourceId, {
        controls: { ...controls, key_color: controls.key_color?.toLowerCase() ?? null },
        generation
      }, signal))
  }

  function saveDraft() {
    if (!sourceId || !preview || !controls || !canSave) return
    void runJob("publish", "publish", sourceId, state.generation, (signal) =>
      publishPersonaVideoPack(personaId, sourceId, {
        controls: { ...controls, key_color: controls.key_color?.toLowerCase() ?? null },
        generation: state.generation,
        title: title.trim(),
        preview_job_id: preview.jobId,
        confirmed: state.confirmed,
        retain_source: state.retainSource
      }, signal))
  }

  function actOnJob(action: "cancel" | "retry" | "refresh") {
    if (!sourceId || !job) return
    const start = { cancel: cancelPersonaVideoJob, retry: retryPersonaVideoJob, refresh: getPersonaVideoJob }[action]
    void runJob(action, job.operation, sourceId, state.generation, (signal) =>
      start(personaId, job.job_id, signal))
  }

  async function openDraft() {
    if (!published) return
    setOpeningDraft(true)
    setError(null)
    const opened = await onOpenDraft(published).catch(() => false)
    if (!opened) {
      setError(copy("openFailed", "The saved draft could not be opened. Try opening it again."))
    }
    setOpeningDraft(false)
  }

  const progress = {
    upload: copy("progress.upload", "Staging source…"),
    analyze: copy("progress.analyze", "Analyzing source…"),
    preview: copy("progress.preview", "Creating preview…"),
    publish: copy("progress.publish", "Converting and saving draft…"),
    cancel: copy("progress.cancel", "Cancelling job…"),
    retry: copy("progress.retry", "Retrying job…"),
    refresh: copy("progress.refresh", "Checking job status…")
  }
  const activeRequest = request ?? (activeJob ? job?.operation : undefined)
  const jobError = job?.error_code && [
    "source_expired", "preview_expired", "invalid_transparency", "empty_visible_bounds"
  ].includes(job.error_code) ? job.error_code : null
  const knownJobErrors: Record<string, string> = {
    source_expired: copy("job.sourceExpired", "The staged source expired. Choose the file again."),
    preview_expired: copy("job.previewExpired", "The preview expired. Create a new preview to continue."),
    invalid_transparency: copy("job.invalidAlpha", "Adjust the key color, tolerance, or crop to preserve visible and transparent pixels."),
    invalid_video_canvas: copy("job.invalidCanvas", "Adjust the crop or scale to fit within 1024 pixels per side."),
    dsh_pet_clip_requires_key_color: copy("job.archiveKey", "Enter the background key color for the opaque archive clips and preview again."),
    video_source_expired: copy("job.sourceExpired", "The staged source expired. Choose the file again."),
    video_operation_timeout: copy("job.timedOut", "The conversion timed out. Try a shorter clip or smaller archive."),
    empty_visible_bounds: copy("job.emptyVisibleBounds", "The preview has no visible subject. Adjust the key color or crop.")
  }
  const mediaCopy = (media: PersonaVideoConversionMedia) =>
    copy("mediaSummary", "{{width}} × {{height}} · {{duration}} s", {
      width: media.width,
      height: media.height,
      duration: (media.duration_ms / 1000).toFixed(2)
    })

  return (
    <div className="space-y-4 text-sm text-text">
      {published ? (
        <>
          <Alert type="success" showIcon title={copy("savedTitle", "Inactive draft saved")}
            description={copy("savedDescription", "{{title}} is ready to open in Visual Packs. Activate it there when ready.", { title: title.trim() })} />
          <div className="flex flex-wrap gap-2">
            <Button type="primary" loading={openingDraft} onClick={() => void openDraft()}>
              {copy("openDraft", "Open saved draft")}
            </Button>
            <Button disabled={openingDraft} onClick={() => chooseFile(null)}>
              {copy("createAnother", "Create another pack")}
            </Button>
          </div>
        </>
      ) : (
        <>
          <div className="space-y-2">
            <p className="font-medium">{copy("sourceLabel", "Local video or dsh-pet archive")}</p>
            <input ref={fileInput} type="file" className="hidden" accept={sourceAccept}
              aria-label={copy("sourceLabel", "Local video or dsh-pet archive")}
              disabled={publishing}
              onChange={(event) => {
                const selected = event.currentTarget.files?.[0]
                event.currentTarget.value = ""
                if (selected) chooseFile(selected)
              }} />
            <div className="flex flex-wrap items-center gap-2">
              <Button size="small" disabled={publishing} onClick={() => fileInput.current?.click()}>
                {file ? copy("changeFile", "Change file") : copy("chooseFile", "Choose file")}
              </Button>
              {file ? <p className="break-all text-xs text-text-muted">{file.name}</p> : null}
            </div>
            {!file ? (
              <p className="text-xs text-text-muted">
                {copy("sourceHelp", "Choose a green-screen or transparent WebM, MP4, or MOV, or a dsh-pet ZIP or TGZ.")}
              </p>
            ) : null}
            {!analysis && !job ? (
              <Button type="primary" disabled={!file || busy} onClick={() => void uploadAndAnalyze()}>
                {copy("analyzeButton", "Analyze source")}
              </Button>
            ) : null}
          </div>

          {analysis && controls ? (
            <div className="space-y-3 border-t border-border pt-3">
              <p className="text-xs text-text-muted">
                {mediaCopy(analysis.media)} · {copy("confidence", "Detection confidence {{confidence}}%", {
                  confidence: Math.round(analysis.confidence * 100)
                })}
              </p>
              {analysis.requires_manual_confirmation ? (
                <Alert type="warning" showIcon title={copy("lowConfidence", "Low confidence")}
                  description={copy("lowConfidenceHelp", "Adjust at least one setting, create a preview, and confirm the result before saving.")} />
              ) : null}
              <VideoControls controls={controls} disabled={publishing} onChange={changeControls} />
              {!controlsValid ? (
                <p role="status" className="text-xs text-danger">
                  {copy("invalidControls", "Enter a six-digit hex key color or leave it blank. Keep the crop inside the source and other values in range.")}
                </p>
              ) : null}
              <Button type={preview ? "default" : "primary"} disabled={!canPreview} onClick={createPreview}>
                {copy("previewButton", "Create preview")}
              </Button>
            </div>
          ) : null}

          {preview && analysis ? (
            <section className="space-y-3 border-t border-border pt-3"
              aria-label={copy("reviewTitle", "Review transparency and fallback")}>
              <h3 className="text-sm font-semibold">{copy("reviewTitle", "Review transparency and fallback")}</h3>
              <p className="text-xs text-text-muted">
                {copy("previewSummary", "Verified VP9 alpha · {{media}}", { media: mediaCopy(preview.result.media) })}
                {preview.result.media.byte_size != null ? " · " + copy("byteSize", "{{kib}} KiB", {
                  kib: Math.round(preview.result.media.byte_size / 1024)
                }) : null}
              </p>
              {isOpen ? <PersonaVideoPreview personaId={personaId} jobId={preview.jobId}
                baseline={controls?.baseline} onStillsReady={setStillJobId} /> : null}
              <MappingReview archive={preview.result.archive ?? analysis.archive} warnings={preview.result.warnings} />
              <label className="block max-w-sm space-y-1">
                <span className="text-xs font-medium">{copy("packTitle", "Pack title")}</span>
                <Input value={title} maxLength={200} disabled={publishing}
                  onChange={(event) => setTitle(event.target.value)} />
              </label>
              <div className="space-y-2">
                <div>
                  <Checkbox checked={state.retainSource} disabled={publishing}
                    onChange={(event) => dispatch({ type: "retentionChanged", value: event.target.checked })}>
                    {copy("retainSource", "Keep the source after conversion")}
                  </Checkbox>
                  <p className="text-xs text-text-muted">
                    {copy("retentionHelp", "By default, the private source is deleted after the draft is saved.")}
                  </p>
                </div>
                <Checkbox checked={state.confirmed} disabled={!stillsReady || publishing}
                  onChange={(event) => dispatch({ type: "confirmed", value: event.target.checked })}>
                  {analysis.requires_manual_confirmation
                    ? copy("confirmLowConfidence", "I reviewed the adjusted preview and confirm the background removal and fallback mapping.")
                    : copy("confirmPreview", "I reviewed the preview and fallback mapping.")}
                </Checkbox>
              </div>
              <Button type="primary" disabled={!canSave} onClick={saveDraft}>
                {copy("saveDraft", "Convert and save draft")}
              </Button>
            </section>
          ) : null}
        </>
      )}

      {activeRequest || isRetryableJob(job) ? (
        <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3 text-xs text-text-muted">
          <p role="status">
            {activeRequest ? progress[activeRequest] : job?.status === "cancelled"
              ? copy("job.cancelled", "Job cancelled.")
              : jobError ? knownJobErrors[jobError]
                : copy("job.failed", "Conversion failed. Retry the job or adjust the source settings.")}
          </p>
          {activeJob ? (
            <>
              <Button size="small" disabled={request === "cancel"} onClick={() => actOnJob("cancel")}>
                {copy("cancelJob", "Cancel job")}
              </Button>
              {!request ? (
                <Button size="small" onClick={() => actOnJob("refresh")}>
                  {copy("refreshJob", "Resume checking status")}
                </Button>
              ) : null}
            </>
          ) : isRetryableJob(job) ? (
            <Button size="small" disabled={Boolean(request)} onClick={() => actOnJob("retry")}>
              {copy("retryJob", "Retry job")}
            </Button>
          ) : null}
        </div>
      ) : null}
      {error ? <Alert type="error" showIcon title={error} /> : null}
    </div>
  )
}

export function PersonaVideoPackCreator({ personaId, onOpenDraft }: CreatorProps) {
  const copy = useCreatorCopy()
  const [capability, setCapability] = React.useState<PersonaVideoCreatorCapability | null>(null)
  const [open, setOpen] = React.useState(false)
  const title = copy("entry", "Create transparent video pack")

  React.useEffect(() => {
    const controller = new AbortController()
    void getPersonaVideoCreatorCapability(controller.signal).then((result) => {
      if (!controller.signal.aborted) {
        setCapability({
          creator_enabled: result?.creator_enabled === true,
          blockers: Array.isArray(result?.blockers) ? result.blockers : []
        })
      }
    }).catch(() => {
      if (!controller.signal.aborted) setCapability({ creator_enabled: false, blockers: [] })
    })
    return () => controller.abort()
  }, [personaId])

  if (!capability) return null
  if (!capability.creator_enabled) {
    const blockers: Record<string, string> = {
      local_ffmpeg_and_ffprobe_required: copy("blocker.ffmpeg", "Install FFmpeg and FFprobe on the server."),
      local_media_tool_unavailable: copy("blocker.media", "Check that the local FFmpeg tools can run on the server."),
      libvpx_vp9_alpha_support_required: copy("blocker.vp9", "Enable the libvpx VP9 alpha encoder and decoder in FFmpeg."),
      enable_persona_visual_portability_worker: copy("blocker.worker", "Enable the Persona Visual Portability worker on the server.")
    }
    const generalBlocker = copy("blocker.jobs", "Check the server’s local media tools and Jobs worker configuration.")
    const messages = Array.from(new Set(capability.blockers.map((blocker) =>
      Object.hasOwn(blockers, blocker) ? blockers[blocker] : generalBlocker)))
    return (
      <div className="space-y-1 text-xs text-text-muted" role="status">
        <p>{copy("unavailable", "Transparent video creation is unavailable on this server.")}</p>
        {messages.length ? <ul>{messages.map((message) => <li key={message}>{message}</li>)}</ul> : null}
      </div>
    )
  }
  return (
    <div>
      <Button onClick={() => setOpen(true)}>{title}</Button>
      {/* Keep the review above the floating Buddy dock. */}
      <Modal title={title} open={open} footer={null} width={680} zIndex={1200} maskClosable={false}
        onCancel={() => setOpen(false)}>
        <PersonaVideoPackWizard key={personaId} personaId={personaId} isOpen={open}
          onOpenDraft={async (result) => {
            const opened = await onOpenDraft(result)
            if (opened) setOpen(false)
            return opened
          }} />
      </Modal>
    </div>
  )
}
