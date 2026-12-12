import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const fetchWithAuth = vi.hoisted(() => vi.fn())

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { fetchWithAuth }
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_: string, options: { defaultValue: string; [key: string]: unknown }) => {
      let message = options.defaultValue
      for (const [name, value] of Object.entries(options)) {
        message = message.replaceAll("{{" + name + "}}", String(value))
      }
      return message
    }
  })
}))

import { PersonaVideoPackCreator } from "../PersonaVideoPackWizard"

const profile = "/api/v1/persona/profiles/persona-1/visual-conversions"
const sourcePath = profile + "/sources/source-1"
const controls = {
  key_color: "#00ff00",
  tolerance: 0.2,
  spill_suppression: 0.15,
  crop_x: 0,
  crop_y: 0,
  crop_width: 1,
  crop_height: 1,
  scale: 1,
  baseline: 0.92
}
const source = {
  source_id: "source-1",
  source_kind: "video",
  sha256: "a".repeat(64),
  byte_size: 600,
  expires_at: "2026-12-05T12:00:00Z"
}
const media = { width: 128, height: 128, duration_ms: 2000 }
const published = {
  pack_id: "draft-video",
  review_id: "review-video",
  fingerprint: "review-fingerprint",
  version: 1
}
const analysis = {
  controls,
  confidence: 0.94,
  requires_manual_confirmation: false,
  sample_timestamps_ms: [0, 1000],
  media
}
const job = (job_id: number, operation: string, result: unknown, status = "completed") => ({
  job_id, operation, result, status
})
const preview = (generation: number) => ({
  generation,
  media,
  warnings: [],
  before_url: "https://invalid.example/before.png",
  after_url: "https://invalid.example/after.png",
  clip_url: "https://invalid.example/clip.webm"
})
const ok = (data: unknown) => Promise.resolve({ ok: true, data, json: async () => data })
const png = Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a).buffer
const body = (init: { body: string }) => JSON.parse(init.body)

type MockRoute = (path: string, init: { body: string }) => ReturnType<typeof ok> | undefined
const respond = (override?: MockRoute) => {
  fetchWithAuth.mockImplementation((path, init) => {
    const custom = override?.(path, init)
    if (custom) return custom
    if (path.endsWith("/video-capability")) return ok({ creator_enabled: true, blockers: [] })
    if (path === profile + "/sources") return ok(source)
    if (path === sourcePath + "/analyze") return ok(job(1, "analyze", analysis))
    if (path === sourcePath + "/previews") return ok(job(2, "preview", preview(body(init).generation)))
    if (path === sourcePath + "/jobs") return ok(job(3, "publish", published))
    if (/\/assets\/(before|after)$/.test(path)) return ok(png)
    return Promise.reject(new Error("Unexpected route " + path))
  })
}

const openWizard = async (onOpenDraft = vi.fn().mockResolvedValue(true)) => {
  render(<PersonaVideoPackCreator personaId="persona-1" onOpenDraft={onOpenDraft} />)
  fireEvent.click(await screen.findByRole("button", { name: "Create transparent video pack" }))
  await screen.findByRole("dialog", { name: "Create transparent video pack" })
  return onOpenDraft
}

const chooseFile = (file: File) =>
  fireEvent.change(screen.getByLabelText("Local video or dsh-pet archive"), { target: { files: [file] } })
const upload = (file = new File(["sample"], "buddy.webm", { type: "video/webm" })) => {
  chooseFile(file)
  fireEvent.click(screen.getByRole("button", { name: "Analyze source" }))
  return file
}

const loadStills = async () => {
  fireEvent.load(await screen.findByRole("img", { name: "Before background removal" }))
  fireEvent.load(await screen.findByRole("img", { name: "After background removal" }))
}

beforeEach(() => {
  fetchWithAuth.mockReset()
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:preview")
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
})

afterEach(() => vi.restoreAllMocks())

describe("Persona video creator", () => {
  it("lists disabled capability blockers before offering a workflow", async () => {
    respond((path) => path.endsWith("/video-capability")
      ? ok({ creator_enabled: false, blockers: ["libvpx_vp9_alpha_support_required"] })
      : undefined)
    render(<PersonaVideoPackCreator personaId="persona-1" onOpenDraft={vi.fn()} />)
    expect(await screen.findByText("Enable the libvpx VP9 alpha encoder and decoder in FFmpeg."))
      .toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Create transparent video pack" }))
      .not.toBeInTheDocument()
  })

  it("uses a shared alert when staging the source fails", async () => {
    respond((path) => path === profile + "/sources"
      ? Promise.reject(new Error("Connection interrupted"))
      : undefined)
    await openWizard()
    upload()

    const failure = await screen.findByRole("alert")
    expect(failure).toHaveTextContent("The conversion request could not finish. Check the server connection and try again.")
    expect(screen.getByRole("button", { name: "Analyze source" })).toBeEnabled()
    expect(failure).toHaveAttribute("data-ds-component", "Alert")
  })

  it("requires adjusted low-confidence stills, a reviewed mapping, and an explicit draft action", async () => {
    respond((path) => path === sourcePath + "/analyze"
      ? ok(job(1, "analyze", { ...analysis, confidence: 0.32, requires_manual_confirmation: true }))
      : undefined)
    const openDraft = await openWizard()
    const file = upload()
    const warning = await screen.findByRole("alert")
    expect(warning).toHaveTextContent("Low confidence")
    expect(warning).toHaveTextContent("Adjust at least one setting, create a preview, and confirm the result before saving.")
    expect(warning).toHaveAttribute("data-ds-component", "Alert")
    const sent = fetchWithAuth.mock.calls.find(([path]) => path === profile + "/sources")?.[1].body
    expect(sent.get("file")).toBe(file)
    const makePreview = screen.getByRole("button", { name: "Create preview" })
    expect(makePreview).toBeDisabled()
    fireEvent.change(screen.getByLabelText("Tolerance"), { target: { value: "0.3" } })
    fireEvent.click(makePreview)

    const fallback = await screen.findByRole("list", { name: "Fallback states" })
    expect(within(fallback).getAllByRole("listitem")).toHaveLength(9)
    expect(within(fallback).getByText("Wake armed")).toBeInTheDocument()
    expect(screen.getByText(/same still for all nine states/i)).toBeInTheDocument()
    expect(screen.getByText(/No turn, move, click, or drag clips/i)).toBeInTheDocument()
    const keepSource = screen.getByRole("checkbox", { name: "Keep the source after conversion" })
    const confirm = screen.getByRole("checkbox", {
      name: "I reviewed the adjusted preview and confirm the background removal and fallback mapping."
    })
    const save = screen.getByRole("button", { name: "Convert and save draft" })
    expect(keepSource).not.toBeChecked()
    expect(confirm).toBeDisabled()
    expect(save).toBeDisabled()
    await loadStills()
    fireEvent.click(confirm)
    fireEvent.click(keepSource)
    fireEvent.click(save)

    await screen.findByText("Inactive draft saved")
    const savedNotice = screen.getByRole("status")
    expect(savedNotice).toHaveAttribute("data-ds-component", "Alert")
    expect(savedNotice).toHaveTextContent("Inactive draft saved")
    expect(savedNotice).toHaveTextContent("buddy is ready to open in Visual Packs. Activate it there when ready.")
    const request = fetchWithAuth.mock.calls.find(([path]) => path === sourcePath + "/jobs")
    expect(body(request?.[1])).toEqual({
      controls: { ...controls, tolerance: 0.3 },
      generation: expect.any(Number),
      title: "buddy",
      preview_job_id: 2,
      confirmed: true,
      retain_source: true
    })
    expect(openDraft).not.toHaveBeenCalled()
    expect(fetchWithAuth.mock.calls.some(([path]) => path.includes("invalid.example"))).toBe(false)
    expect(screen.queryByRole("button", { name: "Activate" })).not.toBeInTheDocument()
    expect(screen.queryByText(/licens|attest/i)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Open saved draft" }))
    await waitFor(() => expect(openDraft).toHaveBeenCalledWith(published))
  })

  it("aborts a previous preview and discards it if the server completes out of order", async () => {
    let oldGeneration = 0
    let completeOld!: (result: PromiseLike<Awaited<ReturnType<typeof ok>>>) => void
    const delayed = new Promise<Awaited<ReturnType<typeof ok>>>((resolve) => { completeOld = resolve })
    respond((path, init) => {
      if (path === sourcePath + "/previews" && !oldGeneration) {
        oldGeneration = body(init).generation
        return delayed
      }
    })
    await openWizard()
    upload()
    fireEvent.click(await screen.findByRole("button", { name: "Create preview" }))
    const firstRequest = fetchWithAuth.mock.calls.find(([path]) => path === sourcePath + "/previews")

    fireEvent.change(screen.getByLabelText("Baseline"), { target: { value: "0.8" } })
    expect(firstRequest?.[1].signal.aborted).toBe(true)
    fireEvent.click(screen.getByRole("button", { name: "Create preview" }))
    await loadStills()
    await act(async () => completeOld(ok(job(99, "preview", preview(oldGeneration)))))
    expect(fetchWithAuth.mock.calls.some(([path]) => path.includes("/jobs/99/assets/"))).toBe(false)
    expect(screen.getByRole("checkbox", { name: "I reviewed the preview and fallback mapping." })).toBeEnabled()
  })

  it("rejects a late preview after replacing the source with a different file of the same name", async () => {
    let staged = 0
    let generation = 0
    let completeOld!: (result: PromiseLike<Awaited<ReturnType<typeof ok>>>) => void
    const delayed = new Promise<Awaited<ReturnType<typeof ok>>>((resolve) => { completeOld = resolve })
    respond((path, init) => {
      if (path === profile + "/sources") return ok({ ...source, source_id: "source-" + (++staged) })
      if (path === sourcePath + "/previews") {
        generation = body(init).generation
        return delayed
      }
      if (path === profile + "/sources/source-2/analyze") {
        return ok(job(4, "analyze", { ...analysis, media: { ...media, width: 256 } }))
      }
    })
    await openWizard()
    const firstFile = upload(new File(["first"], "same-name.webm"))
    fireEvent.click(await screen.findByRole("button", { name: "Create preview" }))
    const firstRequest = fetchWithAuth.mock.calls.find(([path]) => path === sourcePath + "/previews")
    const secondFile = upload(new File(["replacement"], "same-name.webm"))
    expect(await screen.findByText(/256 × 128/)).toBeInTheDocument()
    expect(firstRequest?.[1].signal.aborted).toBe(true)
    await act(async () => completeOld(ok(job(99, "preview", preview(generation)))))
    const uploads = fetchWithAuth.mock.calls.filter(([path]) => path === profile + "/sources")
    expect(uploads.map(([, init]) => init.body.get("file"))).toEqual([firstFile, secondFile])
    expect(screen.queryByRole("list", { name: "Fallback states" })).not.toBeInTheDocument()
    expect(fetchWithAuth.mock.calls.some(([path]) => path.includes("/jobs/99/assets/"))).toBe(false)
  })

  it("cancels an active job and retries with a replacement job ID", async () => {
    respond((path) => {
      if (path === sourcePath + "/analyze") return ok(job(1, "analyze", null, "queued"))
      if (path === profile + "/jobs/1/cancel") return ok(job(1, "analyze", null, "cancelled"))
      if (path === profile + "/jobs/1/retry") return ok(job(10, "analyze", null, "queued"))
      if (path === profile + "/jobs/10") return ok(job(10, "analyze", analysis))
    })
    await openWizard()
    upload()
    fireEvent.click(await screen.findByRole("button", { name: "Cancel job" }))
    expect(await screen.findByText("Job cancelled.")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Retry job" }))
    expect(await screen.findByRole("button", { name: "Create preview" }, { timeout: 2500 }))
      .toBeEnabled()
    expect(fetchWithAuth).toHaveBeenCalledWith(profile + "/jobs/10", expect.objectContaining({
      method: "GET"
    }))
  })

  it.each([
    ["invalid_video_canvas", "Adjust the crop or scale to fit within 1024 pixels per side."],
    ["dsh_pet_clip_requires_key_color", "Enter the background key color for the opaque archive clips and preview again."],
    ["video_source_expired", "The staged source expired. Choose the file again."],
    ["video_operation_timeout", "The conversion timed out. Try a shorter clip or smaller archive."],
    ["__proto__", "Conversion failed. Retry the job or adjust the source settings."]
  ])("shows the recovery message for a failed conversion job with code %s", async (errorCode, message) => {
    respond((path) => path === sourcePath + "/previews"
      ? ok({ ...job(2, "preview", null, "failed"), error_code: errorCode })
      : undefined)

    await openWizard()
    upload()
    fireEvent.click(await screen.findByRole("button", { name: "Create preview" }))

    expect(await screen.findByText(message)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Retry job" })).toBeEnabled()
  })

  it("reviews archive proposals without adding editable conversion controls", async () => {
    respond((path) => {
      if (path === profile + "/sources") return ok({ ...source, source_kind: "dsh_pet" })
      if (path === sourcePath + "/analyze") return ok(job(1, "analyze", {
        ...analysis,
        archive: {
          warnings: ["native_calm_scheduling_applies"],
          ignored_fields: ["pets.multiplicity"],
          first_size_hint: 2,
          clamps: [{
            state: "ambient.move.walk",
            requested: { motion_start_ratio: 0.6, motion_end_ratio: 0.5 },
            applied: { motion_start_ratio: 0.6, motion_end_ratio: 0.6 }
          }],
          entries: [
            { state: "idle", source: "clips/idle.mov", weight: 2, mirror_safe: true },
            { state: "reaction.click.wave", source: "clips/wave.mov", weight: 1, mirror_safe: false },
            { state: "ambient.move.walk", source: "clips/walk.mov", weight: 1, mirror_safe: true,
              movement: { motion_start_ratio: 0.6, motion_end_ratio: 0.6 } }
          ]
        }
      }))
    })
    await openWizard()
    upload(new File(["archive"], "pet.tgz"))
    fireEvent.click(await screen.findByRole("button", { name: "Create preview" }))
    expect(await screen.findByText("reaction.click.wave")).toBeInTheDocument()
    expect(screen.getByText("clips/wave.mov")).toBeInTheDocument()
    expect(screen.getByText("Mirroring disabled")).toBeInTheDocument()
    expect(screen.getByText("Motion from 60% to 60% of the clip")).toBeInTheDocument()
    expect(screen.getByText(/motion adjusted from 60%–50% to 60%–60%/)).toBeInTheDocument()
    expect(screen.getByText(/Ignored archive fields · pets.multiplicity/)).toBeInTheDocument()
    expect(screen.getByText(/Imported size hint · 2/)).toBeInTheDocument()
    expect(screen.getByText("Imported actions follow Buddy’s calm scheduling.")).toBeInTheDocument()
  })
})
