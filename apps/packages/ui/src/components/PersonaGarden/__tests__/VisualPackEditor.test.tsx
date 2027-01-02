import { createHash } from "node:crypto"
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import * as personaVideoPlayback from "@/components/Common/PersonaBuddy/personaVideoPlayback"
import { asPersonaVisualCustomStateId, PERSONA_VISUAL_BUILTIN_STATES } from "@/types/persona-visuals"

const mocks = vi.hoisted(() => ({
  fetchWithAuth: vi.fn(),
  translate: vi.fn(
    (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            count?: number
            [name: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        let value = defaultValueOrOptions.defaultValue
        for (const [name, replacement] of Object.entries(defaultValueOrOptions)) {
          if (name !== "defaultValue") {
            value = value.replaceAll(`{{${name}}}`, String(replacement ?? ""))
          }
        }
        return value
      }
      return key
    }
  )
}))

// Artwork transport and image-load gating are exercised in BuddyStarterCatalogPicker.preview.test.tsx.
vi.mock("../BuddyStarterArtwork", () => ({ BuddyStarterArtwork: ({ title, onReadyChange }: { title: string; onReadyChange: (ready: boolean) => void }) => {
  React.useEffect(() => { onReadyChange(true) }, [onReadyChange])
  return <div>{title} preview</div>
} }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (...args: Parameters<typeof mocks.translate>) => mocks.translate(...args)
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    fetchWithAuth: (...args: unknown[]) =>
      (mocks.fetchWithAuth as (...args: unknown[]) => unknown)(...args)
  }
}))

import { VisualPackEditor } from "../VisualPackEditor"

const okResponse = (payload: unknown) =>
  Promise.resolve({
    ok: true,
    json: async () => payload
  })

const okBinaryResponse = (payload: ArrayBuffer) =>
  Promise.resolve({
    ok: true,
    data: payload,
    json: async () => payload
  })

const deferredResponse = <T,>() => {
  let resolve: (value: T) => void = () => undefined
  const promise = new Promise<T>((nextResolve) => {
    resolve = nextResolve
  })
  return { promise, resolve }
}

const parseJsonBody = (body: unknown): any => {
  if (typeof body === "string") return JSON.parse(body)
  return body
}

const findGuidedBuilder = async () => {
  const builder = await screen.findByTestId("buddy-guided-builder")
  expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  return builder
}

const selectBuddyBuilderSource = async (name: string) => {
  const sourcePicker = await screen.findByTestId("buddy-builder-source-picker")
  const disclosure = sourcePicker.closest("details")
  if (disclosure && !disclosure.open) fireEvent.click(disclosure.querySelector("summary")!)
  fireEvent.click(within(sourcePicker).getByRole("button", { name }))
}

const selectNativeImportSource = async () => {
  await selectBuddyBuilderSource("Import Persona Visual pack")
  return screen.findByTestId("persona-visual-import-preview-input")
}

const selectCodexImportSource = async () => {
  await selectBuddyBuilderSource("Import Codex/Petdex pet")
  return screen.findByTestId("persona-visual-import-preview-input")
}

const clickRecommendedStarterCopy = async () => {
  const catalog = await screen.findByTestId("buddy-builder-starter-catalog")
  await waitFor(() =>
    expect(within(catalog).getByRole("button", { name: "Copy as draft" })).toBeEnabled()
  )
  fireEvent.click(within(catalog).getByRole("button", { name: "Copy as draft" }))
}

const baseManifest = {
  manifest_version: 1,
  renderer_type: "sprite_frames",
  states: {
    idle: { animation_id: "idle" },
    listening: { animation_id: "listening" },
    thinking: { animation_id: "thinking" },
    speaking: { animation_id: "speaking" },
    error: { animation_id: "error" }
  },
  animations: {
    idle: {
      frames: [{ asset_id: "asset-a" }, { asset_id: "asset-b" }],
      frame_rate: 1,
      loop: true,
      alignment: { x: 0.5, y: 1 },
      preview_frame: 0
    },
    listening: { frames: [{ asset_id: "asset-a" }], frame_rate: 8, loop: true },
    thinking: { frames: [{ asset_id: "asset-a" }], frame_rate: 8, loop: true },
    speaking: { frames: [{ asset_id: "asset-a" }], frame_rate: 12, loop: true },
    error: { frames: [{ asset_id: "asset-b" }], frame_rate: 1, loop: false }
  },
  fallbacks: { tool_running: ["thinking", "idle"] },
  authored_triggers: []
}

const visualAssets = [
  {
    id: "asset-a",
    pack_id: "pack-1",
    persona_id: "persona-1",
    asset_role: "frame",
    url: "/asset-a.png",
    original_filename: "idle-a.png",
    mime_type: "image/png",
    byte_size: 100,
    checksum_sha256: "sha-a",
    width: 128,
    height: 128
  },
  {
    id: "asset-b",
    pack_id: "pack-1",
    persona_id: "persona-1",
    asset_role: "frame",
    url: "/asset-b.png",
    original_filename: "idle-b.png",
    mime_type: "image/png",
    byte_size: 120,
    checksum_sha256: "sha-b",
    width: 128,
    height: 128
  }
]

const readyGenerationReadiness = {
  available: true,
  worker_enabled: true,
  queue: "generation",
  image_backend_available: true,
  default_backend: "openrouter",
  requested_backend: null,
  requested_backend_available: null,
  enabled_backends: ["openrouter"],
  reasons: []
}

const mockVisualPackBackgroundGet = (path: string, method: string) => {
  if (method !== "GET") return null
  if (path.endsWith("/generation-readiness")) {
    return okResponse(readyGenerationReadiness)
  }
  if (path === "/api/v1/persona/catalog") {
    return okResponse([])
  }
  if (path === "/api/v1/persona/visual-library") {
    return okResponse({ items: [] })
  }
  return null
}

const starterCatalogPayload = {
  starter_packs: [
    {
      id: "search-lens-basic",
      title: "Search Lens Buddy",
      description: "Bundled starter",
      renderer_type: "sprite_frames",
      manifest_version: 1,
      states_offered: ["idle", "thinking"],
      asset_count: 1,
      total_bytes: 512,
      tags: ["starter"],
      license_label: "bundled",
      complexity_tier: "basic",
      production_status: "art_ready",
      neutral_anchor_required: true,
      expected_asset_groups: [
        "identity_brief",
        "neutral_anchor",
        "preview_image",
        "required_state_loops"
      ],
      animation_coverage_notes: [
        "Reviewed bundled basic default with neutral-anchor-derived required-state loops."
      ]
    }
  ]
}

const makeVisualPack = (
  overrides: Partial<{
    id: string
    title: string
    status: string
    persona_id: string
    manifest: typeof baseManifest
  }> = {}
) => ({
  id: overrides.id || "pack-1",
  persona_id: overrides.persona_id || "persona-1",
  title: overrides.title || "Animated pack",
  renderer_type: "sprite_frames",
  status: overrides.status || "draft",
  manifest: structuredClone(overrides.manifest || baseManifest),
  assets: visualAssets,
  version: 3
})

const visualPacksPath = "/api/v1/persona/profiles/persona-1/visual-packs"
const importedVideoPackPath = `${visualPacksPath}/imported-video`
const importedVideoAssetPath = (id: string) => `${importedVideoPackPath}/assets/${id}/content`

const makeImportedVideoPack = () => {
  const rasterBytes = Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a)
  const videoBytes = Uint8Array.of(0x1a, 0x45, 0xdf, 0xa3)
  const assetResponses = new Map<string, ArrayBuffer>()
  const asset = (id: string, video = false) => {
    const url = importedVideoAssetPath(id)
    const bytes = video ? videoBytes : rasterBytes
    assetResponses.set(url, bytes.buffer)
    return {
      ...visualAssets[0], id, url,
      pack_id: "imported-video",
      asset_role: video ? "video_clip" : "still_pose",
      original_filename: `${id}.${video ? "webm" : "png"}`,
      mime_type: video ? "video/webm" : "image/png",
      duration_ms: video ? 1400 : null,
      byte_size: bytes.byteLength,
      checksum_sha256: createHash("sha256").update(bytes).digest("hex")
    }
  }
  const pack = {
    ...makeVisualPack({ id: "imported-video", title: "Imported native video" }),
    version: 1,
    manifest_version: 1,
    renderer_type: "video_clips",
    provenance: "imported",
    review: null,
    companion_behavior: {
      schema_version: 1,
      entries: [{ state: "reaction.click.wave", trigger: "click", category: "reaction" }]
    },
    manifest: {
      manifest_version: 1,
      renderer_type: "video_clips",
      states: { idle: { animation_id: "rest" }, "reaction.click.wave": { animation_id: "wave" } },
      animations: {
        rest: { asset_id: "rest-clip", loop: true, alignment: { baseline: 0.92 } },
        wave: { asset_id: "greeting-clip", loop: false, alignment: { baseline: 0.92 } }
      },
      fallback_manifest: {
        manifest_version: 1,
        renderer_type: "sprite_frames",
        states: Object.fromEntries(PERSONA_VISUAL_BUILTIN_STATES.map((state) => [state, { animation_id: `fallback-${state}` }])),
        animations: Object.fromEntries(PERSONA_VISUAL_BUILTIN_STATES.map((state) => [
          `fallback-${state}`, { frames: [{ asset_id: `still-${state}` }], frame_rate: 1, loop: false }
        ]))
      }
    },
    assets: [
      ...PERSONA_VISUAL_BUILTIN_STATES.map((state) => asset(`still-${state}`)),
      asset("rest-clip", true), asset("greeting-clip", true)
    ]
  }
  return { pack, assetResponses }
}

describe("VisualPackEditor", () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    mocks.fetchWithAuth.mockReset()
    mocks.translate.mockReset()
    mocks.translate.mockImplementation(
      (
        key: string,
        defaultValueOrOptions?:
          | string
          | {
              defaultValue?: string
            }
      ) => {
        if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
        if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
        return key
      }
    )
  })

  it("loads a completed video draft and activates only through the existing explicit action", async () => {
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:video-editor-preview")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
    const personaPath = "/api/v1/persona/profiles/persona-1"
    const conversionPath = personaPath + "/visual-conversions"
    const sourcePath = conversionPath + "/sources/source-1"
    const publish = { pack_id: "new-video", review_id: "review-1", fingerprint: "a".repeat(64), version: 1 }
    const fallback = {
      manifest_version: 1,
      renderer_type: "sprite_frames",
      states: Object.fromEntries(PERSONA_VISUAL_BUILTIN_STATES.map((state) => [state, { animation_id: "shared-still" }])),
      animations: { "shared-still": { frames: [{ asset_id: "asset-a" }], frame_rate: 1, loop: false } }
    }
    const videoPack = {
      ...makeVisualPack({ id: publish.pack_id, title: "New video" }),
      status: "review",
      version: publish.version,
      manifest_version: 1,
      renderer_type: "video_clips",
      review: { id: publish.review_id, fingerprint: publish.fingerprint, pack_version: publish.version },
      manifest: {
        manifest_version: 1,
        renderer_type: "video_clips",
        states: { idle: { animation_id: "idle" } },
        animations: { idle: { asset_id: "asset-clip", alignment: { baseline: 0.92 }, loop: true } },
        fallback_manifest: fallback
      },
      assets: [visualAssets[0], { ...visualAssets[1], id: "asset-clip", asset_role: "video_clip", mime_type: "video/webm" }]
    }
    const media = { width: 128, height: 128, duration_ms: 2000, byte_size: 2000 }
    let saved = false
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: string }) => {
      if (path.endsWith("/video-capability")) return okResponse({ creator_enabled: true, blockers: [] })
      if (path === personaPath + "/visual-packs") {
        return okResponse({ packs: saved ? [videoPack] : [], active_pack: null })
      }
      if (path === conversionPath + "/sources") {
        return okResponse({ source_id: "source-1", source_kind: "video", byte_size: 600 })
      }
      if (path === sourcePath + "/analyze") {
        return okResponse({ operation: "analyze", job_id: 1, status: "completed", result: {
          controls: {
            key_color: null, tolerance: 0.2, spill_suppression: 0, crop_x: 0, crop_y: 0,
            crop_width: 1, crop_height: 1, scale: 1, baseline: 0.92
          },
          confidence: 0.98, requires_manual_confirmation: false, media
        } })
      }
      if (path === sourcePath + "/previews") {
        const generation = parseJsonBody(init?.body).generation
        return okResponse({ operation: "preview", job_id: 2, status: "completed", result: { generation, media, warnings: [] } })
      }
      if (path.includes("/jobs/2/assets/")) {
        return okBinaryResponse(Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a).buffer)
      }
      if (path === sourcePath + "/jobs") {
        saved = true
        return okResponse({ operation: "publish", job_id: 3, status: "completed", result: publish })
      }
      if (path.endsWith("/new-video/export")) {
        return okResponse({
          job_id: "fallback-export", portability_job_id: "fallback-export",
          operation: "export", persona_id: "persona-1", pack_id: "new-video",
          status: "pending", stage: "queued"
        })
      }
      if (path.endsWith("/new-video/activate")) return okResponse({ ...videoPack, status: "active" })
      return mockVisualPackBackgroundGet(path, init?.method || "GET") ?? okResponse([])
    })

    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    fireEvent.click(await screen.findByRole("button", { name: "Create transparent video pack" }))
    fireEvent.change(screen.getByLabelText("Local video or dsh-pet archive"), {
      target: { files: [new File(["video"], "New video.webm", { type: "video/webm" })] }
    })
    fireEvent.click(screen.getByRole("button", { name: "Analyze source" }))
    fireEvent.click(await screen.findByRole("button", { name: "Create preview" }))
    fireEvent.load(await screen.findByRole("img", { name: "Before background removal" }))
    fireEvent.load(await screen.findByRole("img", { name: "After background removal" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "I reviewed the preview and fallback mapping." }))
    fireEvent.click(screen.getByRole("button", { name: "Convert and save draft" }))
    fireEvent.click(await screen.findByRole("button", { name: "Open saved draft" }))

    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("new-video"))
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("review")
    expect(screen.queryByTestId("persona-visual-save-manifest")).not.toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-review-button")).toHaveTextContent("Reviewed")
    const activate = screen.getByTestId("persona-visual-activate-button")
    expect(activate).toBeEnabled()
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path.endsWith("/activate"))).toBe(false)
    fireEvent.click(activate)
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("active"))
    const activation = mocks.fetchWithAuth.mock.calls.find(([path]) => path.endsWith("/activate"))
    expect(parseJsonBody(activation?.[1]?.body)).toEqual({
      expected_version: 1,
      reviewed_fingerprint: publish.fingerprint
    })
    fireEvent.click(screen.getByRole("button", { name: "Export Chatbook fallback" }))
    await waitFor(() => expect(screen.getByTestId("persona-visual-export-status")).toHaveTextContent("pending"))
    const fallbackExport = mocks.fetchWithAuth.mock.calls.find(([path]) => path.endsWith("/new-video/export"))
    expect(parseJsonBody(fallbackExport?.[1]?.body)).toEqual({ chatbook_fallback: true })
  })

  it("previews native import fallbacks and a selected clip before reviewing and activating the draft", async () => {
    const { pack, assetResponses } = makeImportedVideoPack()
    vi.spyOn(URL, "createObjectURL").mockImplementation((blob) =>
      "type" in blob && blob.type === "video/webm" ? "blob:review-clip" : "blob:review-raster")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
    vi.spyOn(personaVideoPlayback, "probePersonaVideoAlpha").mockResolvedValue(true)
    vi.spyOn(personaVideoPlayback, "waitForPersonaVideoFrame").mockResolvedValue(undefined)
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
    vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
    const archivePreview = {
      preview_id: "native-preview", job_id: "native-preview-job", operation: "import_preview",
      target_persona_id: "persona-1", status: "queued", stage: "queued"
    }
    const commit = {
      job_id: "native-import-job", operation: "import_commit", target_persona_id: "persona-1",
      preview_id: archivePreview.preview_id, status: "queued", stage: "queued"
    }
    const fingerprint = "a".repeat(64)
    const reviewed = {
      ...pack, status: "review", review: { id: "native-review", pack_version: 1, fingerprint }
    }
    const reviewJobStart = `${importedVideoPackPath}/video-review-jobs`
    const reviewJobPath = "/api/v1/persona/profiles/persona-1/visual-conversions/jobs/41"
    let imported = false

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const bytes = assetResponses.get(path)
      if (bytes) return okBinaryResponse(bytes)
      if (path === visualPacksPath) return okResponse({ packs: imported ? [pack] : [], active_pack: null })
      if (path === `${visualPacksPath}/import-previews`) return okResponse(archivePreview)
      if (path === `${visualPacksPath}/import-previews/native-preview`) {
        return okResponse({
          ...archivePreview, status: "completed", stage: "completed",
          schema_version: "persona_visual_pack.v1", archive_sha256: "archive-sha",
          canonical_payload_fingerprint: "archive-fingerprint",
          bundle_summary: { pack_title: pack.title, renderer_type: "video_clips", asset_count: 11 },
          proposed_plan: { target_mode: "create_new" }, validation_warnings: [], required_choices: [], conflicts: []
        })
      }
      if (path === `${visualPacksPath}/import-previews/native-preview/commit`) return okResponse(commit)
      if (path === `${visualPacksPath}/imports/native-import-job`) {
        imported = true
        return okResponse({ ...commit, status: "completed", stage: "completed", pack_id: pack.id })
      }
      if (path === reviewJobStart) return okResponse({ job_id: 41, operation: "review", status: "queued" })
      if (path === reviewJobPath) {
        return okResponse({ job_id: 41, operation: "review", status: "completed",
          result: { pack_id: pack.id, review_id: reviewed.review.id, fingerprint, version: 1 } })
      }
      if (path === importedVideoPackPath) return okResponse(reviewed)
      if (path === `${importedVideoPackPath}/activate`) return okResponse({ ...reviewed, status: "active" })
      return mockVisualPackBackgroundGet(path, init?.method || "GET") ?? okResponse([])
    })

    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [new File(["archive"], "native.tldw-persona-vpack", { type: "application/octet-stream" })] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    fireEvent.click(await screen.findByTestId("persona-visual-import-preview-refresh-button"))
    const commitButton = await screen.findByTestId("persona-visual-import-commit-button")
    await waitFor(() => expect(commitButton).toBeEnabled())
    fireEvent.click(commitButton)
    await waitFor(() => expect(screen.getByTestId("persona-visual-import-commit-refresh-button")).toBeEnabled())
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-refresh-button"))
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(pack.id))

    const reviewSection = await screen.findByRole("region", { name: "Video and fallback review" })
    fireEvent.click(screen.getByRole("button", { name: "Open video review" }))
    expect(reviewSection).toHaveFocus()
    const reviewPanel = within(reviewSection)
    expect(await reviewPanel.findByRole("img", { name: "Visual preview" })).toHaveAttribute("src", "blob:review-raster")
    const statePicker = reviewPanel.getByRole("combobox", { name: "State to preview" })
    const builtInStates = ["idle", "wake_armed", "listening", "thinking", "speaking", "tool_running", "approval_needed", "error", "offline"]
    expect(reviewPanel.getAllByRole("option").map((option) => option.getAttribute("value"))).toEqual([
      ...builtInStates, "reaction.click.wave"
    ])
    for (const state of builtInStates) {
      fireEvent.change(statePicker, { target: { value: state } })
      await waitFor(() => expect(reviewPanel.getByRole("img", { name: "Visual preview" })).toHaveAttribute("data-visual-state", state))
      expect(mocks.fetchWithAuth).toHaveBeenCalledWith(importedVideoAssetPath(`still-${state}`), expect.objectContaining({
        responseType: "arrayBuffer", maxResponseBytes: 8
      }))
    }
    fireEvent.change(statePicker, { target: { value: "reaction.click.wave" } })
    expect(reviewPanel.getByText("greeting-clip.webm")).toBeVisible()
    expect(reviewPanel.getByText("fallback-idle")).toBeVisible()
    await waitFor(() => expect(reviewPanel.getByRole("img", { name: "Visual preview" })).toHaveAttribute("data-visual-state", "reaction.click.wave"))
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path.endsWith("-clip/content"))).toBe(false)

    const review = screen.getByTestId("persona-visual-review-button")
    const activate = screen.getByTestId("persona-visual-activate-button")
    expect(review).toBeDisabled()
    expect(activate).toBeDisabled()
    fireEvent.click(reviewPanel.getByRole("button", { name: "Play video preview" }))
    const video = await reviewPanel.findByTestId("persona-buddy-video")
    await waitFor(() => expect(video).toHaveAttribute("aria-hidden", "false"))
    expect(video).toHaveAttribute("src", "blob:review-clip")
    expect(video).not.toHaveAttribute("loop")
    expect(mocks.fetchWithAuth).toHaveBeenCalledWith(importedVideoAssetPath("greeting-clip"), expect.objectContaining({
      responseType: "arrayBuffer", maxResponseBytes: 4
    }))
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path === importedVideoAssetPath("rest-clip"))).toBe(false)
    fireEvent.ended(video)
    await waitFor(() => expect(video).not.toBeInTheDocument())

    fireEvent.click(reviewPanel.getByRole("checkbox", { name: "I reviewed the fallback states and available video clips." }))
    fireEvent.click(review)
    await waitFor(() => expect(mocks.fetchWithAuth).toHaveBeenCalledWith(reviewJobStart, expect.objectContaining({ method: "POST" })))
    expect(activate).toBeDisabled()
    await waitFor(() => expect(activate).toBeEnabled())
    expect(parseJsonBody(mocks.fetchWithAuth.mock.calls.find(([path]) => path === reviewJobStart)?.[1]?.body)).toEqual({
      expected_version: 1
    })
    expect(mocks.fetchWithAuth).toHaveBeenCalledWith(reviewJobPath, expect.objectContaining({ method: "GET" }))
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path === `${importedVideoPackPath}/reviews`)).toBe(false)
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path === `${importedVideoPackPath}/activate`)).toBe(false)
    fireEvent.click(activate)
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("active"))
    expect(parseJsonBody(mocks.fetchWithAuth.mock.calls.find(([path]) => path === `${importedVideoPackPath}/activate`)?.[1]?.body)).toEqual({
      expected_version: 1, reviewed_fingerprint: fingerprint
    })
  })

  it("allows native draft review with the raster fallback when the browser cannot present alpha video", async () => {
    const { pack, assetResponses } = makeImportedVideoPack()
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:review-supported-raster")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
    vi.spyOn(personaVideoPlayback, "probePersonaVideoAlpha").mockResolvedValue(false)
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
    vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const bytes = assetResponses.get(path)
      if (bytes) return okBinaryResponse(bytes)
      if (path === visualPacksPath) return okResponse({ packs: [pack], active_pack: null })
      return mockVisualPackBackgroundGet(path, init?.method || "GET") ?? okResponse([])
    })

    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    const reviewPanel = within(await screen.findByRole("region", { name: "Video and fallback review" }))
    expect(await reviewPanel.findByRole("img", { name: "Visual preview" })).toHaveAttribute("src", "blob:review-supported-raster")
    fireEvent.click(reviewPanel.getByRole("button", { name: "Play video preview" }))
    expect(await reviewPanel.findByText("Video preview is unavailable. You can review the raster fallbacks.")).toBeVisible()
    expect(reviewPanel.getByRole("img", { name: "Visual preview" })).toHaveAttribute("src", "blob:review-supported-raster")
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path.endsWith("-clip/content"))).toBe(false)

    fireEvent.click(reviewPanel.getByRole("checkbox", { name: "I reviewed the fallback states and available video clips." }))
    expect(screen.getByTestId("persona-visual-review-button")).toBeEnabled()
    expect(screen.getByTestId("persona-visual-activate-button")).toBeDisabled()
  })

  it("uses the refreshed archived video version and the sealed review fingerprint for reactivation", async () => {
    const { pack, assetResponses } = makeImportedVideoPack()
    const review = { id: "sealed-review", fingerprint: "e".repeat(64), pack_version: 1 }
    const archived = { ...pack, status: "archived", version: 4, review }
    const activationPath = `${importedVideoPackPath}/activate`
    let listedPack = { ...pack, version: 2, review }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const bytes = assetResponses.get(path)
      if (bytes) return okBinaryResponse(bytes)
      if (path === visualPacksPath) return okResponse([listedPack])
      if (path === activationPath) return okResponse({ ...archived, status: "active", version: 5 })
      return mockVisualPackBackgroundGet(path, init?.method || "GET") ?? okResponse([])
    })

    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    const activate = await screen.findByTestId("persona-visual-activate-button")
    expect(activate).toBeDisabled()
    listedPack = archived
    fireEvent.click(screen.getByTestId("persona-visual-pack-refresh-button"))
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("archived"))

    expect(activate).toBeEnabled()
    expect(screen.getByTestId("persona-visual-review-button")).toHaveTextContent("Reviewed")
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path === activationPath)).toBe(false)
    fireEvent.click(activate)
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("active"))
    expect(parseJsonBody(mocks.fetchWithAuth.mock.calls.find(([path]) => path === activationPath)?.[1]?.body)).toEqual({
      expected_version: 4, reviewed_fingerprint: review.fingerprint
    })
    expect(mocks.fetchWithAuth.mock.calls.some(([path]) => path.endsWith("/video-review-jobs"))).toBe(false)
  })

  it.each(["deactivation", "replacement"])("refreshes an archived video before same-session reactivation after %s", async (action) => {
    const { pack, assetResponses } = makeImportedVideoPack()
    const review = { id: "sealed-review", fingerprint: "e".repeat(64), pack_version: 1 }
    const activeVideo = { ...pack, status: "active", version: 2, review }
    const sprite = {
      ...makeVisualPack({ id: "sprite-draft", status: "review" }),
      review: { id: "sprite-review", fingerprint: "f".repeat(64), pack_version: 3 }
    }
    const archivedRead = deferredResponse<Awaited<ReturnType<typeof okResponse>>>()
    const activationPath = `${importedVideoPackPath}/activate`
    let videoArchived = false
    let listRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const bytes = assetResponses.get(path)
      if (bytes) return okBinaryResponse(bytes)
      if (path === visualPacksPath) {
        listRequests += 1
        return videoArchived ? archivedRead.promise : okResponse([activeVideo, sprite])
      }
      if (path === `${visualPacksPath}/deactivate`) {
        videoArchived = true
        return okResponse({ status: "deactivated", persona_id: pack.persona_id })
      }
      if (path === `${visualPacksPath}/${sprite.id}/activate`) {
        videoArchived = true
        return okResponse({ ...sprite, status: "active", version: 4 })
      }
      if (path === activationPath) return okResponse({ ...activeVideo, version: 4 })
      return mockVisualPackBackgroundGet(path, init?.method || "GET") ?? okResponse([])
    })

    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    const packPicker = screen.getByTestId("persona-visual-pack-select")
    const activate = await screen.findByTestId("persona-visual-activate-button")
    if (action === "deactivation") {
      fireEvent.click(screen.getByTestId("persona-visual-deactivate-button"))
    } else {
      fireEvent.change(packPicker, { target: { value: sprite.id } })
      await waitFor(() => expect(activate).toBeEnabled())
      fireEvent.click(activate)
    }
    await waitFor(() => expect(listRequests).toBe(2))
    if (action === "replacement") fireEvent.change(packPicker, { target: { value: pack.id } })
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("archived")
    expect(activate).toBeDisabled()

    await act(async () => archivedRead.resolve(await okResponse([
      { ...activeVideo, status: "archived", version: 3 },
      action === "replacement" ? { ...sprite, status: "active", version: 4 } : sprite
    ])))
    await waitFor(() => expect(activate).toBeEnabled())
    fireEvent.click(activate)
    await waitFor(() => expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("active"))
    expect(parseJsonBody(mocks.fetchWithAuth.mock.calls.find(([path]) => path === activationPath)?.[1]?.body)).toEqual({
      expected_version: 3, reviewed_fingerprint: review.fingerprint
    })
  })

  it("retries a failed bundled catalog without replacing the active Buddy", async () => {
    const pack = makeVisualPack({ status: "active" })
    const retry = deferredResponse<Awaited<ReturnType<typeof okResponse>>>()
    let catalogReads = 0
    mocks.fetchWithAuth.mockImplementation((path: string) => {
      if (path === "/api/v1/persona/visual-starter-packs") {
        catalogReads += 1
        return catalogReads === 1
          ? Promise.resolve({ ok: false, status: 0, error: "Failed to fetch", json: async () => null })
          : retry.promise
      }
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs") {
        return okResponse({ packs: [pack], active_pack: pack })
      }
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1") return okResponse(pack)
      if (path === "/api/v1/persona/catalog") return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      return okResponse({ items: [], candidates: [] })
    })
    render(<VisualPackEditor selectedPersonaId="persona-1" selectedPersonaName="Garden Helper" isActive />)
    const catalog = await screen.findByTestId("buddy-builder-starter-catalog")
    await waitFor(() => expect(catalog).toHaveTextContent("Failed to fetch"))
    fireEvent.click(within(catalog).getByRole("button", { name: "Retry catalog" }))
    expect(within(catalog).getByRole("button", { name: "Refresh catalog" })).toBeDisabled()
    fireEvent.click(within(catalog).getByRole("button", { name: "Refresh catalog" }))
    expect(catalogReads).toBe(2)
    await act(async () => retry.resolve(await okResponse(starterCatalogPayload)))
    await waitFor(() => expect(catalog).toHaveTextContent("Search Lens Buddy"))
    expect(within(catalog).queryByText("Failed to fetch")).not.toBeInTheDocument()
    expect(screen.getByTestId("buddy-guided-builder-active-pack")).toHaveTextContent("Animated pack")
    expect(mocks.fetchWithAuth.mock.calls.every(([, init]) => !init?.method || init.method === "GET")).toBe(true)
  })

  it("shows the guided builder when there is no active pack and no packs", async () => {
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const builder = await findGuidedBuilder()
    expect(builder).toHaveTextContent("Choose a ready-made avatar")
    expect(builder).toHaveTextContent("Search Lens Buddy")
  })

  it("hides the setup choice card when there is an active pack", async () => {
    const pack = makeVisualPack({ status: "active" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [pack], active_pack: pack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await screen.findByTestId("persona-visual-pack-status")
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  })

  it("hides the setup choice card when active_pack is returned outside packs", async () => {
    const activePack = makeVisualPack({ id: "active-pack", status: "active" })
    const draftPack = makeVisualPack({ id: "draft-pack", status: "draft" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [draftPack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByTestId("persona-visual-pack-status")).toHaveTextContent(
      "active"
    )
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  })

  it("shows a post-setup management header with active pack counts and top attention", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active"
    })
    const draftPack = makeVisualPack({
      id: "draft-pack",
      title: "Draft pack",
      status: "draft"
    })
    const reviewPack = makeVisualPack({
      id: "review-pack",
      title: "Review pack",
      status: "review"
    })
    const candidate = {
      id: "candidate-1",
      pack_id: "active-pack",
      persona_id: "persona-1",
      job_id: "job-1",
      status: "review",
      proposed_manifest_patch: {},
      generated_asset_ids: ["asset-a"],
      generated_assets: [visualAssets[0]],
      prompt: "review this pose",
      failure_reason: null,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 1
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({
          packs: [activePack, draftPack, reviewPack],
          active_pack: activePack
        })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({
          candidates: [candidate, { ...candidate, id: "candidate-2" }]
        })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const header = await screen.findByTestId("persona-visual-management-header")
    expect(header).toHaveTextContent("Selected persona")
    expect(header).toHaveTextContent("Garden Helper")
    expect(header).toHaveTextContent("Rendered now")
    expect(header).toHaveTextContent("active 1")
    expect(header).toHaveTextContent("draft 1")
    expect(header).toHaveTextContent("review 1")
    await waitFor(() => expect(header).toHaveTextContent("Review required"))
    expect(header).toHaveTextContent("2 generated candidates need review.")
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-section-jobs-review")).toHaveFocus()
    expect(screen.getByTestId("persona-visual-pack-select")).toBeInTheDocument()
  })

  it("opens library attention from the management header", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active"
    })
    const libraryItem = {
      id: "library-stale",
      user_id: "user-1",
      source_persona_id: null,
      source_pack_id: null,
      title: "Missing source pack",
      notes: null,
      tags: [],
      source_persona_name: null,
      source_pack_title: null,
      source_pack_version: 1,
      source_current_version: null,
      source_available: false,
      source_changed: false,
      created_at: "2026-05-08T00:00:00Z",
      last_modified: "2026-05-08T00:00:00Z",
      version: 1
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [libraryItem] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const header = await screen.findByTestId("persona-visual-management-header")
    await waitFor(() => expect(header).toHaveTextContent("Library source unavailable"))
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-section-library")).toHaveFocus()
  })

  it("opens validation attention from the management header", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active",
      manifest: {
        ...structuredClone(baseManifest),
        states: {} as typeof baseManifest.states
      }
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const header = await screen.findByTestId("persona-visual-management-header")
    await waitFor(() => expect(header).toHaveTextContent("Activation is blocked"))
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-section-validation-activation")).toContainElement(
      document.activeElement as HTMLElement
    )
  })

  it("opens generation attention from the management header", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse({
          ...readyGenerationReadiness,
          available: false,
          worker_enabled: false,
          reasons: ["jobs_worker_unavailable"]
        })
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const header = await screen.findByTestId("persona-visual-management-header")
    await waitFor(() => expect(header).toHaveTextContent("Generation unavailable"))
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-generation-readiness")).toHaveFocus()
  })

  it("opens import attention from the management header without a selected pack", async () => {
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          bundle_summary: { pack_title: "Imported Visuals", asset_count: 2 },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          required_choices: []
        })
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    const header = await screen.findByTestId("persona-visual-management-header")
    await waitFor(() => expect(header).toHaveTextContent("Import preview ready"))
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-import-preview-input")).toHaveFocus()
  })

  it("opens export attention from the management header", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/export" &&
        method === "POST"
      ) {
        return okResponse({
          job_id: "export-job-1",
          portability_job_id: "portability-1",
          operation: "export",
          persona_id: "persona-1",
          pack_id: "active-pack",
          status: "queued",
          stage: "queued",
          download_url: null
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/exports/export-job-1" &&
        method === "GET"
      ) {
        return okResponse({
          job_id: "export-job-1",
          portability_job_id: "portability-1",
          operation: "export",
          persona_id: "persona-1",
          pack_id: "active-pack",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          download_url:
            "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/exports/export-job-1/download"
        })
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await screen.findByTestId("persona-visual-management-header")
    fireEvent.click(screen.getByTestId("persona-visual-export-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-export-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-export-refresh-button"))
    const header = screen.getByTestId("persona-visual-management-header")
    await waitFor(() => expect(header).toHaveTextContent("Export ready"))
    fireEvent.click(screen.getByTestId("persona-visual-management-attention-action"))
    expect(screen.getByTestId("persona-visual-section-portable-actions")).toHaveFocus()
  })

  it("groups post-setup Persona Visual controls into workspace sections", async () => {
    const activePack = makeVisualPack({
      id: "active-pack",
      title: "Rendered now",
      status: "active"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/active-pack/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      throw new Error(`Unhandled path: ${path}`)
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await screen.findByTestId("persona-visual-management-header")
    const expectedSections = [
      ["persona-visual-section-pack-basics", "Rendered now"],
      ["persona-visual-section-reuse-portability", "Reuse and portability"],
      ["persona-visual-section-library", "Personal library"],
      ["persona-visual-section-assets", "Assets"],
      ["persona-visual-section-portable-actions", "Portable archive and duplicate actions"],
      ["persona-visual-section-state-mapping", "State mappings and fallbacks"],
      ["persona-visual-section-animations", "Animations"],
      ["persona-visual-section-authored-triggers", "Authored triggers"],
      ["persona-visual-section-validation-activation", "Validation and activation"],
      ["persona-visual-section-jobs-review", "Jobs and review"]
    ]

    for (const [testId, label] of expectedSections) {
      expect(screen.getByTestId(testId)).toHaveTextContent(label)
    }
    expect(screen.getByTestId("persona-visual-upload-button")).toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-activate-button")).toBeInTheDocument()
    expect(screen.queryByText(/Unhandled path:/)).not.toBeInTheDocument()
    await waitFor(() =>
      expect(
        screen.queryByTestId("persona-visual-management-attention-action")
      ).not.toBeInTheDocument()
    )
  })

  it("does not show setup choices before active pack state is known", async () => {
    const activePack = makeVisualPack({ status: "active" })
    const packsDeferred = deferredResponse<any>()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return packsDeferred.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(mocks.fetchWithAuth).toHaveBeenCalledWith(
        "/api/v1/persona/visual-starter-packs",
        expect.objectContaining({ method: "GET" })
      )
    )
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()

    await act(async () => {
      packsDeferred.resolve({
        ok: true,
        json: async () => ({ packs: [activePack], active_pack: activePack })
      })
    })

    await screen.findByTestId("persona-visual-pack-status")
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  })

  it("ignores stale pack-list responses after switching personas", async () => {
    const activePack = makeVisualPack({
      id: "persona-2-pack",
      persona_id: "persona-2",
      status: "active"
    })
    const personaOnePacks = deferredResponse<any>()
    const personaTwoPacks = deferredResponse<any>()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return personaOnePacks.promise
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return personaTwoPacks.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(mocks.fetchWithAuth).toHaveBeenCalledWith(
        "/api/v1/persona/profiles/persona-1/visual-packs",
        expect.objectContaining({ method: "GET" })
      )
    )

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )

    await act(async () => {
      personaOnePacks.resolve({
        ok: true,
        json: async () => ({ packs: [], active_pack: null })
      })
    })
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()

    await waitFor(() =>
      expect(mocks.fetchWithAuth).toHaveBeenCalledWith(
        "/api/v1/persona/profiles/persona-2/visual-packs",
        expect.objectContaining({ method: "GET" })
      )
    )

    await act(async () => {
      personaTwoPacks.resolve({
        ok: true,
        json: async () => ({
          packs: [activePack],
          active_pack: activePack
        })
      })
    })

    await screen.findByTestId("persona-visual-pack-status")
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  })

  it("does not reuse loaded setup state after switching personas", async () => {
    const activePack = makeVisualPack({
      id: "persona-2-pack",
      persona_id: "persona-2",
      status: "active"
    })
    const personaTwoPacks = deferredResponse<any>()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return personaTwoPacks.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await findGuidedBuilder()

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )

    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()

    await act(async () => {
      personaTwoPacks.resolve({
        ok: true,
        json: async () => ({
          packs: [activePack],
          active_pack: activePack
        })
      })
    })

    await screen.findByTestId("persona-visual-pack-status")
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
  })

  it("clears pack loading when inactive state invalidates an in-flight load", async () => {
    const personaPacks = deferredResponse<any>()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return personaPacks.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const refreshButton = await screen.findByTestId(
      "persona-visual-pack-refresh-button"
    )
    await waitFor(() => expect(refreshButton).toBeDisabled())

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive={false}
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-refresh-button")).toBeEnabled()
    )
    expect(screen.getByTestId("persona-visual-pack-refresh-button")).toHaveTextContent(
      "Refresh"
    )
  })

  it("ignores stale draft creation after switching personas", async () => {
    const createDeferred = deferredResponse<any>()
    const staleDraft = makeVisualPack({
      id: "stale-draft",
      persona_id: "persona-1",
      title: "Stale draft"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "POST") {
        return createDeferred.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await findGuidedBuilder()
    fireEvent.change(screen.getByTestId("persona-visual-pack-title-input"), {
      target: { value: "Stale draft" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-create-pack"))

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await findGuidedBuilder()

    await act(async () => {
      createDeferred.resolve({
        ok: true,
        json: async () => staleDraft
      })
    })

    expect(screen.queryByText("Stale draft")).not.toBeInTheDocument()
    expect(screen.getByTestId("buddy-guided-builder")).toBeInTheDocument()
  })

  it("shows draft-review setup copy when drafts exist but no active pack exists", async () => {
    const oldDraft = makeVisualPack({ id: "old-draft", title: "Old draft" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [oldDraft], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const builder = await findGuidedBuilder()
    expect(builder).toHaveTextContent("Review draft readiness")
    expect(builder).toHaveTextContent("review")
  })

  it("copies the recommended default as a selected inactive draft without activating it", async () => {
    const calls: string[] = []
    const copiedDraft = makeVisualPack({
      id: "copied-draft",
      title: "Search Lens Buddy",
      status: "draft"
    })
    let packsResponse = { packs: [], active_pack: null as any }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse(packsResponse)
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/search-lens-basic/copy" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toEqual({ target_persona_id: "persona-1" })
        packsResponse = { packs: [copiedDraft], active_pack: null }
        return okResponse(copiedDraft)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await clickRecommendedStarterCopy()

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "copied-draft"
      )
    )
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
    expect(calls).toContain(
      "POST /api/v1/persona/visual-starter-packs/search-lens-basic/copy"
    )
    expect(calls.some((call) => call.includes("/activate"))).toBe(false)
  })

  it("keeps the copied draft selected after reload instead of falling back to an older draft", async () => {
    const calls: string[] = []
    const oldDraft = makeVisualPack({ id: "old-draft", title: "Old draft" })
    const copiedDraft = makeVisualPack({
      id: "copied-draft",
      title: "Copied starter",
      status: "draft"
    })
    let visualPackListCalls = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        visualPackListCalls += 1
        return okResponse(
          visualPackListCalls === 1
            ? { packs: [oldDraft], active_pack: null }
            : { packs: [oldDraft, copiedDraft], active_pack: null }
        )
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/search-lens-basic/copy" &&
        method === "POST"
      ) {
        return okResponse(copiedDraft)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByTestId("persona-visual-pack-select")).toHaveValue(
      "old-draft"
    )
    await clickRecommendedStarterCopy()

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "copied-draft"
      )
    )
    expect(calls.some((call) => call.includes("/activate"))).toBe(false)
  })

  it("ignores stale starter copy responses after switching personas", async () => {
    const calls: string[] = []
    const copyDeferred = deferredResponse<any>()
    const staleCopiedDraft = makeVisualPack({
      id: "stale-copied-draft",
      title: "Stale copied starter",
      status: "draft",
      persona_id: "persona-1"
    })
    const activePack = makeVisualPack({
      id: "persona-2-active",
      title: "Active persona two",
      status: "active",
      persona_id: "persona-2"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/search-lens-basic/copy" &&
        method === "POST"
      ) {
        return copyDeferred.promise
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await clickRecommendedStarterCopy()
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/visual-starter-packs/search-lens-basic/copy"
      )
    )

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "persona-2-active"
      )
    )

    await act(async () => {
      copyDeferred.resolve({
        ok: true,
        json: async () => staleCopiedDraft
      })
    })

    expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
      "persona-2-active"
    )
    expect(screen.queryByText("Stale copied starter")).not.toBeInTheDocument()
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()
    expect(
      calls.filter(
        (call) =>
          call === "GET /api/v1/persona/profiles/persona-1/visual-packs"
      )
    ).toHaveLength(1)
  })

  it("disables starter copy when starter catalog loading fails while keeping import and blank choices usable", async () => {
    const clickFileInput = vi
      .spyOn(HTMLInputElement.prototype, "click")
      .mockImplementation(() => undefined)

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return Promise.reject(new Error("catalog failed"))
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const builder = await findGuidedBuilder()
    await waitFor(() => expect(builder).toHaveTextContent("catalog failed"))
    expect(within(builder).queryByRole("button", { name: "Copy as draft" })).not.toBeInTheDocument()
    fireEvent.click(within(builder).getByRole("button", { name: "Start blank" }))
    expect(screen.getByTestId("persona-visual-pack-title-input")).toHaveFocus()
    fireEvent.click(within(builder).getByRole("button", { name: "Import Persona Visual pack" }))
    expect(await screen.findByTestId("persona-visual-import-preview-input")).toBeVisible()
    expect(clickFileInput).not.toHaveBeenCalled()
  })

  it("focuses the draft title input when Start blank is selected", async () => {
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const sourcePicker = await screen.findByTestId("buddy-builder-source-picker")
    fireEvent.click(within(sourcePicker).getByRole("button", { name: "Start blank" }))
    expect(screen.getByTestId("persona-visual-pack-title-input")).toHaveFocus()
  })

  it("shows import preview from the guided import source when there are no packs", async () => {
    const clickFileInput = vi
      .spyOn(HTMLInputElement.prototype, "click")
      .mockImplementation(() => undefined)

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const input = await selectNativeImportSource()
    expect(input).toBeVisible()
    expect(clickFileInput).not.toHaveBeenCalled()
  })

  it("shows the guided starter catalog and copies the chosen non-recommended starter", async () => {
    const calls: string[] = []
    const copiedDraft = makeVisualPack({
      id: "alt-copied-draft",
      title: "Alt starter",
      status: "draft"
    })
    let packsResponse = { packs: [], active_pack: null as any }
    const catalogWithAlternates = {
      starter_packs: [
        ...starterCatalogPayload.starter_packs,
        {
          id: "alt-starter",
          title: "Alt Starter",
          description: "Alternate bundled starter",
          renderer_type: "sprite_frames",
          manifest_version: 1,
          states_offered: ["idle", "speaking"],
          asset_count: 2,
          total_bytes: 1024,
          tags: ["alt", "starter"],
          license_label: "bundled-alt",
          complexity_tier: "intermediate",
          production_status: "scaffold",
          neutral_anchor_required: true,
          expected_asset_groups: [
            "neutral_anchor",
            "static_talking_reaction_sheet"
          ],
          animation_coverage_notes: [
            "Scaffold fixture only; replace with authored reactions.",
            "Secondary motion pass still needs review."
          ]
        }
      ]
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse(packsResponse)
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(catalogWithAlternates)
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/alt-starter/copy" &&
        method === "POST"
      ) {
        packsResponse = { packs: [copiedDraft], active_pack: null }
        return okResponse(copiedDraft)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const picker = await screen.findByTestId("buddy-builder-starter-alt-starter")
    expect(picker).toHaveTextContent("Alt Starter")
    expect(picker).toHaveTextContent("Alternate bundled starter")
    expect(picker).toHaveTextContent("Template only. Add artwork before activation.")
    fireEvent.click(screen.getByText("Custom artwork templates"))

    fireEvent.click(within(picker).getByRole("button", { name: "Copy template as draft" }))

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "alt-copied-draft"
      )
    )
    expect(calls).toContain(
      "POST /api/v1/persona/visual-starter-packs/alt-starter/copy"
    )
    expect(calls.some((call) => call.includes("search-lens-basic/copy"))).toBe(false)
  })

  it("localizes loading and refresh labels while candidates are loading", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    let resolveCandidates: (value: unknown) => void = () => undefined

    mocks.translate.mockImplementation(
      (
        key: string,
        defaultValueOrOptions?:
          | string
          | {
              defaultValue?: string
            }
      ) => {
        if (key === "common:loading.title") return "Localized loading"
        if (key === "common:refresh") return "Localized refresh"
        if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
        if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
        return key
      }
    )
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      const backgroundResponse = mockVisualPackBackgroundGet(path, method)
      if (backgroundResponse) return backgroundResponse
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return new Promise((resolve) => {
          resolveCandidates = resolve
        })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse({ starter_packs: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
    const candidatesRefreshButton = await screen.findByTestId(
      "persona-visual-candidates-refresh-button"
    )
    await waitFor(() =>
      expect(candidatesRefreshButton).toHaveTextContent("Localized loading")
    )

    resolveCandidates({
      ok: true,
      json: async () => ({ candidates: [] })
    })

    await waitFor(() =>
      expect(candidatesRefreshButton).toHaveTextContent("Localized refresh")
    )
  })

  it("preserves the current pack selection when refreshing packs", async () => {
    const activePack = {
      id: "pack-active",
      persona_id: "persona-1",
      title: "Active pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const draftPack = {
      id: "pack-draft",
      persona_id: "persona-1",
      title: "Draft pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 4
    }
    let listRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        listRequests += 1
        return okResponse({
          packs: [activePack, draftPack],
          active_pack: activePack
        })
      }
      if (
        path.startsWith("/api/v1/persona/profiles/persona-1/visual-packs/") &&
        path.endsWith("/generated-candidates") &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const select = await screen.findByTestId("persona-visual-pack-select")
    await waitFor(() => expect(select).toHaveValue("pack-active"))

    fireEvent.change(select, { target: { value: "pack-draft" } })
    expect(select).toHaveValue("pack-draft")

    fireEvent.click(screen.getByTestId("persona-visual-pack-refresh-button"))

    await waitFor(() => expect(listRequests).toBeGreaterThan(1))
    expect(select).toHaveValue("pack-draft")
  })

  it("shows selected pack health diagnostics from the shared visual pack classifier", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: [visualAssets[0]],
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      const backgroundResponse = mockVisualPackBackgroundGet(path, method)
      if (backgroundResponse) return backgroundResponse
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const health = await screen.findByTestId("persona-visual-pack-health")
    await waitFor(() => {
      expect(health).toHaveTextContent("Visual asset is missing")
      expect(health).toHaveTextContent("asset-b")
    })
    expect(health).toHaveClass("border-danger/30")
    expect(health).toHaveClass("text-danger")
  })

  it("explains visual pack ownership and active pack semantics", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const ownership = await screen.findByTestId("persona-visual-ownership-copy")
    expect(ownership).toHaveTextContent("Assets are user-owned")
    expect(ownership).toHaveTextContent("attached to Garden Helper by default")
    expect(ownership).toHaveTextContent("stored as manifests")
    expect(ownership).toHaveTextContent(
      "The active pack is the one the persona avatar renders now"
    )
  })

  it("clarifies import export and generated candidate review semantics", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByTestId("persona-visual-pack-status")).toHaveTextContent(
      "draft"
    )
    const portability = await screen.findByTestId("persona-visual-portability-copy")
    expect(portability).toHaveTextContent(
      "Import preview validates a portable pack archive before it changes this persona"
    )
    expect(portability).toHaveTextContent(
      "Commit import creates a reviewed draft pack"
    )
    expect(portability).toHaveTextContent(
      "Export downloads a portable archive and does not publish to a shared library"
    )

    expect(screen.getByTestId("persona-visual-generation-review-copy")).toHaveTextContent(
      "Generated candidates stay in review until accepted"
    )
  })

  it("copies a bundled starter pack as an inactive draft before activation", async () => {
    const calls: string[] = []
    const copiedPack = {
      id: "starter-copy-1",
      persona_id: "persona-1",
      title: "Search Lens Buddy",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 1
    }
    let starterCopied = false

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse(starterCopied ? [copiedPack] : [])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse({
          starter_packs: [
            {
              id: "search-lens-basic",
              title: "Search Lens Buddy",
              description: "A deterministic sprite-frame starter.",
              renderer_type: "sprite_frames",
              manifest_version: 1,
              states_offered: ["idle", "listening", "thinking", "speaking", "error"],
              asset_count: 1,
              total_bytes: 92,
              tags: ["starter", "sprite_frames"],
              license_label: "bundled",
              complexity_tier: "basic",
              production_status: "art_ready",
              neutral_anchor_required: true,
              expected_asset_groups: [
                "identity_brief",
                "neutral_anchor",
                "preview_image",
                "required_state_loops"
              ],
              animation_coverage_notes: [
                "Reviewed bundled basic default with neutral-anchor-derived required-state loops."
              ]
            }
          ]
        })
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/search-lens-basic/copy" &&
        method === "POST"
      ) {
        starterCopied = true
        expect(parseJsonBody(init?.body)).toMatchObject({
          target_persona_id: "persona-1"
        })
        return okResponse(copiedPack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/starter-copy-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/starter-copy-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-empty")).toHaveTextContent(
        "does not have a visual pack yet"
      )
    )
    expect(await findGuidedBuilder()).toHaveTextContent("Search Lens Buddy")

    await clickRecommendedStarterCopy()

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "starter-copy-1"
      )
    )
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
    expect(
      calls.some((call) => call.includes("/starter-copy-1/activate"))
    ).toBe(false)
  })

  it("keeps a copied starter draft visible when the post-copy pack refresh fails", async () => {
    const copiedPack = {
      id: "starter-copy-1",
      persona_id: "persona-1",
      title: "Search Lens Buddy",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 1
    }
    let packListRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        packListRequests += 1
        if (packListRequests > 1) {
          return Promise.resolve({
            ok: false,
            status: 503,
            error: "Pack refresh failed",
            json: async () => ({ detail: "Pack refresh failed" })
          })
        }
        return okResponse([])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (
        path === "/api/v1/persona/visual-starter-packs/search-lens-basic/copy" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toMatchObject({
          target_persona_id: "persona-1"
        })
        return okResponse(copiedPack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/starter-copy-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/starter-copy-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await clickRecommendedStarterCopy()

    await waitFor(() => expect(screen.getByText("Pack refresh failed")).toBeInTheDocument())
    expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
      "starter-copy-1"
    )
  })

  it("ignores stale starter pack responses after switching personas", async () => {
    const firstStarterResponse = deferredResponse<{
      ok: boolean
      json: () => Promise<unknown>
    }>()
    let starterRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs" &&
        method === "GET"
      ) {
        return okResponse([])
      }
      if (
        path === "/api/v1/persona/profiles/persona-2/visual-packs" &&
        method === "GET"
      ) {
        return okResponse([])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        starterRequests += 1
        if (starterRequests === 1) return firstStarterResponse.promise
        return okResponse({
          starter_packs: [
            {
              id: "persona-2-starter",
              title: "Persona 2 Starter",
              renderer_type: "sprite_frames",
              manifest_version: 1,
              states_offered: ["idle"],
              asset_count: 1,
              total_bytes: 96,
              tags: []
            }
          ]
        })
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "First Persona" },
          { id: "persona-2", name: "Second Persona" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="First Persona"
        isActive
      />
    )

    await waitFor(() => expect(starterRequests).toBe(1))

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Second Persona"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("buddy-guided-builder")).toHaveTextContent(
        "Persona 2 Starter"
      )
    )

    await act(async () => {
      firstStarterResponse.resolve({
        ok: true,
        json: async () => ({
          starter_packs: [
            {
              id: "persona-1-starter",
              title: "Persona 1 Starter",
              renderer_type: "sprite_frames",
              manifest_version: 1,
              states_offered: ["idle"],
              asset_count: 1,
              total_bytes: 96,
              tags: []
            }
          ]
        })
      })
      await firstStarterResponse.promise
    })

    expect(screen.getByTestId("buddy-guided-builder")).toHaveTextContent(
      "Persona 2 Starter"
    )
    expect(screen.getByTestId("buddy-guided-builder")).not.toHaveTextContent(
      "Persona 1 Starter"
    )
  })

  it("surfaces reusable visual-pack routes through existing editor controls", async () => {
    const clickFileInput = vi
      .spyOn(HTMLInputElement.prototype, "click")
      .mockImplementation(() => undefined)
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const libraryItem = {
      id: "library-1",
      user_id: "user-1",
      source_persona_id: "persona-1",
      source_pack_id: "pack-1",
      title: "Saved animated pack",
      notes: "Reusable idle and speaking poses.",
      tags: ["idle"],
      source_persona_name: "Source Persona",
      source_pack_title: "Animated pack",
      source_pack_version: 3,
      source_current_version: 3,
      source_available: true,
      source_changed: false,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 2
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Research Buddy" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [libraryItem] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Source Persona"
        isActive
      />
    )

    const reusePanel = await screen.findByTestId("persona-visual-reuse-panel")
    expect(reusePanel).toHaveTextContent("Reuse visual packs")
    expect(reusePanel).toHaveTextContent("user-owned")
    expect(reusePanel).not.toHaveTextContent(/marketplace/i)
    expect(reusePanel).not.toHaveTextContent(/\bVN\b/)
    expect(reusePanel).not.toHaveTextContent(/CYOA/i)

    fireEvent.click(within(reusePanel).getByRole("button", { name: /create draft/i }))
    expect(screen.getByTestId("persona-visual-pack-title-input")).toHaveFocus()

    fireEvent.click(
      within(reusePanel).getByRole("button", { name: /use personal library/i })
    )
    expect(screen.getByTestId("persona-visual-section-library")).toHaveFocus()

    await waitFor(() =>
      expect(
        within(reusePanel).getByRole("button", { name: /duplicate to persona/i })
      ).toBeEnabled()
    )
    fireEvent.click(
      within(reusePanel).getByRole("button", { name: /duplicate to persona/i })
    )
    expect(screen.getByTestId("persona-visual-duplicate-target-select")).toHaveFocus()

    fireEvent.click(within(reusePanel).getByRole("button", { name: /import archive/i }))
    await waitFor(() => expect(clickFileInput).toHaveBeenCalled())
  })

  it("keeps duplicate reuse unavailable until a pack and another persona exist", async () => {
    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([])
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Solo Persona" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Solo Persona"
        isActive
      />
    )

    const reusePanel = await screen.findByTestId("persona-visual-reuse-panel")
    expect(reusePanel).toHaveTextContent("No saved visual packs yet")
    expect(reusePanel).toHaveTextContent("Save a pack here first")
    expect(reusePanel).not.toHaveTextContent("Use one to create")
    expect(reusePanel).toHaveTextContent("Select a pack before duplicating")
    expect(
      within(reusePanel).getByRole("button", { name: /duplicate to persona/i })
    ).toBeDisabled()
    expect(within(reusePanel).getByRole("button", { name: /import archive/i })).toBeEnabled()
    expect(
      within(reusePanel).getByRole("button", { name: /use personal library/i })
    ).toBeEnabled()
  })

  it("loads pack list, creates a draft pack, and uploads the selected asset role", async () => {
    let packs: any[] = []
    const uploadedAssets: any[] = []

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse(packs)
      }
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "POST") {
        const body = parseJsonBody(init?.body)
        const pack = {
          id: "pack-created",
          persona_id: "persona-1",
          title: body.title,
          renderer_type: "sprite_frames",
          status: "draft",
          manifest: body.manifest,
          assets: [],
          version: 1
        }
        packs = [pack]
        return okResponse(pack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-created/assets" &&
        method === "POST"
      ) {
        const form = init?.body as FormData
        const file = form.get("file") as File
        const asset = {
          id: "asset-uploaded",
          pack_id: "pack-created",
          persona_id: "persona-1",
          asset_role: form.get("asset_role"),
          url: "/uploaded.png",
          original_filename: file.name,
          mime_type: file.type,
          byte_size: file.size,
          checksum_sha256: "sha-uploaded"
        }
        uploadedAssets.push(asset)
        packs = [{ ...packs[0], assets: [asset] }]
        return okResponse(asset)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const emptyState = await screen.findByTestId("persona-visual-pack-empty")
    expect(emptyState).toHaveTextContent(
      "Garden Helper's persona avatar does not have a visual pack yet."
    )
    expect(emptyState).toHaveTextContent("Choose a ready-made avatar above, or create a custom draft here.")
    expect(emptyState).toHaveTextContent(
      "Custom drafts support uploaded artwork, state animations, and generation. Review and activate when ready."
    )
    expect(emptyState).not.toHaveTextContent("VN")
    expect(emptyState).not.toHaveTextContent("CYOA")
    fireEvent.change(screen.getByTestId("persona-visual-pack-title-input"), {
      target: { value: "First pack" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-create-pack"))

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    expect(screen.getAllByText("First pack").length).toBeGreaterThan(0)

    fireEvent.change(screen.getByTestId("persona-visual-upload-role-select"), {
      target: { value: "sprite_sheet" }
    })
    const file = new File(["fake image"], "sheet.png", { type: "image/png" })
    fireEvent.change(screen.getByTestId("persona-visual-upload-input"), {
      target: { files: [file] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-upload-button"))

    await waitFor(() => expect(uploadedAssets).toHaveLength(1))
    expect(uploadedAssets[0].asset_role).toBe("sprite_sheet")
    expect(await screen.findByText("sheet.png")).toBeInTheDocument()
  })

  it("edits state mappings, frame order, sprite-sheet regions, preview frame, and authored triggers", async () => {
    const savedManifests: any[] = []
    let pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/manifest" &&
        method === "PATCH"
      ) {
        const body = parseJsonBody(init?.body)
        savedManifests.push(body.manifest)
        pack = { ...pack, manifest: body.manifest, version: 4 }
        return okResponse(pack)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    // Pack metadata renders before the manifest-derived controls initialize.
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-state-idle-select")).toHaveValue("idle")
    )
    fireEvent.change(screen.getByTestId("persona-visual-state-speaking-select"), {
      target: { value: "idle" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-animation-select"), {
      target: { value: "idle" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-frame-move-down-0"))
    const firstFrame = screen.getByTestId("persona-visual-frame-row-0")
    fireEvent.change(within(firstFrame).getByTestId("persona-visual-frame-region-x"), {
      target: { value: "8" }
    })
    fireEvent.change(within(firstFrame).getByTestId("persona-visual-frame-region-y"), {
      target: { value: "4" }
    })
    fireEvent.change(within(firstFrame).getByTestId("persona-visual-frame-region-width"), {
      target: { value: "64" }
    })
    fireEvent.change(within(firstFrame).getByTestId("persona-visual-frame-region-height"), {
      target: { value: "48" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-preview-frame-select"), {
      target: { value: "1" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-trigger-source-select"), {
      target: { value: "tool_category" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-trigger-match-input"), {
      target: { value: "notes" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-trigger-state-select"), {
      target: { value: "tool_running" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-trigger-duration-input"), {
      target: { value: "2500" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-trigger-priority-input"), {
      target: { value: "20" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-add-trigger"))
    fireEvent.click(screen.getByTestId("persona-visual-save-manifest"))

    await waitFor(() => expect(savedManifests).toHaveLength(1))
    const saved = savedManifests[0]
    expect(saved.states.speaking.animation_id).toBe("idle")
    expect(saved.animations.idle.frames.map((frame: any) => frame.asset_id)).toEqual([
      "asset-b",
      "asset-a"
    ])
    expect(saved.animations.idle.frames[0].region).toEqual({
      x: 8,
      y: 4,
      width: 64,
      height: 48
    })
    expect(saved.animations.idle.preview_frame).toBe(1)
    expect(saved.authored_triggers[0]).toMatchObject({
      source: "tool_category",
      match: "notes",
      state: "tool_running",
      duration_ms: 2500,
      priority: 20
    })
  })

  it("delegates guided builder state configuration saving to the manifest save endpoint", async () => {
    const savedManifests: any[] = []
    let pack = makeVisualPack({ status: "draft" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/manifest" &&
        method === "PATCH"
      ) {
        const body = parseJsonBody(init?.body)
        savedManifests.push(body.manifest)
        pack = { ...pack, manifest: body.manifest, version: 4 }
        return okResponse(pack)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByTestId("buddy-state-configuration-panel")).toHaveTextContent(
      "Configure visual states"
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-state-idle-select")).toHaveValue("idle")
    )
    fireEvent.click(
      screen.getByRole("button", { name: "Save visual state configuration" })
    )

    await waitFor(() => expect(savedManifests).toHaveLength(1))
    expect(savedManifests[0].states.idle.animation_id).toBe("idle")
  })

  it("blocks activation when required states are missing, then saves, activates, and deactivates", async () => {
    const calls: string[] = []
    let pack: any = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Incomplete pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: {
        manifest_version: 1,
        renderer_type: "sprite_frames",
        states: { idle: { animation_id: "idle" } },
        animations: {
          idle: { frames: [{ asset_id: "asset-a" }], frame_rate: 1, loop: true }
        },
        fallbacks: {},
        authored_triggers: []
      },
      assets: [visualAssets[0]],
      version: 1
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/manifest" &&
        method === "PATCH"
      ) {
        const body = parseJsonBody(init?.body)
        pack = { ...pack, manifest: body.manifest, version: 2 }
        return okResponse(pack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/reviews" &&
        method === "POST"
      ) {
        const body = parseJsonBody(init?.body)
        pack = {
          ...pack,
          review: {
            id: "review-1",
            pack_id: "pack-1",
            user_id: "user-1",
            reviewer_user_id: "user-1",
            fingerprint: "a".repeat(64),
            pack_version: body.expected_version,
            reviewed_at: "2026-08-24T00:00:00Z",
            created_at: "2026-08-24T00:00:00Z"
          }
        }
        return okResponse(pack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/activate" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toEqual({
          expected_version: 2,
          reviewed_fingerprint: "a".repeat(64)
        })
        pack = { ...pack, status: "active" }
        return okResponse(pack)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/deactivate" &&
        method === "POST"
      ) {
        pack = { ...pack, status: "archived" }
        return okResponse({ status: "deactivated", persona_id: "persona-1" })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    expect(screen.getByTestId("buddy-guided-builder")).toHaveTextContent(
      "review"
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-validation-errors")).toHaveTextContent(
        "Missing required visual states: listening, thinking, speaking, error"
      )
    )
    expect(screen.getByTestId("persona-visual-activate-button")).toBeDisabled()

    for (const state of ["listening", "thinking", "speaking", "error"]) {
      fireEvent.change(screen.getByTestId(`persona-visual-state-${state}-select`), {
        target: { value: "idle" }
      })
    }
    fireEvent.click(screen.getByTestId("persona-visual-save-manifest"))
    await waitFor(() =>
      expect(calls).toContain(
        "PATCH /api/v1/persona/profiles/persona-1/visual-packs/pack-1/manifest"
      )
    )
    await waitFor(() =>
      expect(screen.queryByTestId("persona-visual-validation-errors")).not.toBeInTheDocument()
    )

    expect(screen.getByTestId("persona-visual-activate-button")).toBeDisabled()
    fireEvent.click(screen.getByTestId("persona-visual-review-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/reviews"
      )
    )
    expect(screen.getByTestId("persona-visual-shared-still-warning")).toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-activate-button")).not.toBeDisabled()
    fireEvent.click(screen.getByTestId("persona-visual-activate-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/activate"
      )
    )
    expect(await screen.findByTestId("persona-visual-pack-status")).toHaveTextContent("active")
    expect(screen.queryByTestId("visual-buddy-setup-choice-card")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("persona-visual-deactivate-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/deactivate"
      )
    )
    expect(await screen.findByTestId("buddy-guided-builder")).toHaveTextContent(
      "review"
    )
  })

  it("forks an active pack revision before saving edited manifest data", async () => {
    const calls: Array<{ path: string; method: string; body: any }> = []
    const activePack = makeVisualPack({
      id: "pack-active",
      persona_id: "persona-1",
      title: "Active avatar",
      status: "active"
    })
    const forkedPack = {
      ...activePack,
      id: "pack-fork",
      status: "draft",
      parent_pack_id: "pack-active",
      revision_number: 2,
      version: 2,
      review: null
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push({ path, method, body: parseJsonBody(init?.body) })
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-active/fork" &&
        method === "POST"
      ) {
        return okResponse(forkedPack)
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({ ok: false, status: 404, json: async () => ({}) })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("active")
    )
    fireEvent.click(screen.getByTestId("persona-visual-save-manifest"))

    await waitFor(() =>
      expect(calls).toContainEqual(
        expect.objectContaining({
          path: "/api/v1/persona/profiles/persona-1/visual-packs/pack-active/fork",
          method: "POST",
          body: expect.objectContaining({ expected_version: 3 })
        })
      )
    )
    expect(await screen.findByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
    expect(calls.some((call) => call.path.endsWith("/manifest") && call.method === "PATCH")).toBe(false)
  })

  it("ignores stale activation after switching personas", async () => {
    const activateDeferred = deferredResponse<any>()
    const pack = makeVisualPack({
      id: "pack-1",
      persona_id: "persona-1",
      title: "Draft to activate",
      status: "draft"
    })
    const activatedPack = {
      ...pack,
      status: "active"
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/activate" &&
        method === "POST"
      ) {
        return activateDeferred.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-activate-button"))

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await findGuidedBuilder()

    await act(async () => {
      activateDeferred.resolve({
        ok: true,
        json: async () => activatedPack
      })
    })

    expect(screen.queryByText("Draft to activate")).not.toBeInTheDocument()
    expect(screen.getByTestId("buddy-guided-builder")).toBeInTheDocument()
  })

  it("enqueues generation jobs and accepts or rejects review candidates", async () => {
    const calls: string[] = []
    const candidate = {
      id: "candidate-1",
      pack_id: "pack-1",
      persona_id: "persona-1",
      job_id: "job-1",
      status: "review",
      proposed_manifest_patch: {
        states: { thinking: { animation_id: "generated-thinking" } }
      },
      generated_asset_ids: ["asset-a"],
      generated_assets: [visualAssets[0]],
      prompt: "make a thinking pose",
      failure_reason: null,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 1
    }
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [candidate] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-jobs" &&
        method === "POST"
      ) {
        return okResponse({ job_id: "job-created", status: "queued" })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/candidates/candidate-1/review" &&
        method === "POST"
      ) {
        return okResponse({
          ...candidate,
          status: parseJsonBody(init?.body).status
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByText("make a thinking pose")).toBeInTheDocument()
    fireEvent.change(screen.getByTestId("persona-visual-generation-prompt-input"), {
      target: { value: "make a speaking pose" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-generation-target-state-select"), {
      target: { value: "speaking" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-generation-enqueue-button"))

    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-jobs"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-candidate-accept-candidate-1"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/candidates/candidate-1/review"
      )
    )
    // AntD clears its loading state after the accepted status renders.
    expect(await screen.findByText("Candidate accepted.")).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-candidate-reject-candidate-1"))
        .not.toHaveClass("ant-btn-loading")
    )
    fireEvent.click(screen.getByTestId("persona-visual-candidate-reject-candidate-1"))
    await waitFor(() =>
      expect(
        calls.filter((call) =>
          call.includes("/visual-packs/pack-1/candidates/candidate-1/review")
        )
      ).toHaveLength(2)
    )
    expect(await screen.findByText("Candidate rejected.")).toBeInTheDocument()
  })

  it("clamps stale generation target states after switching packs", async () => {
    const queuedPayloads: any[] = []
    const customState = asPersonaVisualCustomStateId("tool.notes_search")
    const customManifest = {
      ...structuredClone(baseManifest),
      state_catalog: {
        [customState]: {
          label: "Searching notes",
          kind: "tool_variant"
        }
      },
      states: {
        ...structuredClone(baseManifest).states,
        [customState]: { animation_id: "thinking" }
      }
    }
    const customPack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Custom pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: customManifest,
      assets: visualAssets,
      version: 3
    }
    const plainPack = {
      id: "pack-2",
      persona_id: "persona-1",
      title: "Plain pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 1
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([customPack, plainPack])
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-2/generation-jobs" &&
        method === "POST"
      ) {
        queuedPayloads.push(parseJsonBody(init?.body))
        return okResponse({ job_id: "job-created", status: "queued" })
      }
      const backgroundResponse = mockVisualPackBackgroundGet(path, method)
      if (backgroundResponse) return backgroundResponse
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-1")
    )
    // The selected pack ID is available before its custom-state options.
    await waitFor(() =>
      expect(
        within(screen.getByTestId("persona-visual-generation-target-state-select"))
          .getByRole("option", { name: "tool.notes_search" })
      ).toHaveValue("tool.notes_search")
    )
    fireEvent.change(screen.getByTestId("persona-visual-generation-target-state-select"), {
      target: { value: "tool.notes_search" }
    })
    expect(screen.getByTestId("persona-visual-generation-target-state-select")).toHaveValue(
      "tool.notes_search"
    )

    fireEvent.change(screen.getByTestId("persona-visual-pack-select"), {
      target: { value: "pack-2" }
    })

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-2")
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-generation-target-state-select")).toHaveValue(
        "thinking"
      )
    )

    fireEvent.change(screen.getByTestId("persona-visual-generation-prompt-input"), {
      target: { value: "make a thinking pose" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-generation-enqueue-button"))

    await waitFor(() => expect(queuedPayloads).toHaveLength(1))
    expect(queuedPayloads[0]).toMatchObject({
      target_state: "thinking"
    })
  })

  it("ignores stale generated candidate lists after switching personas", async () => {
    const staleCandidate = {
      id: "stale-candidate",
      pack_id: "pack-1",
      persona_id: "persona-1",
      job_id: "job-stale",
      status: "review",
      proposed_manifest_patch: {},
      generated_asset_ids: ["asset-a"],
      generated_assets: [visualAssets[0]],
      prompt: "stale generated pose",
      failure_reason: null,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 1
    }
    const packOne = makeVisualPack({ id: "pack-1", persona_id: "persona-1" })
    const packTwo = makeVisualPack({ id: "pack-2", persona_id: "persona-2" })
    const candidatesDeferred = deferredResponse<any>()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([packOne])
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse([packTwo])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return candidatesDeferred.promise
      }
      if (
        path === "/api/v1/persona/profiles/persona-2/visual-packs/pack-2/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(mocks.fetchWithAuth).toHaveBeenCalledWith(
        "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates",
        expect.objectContaining({ method: "GET" })
      )
    )

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )

    await act(async () => {
      candidatesDeferred.resolve({
        ok: true,
        json: async () => ({ candidates: [staleCandidate] })
      })
    })

    expect(screen.queryByText("stale generated pose")).not.toBeInTheDocument()
  })

  it("ignores stale accepted candidate reviews after switching personas", async () => {
    const reviewDeferred = deferredResponse<any>()
    const candidate = {
      id: "candidate-1",
      pack_id: "pack-1",
      persona_id: "persona-1",
      job_id: "job-1",
      status: "review",
      proposed_manifest_patch: {},
      generated_asset_ids: ["asset-a"],
      generated_assets: [visualAssets[0]],
      prompt: "candidate to accept",
      failure_reason: null,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 1
    }
    const packOne = makeVisualPack({ id: "pack-1", persona_id: "persona-1" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([packOne])
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [candidate] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/candidates/candidate-1/review" &&
        method === "POST"
      ) {
        return reviewDeferred.promise
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    expect(await screen.findByText("candidate to accept")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("persona-visual-candidate-accept-candidate-1"))

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await findGuidedBuilder()

    await act(async () => {
      reviewDeferred.resolve({
        ok: true,
        json: async () => ({ ...candidate, status: "accepted" })
      })
    })

    expect(screen.queryByText("candidate to accept")).not.toBeInTheDocument()
    expect(screen.getByTestId("buddy-guided-builder")).toBeInTheDocument()
  })

  it("disables visual generation when the Jobs worker is unavailable", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse({
          ...readyGenerationReadiness,
          available: false,
          worker_enabled: false,
          reasons: ["jobs_worker_disabled"]
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const readiness = await screen.findByTestId("persona-visual-generation-readiness")
    expect(readiness).toHaveTextContent("Generation worker is not enabled.")
    expect(readiness).toHaveTextContent("Jobs queue: generation")

    fireEvent.change(screen.getByTestId("persona-visual-generation-prompt-input"), {
      target: { value: "make an idle pose" }
    })

    expect(screen.getByTestId("persona-visual-generation-enqueue-button")).toBeDisabled()
    expect(calls).not.toContain(
      "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-jobs"
    )
  })

  it("disables visual generation when no image provider is configured", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse({
          ...readyGenerationReadiness,
          available: false,
          image_backend_available: false,
          default_backend: null,
          enabled_backends: [],
          reasons: ["image_backend_unavailable"]
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const readiness = await screen.findByTestId("persona-visual-generation-readiness")
    expect(readiness).toHaveTextContent("No image generation provider is configured.")
    expect(readiness).toHaveTextContent("Enable an image backend before queueing a persona avatar visual generation job.")

    fireEvent.change(screen.getByTestId("persona-visual-generation-prompt-input"), {
      target: { value: "make an idle pose" }
    })

    expect(screen.getByTestId("persona-visual-generation-enqueue-button")).toBeDisabled()
    expect(calls).not.toContain(
      "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-jobs"
    )
  })

  it("ignores stale generation readiness responses after switching packs", async () => {
    const delayedPackOneReadiness = deferredResponse<Awaited<ReturnType<typeof okResponse>>>()
    const packOne = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const packTwo = {
      ...packOne,
      id: "pack-2",
      title: "Second pack",
      manifest: structuredClone(baseManifest)
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([packOne, packTwo])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-2/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return delayedPackOneReadiness.promise
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-2/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse({
          ...readyGenerationReadiness,
          available: false,
          image_backend_available: false,
          default_backend: null,
          enabled_backends: [],
          reasons: ["image_backend_unavailable"]
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-1")
    )
    fireEvent.change(screen.getByTestId("persona-visual-pack-select"), {
      target: { value: "pack-2" }
    })

    const readiness = await screen.findByTestId("persona-visual-generation-readiness")
    expect(readiness).toHaveTextContent("No image generation provider is configured.")

    await act(async () => {
      delayedPackOneReadiness.resolve(await okResponse(readyGenerationReadiness))
      await delayedPackOneReadiness.promise
    })

    expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-2")
    expect(screen.getByTestId("persona-visual-generation-readiness")).toHaveTextContent(
      "No image generation provider is configured."
    )
  })

  it("ignores stale duplicate target responses after switching personas", async () => {
    const delayedPersonaOneTargets = deferredResponse<Awaited<ReturnType<typeof okResponse>>>()
    const personaOnePack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Source pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const personaTwoPack = {
      ...personaOnePack,
      id: "pack-2",
      persona_id: "persona-2",
      title: "Target pack",
      assets: visualAssets.map((asset) => ({
        ...asset,
        pack_id: "pack-2",
        persona_id: "persona-2"
      }))
    }
    let catalogCalls = 0
    const calls: string[] = []

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([personaOnePack])
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse([personaTwoPack])
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        catalogCalls += 1
        if (catalogCalls === 1) return delayedPersonaOneTargets.promise
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Target Persona" }
        ])
      }
      if (
        path === "/api/v1/persona/profiles/persona-2/visual-packs/pack-2/duplicate" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toEqual({
          target_persona_id: "persona-1",
          title: "Copy of Target pack"
        })
        return okResponse({
          ...personaTwoPack,
          id: "pack-copy",
          persona_id: "persona-1",
          status: "draft",
          parent_pack_id: "pack-2"
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Source Persona"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-1")
    )
    await waitFor(() => expect(catalogCalls).toBe(1))

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Target Persona"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue("pack-2")
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-duplicate-target-select")).toHaveValue(
        "persona-1"
      )
    )

    await act(async () => {
      delayedPersonaOneTargets.resolve(
        await okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Target Persona" }
        ])
      )
      await delayedPersonaOneTargets.promise
    })

    expect(screen.getByTestId("persona-visual-duplicate-target-select")).toHaveValue(
      "persona-1"
    )
    expect(screen.getByTestId("persona-visual-duplicate-target-select")).not.toHaveTextContent(
      "Target Persona"
    )
    fireEvent.click(screen.getByTestId("persona-visual-duplicate-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-2/visual-packs/pack-2/duplicate"
      )
    )
  })

  it("duplicates a visual pack to another persona as a draft", async () => {
    const sourcePack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const duplicatedPack = {
      ...sourcePack,
      id: "pack-duplicate",
      persona_id: "persona-2",
      title: "Research Buddy copy",
      status: "draft",
      parent_pack_id: "pack-1",
      assets: [
        {
          ...visualAssets[0],
          id: "asset-copy",
          pack_id: "pack-duplicate",
          persona_id: "persona-2"
        }
      ]
    }
    const openTarget = vi.fn()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([sourcePack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Research Buddy" }
        ])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/duplicate" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toEqual({
          target_persona_id: "persona-2",
          title: "Research Buddy copy"
        })
        return okResponse(duplicatedPack)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Source Persona"
        isActive
        onOpenPersonaVisuals={openTarget}
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "active"
      )
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-duplicate-target-select")).toHaveTextContent(
        "Research Buddy"
      )
    )
    expect(screen.getByTestId("persona-visual-duplicate-target-select")).not.toHaveTextContent(
      "Source Persona"
    )

    fireEvent.change(screen.getByTestId("persona-visual-duplicate-title-input"), {
      target: { value: "Research Buddy copy" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-duplicate-target-select"), {
      target: { value: "persona-2" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-duplicate-button"))

    await waitFor(() =>
      expect(screen.getByText(/Duplicated as a draft for Research Buddy/)).toBeInTheDocument()
    )
    fireEvent.click(screen.getByTestId("persona-visual-duplicate-open-target"))
    expect(openTarget).toHaveBeenCalledWith("persona-2")
  })

  it("saves the selected pack to the personal library and shows source status", async () => {
    const calls: string[] = []
    const sourcePack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const changedLibraryItem = {
      id: "library-1",
      user_id: "user-1",
      source_persona_id: "persona-1",
      source_pack_id: "pack-1",
      title: "Saved animated pack",
      notes: "Reusable idle and speaking poses.",
      tags: ["idle", "speaking"],
      source_persona_name: "Source Persona",
      source_pack_title: "Animated pack",
      source_pack_version: 2,
      source_current_version: 3,
      source_available: true,
      source_changed: true,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 2
    }
    const savedLibraryItem = {
      ...changedLibraryItem,
      source_pack_version: 3,
      source_changed: false,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([sourcePack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Research Buddy" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [changedLibraryItem] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/library" &&
        method === "POST"
      ) {
        expect(parseJsonBody(init?.body)).toEqual({
          title: "Saved animated pack",
          notes: "Reusable idle and speaking poses.",
          tags: ["idle", "speaking"]
        })
        return okResponse(savedLibraryItem)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Source Persona"
        isActive
      />
    )

    const libraryPanel = await screen.findByTestId("persona-visual-section-library")
    expect(libraryPanel).toHaveTextContent("Personal library")
    expect(within(libraryPanel).getByText("Saved animated pack")).toBeInTheDocument()
    expect(within(libraryPanel).getByText("source changed")).toBeInTheDocument()
    expect(within(libraryPanel).getByText("idle")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("persona-visual-library-save-button"))

    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/pack-1/library"
      )
    )
    expect(await screen.findByText("Saved to personal library.")).toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-library-item-library-1")).toHaveTextContent(
      "Saved animated pack"
    )
  })

  it("shows personal library items and uses them when the selected persona has no packs", async () => {
    const calls: string[] = []
    const sourceLibraryItem = {
      id: "library-1",
      user_id: "user-1",
      source_persona_id: "persona-1",
      source_pack_id: "pack-1",
      title: "Reusable source pack",
      notes: "Useful for new personas.",
      tags: ["idle"],
      source_persona_name: "Source Persona",
      source_pack_title: "Animated pack",
      source_pack_version: 3,
      source_current_version: 3,
      source_available: true,
      source_changed: false,
      created_at: "2026-05-09T00:00:00Z",
      last_modified: "2026-05-09T00:00:00Z",
      version: 2
    }
    const duplicatedPack = {
      id: "pack-library-copy",
      persona_id: "persona-2",
      title: "Reusable source pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      parent_pack_id: "pack-1",
      version: 1
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse([])
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Target Persona" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [sourceLibraryItem] })
      }
      if (path === "/api/v1/persona/visual-library/library-1/use" && method === "POST") {
        expect(parseJsonBody(init?.body)).toEqual({
          target_persona_id: "persona-2"
        })
        return okResponse(duplicatedPack)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Target Persona"
        isActive
      />
    )

    const libraryPanel = await screen.findByTestId("persona-visual-section-library")
    expect(libraryPanel).toHaveTextContent("Personal library")
    expect(within(libraryPanel).getByText("Reusable source pack")).toBeInTheDocument()

    fireEvent.change(screen.getByTestId("persona-visual-library-target-library-1"), {
      target: { value: "persona-2" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-library-use-library-1"))

    await waitFor(() =>
      expect(calls).toContain("POST /api/v1/persona/visual-library/library-1/use")
    )
    expect(
      await screen.findByText(/Library item copied as a draft for Target Persona/)
    ).toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
  })

  it("edits, removes, and uses personal library entries as draft target packs", async () => {
    const calls: string[] = []
    const sourcePack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "active",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    let libraryItems: any[] = [
      {
        id: "library-1",
        user_id: "user-1",
        source_persona_id: "persona-1",
        source_pack_id: "pack-1",
        title: "Reusable source pack",
        notes: "Useful for research persona.",
        tags: ["idle"],
        source_persona_name: "Source Persona",
        source_pack_title: "Animated pack",
        source_pack_version: 3,
        source_current_version: 3,
        source_available: true,
        source_changed: false,
        created_at: "2026-05-09T00:00:00Z",
        last_modified: "2026-05-09T00:00:00Z",
        version: 2
      },
      {
        id: "library-stale",
        user_id: "user-1",
        source_persona_id: null,
        source_pack_id: null,
        title: "Missing source pack",
        notes: null,
        tags: [],
        source_persona_name: null,
        source_pack_title: null,
        source_pack_version: 1,
        source_current_version: null,
        source_available: false,
        source_changed: false,
        created_at: "2026-05-08T00:00:00Z",
        last_modified: "2026-05-08T00:00:00Z",
        version: 1
      }
    ]
    const duplicatedPack = {
      ...sourcePack,
      id: "pack-library-copy",
      persona_id: "persona-2",
      title: "Reusable source pack",
      status: "draft",
      parent_pack_id: "pack-1"
    }
    const openTarget = vi.fn()

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([sourcePack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generation-readiness" &&
        method === "GET"
      ) {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Source Persona" },
          { id: "persona-2", name: "Research Buddy" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: libraryItems })
      }
      if (path === "/api/v1/persona/visual-library/library-1" && method === "PATCH") {
        expect(parseJsonBody(init?.body)).toEqual({
          title: "Edited library title",
          notes: "Ready for reuse.",
          tags: ["idle", "formal"],
          expected_version: 2
        })
        libraryItems = libraryItems.map((item) =>
          item.id === "library-1"
            ? {
                ...item,
                title: "Edited library title",
                notes: "Ready for reuse.",
                tags: ["idle", "formal"],
                version: 3
              }
            : item
        )
        return okResponse(libraryItems[0])
      }
      if (path === "/api/v1/persona/visual-library/library-stale" && method === "DELETE") {
        libraryItems = libraryItems.filter((item) => item.id !== "library-stale")
        return okResponse({ status: "deleted", item_id: "library-stale" })
      }
      if (path === "/api/v1/persona/visual-library/library-1/use" && method === "POST") {
        expect(parseJsonBody(init?.body)).toEqual({
          target_persona_id: "persona-2"
        })
        return okResponse(duplicatedPack)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Source Persona"
        isActive
        onOpenPersonaVisuals={openTarget}
      />
    )

    const staleItem = await screen.findByTestId(
      "persona-visual-library-item-library-stale"
    )
    expect(staleItem).toHaveTextContent("Missing source pack")
    expect(staleItem).toHaveTextContent("unavailable")
    expect(
      screen.getByTestId("persona-visual-library-use-library-stale")
    ).toBeDisabled()

    fireEvent.click(screen.getByTestId("persona-visual-library-edit-library-1"))
    fireEvent.change(screen.getByTestId("persona-visual-library-edit-title-library-1"), {
      target: { value: "Edited library title" }
    })
    fireEvent.change(screen.getByTestId("persona-visual-library-edit-notes-library-1"), {
      target: { value: "Ready for reuse." }
    })
    fireEvent.change(screen.getByTestId("persona-visual-library-edit-tags-library-1"), {
      target: { value: "idle, formal" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-library-save-edit-library-1"))

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-library-item-library-1")).toHaveTextContent(
        "Edited library title"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-library-remove-library-stale"))
    await waitFor(() =>
      expect(calls).toContain("DELETE /api/v1/persona/visual-library/library-stale")
    )
    expect(screen.queryByText("Missing source pack")).not.toBeInTheDocument()

    fireEvent.change(screen.getByTestId("persona-visual-library-target-library-1"), {
      target: { value: "persona-2" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-library-use-library-1"))

    await waitFor(() =>
      expect(calls).toContain("POST /api/v1/persona/visual-library/library-1/use")
    )
    expect(
      await screen.findByText(/Library item copied as a draft for Research Buddy/)
    ).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("persona-visual-duplicate-open-target"))
    expect(openTarget).toHaveBeenCalledWith("persona-2")
  })

  it("queues, polls, and downloads visual pack exports through the authenticated client", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const createObjectUrl = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:persona-visual-export")
    const revokeObjectUrl = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => undefined)
    const clickDownload = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined)

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any; responseType?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/export" &&
        method === "POST"
      ) {
        return okResponse({
          job_id: "export-job-1",
          portability_job_id: "portability-1",
          operation: "export",
          persona_id: "persona-1",
          pack_id: "pack-1",
          status: "queued",
          stage: "queued",
          download_url: null
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/exports/export-job-1" &&
        method === "GET"
      ) {
        return okResponse({
          job_id: "export-job-1",
          portability_job_id: "portability-1",
          operation: "export",
          persona_id: "persona-1",
          pack_id: "pack-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          progress: { assets: 2 },
          warnings: [],
          archive_sha256: "sha-export",
          canonical_payload_fingerprint: "fingerprint-export",
          download_url: "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/exports/export-job-1/download"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/exports/export-job-1/download" &&
        method === "GET"
      ) {
        expect(init?.responseType).toBe("arrayBuffer")
        return okBinaryResponse(Uint8Array.from([1, 2, 3, 4]).buffer)
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-export-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-export-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-export-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-export-status")).toHaveTextContent(
        "completed"
      )
    )
    expect(screen.getByTestId("persona-visual-export-stage")).toHaveTextContent(
      "completed"
    )

    fireEvent.click(screen.getByTestId("persona-visual-export-download-button"))
    await waitFor(() => expect(createObjectUrl).toHaveBeenCalledTimes(1))
    expect(clickDownload).toHaveBeenCalledTimes(1)
    expect(revokeObjectUrl).toHaveBeenCalledWith("blob:persona-visual-export")
    expect(calls).toContain(
      "GET /api/v1/persona/profiles/persona-1/visual-packs/pack-1/exports/export-job-1/download"
    )
  })

  it("uploads import-preview archives and renders the review summary without mutating packs", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const importedPack = {
      id: "pack-imported",
      persona_id: "persona-1",
      title: "Imported Visuals",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 1
    }
    let importCommitted = false
    let importCommitStarts = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse(importCommitted ? [pack, importedPack] : [pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        const form = init?.body as FormData
        expect(form.get("file")).toBeNull()
        expect((form.get("archive") as File).name).toBe("portable.tldw-persona-vpack")
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          archive_sha256: "sha-preview",
          canonical_payload_fingerprint: "fingerprint-preview",
          schema_version: "persona_visual_pack.v1",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: ["Unsigned archive"],
          conflicts: [{ type: "title", value: "Animated pack" }],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: { asset_bytes: 512 },
          required_choices: [],
          target_warnings: ["Review target persona before import"]
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        importCommitStarts += 1
        expect(parseJsonBody(init?.body)).toMatchObject({
          trust_mode: "untrusted_import",
          target_mode: "create_new"
        })
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/imports/import-job-1" &&
        method === "GET"
      ) {
        importCommitted = true
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          persona_id: "persona-1",
          pack_id: "pack-imported",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          progress: { asset_count: 2 },
          warnings: []
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )
    expect(screen.getByTestId("persona-visual-import-preview-summary")).toHaveTextContent(
      "Imported Visuals"
    )
    expect(screen.getByTestId("persona-visual-import-preview-summary")).toHaveTextContent(
      "2 assets"
    )
    expect(screen.getByTestId("persona-visual-import-preview-warnings")).toHaveTextContent(
      "Unsigned archive"
    )
    expect(screen.getByTestId("persona-visual-import-preview-conflicts")).toHaveTextContent(
      "Animated pack"
    )
    expect(screen.getByTestId("persona-visual-import-preview-plan")).toHaveTextContent(
      "create_new"
    )

    const commitButton = screen.getByTestId("persona-visual-import-commit-button")
    expect(commitButton).toBeEnabled()
    fireEvent.click(commitButton)
    fireEvent.click(commitButton)
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "queued"
      )
    )
    expect(importCommitStarts).toBe(1)
    expect(screen.getByTestId("persona-visual-import-commit-stage")).toHaveTextContent(
      "queued"
    )
    expect(screen.getByTestId("persona-visual-import-commit-job-id")).toHaveTextContent(
      "import-job-1"
    )
    expect(screen.getByTestId("persona-visual-import-commit-refresh-button")).toBeEnabled()

    fireEvent.click(screen.getByTestId("persona-visual-import-commit-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "completed"
      )
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-select")).toHaveValue(
        "pack-imported"
      )
    )
    expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent("draft")
    expect(
      calls.some((call) => call.includes("/activate") || call.includes("/manifest"))
    ).toBe(false)
  })

  it("surfaces Buddy production packet asset diagnostics during import review", async () => {
    const calls: string[] = []
    const pack = makeVisualPack()
    let importCommitStarts = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-buddy-packet",
          job_id: "preview-job-buddy-packet",
          portability_job_id: "portability-preview-buddy-packet",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-buddy-packet" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-buddy-packet",
          job_id: "preview-job-buddy-packet",
          portability_job_id: "portability-preview-buddy-packet",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          archive_sha256: "sha-buddy-packet",
          canonical_payload_fingerprint: "fingerprint-buddy-packet",
          schema_version: "persona_visual_pack.v1",
          bundle_summary: {
            pack_title: "Buddy Pipeline Packet",
            asset_count: 6,
            assets_with_bytes: 6,
            manifest_asset_references: [
              "buddy-animation-atlas",
              "buddy-strip-required"
            ],
            assets: [
              {
                source_asset_id: "buddy-neutral-anchor",
                asset_role: "preview",
                asset_group: "neutral_anchor",
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 0,
                height: 512,
                manifest_referenced: false
              },
              {
                source_asset_id: "buddy-static-talking-sheet",
                asset_role: "still_pose",
                asset_group: "static_talking_sheet",
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 1024,
                height: 512,
                manifest_referenced: false
              },
              {
                source_asset_id: "buddy-static-reaction-sheet",
                asset_role: "still_pose",
                asset_group: "static_reaction_sheet",
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 1024,
                height: 512,
                manifest_referenced: false
              },
              {
                source_asset_id: "buddy-strip-required",
                asset_role: "sprite_sheet",
                asset_group: "animation_strips",
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 1024,
                height: 256,
                manifest_referenced: true
              },
              {
                source_asset_id: "buddy-animation-atlas",
                asset_role: "sprite_sheet",
                asset_group: "animation_atlas",
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 1024,
                height: 1024,
                manifest_referenced: true
              },
              {
                source_asset_id: "mystery-source",
                asset_role: "frame",
                asset_group: null,
                asset_bytes_status: "present",
                mime_type: "image/png",
                width: 128,
                height: 128,
                manifest_referenced: false
              }
            ]
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: { asset_bytes: 4096 },
          required_choices: [],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-buddy-packet/commit" &&
        method === "POST"
      ) {
        importCommitStarts += 1
        expect(parseJsonBody(init?.body)).toMatchObject({
          trust_mode: "untrusted_import",
          target_mode: "create_new"
        })
        return okResponse({
          job_id: "import-job-buddy-packet",
          portability_job_id: "portability-import-buddy-packet",
          operation: "import_commit",
          preview_id: "preview-buddy-packet",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )

    const diagnostics = screen.getByTestId(
      "persona-visual-import-buddy-packet-diagnostics"
    )
    expect(diagnostics).toHaveTextContent("Avatar pipeline packet")
    expect(diagnostics).toHaveTextContent("Neutral anchor")
    expect(diagnostics).toHaveTextContent("Static talking sheet")
    expect(diagnostics).toHaveTextContent("Static reaction sheet")
    expect(diagnostics).toHaveTextContent("Animation strips")
    expect(diagnostics).toHaveTextContent("Animation atlas")
    expect(diagnostics).toHaveTextContent("Source material")
    expect(diagnostics).toHaveTextContent("Runtime output")
    expect(diagnostics).toHaveTextContent("Manifest references")
    expect(diagnostics).toHaveTextContent("0x512")
    expect(diagnostics).toHaveTextContent("buddy-animation-atlas")
    expect(diagnostics).toHaveTextContent("buddy-strip-required")
    expect(diagnostics).not.toHaveTextContent("mystery-source")

    const commitButton = screen.getByTestId("persona-visual-import-commit-button")
    expect(commitButton).toBeEnabled()
    fireEvent.click(commitButton)
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "queued"
      )
    )
    expect(importCommitStarts).toBe(1)
    expect(calls.some((call) => call.includes("/activate"))).toBe(false)
  })

  it("accepts Codex and Petdex zip archives for import preview", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-zip",
          job_id: "preview-job-zip",
          portability_job_id: "portability-preview-zip",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "validation"
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["codex pet archive"], "pet.zip", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectCodexImportSource(), {
      target: { files: [archive] }
    })

    expect(
      screen.queryByTestId("persona-visual-import-preview-file-error")
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("persona-visual-import-preview-button")).toBeEnabled()

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )
    expect(calls).toContain(
      "POST /api/v1/persona/profiles/persona-1/visual-packs/import-previews"
    )
  })

  it("rejects unsupported visual import archive filenames before upload", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["not a portable pack"], "visuals.png", {
      type: "image/png"
    })
    fireEvent.change(await selectCodexImportSource(), {
      target: { files: [archive] }
    })

    expect(
      await screen.findByTestId("persona-visual-import-preview-file-error")
    ).toHaveTextContent("Codex/Petdex .zip")
    expect(screen.getByTestId("persona-visual-import-preview-button")).toBeDisabled()

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))

    expect(
      calls.some((call) => call.includes("/visual-packs/import-previews"))
    ).toBe(false)
  })

  it("rejects unsupported visual import archive media types before upload", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["not a portable archive"], "portable.tldw-persona-vpack", {
      type: "text/plain"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })

    expect(
      await screen.findByTestId("persona-visual-import-preview-file-error")
    ).toHaveTextContent("supported zip media type")
    expect(screen.getByTestId("persona-visual-import-preview-button")).toBeDisabled()

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))

    expect(
      calls.some((call) => call.includes("/visual-packs/import-previews"))
    ).toBe(false)
  })

  it("shows import preview failure copy from the job response", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([{ id: "persona-1", name: "Garden Helper" }])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "failed",
          visual_status: "failed",
          stage: "validate_archive",
          bundle_summary: {},
          validation_warnings: [],
          conflicts: [],
          proposed_plan: {},
          quota_estimate: {},
          required_choices: [],
          target_warnings: [],
          error_code: "invalid_archive",
          error_message: "The archive could not be opened as a Persona Visual pack."
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))

    expect(
      await screen.findByTestId("persona-visual-import-preview-job-copy")
    ).toHaveTextContent("The archive could not be opened as a Persona Visual pack.")
  })

  it("ignores stale import preview responses after switching personas", async () => {
    const calls: string[] = []
    const previewDeferred = deferredResponse<any>()
    const activePack = makeVisualPack({
      id: "persona-2-pack",
      persona_id: "persona-2",
      status: "active"
    })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [activePack], active_pack: activePack })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return previewDeferred.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path.endsWith("/generated-candidates") && method === "GET") {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/import-previews"
      )
    )

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "active"
      )
    )

    await act(async () => {
      previewDeferred.resolve({
        ok: true,
        json: async () => ({
          preview_id: "stale-preview",
          job_id: "stale-preview-job",
          portability_job_id: "stale-portability-preview",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      })
    })

    expect(screen.queryByTestId("persona-visual-import-preview-status")).not.toBeInTheDocument()
  })

  it("ignores stale import commit responses after switching personas", async () => {
    const calls: string[] = []
    const commitDeferred = deferredResponse<any>()
    const pack = makeVisualPack({ id: "pack-1", status: "draft" })

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (path === "/api/v1/persona/profiles/persona-2/visual-packs" && method === "GET") {
        return okResponse({ packs: [], active_pack: null })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (path.endsWith("/generation-readiness") && method === "GET") {
        return okResponse(readyGenerationReadiness)
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: { asset_bytes: 512 },
          required_choices: [],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        return commitDeferred.promise
      }
      if (path === "/api/v1/persona/visual-starter-packs" && method === "GET") {
        return okResponse(starterCatalogPayload)
      }
      if (path === "/api/v1/persona/catalog" && method === "GET") {
        return okResponse([
          { id: "persona-1", name: "Garden Helper" },
          { id: "persona-2", name: "Active Helper" }
        ])
      }
      if (path === "/api/v1/persona/visual-library" && method === "GET") {
        return okResponse({ items: [] })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    const { rerender } = render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await screen.findByTestId("persona-visual-import-preview-status")
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    await waitFor(() =>
      expect(calls).toContain(
        "POST /api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit"
      )
    )

    rerender(
      <VisualPackEditor
        selectedPersonaId="persona-2"
        selectedPersonaName="Active Helper"
        isActive
      />
    )
    await findGuidedBuilder()

    await act(async () => {
      commitDeferred.resolve({
        ok: true,
        json: async () => ({
          job_id: "stale-import-job",
          portability_job_id: "stale-portability-import",
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      })
    })

    expect(screen.queryByTestId("persona-visual-import-commit-status")).not.toBeInTheDocument()
    expect(screen.getByTestId("buddy-guided-builder")).toBeInTheDocument()
  })

  it("surfaces blocked renderer import diagnostics and disables commit", async () => {
    const calls: string[] = []
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      calls.push(`${method} ${path}`)
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-live2d",
          job_id: "preview-job-live2d",
          portability_job_id: "portability-preview-live2d",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-live2d" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-live2d",
          job_id: "preview-job-live2d",
          portability_job_id: "portability-preview-live2d",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "blocked",
          stage: "blocked",
          archive_sha256: "sha-live2d-preview",
          canonical_payload_fingerprint: "fingerprint-live2d-preview",
          schema_version: "persona_visual_pack.v2",
          bundle_summary: {
            pack_title: "Imported Live2D Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: {
            target_mode: "create_new",
            commit_eligible: false,
            activation_eligible: false,
            commit_blockers: ["runtime_adapter_not_implemented"],
            renderer_import_preview: {
              status: "feature_gated",
              renderer_type: "live2d",
              manifest_version: 2,
              renderer_contract_version: 1,
              can_commit: false,
              activation_eligible: false,
              blockers: ["runtime_adapter_not_implemented"],
              warnings: ["requires_license_ack"],
              normalized_role_categories: {
                model: ["source-model"],
                texture: ["source-texture"]
              },
              setup_status: "feature_gated",
              setup_blockers: [],
              disabled_reason: "runtime_adapter_not_implemented"
            }
          },
          quota_estimate: { asset_bytes: 2048 },
          required_choices: [],
          target_warnings: []
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )

    const diagnostics = screen.getByTestId(
      "persona-visual-import-renderer-diagnostics"
    )
    expect(diagnostics).toHaveTextContent("live2d")
    expect(diagnostics).toHaveTextContent("feature_gated")
    expect(diagnostics).toHaveTextContent("runtime_adapter_not_implemented")
    expect(diagnostics).toHaveTextContent("requires_license_ack")
    expect(diagnostics).toHaveTextContent("source-model")
    expect(diagnostics).toHaveTextContent("Activation unavailable")
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.rendererDiagnosticsTitle",
      { defaultValue: "Renderer diagnostics" }
    )
    expect(mocks.translate).toHaveBeenCalledWith("common:unknown", {
      defaultValue: "unknown"
    })
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.manifestVersion",
      { defaultValue: "Manifest v" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.contractVersion",
      { defaultValue: "Contract v" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.activationUnavailable",
      { defaultValue: "Activation unavailable" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.commitBlockers",
      { defaultValue: "Commit blockers" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.rendererWarnings",
      { defaultValue: "Warnings" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.assetRoles",
      { defaultValue: "Asset roles" }
    )
    expect(mocks.translate).toHaveBeenCalledWith(
      "sidepanel:personaGarden.visuals.importCommitBlocked",
      {
        defaultValue: "Commit unavailable until preview blockers are resolved"
      }
    )

    expect(screen.getByTestId("persona-visual-import-commit-button")).toBeDisabled()
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    expect(
      calls.some((call) => call.includes("/commit"))
    ).toBe(false)
  })

  it("sends explicit replace-draft choices for conflicted visual imports", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    let commitPayload: any = null

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          archive_sha256: "sha-preview",
          canonical_payload_fingerprint: "fingerprint-preview",
          schema_version: "persona_visual_pack.v1",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [
            {
              conflict_id: "target_pack_title_match:draft-pack-1",
              type: "target_pack_title_match",
              message: "Target persona already has a draft visual pack named Imported Visuals.",
              pack_id: "draft-pack-1",
              pack_title: "Imported Visuals",
              pack_status: "draft",
              allowed_choices: ["create_new", "replace_draft"]
            }
          ],
          proposed_plan: {
            target_mode: "create_new",
            target_modes: ["create_new", "replace_draft"],
            replaceable_pack_ids: ["draft-pack-1"]
          },
          quota_estimate: { asset_bytes: 512 },
          required_choices: [
            {
              choice_id: "import_target_mode",
              reason: "target_pack_conflicts",
              default_target_mode: "create_new",
              allowed_target_modes: ["create_new", "replace_draft"],
              replaceable_pack_ids: ["draft-pack-1"]
            }
          ],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        commitPayload = parseJsonBody(init?.body)
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-conflict-choice")).toBeInTheDocument()
    )
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-button")).toBeDisabled()
    )

    fireEvent.change(screen.getByTestId("persona-visual-import-target-mode"), {
      target: { value: "replace_draft" }
    })
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-replace-pack")).toHaveValue(
        "draft-pack-1"
      )
    )
    fireEvent.change(screen.getByTestId("persona-visual-import-draft-title"), {
      target: { value: "Replacement Visuals" }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))

    await waitFor(() => expect(commitPayload).not.toBeNull())
    expect(commitPayload).toMatchObject({
      trust_mode: "untrusted_import",
      target_mode: "replace_draft",
      target_pack_id: "draft-pack-1",
      title: "Replacement Visuals"
    })
  })

  it("allows failed import commit jobs to be retried", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    let commitAttempts = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: {},
          required_choices: [],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        commitAttempts += 1
        expect(parseJsonBody(init?.body)).toMatchObject({
          trust_mode: "untrusted_import",
          target_mode: "create_new"
        })
        return okResponse({
          job_id: `import-job-${commitAttempts}`,
          portability_job_id: `portability-import-${commitAttempts}`,
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/imports/import-job-1" &&
        method === "GET"
      ) {
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          persona_id: "persona-1",
          pack_id: null,
          status: "failed",
          visual_status: "failed",
          stage: "failed",
          error_message: "Archive failed validation"
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "queued"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "failed"
      )
    )
    expect(screen.getByTestId("persona-visual-import-commit-refresh-button")).toBeDisabled()
    expect(screen.getByTestId("persona-visual-import-commit-button")).toBeEnabled()

    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-job-id")).toHaveTextContent(
        "import-job-2"
      )
    )
    expect(commitAttempts).toBe(2)
    expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
      "queued"
    )
  })

  it("ignores duplicate import commit refresh clicks while a status request is in flight", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    const statusResponse = deferredResponse<{
      ok: boolean
      json: () => Promise<unknown>
    }>()
    let statusRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: {},
          required_choices: [],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/imports/import-job-1" &&
        method === "GET"
      ) {
        statusRequests += 1
        return statusResponse.promise
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "queued"
      )
    )

    const refreshButton = screen.getByTestId(
      "persona-visual-import-commit-refresh-button"
    )
    await act(async () => {
      refreshButton.dispatchEvent(new MouseEvent("click", { bubbles: true }))
      refreshButton.dispatchEvent(new MouseEvent("click", { bubbles: true }))
    })

    expect(statusRequests).toBe(1)
    statusResponse.resolve({
      ok: true,
      json: async () => ({
        job_id: "import-job-1",
        portability_job_id: "portability-import-1",
        operation: "import_commit",
        persona_id: "persona-1",
        pack_id: null,
        status: "failed",
        visual_status: "failed",
        stage: "failed",
        error_message: "Archive failed validation"
      })
    })
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "failed"
      )
    )
  })

  it("does not show import completion success when pack refresh fails", async () => {
    const pack = {
      id: "pack-1",
      persona_id: "persona-1",
      title: "Animated pack",
      renderer_type: "sprite_frames",
      status: "draft",
      manifest: structuredClone(baseManifest),
      assets: visualAssets,
      version: 3
    }
    let packListRequests = 0

    mocks.fetchWithAuth.mockImplementation((path: string, init?: { method?: string; body?: any }) => {
      const method = init?.method || "GET"
      if (path === "/api/v1/persona/profiles/persona-1/visual-packs" && method === "GET") {
        packListRequests += 1
        if (packListRequests > 1) {
          return Promise.resolve({
            ok: false,
            status: 503,
            error: "Pack refresh failed",
            json: async () => ({ detail: "Pack refresh failed" })
          })
        }
        return okResponse([pack])
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/pack-1/generated-candidates" &&
        method === "GET"
      ) {
        return okResponse({ candidates: [] })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews" &&
        method === "POST"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1" &&
        method === "GET"
      ) {
        return okResponse({
          preview_id: "preview-1",
          job_id: "preview-job-1",
          portability_job_id: "portability-preview-1",
          operation: "import_preview",
          target_persona_id: "persona-1",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          bundle_summary: {
            pack_title: "Imported Visuals",
            asset_count: 2,
            assets_with_bytes: 2
          },
          validation_warnings: [],
          conflicts: [],
          proposed_plan: { target_mode: "create_new" },
          quota_estimate: {},
          required_choices: [],
          target_warnings: []
        })
      }
      if (
        path ===
          "/api/v1/persona/profiles/persona-1/visual-packs/import-previews/preview-1/commit" &&
        method === "POST"
      ) {
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          preview_id: "preview-1",
          target_persona_id: "persona-1",
          status: "queued",
          stage: "queued"
        })
      }
      if (
        path === "/api/v1/persona/profiles/persona-1/visual-packs/imports/import-job-1" &&
        method === "GET"
      ) {
        return okResponse({
          job_id: "import-job-1",
          portability_job_id: "portability-import-1",
          operation: "import_commit",
          persona_id: "persona-1",
          pack_id: "pack-imported",
          status: "completed",
          visual_status: "completed",
          stage: "completed",
          progress: { asset_count: 2 },
          warnings: []
        })
      }
      return Promise.resolve({
        ok: false,
        status: 404,
        error: `Unhandled path: ${path}`,
        json: async () => ({})
      })
    })

    render(
      <VisualPackEditor
        selectedPersonaId="persona-1"
        selectedPersonaName="Garden Helper"
        isActive
      />
    )

    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-pack-status")).toHaveTextContent(
        "draft"
      )
    )
    const archive = new File(["portable archive"], "portable.tldw-persona-vpack", {
      type: "application/octet-stream"
    })
    fireEvent.change(await selectNativeImportSource(), {
      target: { files: [archive] }
    })
    fireEvent.click(screen.getByTestId("persona-visual-import-preview-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "queued"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-preview-refresh-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-preview-status")).toHaveTextContent(
        "completed"
      )
    )

    fireEvent.click(screen.getByTestId("persona-visual-import-commit-button"))
    await waitFor(() =>
      expect(screen.getByTestId("persona-visual-import-commit-status")).toHaveTextContent(
        "queued"
      )
    )
    fireEvent.click(screen.getByTestId("persona-visual-import-commit-refresh-button"))
    await waitFor(() => expect(screen.getByText("Pack refresh failed")).toBeInTheDocument())
    expect(
      screen.queryByText(
        "Import commit completed. Review and activate the new draft when ready."
      )
    ).not.toBeInTheDocument()
  })
})
