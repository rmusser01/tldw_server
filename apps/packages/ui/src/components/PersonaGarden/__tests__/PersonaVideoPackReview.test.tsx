import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import type { PersonaVideoManifest, PersonaVisualPack } from "@/types/persona-visuals"
import { PersonaVideoPackReview } from "../PersonaVideoPackReview"

vi.mock("@/design-system/states", () => ({
  UNAVAILABLE_STATE_LABEL: "Registry unavailable"
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_: string, options: { defaultValue: string }) => options.defaultValue
  })
}))

vi.mock("../../Common/PersonaBuddy/personaVisualRenderers", () => ({
  PersonaVisualRendererHost: () => null
}))

const manifest: PersonaVideoManifest = {
  manifest_version: 1,
  renderer_type: "video_clips",
  states: { speaking: { animation_id: "speaking-video" } },
  animations: {
    "speaking-video": {
      asset_id: "missing-video",
      loop: false,
      alignment: { baseline: 0.8 }
    }
  },
  fallback_manifest: {
    manifest_version: 1,
    renderer_type: "sprite_frames",
    states: {},
    animations: {}
  }
}

const renderReview = (videoManifest = manifest) => {
  const pack: PersonaVisualPack = {
    id: "pack",
    persona_id: "persona",
    user_id: "user",
    title: "Video pack",
    renderer_type: "video_clips",
    status: "draft",
    manifest_version: 1,
    manifest: videoManifest.fallback_manifest,
    companion_behavior: null,
    review: null,
    parent_pack_id: null,
    revision_number: 1,
    provenance: "test",
    active_at: null,
    assets: [],
    created_at: "2026-01-01T00:00:00Z",
    last_modified: "2026-01-01T00:00:00Z",
    version: 1
  }
  render(<PersonaVideoPackReview pack={pack} manifest={videoManifest} sectionRef={null} />)
}

const reviewValue = (label: string) => screen.getByText(label).nextElementSibling

describe("PersonaVideoPackReview", () => {
  it("uses the registry label when no raster fallback exists", () => {
    renderReview()

    expect(reviewValue("Raster animation")).toHaveTextContent(/^Registry unavailable$/)
  })

  it("distinguishes a missing referenced clip from no clip", () => {
    renderReview()

    expect(reviewValue("Video clip")).toHaveTextContent(/^Raster only$/)
    fireEvent.change(screen.getByLabelText("State to preview"), { target: { value: "speaking" } })
    expect(reviewValue("Video clip")).toHaveTextContent(/^Registry unavailable$/)
  })

  it("keeps the idle raster fallback for an unmapped state", () => {
    renderReview({
      ...manifest,
      fallback_manifest: {
        ...manifest.fallback_manifest,
        states: { idle: { animation_id: "idle-raster" } },
        animations: { "idle-raster": { asset_ids: ["idle-frame"] } }
      }
    })

    fireEvent.change(screen.getByLabelText("State to preview"), { target: { value: "thinking" } })
    expect(reviewValue("Raster animation")).toHaveTextContent("idle-raster")
    expect(screen.getByText("Uses the idle raster.")).toBeInTheDocument()
  })
})
