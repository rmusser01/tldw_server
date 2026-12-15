import { describe, expect, it } from "vitest"

import type {
  PersonaVideoAnalysisResult,
  PersonaVideoConversionSource,
  PersonaVideoPreviewResult,
  PersonaVideoPublishResult
} from "@/services/persona-video-conversions"

import {
  hasValidPersonaVideoControls,
  initialPersonaVideoWizardState,
  reducePersonaVideoWizard
} from "../personaVideoWizardState"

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
const source: PersonaVideoConversionSource = {
  source_id: "source-a",
  source_kind: "video",
  sha256: "a".repeat(64),
  byte_size: 100,
  expires_at: "2026-12-05T12:00:00Z"
}
const analysis: PersonaVideoAnalysisResult = {
  controls,
  confidence: 0.4,
  requires_manual_confirmation: true,
  sample_timestamps_ms: [0, 1000],
  media: { width: 128, height: 128, duration_ms: 2000 }
}
const preview: PersonaVideoPreviewResult = {
  generation: 2,
  before_url: "/before",
  after_url: "/after",
  clip_url: "/clip",
  media: analysis.media,
  warnings: []
}
const published: PersonaVideoPublishResult = {
  pack_id: "draft-video",
  review_id: "review-video",
  fingerprint: "review-fingerprint",
  version: 1
}

const analyzedState = reducePersonaVideoWizard(
  reducePersonaVideoWizard(initialPersonaVideoWizardState, { type: "sourceStaged", source }),
  { type: "analysisReady", sourceId: source.source_id, result: analysis }
)

describe("Persona video wizard state", () => {
  it("ignores an old preview generation and a different source", () => {
    const waiting = reducePersonaVideoWizard(analyzedState, {
      type: "previewRequested",
      generation: 2
    })
    expect(reducePersonaVideoWizard(waiting, {
      type: "previewReady",
      sourceId: source.source_id,
      jobId: 4,
      result: { ...preview, generation: 1 }
    })).toBe(waiting)
    expect(reducePersonaVideoWizard(waiting, {
      type: "previewReady",
      sourceId: "old-source",
      jobId: 5,
      result: preview
    })).toBe(waiting)
  })

  it("invalidates the preview and confirmation when controls change", () => {
    const waiting = reducePersonaVideoWizard(analyzedState, {
      type: "previewRequested",
      generation: 2
    })
    const ready = reducePersonaVideoWizard(waiting, {
      type: "previewReady",
      sourceId: source.source_id,
      jobId: 4,
      result: preview
    })
    const confirmed = reducePersonaVideoWizard(ready, { type: "confirmed", value: true })
    const adjusted = reducePersonaVideoWizard(confirmed, {
      type: "controlsChanged",
      controls: { ...controls, baseline: 0.8 }
    })
    expect(adjusted.preview).toBeNull()
    expect(adjusted.confirmed).toBe(false)
    expect(reducePersonaVideoWizard(adjusted, {
      type: "previewReady",
      sourceId: source.source_id,
      jobId: 4,
      result: preview
    })).toBe(adjusted)
  })

  it("resets the retention choice for each source and keeps the published revision IDs", () => {
    expect(analyzedState.retainSource).toBe(false)
    const retained = reducePersonaVideoWizard(analyzedState, { type: "retentionChanged", value: true })
    const nextSource = reducePersonaVideoWizard(retained, {
      type: "sourceStaged",
      source: { ...source, source_id: "source-b" }
    })
    expect(nextSource.retainSource).toBe(false)
    expect(nextSource.analysis).toBeNull()
    const requested = reducePersonaVideoWizard(analyzedState, { type: "previewRequested", generation: 2 })
    const reviewed = reducePersonaVideoWizard(requested, {
      type: "previewReady",
      sourceId: source.source_id,
      jobId: 4,
      result: preview
    })
    const confirmed = reducePersonaVideoWizard(reviewed, { type: "confirmed", value: true })
    const saved = reducePersonaVideoWizard(confirmed, {
      type: "published",
      sourceId: source.source_id,
      generation: confirmed.generation,
      result: published
    })
    expect(saved.published).toEqual(published)
    expect(reducePersonaVideoWizard(saved, {
      type: "published",
      sourceId: source.source_id,
      generation: confirmed.generation,
      result: { ...published, pack_id: "unexpected-pack" }
    })).toBe(saved)
  })

  it("rejects invalid key colors, nonfinite values, and crops outside the source", () => {
    expect(hasValidPersonaVideoControls(controls)).toBe(true)
    expect(hasValidPersonaVideoControls({ ...controls, key_color: null })).toBe(true)
    expect(hasValidPersonaVideoControls({ ...controls, key_color: "green" })).toBe(false)
    expect(hasValidPersonaVideoControls({ ...controls, baseline: Number.NaN })).toBe(false)
    expect(hasValidPersonaVideoControls({ ...controls, crop_x: 0.2 })).toBe(false)
  })
})
