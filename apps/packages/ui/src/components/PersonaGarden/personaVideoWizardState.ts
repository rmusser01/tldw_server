import type {
  PersonaVideoAnalysisResult,
  PersonaVideoConversionControls,
  PersonaVideoConversionSource,
  PersonaVideoPreviewResult,
  PersonaVideoPublishResult
} from "@/services/persona-video-conversions"

type WizardState = {
  source: PersonaVideoConversionSource | null
  analysis: PersonaVideoAnalysisResult | null
  controls: PersonaVideoConversionControls | null
  generation: number
  preview: { jobId: number; result: PersonaVideoPreviewResult } | null
  confirmed: boolean
  retainSource: boolean
  published: PersonaVideoPublishResult | null
}

type WizardAction =
  | { type: "startOver" }
  | { type: "sourceStaged"; source: PersonaVideoConversionSource }
  | { type: "analysisReady"; sourceId: string; result: PersonaVideoAnalysisResult }
  | { type: "controlsChanged"; controls: PersonaVideoConversionControls }
  | { type: "previewRequested"; generation: number }
  | { type: "previewReady"; sourceId: string; jobId: number; result: PersonaVideoPreviewResult }
  | { type: "confirmed"; value: boolean }
  | { type: "retentionChanged"; value: boolean }
  | { type: "published"; sourceId: string; generation: number; result: PersonaVideoPublishResult }

export const initialPersonaVideoWizardState: WizardState = {
  source: null,
  analysis: null,
  controls: null,
  generation: 0,
  preview: null,
  confirmed: false,
  retainSource: false,
  published: null
}

export function reducePersonaVideoWizard(state: WizardState, action: WizardAction): WizardState {
  switch (action.type) {
    case "startOver":
      return { ...initialPersonaVideoWizardState, generation: state.generation + 1 }
    case "sourceStaged":
      return { ...initialPersonaVideoWizardState, generation: state.generation + 1, source: action.source }
    case "analysisReady":
      return state.source?.source_id === action.sourceId
        ? { ...state, analysis: action.result, controls: action.result.controls }
        : state
    case "controlsChanged":
      return {
        ...state,
        controls: action.controls,
        generation: state.generation + 1,
        preview: null,
        confirmed: false
      }
    case "previewRequested":
      return action.generation > state.generation
        ? { ...state, generation: action.generation, preview: null, confirmed: false }
        : state
    case "previewReady":
      return state.source?.source_id === action.sourceId && state.generation === action.result.generation
        ? { ...state, preview: { jobId: action.jobId, result: action.result } }
        : state
    case "confirmed":
      return state.preview ? { ...state, confirmed: action.value } : state
    case "retentionChanged":
      return { ...state, retainSource: action.value }
    case "published":
      return !state.published && state.confirmed &&
        state.source?.source_id === action.sourceId && state.generation === action.generation
        ? { ...state, published: action.result }
        : state
  }
}

const inRange = (value: number, min: number, max: number) =>
  Number.isFinite(value) && value >= min && value <= max

export function hasValidPersonaVideoControls(controls: PersonaVideoConversionControls): boolean {
  return (controls.key_color === null || /^#[0-9a-f]{6}$/i.test(controls.key_color))
    && inRange(controls.tolerance, 0, 1)
    && inRange(controls.spill_suppression, 0, 1)
    && controls.crop_x >= 0 && controls.crop_x < 1
    && controls.crop_y >= 0 && controls.crop_y < 1
    && controls.crop_width > 0 && controls.crop_height > 0
    && controls.crop_x + controls.crop_width <= 1
    && controls.crop_y + controls.crop_height <= 1
    && inRange(controls.scale, 0.1, 4)
    && inRange(controls.baseline, 0, 1)
}
