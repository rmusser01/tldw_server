import { getModelSettings } from "@/services/model-settings"

/**
 * Sampling values a chat request carries when the current chat does not set
 * them (XS-16).
 *
 * ChatTldw always sends temperature, top_p and both penalties. When nothing
 * sets them it falls back to CHAT_REQUEST_SAMPLING_FALLBACKS, so these are
 * the values the side panel shows as "Default (x)".
 */
export const CHAT_REQUEST_SAMPLING_FALLBACKS = Object.freeze({
  temperature: 0.7,
  topP: 1,
  frequencyPenalty: 0,
  presencePenalty: 0
})

/** A model's saved settings: under its provider-qualified id, else under the bare id Normal Chat used before. */
export const getSavedModelSettings = async (model: string, bareModelId?: string | null) => {
  const settings = await getModelSettings(model)
  if (Object.keys(settings).length > 0 || !bareModelId || bareModelId === model) return settings
  return getModelSettings(bareModelId)
}

export type InheritedSampling = {
  temperature: number
  topP: number
  frequencyPenalty: number
  presencePenalty: number
}

type SavedDefaultModelSettings = {
  temperature?: unknown
  topP?: unknown
  frequencyPenalty?: unknown
  presencePenalty?: unknown
}

const finiteOrUndefined = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined

/**
 * What the request sends for a parameter the current chat leaves unset,
 * given the user's saved default model settings.
 *
 * pageAssistModel falls back to the saved defaults for temperature, top_p and
 * both penalties (#3283); ChatTldw sends its own fallback when none is set.
 * Keep this in step with pageAssistModel (models/index.ts);
 * pageAssistModel.sampling-defaults.test.ts fails if the two disagree.
 */
export const resolveInheritedSampling = (
  savedDefaults: SavedDefaultModelSettings | null | undefined,
  /** /chat's Style: this chat's own values, then the model's saved ones, ahead of the device defaults. */
  layers?: { chat?: SavedDefaultModelSettings; perModel?: SavedDefaultModelSettings | null }
): InheritedSampling => {
  const pick = (key: keyof InheritedSampling) =>
    finiteOrUndefined(layers?.chat?.[key]) ??
    finiteOrUndefined(layers?.perModel?.[key]) ??
    finiteOrUndefined(savedDefaults?.[key]) ??
    CHAT_REQUEST_SAMPLING_FALLBACKS[key]
  return {
    temperature: pick("temperature"),
    topP: pick("topP"),
    frequencyPenalty: pick("frequencyPenalty"),
    presencePenalty: pick("presencePenalty")
  }
}
