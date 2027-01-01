import type { TFunction } from "i18next"
import type { ChatStyleValues } from "@/db/dexie/types"

export const STYLE_PRESET_KEYS = ["creative", "balanced", "precise"] as const
export type StylePresetKey = (typeof STYLE_PRESET_KEYS)[number]

/** The sampling values each preset sets; ParameterPresets shows the same values. */
export const STYLE_PRESET_SETTINGS: Record<StylePresetKey, Required<ChatStyleValues>> = {
  creative: { temperature: 1.2, topP: 0.95, topK: 100, frequencyPenalty: 0.3, presencePenalty: 0.3, repeatPenalty: 1.05 },
  balanced: { temperature: 0.7, topP: 0.9, topK: 40, frequencyPenalty: 0, presencePenalty: 0, repeatPenalty: 1.0 },
  precise: { temperature: 0.2, topP: 0.8, topK: 20, frequencyPenalty: 0, presencePenalty: 0, repeatPenalty: 1.0 }
}

// Today's preset rule: temperature and top-p within 0.05, top-k exact when both are set.
const TOLERANCE = 0.05

/** True when this chat set any sampling value of its own; {} is the model default. */
export const chatStyleIsSet = (chat: ChatStyleValues): boolean =>
  Object.values(chat).some((value) => typeof value === "number")

/** The preset this chat's own values match, or null. The model default never matches one. */
export function matchStylePreset(chat: ChatStyleValues): StylePresetKey | null {
  if (typeof chat.temperature !== "number") return null
  for (const key of STYLE_PRESET_KEYS) {
    const preset = STYLE_PRESET_SETTINGS[key]
    if (Math.abs(chat.temperature - preset.temperature) > TOLERANCE) continue
    if (typeof chat.topP === "number" && typeof preset.topP === "number" && Math.abs(chat.topP - preset.topP) > TOLERANCE) continue
    if (typeof chat.topK === "number" && typeof preset.topK === "number" && chat.topK !== preset.topK) continue
    return key
  }
  return null
}

/** The Style row's value line, with the values a send actually carries. */
export function styleValueLine(
  chat: ChatStyleValues,
  sent: { temperature: number; topP: number },
  t: TFunction
): string {
  const values = { temperature: sent.temperature, topP: sent.topP }
  if (!chatStyleIsSet(chat))
    return t("playground:composer.tools.styleModelDefault", "Model default · temperature {{temperature}} · top-p {{topP}}", values)
  if (matchStylePreset(chat))
    return t("playground:composer.tools.styleValues", "Temperature {{temperature}} · top-p {{topP}}", values)
  return t("playground:composer.tools.styleCustom", "Custom: temperature {{temperature}} · top-p {{topP}}", values)
}
