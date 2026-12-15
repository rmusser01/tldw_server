import type { WatchlistJob } from "@/types/watchlists"

const asRecord = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null

const normalizeName = (value: unknown): string | null => {
  if (typeof value !== "string") return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed.toLowerCase() : null
}

export const collectTemplateNames = (outputPrefs: unknown): Set<string> => {
  const names = new Set<string>()
  const root = asRecord(outputPrefs)
  if (!root) return names

  const directKeys = ["template_name", "mece_template_name", "tts_template_name"]
  directKeys.forEach((key) => {
    const normalized = normalizeName(root[key])
    if (normalized) names.add(normalized)
  })

  const templateBlock = asRecord(root.template)
  if (templateBlock) {
    const nestedKeys = ["default_name", "name"]
    nestedKeys.forEach((key) => {
      const normalized = normalizeName(templateBlock[key])
      if (normalized) names.add(normalized)
    })
  }

  // Canonical v1 briefing_pipeline contract
  const pipeline = asRecord(root.briefing_pipeline)
  if (pipeline) {
    const textStage = asRecord(pipeline.text)
    if (textStage) {
      const textTemplate = normalizeName(textStage.template_name)
      if (textTemplate) names.add(textTemplate)
    }
    const audioStage = asRecord(pipeline.audio)
    if (audioStage) {
      const audioTemplate = normalizeName(audioStage.template_name)
      if (audioTemplate) names.add(audioTemplate)
      const scriptTemplate = normalizeName(audioStage.script_template_name)
      if (scriptTemplate) names.add(scriptTemplate)
    }
  }

  return names
}

export interface TemplateUsage {
  id: number
  name: string
  active?: boolean
}

export const findAllTemplateUsage = (
  jobs: Pick<WatchlistJob, "id" | "name" | "active" | "output_prefs">[],
  templateName: string
): TemplateUsage[] => {
  const normalizedTarget = normalizeName(templateName)
  if (!normalizedTarget) return []

  return jobs
    .filter((job) => collectTemplateNames(job.output_prefs).has(normalizedTarget))
    .map((job) => ({ id: job.id, name: job.name, active: job.active }))
}

export const findActiveTemplateUsage = (
  jobs: Pick<WatchlistJob, "id" | "name" | "active" | "output_prefs">[],
  templateName: string
): TemplateUsage[] => {
  const normalizedTarget = normalizeName(templateName)
  if (!normalizedTarget) return []

  return jobs
    .filter((job) => job.active)
    .filter((job) => collectTemplateNames(job.output_prefs).has(normalizedTarget))
    .map((job) => ({ id: job.id, name: job.name }))
}
