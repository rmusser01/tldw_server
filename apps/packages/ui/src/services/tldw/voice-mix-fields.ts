export const isRecordLike = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v)

/** Mix-only voice fields, kept only when well-typed (plain voices gain none). */
export const pickMixFields = (value: unknown): { kind?: string; starter?: boolean; recipe?: string; speed?: number } => {
  if (!isRecordLike(value)) return {}
  const out: { kind?: string; starter?: boolean; recipe?: string; speed?: number } = {}
  if (typeof value.kind === "string") out.kind = value.kind
  if (typeof value.starter === "boolean") out.starter = value.starter
  if (typeof value.recipe === "string") out.recipe = value.recipe
  if (typeof value.speed === "number" && Number.isFinite(value.speed)) out.speed = value.speed
  return out
}

