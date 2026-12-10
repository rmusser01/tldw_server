import type {
  PersonaVisualAnimation,
  PersonaVisualAsset,
  PersonaVisualFrame,
  PersonaVisualManifest,
  PersonaVisualPack,
  PersonaVisualStateId,
  PersonaVideoManifest
} from "@/types/persona-visuals"

const hasOwnRecordEntry = (record: Record<string, unknown>): boolean => {
  for (const key in record) {
    if (Object.prototype.hasOwnProperty.call(record, key)) return true
  }
  return false
}

export const getAssetsById = (
  pack: PersonaVisualPack | null | undefined
): Record<string, PersonaVisualAsset> => {
  if (!pack) return {}
  if (pack.assets_by_id && hasOwnRecordEntry(pack.assets_by_id)) {
    return pack.assets_by_id
  }
  const assets: Record<string, PersonaVisualAsset> = {}
  for (const asset of pack.assets || []) {
    if (asset?.id) assets[asset.id] = asset
  }
  return assets
}

export const normalizeFrames = (
  animation: PersonaVisualAnimation | null | undefined
): PersonaVisualFrame[] => {
  if (!animation) return []
  if (Array.isArray(animation.frames) && animation.frames.length > 0) {
    return animation.frames.filter((frame) => Boolean(frame?.asset_id))
  }
  return (animation.asset_ids || [])
    .map((assetId) => String(assetId || "").trim())
    .filter((assetId) => Boolean(assetId))
    .map((assetId) => ({ asset_id: assetId }))
}

export const videoManifestFor = (pack: PersonaVisualPack | null | undefined) => {
  if (pack?.renderer_type !== "video_clips" || pack.manifest_version !== 1) return null
  const manifest = pack.manifest as unknown as PersonaVideoManifest | null
  return manifest?.renderer_type === "video_clips"
    && manifest.manifest_version === 1
    && manifest.fallback_manifest?.renderer_type === "sprite_frames"
    && manifest.fallback_manifest.manifest_version === 1
    ? manifest
    : null
}

type ResolvedAnimation = {
  animation: PersonaVisualAnimation
  animationId: string
}

export function resolveSpriteAnimationForState(
  manifest: PersonaVisualManifest,
  visualState: PersonaVisualStateId,
  fallbackToIdle = true
): ResolvedAnimation | null {
  const seen = new Set<PersonaVisualStateId>()
  const resolve = (state: PersonaVisualStateId): ResolvedAnimation | null => {
    if (seen.has(state)) return null
    seen.add(state)
    const animationId = manifest.states?.[state]?.animation_id
    const animation = animationId ? manifest.animations?.[animationId] : undefined
    if (animation) return { animation, animationId }
    for (const fallback of manifest.fallbacks?.[state] ?? []) {
      const resolved = resolve(fallback)
      if (resolved) return resolved
    }
    return null
  }
  return resolve(visualState) ?? (fallbackToIdle ? resolve("idle") : null)
}
