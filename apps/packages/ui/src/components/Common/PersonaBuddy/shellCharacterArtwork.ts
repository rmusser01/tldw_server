import { personaVisualAssetDeclarationError } from "@/services/persona-visual-assets"
import { personaVisualAssetPath } from "@/services/persona-visuals"
import {
  isPersonaVisualBuiltinStateId,
  isPersonaVisualCustomStateIdText,
  type PersonaVisualCustomStateId,
  type PersonaVisualPack
} from "@/types/persona-visuals"
import { hasUnsupportedRegion, resolveInitialFrameIndex } from "./SpriteFrameRenderer"
import { getAssetsById, normalizeFrames, videoManifestFor } from "./personaVisualAssets"
import type { ShellCharacterBinding } from "./shellCharacterBinding"

export function isLinkedShellPack(pack: PersonaVisualPack, binding: ShellCharacterBinding) {
  const userId = binding.requestScope.userId
  return binding.isCurrent() && pack.persona_id === binding.personaId &&
    pack.status === "active" && !!pack.id && !!pack.user_id &&
    (userId === null || pack.user_id === String(userId))
}

export function hasLinkedAssetPaths(pack: PersonaVisualPack) {
  return Object.entries(getAssetsById(pack)).every(([id, asset]) =>
    asset?.id === id && asset.persona_id === pack.persona_id && asset.pack_id === pack.id &&
    asset.url === personaVisualAssetPath(pack.persona_id, pack.id, id)
  )
}

// Never let the ordinary renderer's fallback chain turn an unknown request
// into a match. Even a video needs an exact raster for unsupported browsers.
export function shellCharacterStates(
  pack: PersonaVisualPack,
  reducedMotion: boolean
): PersonaVisualCustomStateId[] {
  const video = videoManifestFor(pack)
  const raster = video?.fallback_manifest ?? pack.manifest
  if (
    pack.status !== "active" || !pack.id || !pack.user_id ||
    !pack.review?.fingerprint || pack.review.pack_id !== pack.id ||
    pack.review.user_id !== pack.user_id ||
    !Number.isSafeInteger(pack.version) || pack.version < 1 ||
    !Number.isSafeInteger(pack.revision_number) || pack.revision_number < 1 ||
    pack.manifest_version !== 1 || (!video && pack.renderer_type !== "sprite_frames") ||
    raster?.renderer_type !== "sprite_frames" || raster.manifest_version !== 1
  ) return []

  const assets = getAssetsById(pack)
  const ownedAsset = (id: string) => {
    const asset = assets[id]
    const url = personaVisualAssetPath(pack.persona_id, pack.id, id)
    return asset?.id === id && asset.pack_id === pack.id &&
      asset.persona_id === pack.persona_id && asset.url === url &&
      !personaVisualAssetDeclarationError(asset) ? asset : null
  }
  return Object.keys(raster.states ?? {}).filter((state): state is PersonaVisualCustomStateId => {
    if (isPersonaVisualBuiltinStateId(state) ||
        !isPersonaVisualCustomStateIdText(state)) return false
    const id = raster.states[state]?.animation_id
    const animation = id && raster.animations?.[id]
    if (!animation) return false
    const frames = normalizeFrames(animation)
    const first = frames[resolveInitialFrameIndex(animation, frames)]
    if (!first) return false
    const clipId = video?.states?.[state]?.animation_id
    if (clipId && !reducedMotion) {
      const clip = video?.animations?.[clipId]
      if (!clip || ownedAsset(clip.asset_id)?.mime_type !== "video/webm") return false
    }
    return (reducedMotion ? [first] : frames).every((frame) => {
      const asset = ownedAsset(frame.asset_id)
      return asset && !hasUnsupportedRegion(frame, asset) && (reducedMotion
        ? asset.mime_type === "image/png"
        : /^image\/(png|jpeg|gif|webp)$/.test(asset.mime_type))
    })
  })
}
