import React from "react"

import { useVerifiedChatOwner } from "@/hooks/useChatDraftOwner"
import { isBuddyAssetPath } from "@/services/buddies"
import { subscribeCharacterVisualHost } from "@/services/character-visual-state"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import {
  servicePromptPrincipalMatches,
  servicePromptSingleUserApiKeyScopeMatches,
  servicePromptTargetsMatch
} from "@/services/tldw/service-prompt-scope-error"
import {
  isPersonaVisualBuiltinStateId,
  isPersonaVisualCustomStateIdText,
  type PersonaVisualCustomStateId
} from "@/types/persona-visuals"
import {
  hasUnsupportedRegion,
  resolveInitialFrameIndex,
  SpriteFrameRenderer,
  type SpriteFrameRendererProps
} from "./SpriteFrameRenderer"
import { normalizeFrames } from "./personaVisualAssets"

type Props = {
  connection: TldwConfig
  conversationId: string
  characterId: string
  attachmentVersion: number
  profileId: string
  profileVersion: number
  artwork: SpriteFrameRendererProps
  available: boolean
  onOwnerLost: () => void
}

type Cue = {
  state: PersonaVisualCustomStateId
  current: () => boolean
  deadline: number
  playing: boolean
}

// Resolving a fallback animation here would incorrectly displace an earlier
// exact match. Check the same frame the sprite renderer will start with.
function hasArtwork(
  profileId: string,
  { manifest, assets, animate }: Pick<SpriteFrameRendererProps, "manifest" | "assets" | "animate">,
  state: string
): state is PersonaVisualCustomStateId {
  if (isPersonaVisualBuiltinStateId(state) || !isPersonaVisualCustomStateIdText(state)) return false
  if (manifest.manifest_version !== 1 || manifest.renderer_type !== "sprite_frames") return false
  const animationId = manifest.states?.[state]?.animation_id
  const animation = animationId && manifest.animations?.[animationId]
  if (!animation) return false
  const frames = normalizeFrames(animation)
  const first = frames[resolveInitialFrameIndex(animation, frames)]
  if (!first) return false
  return (animate ? frames : [first]).every((frame) => {
    const asset = assets[frame.asset_id]
    return (
      asset && isBuddyAssetPath(profileId, frame.asset_id, asset.url) &&
      !hasUnsupportedRegion(frame, asset) &&
      (animate
        ? /^image\/(png|jpeg|gif|webp)$/.test(asset.mime_type)
        : asset.mime_type === "image/png")
    )
  })
}

export function BuddyCharacterArtwork({
  connection,
  conversationId,
  characterId,
  attachmentVersion,
  profileId,
  profileVersion,
  artwork,
  available,
  onOwnerLost
}: Props) {
  const { ownerKey, requestScope, isCurrent } = useVerifiedChatOwner({
    clearComposer: onOwnerLost
  })
  const [cue, setCue] = React.useState<Cue | null>(null)
  const { manifest, assets, animate, state } = artwork
  const eligible =
    available &&
    (state === "thinking" || state === "idle") &&
    requestScope &&
    servicePromptTargetsMatch(connection, requestScope.config) &&
    (connection.authSource === "cookie-session" ||
      (servicePromptPrincipalMatches(connection, requestScope.userId) &&
        servicePromptSingleUserApiKeyScopeMatches(
          connection,
          requestScope.config.expectedSingleUserApiKeyScope
        )))

  React.useLayoutEffect(() => {
    if (!eligible || !ownerKey) return
    const raster = { manifest, assets, animate }
    let detach: (() => void) | undefined
    const bind = () => {
      detach?.()
      if (document.visibilityState === "hidden" || !isCurrent()) return
      detach = subscribeCharacterVisualHost({
        ownerKey,
        conversationId,
        characterId,
        shareableStates: () => Object.keys(manifest.states ?? {}),
        accepts: (label) => isCurrent() && hasArtwork(profileId, raster, label),
        present(label, ownsTurn) {
          if (!isCurrent() || !hasArtwork(profileId, raster, label)) return
          setCue({
            state: label,
            current: () => isCurrent() && ownsTurn(),
            deadline: performance.now() + 1000,
            playing: false
          })
        },
        clear: () => setCue(null)
      })
    }
    bind()
    document.addEventListener("visibilitychange", bind)
    return () => {
      document.removeEventListener("visibilitychange", bind)
      detach?.()
    }
  }, [
    eligible,
    ownerKey,
    isCurrent,
    conversationId,
    characterId,
    attachmentVersion,
    profileId,
    profileVersion,
    manifest,
    assets,
    animate
  ])

  React.useLayoutEffect(() => {
    if (!cue) return
    const remaining = cue.deadline - performance.now()
    const clear = () => setCue((active) => (active === cue ? null : active))
    if (remaining <= 0 || !cue.current() || !eligible || (cue.playing && state !== "idle")) {
      clear()
      return
    }
    if (!cue.playing && state === "idle") {
      setCue({ ...cue, playing: true, deadline: performance.now() + 2000 })
      return
    }
    // The route can lose its lease without causing the global host to render.
    // Watch only while a settled cue is pending or visible.
    let frame: number
    const check = () => {
      if (!cue.current()) clear()
      else frame = requestAnimationFrame(check)
    }
    frame = requestAnimationFrame(check)
    const timer = window.setTimeout(clear, remaining)
    return () => {
      cancelAnimationFrame(frame)
      window.clearTimeout(timer)
    }
  }, [cue, eligible, state])

  // Retiring the layer also aborts its authenticated frame load. The normal
  // static placeholder is available immediately while replacement art loads.
  const expression = cue?.playing && eligible && state === "idle" ? cue.state : null
  return (
    <SpriteFrameRenderer
      key={expression ? `cue:${expression}` : "base"}
      {...artwork}
      state={expression ?? state}
      onRenderError={
        expression
          ? (error) => {
              if (error) setCue((active) => (active === cue ? null : active))
            }
          : undefined
      }
      reducedMotion={!!expression && !animate}
    />
  )
}
