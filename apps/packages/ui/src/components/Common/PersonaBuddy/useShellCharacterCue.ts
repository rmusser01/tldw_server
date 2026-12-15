import React from "react"

import { subscribeCharacterVisualHost } from "@/services/character-visual-state"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { useStoreMessageOption } from "@/store/option"
import {
  PERSONA_VISUAL_PACK_ACTIVATED_EVENT,
  type PersonaVisualCustomStateId,
  type PersonaVisualPack
} from "@/types/persona-visuals"
import { isLinkedShellPack, shellCharacterStates } from "./shellCharacterArtwork"
import type { ShellCharacterBinding } from "./shellCharacterBinding"

type Cue = {
  state: PersonaVisualCustomStateId
  current: () => boolean
  generation: number
  playing: boolean
  deadline: number
}

export function useShellCharacterCue(
  binding: ShellCharacterBinding,
  pack: PersonaVisualPack,
  reducedMotion: boolean,
  busy: boolean
) {
  const thinking = useStoreMessageOption((state) => Boolean(state.streaming || state.isProcessing))
  const [cue, setCue] = React.useState<Cue | null>(null)
  const generation = React.useRef(0)

  React.useLayoutEffect(() => {
    if (!isLinkedShellPack(pack, binding)) return
    const states = shellCharacterStates(pack, reducedMotion)
    if (!states.length) return
    const current = () => document.visibilityState !== "hidden" &&
      !useBuddyManagementStore.getState().attached && binding.isCurrent()
    if (!current()) return
    const accepts = (state: string): state is PersonaVisualCustomStateId =>
      current() && states.some((candidate) => candidate === state)
    // Busy transitions retire captured playback while keeping the same approved names.
    const detach = subscribeCharacterVisualHost({
      ownerKey: binding.ownerKey,
      conversationId: binding.conversationId,
      characterId: binding.characterId,
      presentationBlocked: busy,
      shareableStates: () => current() ? states : [],
      accepts,
      present(state, ownsTurn) {
        if (!accepts(state) || !ownsTurn()) return
        setCue({
          state,
          generation: ++generation.current,
          current: () => current() && ownsTurn(),
          deadline: performance.now() + 1000,
          playing: false
        })
      },
      clear: () => setCue(null)
    })
    const invalidatePack = (event: Event) => {
      const detail = (event as CustomEvent<{ personaId?: string }>).detail
      if (detail?.personaId === binding.personaId) detach()
    }
    // Only the host can resubscribe, after its scoped pack read succeeds.
    document.addEventListener("visibilitychange", detach)
    window.addEventListener(PERSONA_VISUAL_PACK_ACTIVATED_EVENT, invalidatePack)
    return () => {
      document.removeEventListener("visibilitychange", detach)
      window.removeEventListener(PERSONA_VISUAL_PACK_ACTIVATED_EVENT, invalidatePack)
      detach()
    }
  }, [binding, pack, reducedMotion, busy])

  const clear = React.useCallback(() => {
    setCue((active) => active === cue ? null : active)
  }, [cue])

  React.useLayoutEffect(() => {
    if (!cue) return
    const remaining = cue.deadline - performance.now()
    if (remaining <= 0 || !cue.current() || (cue.playing && thinking)) {
      clear()
      return
    }
    if (!cue.playing && !thinking) {
      setCue({ ...cue, playing: true, deadline: performance.now() + 2000 })
      return
    }
    // Route leases may expire without a rerender of the global shell.
    let frame: number
    const check = () => {
      if (!cue.current() || performance.now() >= cue.deadline) clear()
      else frame = requestAnimationFrame(check)
    }
    frame = requestAnimationFrame(check)
    const timer = window.setTimeout(clear, remaining)
    return () => {
      window.clearTimeout(timer)
      cancelAnimationFrame(frame)
    }
  }, [clear, cue, thinking])

  return { cue: cue?.playing && !thinking ? cue : null, clear }
}
