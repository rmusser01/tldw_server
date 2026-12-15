import React from "react"

import type { PersonaVisualPack } from "@/types/persona-visuals"
import { PersonaVisualRequestContext } from "./PersonaVisualRequestContext"
import { PersonaVisualRendererHost } from "./personaVisualRenderers"
import type { PersonaVisualRenderError } from "./personaVisualTypes"
import type { ShellCharacterBinding } from "./shellCharacterBinding"
import { useShellCharacterCue } from "./useShellCharacterCue"

type Props = {
  binding: ShellCharacterBinding
  pack: PersonaVisualPack
  reducedMotion: boolean
  busy: boolean
}

export function ShellCharacterLayer({ binding, pack, reducedMotion, busy }: Props) {
  const { cue, clear } = useShellCharacterCue(binding, pack, reducedMotion, busy)
  const [ready, setReady] = React.useState<number | null>(null)
  const present = React.useCallback(() => {
    if (!cue || !cue.current() || performance.now() >= cue.deadline) clear()
    else setReady(cue.generation)
  }, [clear, cue])
  const fail = React.useCallback((error: PersonaVisualRenderError) => {
    // The video renderer keeps its authenticated raster on decode failure.
    if (error !== "video_playback_failed") clear()
  }, [clear])
  if (busy || !cue) return null
  return (
    <span
      key={cue.generation}
      aria-hidden="true"
      data-testid="persona-shell-character-cue"
      data-visual-state={cue.state}
      className="pointer-events-none absolute inset-0 grid place-items-center bg-surface2"
      style={{ visibility: ready === cue.generation ? "visible" : "hidden" }}
    >
      <PersonaVisualRequestContext.Provider
          value={{ requestScope: binding.requestScope, decodeFrames: true }}
      >
        <PersonaVisualRendererHost
          pack={pack}
          requestedState={cue.state}
          generation={cue.generation}
          reducedMotion={reducedMotion}
          fallbackLabel=""
          className="max-h-10 max-w-10 object-contain"
          onReady={present}
          onVideoPresented={present}
          onFailure={fail}
        />
      </PersonaVisualRequestContext.Provider>
    </span>
  )
}
