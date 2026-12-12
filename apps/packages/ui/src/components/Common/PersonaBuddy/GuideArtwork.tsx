import React from "react"
import { createPortal } from "react-dom"
import { asPersonaVisualStateId } from "@/types/persona-visuals"
import { useGuideSlot } from "./guide-slot"
import {
  SpriteFrameRenderer,
  type SpriteFrameRendererProps
} from "./SpriteFrameRenderer"

type GuideArtworkProps = Pick<
  SpriteFrameRendererProps,
  "manifest" | "assets" | "state"
> & {
  slot: HTMLSpanElement
  animate: boolean
}

/** Keep the interactive dock mounted. Only its presentation joins the tour. */
export function GuideArtwork({
  slot,
  manifest,
  assets,
  state = "idle",
  animate
}: GuideArtworkProps) {
  const expression = useGuideSlot((store) => store.expression)
  const reaction = asPersonaVisualStateId(
    expression === "thinking" ? "thinking" : `reaction.${expression}`
  )
  const pose = manifest.states?.[reaction] ? reaction : "speaking"
  return createPortal(
    <SpriteFrameRenderer
      manifest={manifest}
      assets={assets}
      requestedState={state === "idle" && animate ? pose : state}
      fitSize={72}
      reducedMotion={!animate}
      animate={animate}
      fallbackLabel=""
      className="size-full object-contain"
    />,
    slot
  )
}
