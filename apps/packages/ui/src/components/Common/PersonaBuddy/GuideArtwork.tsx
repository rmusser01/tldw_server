import React from "react"
import { createPortal } from "react-dom"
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
  return createPortal(
    <SpriteFrameRenderer
      manifest={manifest}
      assets={assets}
      requestedState={state === "idle" && animate ? "speaking" : state}
      fitSize={72}
      reducedMotion={!animate}
      animate={animate}
      fallbackLabel=""
      className="size-full object-contain"
    />,
    slot
  )
}
