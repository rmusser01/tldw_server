import { create } from "zustand"

// The tour lends its display surface to the current host. Artwork, identity
// and authorization stay with that host, even across account changes.
export type GuideExpression =
  | "greeting"
  | "explaining"
  | "success"
  | "happy"
  | "thinking"
export const useGuideSlot = create<{
  slot: HTMLSpanElement | null
  expression: GuideExpression
}>(() => ({
  slot: null,
  expression: "explaining"
}))
