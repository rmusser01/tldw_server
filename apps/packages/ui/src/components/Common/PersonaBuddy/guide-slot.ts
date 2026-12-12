import { create } from "zustand"

// The tour lends its display surface to the current host. Artwork, identity
// and authorization stay with that host, even across account changes.
export const useGuideSlot = create<{ slot: HTMLSpanElement | null }>(() => ({
  slot: null
}))
