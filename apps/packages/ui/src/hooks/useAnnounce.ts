import { createContext, useContext } from "react"

export type AnnouncementPriority = "polite" | "assertive"
export type Announce = (text: string, priority?: AnnouncementPriority) => void

const noop: Announce = () => {}
export const AnnounceContext = createContext<Announce | null>(null)
/** For surfaces that also provide live feedback when rendered outside the app shell. */
export const useOptionalAnnounce = () => useContext(AnnounceContext)
export const useAnnounce = () => useOptionalAnnounce() ?? noop
