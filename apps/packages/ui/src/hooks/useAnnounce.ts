import { createContext, useContext } from "react"

export type AnnouncementPriority = "polite" | "assertive"
export type Announce = (text: string, priority?: AnnouncementPriority) => void

export const AnnounceContext = createContext<Announce>(() => {})
export const useAnnounce = () => useContext(AnnounceContext)
