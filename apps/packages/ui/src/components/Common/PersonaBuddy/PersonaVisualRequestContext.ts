import { createContext } from "react"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"

// Both the dock and its guide portal use the captured owner when linked.
// Only the transient expression waits for image decode before publication.
export const PersonaVisualRequestContext = createContext<{
  requestScope?: ServicePromptRequestScope
  decodeFrames?: boolean
}>({})
