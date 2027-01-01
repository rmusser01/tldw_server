import { createContext, useContext, type ReactElement, type ReactNode } from "react"
import {
  useDocumentTTS,
  type UseDocumentTTSReturn
} from "@/hooks/document-workspace/useDocumentTTS"

const NarrationContext = createContext<UseDocumentTTSReturn | null>(null)

export function DocumentNarrationProvider({ children }: { children: ReactNode }) {
  const player = useDocumentTTS()
  return <NarrationContext.Provider value={player}>{children}</NarrationContext.Provider>
}

type ConsumerProps = { children: (player: UseDocumentTTSReturn) => ReactElement }
function StandaloneNarration({ children }: ConsumerProps) {
  return children(useDocumentTTS())
}

/** A standalone control can still own playback when rendered outside the document viewer. */
export function DocumentNarrationConsumer({ children }: ConsumerProps) {
  const player = useContext(NarrationContext)
  return player ? children(player) : <StandaloneNarration>{children}</StandaloneNarration>
}
