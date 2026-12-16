import React from "react"
import { useTranslation } from "react-i18next"
import { WorkspaceSkipLink } from "./WorkspaceFrame"

const TranscriptTarget = React.createContext<React.Dispatch<React.SetStateAction<string | null>> | null>(null)

/** Register only a mounted, keyboard-navigable log, including after a chat switch. */
export function useTranscriptSkipTarget(navigable: boolean) {
  const register = React.useContext(TranscriptTarget)
  const id = React.useId()
  React.useEffect(() => {
    if (!register || !navigable) return
    register(id)
    return () => register(current => current === id ? null : current)
  }, [register, id, navigable])
  return register && navigable ? id : undefined
}

export function ChatTranscriptNavigation({ children, onSkip }: {
  children: React.ReactNode
  onSkip?: () => void
}) {
  const { t } = useTranslation("playground")
  const [targetId, setTargetId] = React.useState<string | null>(null)
  return (
    <TranscriptTarget.Provider value={setTargetId}>
      {targetId && (
        <WorkspaceSkipLink
          targetId={targetId}
          label={t("playground:aria.skipToMessages", "Skip to messages")}
          onClick={onSkip}
        />
      )}
      {children}
    </TranscriptTarget.Provider>
  )
}
