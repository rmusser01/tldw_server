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

/** Keep editing and keyboard focus attached to their original virtual rows. */
export function retainTranscriptRows(
  container: HTMLElement | null,
  visible: number[],
  count: number,
  getKey: (index: number) => string
) {
  const indexes = new Set(visible)
  const movedKeys = new Set<string>()
  const retain = (element: Element | null) => {
    const row = element?.closest<HTMLElement>("[data-timeline-key]")
    if (!row || row.parentElement !== container) return
    const index = Number(row.dataset.index)
    const key = row.dataset.timelineKey
    if (key === undefined) return
    // Resolve by identity after a reorder, without scanning the entire
    // transcript on every scroll while focus stays in an unchanged row.
    if (index < count && getKey(index) === key) indexes.add(index)
    else movedKeys.add(key)
  }
  if (container) {
    container.querySelectorAll("[data-chat-message-editor]").forEach(retain)
    // Recycling a focused row drops focus outside the transcript shortcuts.
    retain(container.ownerDocument.activeElement)
  }
  for (let index = 0; movedKeys.size && index < count; index++) {
    if (movedKeys.delete(getKey(index))) indexes.add(index)
  }
  return [...indexes].sort((a, b) => a - b)
}
