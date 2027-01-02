import { isComposerComposing } from "@/hooks/useComposerCombobox"
import React from "react"
import { useTranslation } from "react-i18next"
import { WorkspaceSkipLink } from "./WorkspaceFrame"
import { ANNOUNCEMENT_CLEAR_MS } from "./Playground/ChatReplyAnnouncer"

export function isTranscriptNavigationKey(event: React.KeyboardEvent) {
  return !event.defaultPrevented && event.altKey && !event.shiftKey && !event.ctrlKey &&
    !event.metaKey && !isComposerComposing(event) &&
    (event.key === "ArrowUp" || event.key === "ArrowDown")
}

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

/** The reply row observes the transition from streaming to settled, even offscreen. */
export function useRetainedReplyRow(busy: boolean, index: number | undefined, key: string | undefined) {
  const [activeKey, setActiveKey] = React.useState<string>()
  React.useEffect(() => {
    if (busy || key !== activeKey) {
      setActiveKey(busy ? key : undefined)
      return
    }
    if (activeKey === undefined) return
    const timer = setTimeout(() => setActiveKey(undefined), ANNOUNCEMENT_CLEAR_MS)
    return () => clearTimeout(timer)
  }, [busy, key, activeKey])
  return busy || (key !== undefined && key === activeKey) ? index : undefined
}

/** Keep editing, keyboard focus and a settling reply attached to their virtual rows. */
export function retainTranscriptRows(
  container: HTMLElement | null,
  visible: number[],
  count: number,
  getKey: (index: number) => string,
  replyIndex?: number
) {
  const indexes = new Set(visible)
  if (replyIndex !== undefined) indexes.add(replyIndex)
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
