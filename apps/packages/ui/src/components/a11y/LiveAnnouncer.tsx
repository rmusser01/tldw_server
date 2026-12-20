import React from "react"
import { toastErrorCopy } from "@/utils/toast-error-copy"
import type { MessageInstance } from "antd/es/message/interface"
import { AnnounceContext, type Announce, type AnnouncementPriority } from "@/hooks/useAnnounce"

export { useAnnounce, type Announce } from "@/hooks/useAnnounce"

type Announcement = { sequence: number; text: string; expiresAt: number }
const CLEAR_AFTER_MS = 4_000

export function useLiveAnnouncement() {
  const [current, setCurrent] = React.useState<Announcement[]>([])
  const sequence = React.useRef(0)
  const publish = React.useCallback((text: string) => {
    if (!text.trim()) return
    // Clearing and publishing can be batched. An additions-only region needs a fresh node.
    const entry = { sequence: ++sequence.current, text, expiresAt: performance.now() + CLEAR_AFTER_MS }
    setCurrent(previous => [...previous, entry])
  }, [])

  const nextExpiry = current[0]?.expiresAt
  React.useEffect(() => {
    if (nextExpiry === undefined) return
    const timer = setTimeout(() => {
      const cutoff = Math.max(nextExpiry, performance.now())
      setCurrent(entries => entries.filter(entry => entry.expiresAt > cutoff))
    }, Math.ceil(nextExpiry - performance.now()))
    return () => clearTimeout(timer)
  }, [nextExpiry])

  const clear = React.useCallback(() => setCurrent(entries => entries.length ? [] : entries), [])
  return [current, publish, clear] as const
}

/** A stable region that announces each new entry as it is added. */
export function LiveRegion({
  priority = "polite",
  announcements
}: {
  priority?: AnnouncementPriority
  announcements: readonly Announcement[]
}) {
  return (
    <div
      aria-live={priority}
      aria-relevant="additions"
      className="sr-only"
      data-testid={`live-announcer-${priority}`}
    >
      {announcements.map(entry => <div key={entry.sequence}>{entry.text}</div>)}
    </div>
  )
}

/** Keep both live regions mounted before a descendant publishes any feedback. */
export function LiveAnnouncer({ children }: { children: React.ReactNode }) {
  const [polite, publishPolite] = useLiveAnnouncement()
  const [assertive, publishAssertive] = useLiveAnnouncement()
  const announce = React.useCallback<Announce>((text, priority = "polite") => {
    if (priority === "assertive") publishAssertive(text)
    else publishPolite(text)
  }, [publishAssertive, publishPolite])

  return (
    <AnnounceContext.Provider value={announce}>
      {children}
      <LiveRegion announcements={polite} />
      <LiveRegion priority="assertive" announcements={assertive} />
    </AnnounceContext.Provider>
  )
}

type MessageKind = "success" | "warning" | "error"
type MessageContent = string | { key: string; content: string }

export function showAnnouncedMessage(
  message: Pick<MessageInstance, MessageKind>,
  kind: MessageKind,
  content: MessageContent,
  announce?: Announce
) {
  const raw = typeof content === "string" ? content : content.content
  const text = kind === "error" ? toastErrorCopy(raw) : raw
  message[kind](typeof content === "string" ? text : { ...content, content: text })
  announce?.(text, kind === "error" ? "assertive" : "polite")
}
