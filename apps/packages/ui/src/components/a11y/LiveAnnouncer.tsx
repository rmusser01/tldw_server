import React from "react"
import type { MessageInstance } from "antd/es/message/interface"
import { AnnounceContext, type Announce, type AnnouncementPriority } from "@/hooks/useAnnounce"

export { useAnnounce, type Announce } from "@/hooks/useAnnounce"

type Announcement = { sequence: number; text: string }
const CLEAR_AFTER_MS = 4_000

export function useLiveAnnouncement() {
  const [current, setCurrent] = React.useState<Announcement[]>([])
  const publish = React.useCallback((text: string) => {
    if (!text.trim()) return
    setCurrent(previous => [
      ...previous,
      { sequence: (previous.at(-1)?.sequence ?? 0) + 1, text }
    ])
  }, [])

  React.useEffect(() => {
    if (!current.length) return
    const timer = setTimeout(() => setCurrent([]), CLEAR_AFTER_MS)
    return () => clearTimeout(timer)
  }, [current])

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
  message[kind](content)
  const text = typeof content === "string" ? content : content.content
  announce?.(text, kind === "error" ? "assertive" : "polite")
}
