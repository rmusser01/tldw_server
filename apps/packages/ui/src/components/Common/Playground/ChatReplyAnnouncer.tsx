import React from "react"
import { useOptionalAnnounce } from "@/hooks/useAnnounce"
import { useTranslation } from "react-i18next"

type ChatReplyAnnouncer = {
  /** Say a generation finished. A repeated call for that completion is ignored. */
  announceComplete: (key: string) => void
}

const NO_BREAK_SPACE = String.fromCharCode(0xa0)
/** Long enough for a screen reader to take the text, short enough not to linger. */
export const ANNOUNCEMENT_CLEAR_MS = 2000

const ChatReplyAnnouncerContext = React.createContext<ChatReplyAnnouncer | null>(
  null
)

/** The transcript's announcer, or null where a surface has none. */
export const useChatReplyAnnouncer = () =>
  React.useContext(ChatReplyAnnouncerContext)

export function useChatReplyCompletion({
  replyId,
  variant,
  generating,
  successful
}: {
  replyId: string | null
  variant: number
  generating: boolean
  successful: boolean
}) {
  const instanceId = React.useId()
  const startedReply = React.useRef<{ replyId: string; variant: number } | null>(null)
  const sequence = React.useRef(0)
  const [completion, setCompletion] = React.useState<{
    replyId: string
    variant: number
    key: string
  } | null>(null)

  React.useEffect(() => {
    if (replyId !== null && generating) {
      // Cancelling regeneration can restore an older variant under the same reply ID.
      startedReply.current ??= { replyId, variant }
      setCompletion(null)
      return
    }

    const originalReply = startedReply.current
    startedReply.current = null
    if (originalReply?.replyId !== replyId || originalReply.variant !== variant || !successful) {
      setCompletion(null)
      return
    }

    sequence.current += 1
    setCompletion({ replyId, variant, key: `${instanceId}:${sequence.current}` })
    const timer = setTimeout(() => setCompletion(null), ANNOUNCEMENT_CLEAR_MS)
    return () => clearTimeout(timer)
  }, [generating, instanceId, replyId, successful, variant])

  return !generating && successful && completion && completion.replyId === replyId && completion.variant === variant
    ? completion.key
    : null
}

/**
 * The transcript's completion announcement (AX-11). The message log is a
 * polite log, busy while a reply streams, so a screen reader reads the new
 * reply once streaming settles. This region, outside the log, then says
 * "Response complete" once. It never repeats the reply's text, so the text
 * is on the page once.
 */
export const ChatReplyAnnouncerProvider = ({
  children
}: {
  children: React.ReactNode
}) => {
  const { t } = useTranslation(["playground"])
  const announce = useOptionalAnnounce()
  const [announcement, setAnnouncement] = React.useState("")
  const lastKeyRef = React.useRef<string | null>(null)
  const clearTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  React.useEffect(
    () => () => {
      if (clearTimerRef.current) clearTimeout(clearTimerRef.current)
    },
    []
  )
  const announceComplete = React.useCallback(
    (key: string) => {
      if (lastKeyRef.current === key) return
      lastKeyRef.current = key
      const text = String(
        t("playground:message.responseComplete", {
          defaultValue: "Response complete"
        })
      )
      if (announce) {
        announce(text)
        return
      }
      // A second reply finishing before the first clears still changes the region.
      setAnnouncement((previous) => (previous === text ? `${text}${NO_BREAK_SPACE}` : text))
      if (clearTimerRef.current) clearTimeout(clearTimerRef.current)
      clearTimerRef.current = setTimeout(() => setAnnouncement(""), ANNOUNCEMENT_CLEAR_MS)
    },
    [announce, t]
  )
  const value = React.useMemo(() => ({ announceComplete }), [announceComplete])
  return (
    <ChatReplyAnnouncerContext.Provider value={value}>
      {children}
      {!announce && (
        <div aria-live="polite" aria-atomic="true" className="sr-only" data-testid="chat-reply-announcer">
          {announcement}
        </div>
      )}
    </ChatReplyAnnouncerContext.Provider>
  )
}
