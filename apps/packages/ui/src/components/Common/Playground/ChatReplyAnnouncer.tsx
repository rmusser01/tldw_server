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

type ReplyContent = {
  message: string
  images?: readonly string[]
  toolCalls?: readonly { id: string }[]
}

const sameContent = (previous: ReplyContent, current: ReplyContent) =>
  previous.message === current.message &&
  (previous.images?.length ?? 0) === (current.images?.length ?? 0) &&
  !previous.images?.some((image, index) => image !== current.images?.[index]) &&
  (previous.toolCalls?.length ?? 0) === (current.toolCalls?.length ?? 0) &&
  !previous.toolCalls?.some((call, index) => call.id !== current.toolCalls?.[index]?.id)

export function useChatReplyCompletion({
  content: { message, images, toolCalls },
  replyId,
  variant,
  generating,
  successful
}: {
  content: ReplyContent
  replyId: string | null
  variant: number
  generating: boolean
  successful: boolean
}) {
  const instanceId = React.useId()
  const startedReply = React.useRef<{ replyId: string; variant: number } | null>(null)
  const settled = React.useRef<(ReplyContent & { replyId: string; variant: number }) | null>(null)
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
    // Request preparation can mark the previous answer busy before a new row exists.
    const previous = settled.current
    settled.current = replyId !== null && successful ? { replyId, variant, message, images, toolCalls } : null
    const sameTurn = previous?.replyId === replyId && previous.variant === variant
    if (!originalReply && sameTurn && successful) return
    if (originalReply?.replyId !== replyId || originalReply.variant !== variant || !successful ||
        (sameTurn && sameContent(previous, { message, images, toolCalls }))) {
      setCompletion(null)
      return
    }

    sequence.current += 1
    setCompletion({ replyId, variant, key: `${instanceId}:${sequence.current}` })
  }, [generating, instanceId, replyId, successful, variant, message, images, toolCalls])

  React.useEffect(() => {
    if (!completion) return
    const timer = setTimeout(() => setCompletion(null), ANNOUNCEMENT_CLEAR_MS)
    return () => clearTimeout(timer)
  }, [completion])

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
