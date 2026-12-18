import React from "react"
import { ChatTranscriptLog, ChatTranscriptTurn } from "../ChatTranscriptLog"
import { formatChatMessageAuthorName, resolveReplyModel } from "@/utils/chat-model-label"
import { describeReadAloudError, formatServerRequestErrorToast } from "@/utils/server-error-message"
import { Button } from "antd"
import { Mic, Send, Volume2, Square } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useServerDictation } from "@/hooks/useServerDictation"
import { useSttSettings } from "@/hooks/useSttSettings"
import { useTTS } from "@/hooks/useTTS"
import { decodeChatErrorPayload } from "@/utils/chat-error-payload"
import {
  acceptBuddyTurn,
  acknowledgeBuddyResult,
  getBuddyAttachment,
  listBuddyActivity,
  listBuddyTurns,
  readBuddyConversation,
  stopBuddyTurn,
  type BuddyActivity,
  type BuddyAttachment,
  type BuddyReplySettings,
  type BuddyConversationSummary,
  type BuddyTurn
} from "@/services/buddies"
import type { BuddyDraftState } from "./buddy-drafts"
import { buddyConversationLabels } from "./buddy-conversation-labels"
import {
  buddyFailureSignature,
  startBuddyPoll,
  type BuddyPoll
} from "./buddy-poll-schedule"
import { useStoreMessageOption } from "@/store/option"
import type { PersonaVisualStateId } from "@/types/persona-visuals"
import type { ServerChatMessage } from "@/services/tldw/TldwApiClient"
type ResultActivity = BuddyActivity & {
  result: NonNullable<BuddyActivity["result"]>
}

const presentBuddyMessage = (message: ServerChatMessage): string => {
  const error =
    message.role === "assistant"
      ? decodeChatErrorPayload(message.content)
      : null
  return error
    ? [error.summary, error.hint].filter(Boolean).join("\n\n")
    : message.content
}

export const BuddyInteraction = ({
  attachment,
  attachmentVersion,
  conversation,
  conversations,
  visible,
  onSelectConversation,
  onAttentionChange,
  onVisualStateChange,
  onBuddyBusyChange,
  draftState,
  conversationPages = 1
}: {
  attachment: BuddyAttachment
  attachmentVersion: number
  conversation: BuddyConversationSummary | null
  conversations: BuddyConversationSummary[]
  visible: boolean
  onSelectConversation?: (id: string) => void
  onAttentionChange?: (count: number) => void
  onVisualStateChange?: (state: PersonaVisualStateId) => void
  onBuddyBusyChange?: (busy: boolean) => void
  draftState?: BuddyDraftState
  conversationPages?: number
}) => {
  const { t, i18n } = useTranslation("sidepanel")
  const label = React.useCallback(
    (key: string, text: string) =>
      t(`buddyManagement.${key}`, { defaultValue: text }),
    [t]
  )
  const [localDrafts, setLocalDrafts] = React.useState<Record<string, string>>(
    {}
  )
  const drafts = draftState?.drafts ?? localDrafts
  const setDrafts = draftState?.setDrafts ?? setLocalDrafts
  const [transcript, setTranscript] = React.useState<{
    conversationId: string
    messages: ServerChatMessage[]
    replySettings?: BuddyReplySettings | null
  }>({ conversationId: "", messages: [] })
  const [turns, setTurns] = React.useState<BuddyTurn[]>([])
  const [activity, setActivity] = React.useState<ResultActivity[]>([])
  const [error, setError] = React.useState<string | null>(null)
  const [loadError, setLoadError] = React.useState<string | null>(null)
  const [sending, setSending] = React.useState(false)
  const [model, setModel] = React.useState("")
  const [provider, setProvider] = React.useState("")
  const [readAloud, setReadAloud] = React.useState(false)
  const [paused, setPaused] = React.useState(false)
  const [queue, setQueue] = React.useState<
    { id: string; conversationId: string }[]
  >([])
  const [speechTick, setSpeechTick] = React.useState(0)
  const [turnPages, setTurnPages] = React.useState(1)
  const [moreTurns, setMoreTurns] = React.useState(false)
  const [revision, setRevision] = React.useState(0)
  const localRequestKeys = React.useRef(
    new Map<string, { text: string; key: string }>()
  )
  const requestKeys = draftState?.requestKeys ?? localRequestKeys
  const mounted = React.useRef(true)
  const seenResults = React.useRef(new Set<string>())
  const firstLoad = React.useRef(true)
  const pendingSend = React.useRef(false)
  const selectedId = conversation?.id ?? ""
  const conversationLabels = React.useMemo(
    () => buddyConversationLabels(conversations, i18n.resolvedLanguage),
    [conversations, i18n.resolvedLanguage]
  )
  const conversationLabel = React.useCallback(
    (id: string, title: string) => conversationLabels.get(id) ?? title,
    [conversationLabels]
  )
  const latestConversationLabel = React.useRef(conversationLabel)
  latestConversationLabel.current = conversationLabel
  const messages = React.useMemo(
    () => transcript.conversationId === selectedId
      ? transcript.messages.filter(message => message.role !== "system")
      : [],
    [selectedId, transcript]
  )
  const replySettings =
    transcript.conversationId === selectedId ? transcript.replySettings : null
  const effectiveModel = model.trim() || replySettings?.model || ""
  const effectiveProvider = provider.trim() || replySettings?.provider || ""
  const modelReady = Boolean(
    replySettings && effectiveModel && effectiveProvider
  )
  const needsSettings = Boolean(
    replySettings && (!replySettings.model || !replySettings.provider)
  )
  const currentTarget = React.useRef(selectedId)
  currentTarget.current = selectedId
  const draft = drafts[selectedId] ?? ""
  const { speak, cancel, isSpeaking } = useTTS()
  const speech = React.useRef({ speak, cancel })
  speech.current = { speak, cancel }
  const speechGeneration = React.useRef(0)
  const activeSpeech = React.useRef<string | null>(null)
  const cancelSpeech = React.useCallback(() => {
    speechGeneration.current++
    speech.current.cancel()
  }, [])
  const sttSettings = useSttSettings()
  const speechToTextLanguage = useStoreMessageOption(
    (state) => state.speechToTextLanguage
  )
  const captureTarget = React.useRef<string | null>(null)
  const dictation = useServerDictation({
    canUseServerStt:
      attachment.scope_type === "conversation" && Boolean(selectedId),
    speechToTextLanguage,
    sttSettings,
    onTranscript: (text) => {
      const target = captureTarget.current
      if (!target || target !== currentTarget.current) return
      setDrafts((previous) => ({
        ...previous,
        [target]: `${previous[target] ?? ""} ${text}`.trim()
      }))
    },
    onError: () =>
      setError(
        label(
          "dictationFailed",
          "Dictation unavailable. Check audio settings or type your reply."
        )
      )
  })
  const stopCapture = React.useRef(dictation.stopServerDictation)
  stopCapture.current = dictation.stopServerDictation
  React.useEffect(() => {
    setModel("")
    setProvider("")
  }, [selectedId])
  React.useEffect(() => {
    captureTarget.current = null
    stopCapture.current()
  }, [visible, selectedId])
  React.useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      captureTarget.current = null
      stopCapture.current()
      cancelSpeech()
    }
  }, [cancelSpeech])
  React.useEffect(() => {
    cancelSpeech()
    setQueue([])
  }, [attachmentVersion, cancelSpeech])

  React.useEffect(() => {
    let active = true
    let pending = false
    let schedule: BuddyPoll | null = null
    const changedTarget = new Error(label("changedTarget", "Attachment changed. Refresh before replying."))
    const poll = async () => {
      if (pending) return
      pending = true
      try {
        const passiveReadOptions = { suppressBackendUnavailableEvent: true }
        const state = await getBuddyAttachment(passiveReadOptions)
        if (!state.attachment || state.version !== attachmentVersion)
          throw changedTarget
        const [results, activeTurns, updates] = await Promise.all([
          listBuddyTurns({ pages: turnPages }, passiveReadOptions),
          listBuddyTurns({ status: "active" }, passiveReadOptions),
          listBuddyActivity({ conversationPages }, passiveReadOptions)
        ])
        if (!active) return
        const ids = new Set(conversations.map((c) => c.id))
        const scopedTurns = [
          ...new Map(
            [...results.turns, ...activeTurns.turns].map((turn) => [
              turn.id,
              turn
            ])
          ).values()
        ].filter((turn) => ids.has(turn.conversation_id))
        setMoreTurns(results.hasMore ?? results.turns.length >= turnPages * 100)
        setTurns(scopedTurns)
        const scopedActivity = updates.items.filter(
          (item): item is ResultActivity =>
            item.result !== null && ids.has(item.conversation_id)
        )
        setActivity(scopedActivity)
        onAttentionChange?.(
          scopedActivity.filter((item) => !item.acknowledged).length
        )
        // Report what this read saw so quiet polls back off (WP-39): turn
        // lifecycle changes and new/acknowledged activity results are what
        // this panel renders from.
        schedule?.settle(
          JSON.stringify([
            scopedTurns.map((turn) => [
              turn.id,
              turn.status,
              turn.updated_at
            ]),
            scopedActivity.map((item) => [
              item.result.id,
              item.acknowledged
            ]),
            results.hasMore ?? results.turns.length >= turnPages * 100
          ])
        )
        if (visible && conversation) {
          const result = await readBuddyConversation(
            attachment,
            conversation.id,
            conversation.workspace_id,
            {
              isCurrent: () => active && mounted.current,
              includeReplySettings: true
            }
          )
          if (active)
            setTranscript({
              conversationId: conversation.id,
              messages: result.messages,
              replySettings: result.replySettings
            })
        }
        if (!active) return
        for (const item of scopedActivity) {
          if (seenResults.current.has(item.result.id)) continue
          seenResults.current.add(item.result.id)
          if (firstLoad.current || !readAloud) continue
          const target = conversations.find(
            (c) => c.id === item.conversation_id
          )
          if (!target) continue
          if (active)
            setQueue((q) => [
              ...q.slice(-19),
              { id: item.result.id, conversationId: target.id }
            ])
        }
        firstLoad.current = false
        if (active) setLoadError(null)
        if (seenResults.current.size > 500)
          seenResults.current = new Set([...seenResults.current].slice(-250))
      } catch (e) {
        const message =
          e instanceof Error ? e.message : "Avatar interaction unavailable"
        schedule?.settle(buddyFailureSignature(message))
        if (active) {
          setLoadError(e === changedTarget ? changedTarget.message : formatServerRequestErrorToast(
            e, label("loadFailed", "Could not load the avatar chat."), t
          ))
          setTranscript({ conversationId: "", messages: [] })
          setTurns([])
          setActivity([])
          onAttentionChange?.(0)
          cancelSpeech()
          setQueue([])
        }
      } finally {
        pending = false
      }
    }
    // WP-39: this poll used to be a fixed 4 s interval that ran whenever a
    // buddy was attached, even with the panel closed or the page hidden. The
    // shared Buddy schedule keeps the fast cadence only while the panel is
    // open (and the page visible), skips hidden pages, and backs off to once
    // a minute while the panel stays closed.
    schedule = startBuddyPoll(() => void poll(), {
      isActive: () => visible
    })
    return () => {
      active = false
      schedule?.stop()
    }
  }, [
    attachment,
    attachmentVersion,
    conversation,
    label,
    t,
    onAttentionChange,
    cancelSpeech,
    visible,
    revision,
    readAloud,
    conversations,
    conversationPages,
    turnPages
  ])

  React.useEffect(() => {
    if (!readAloud || paused || !queue.length || activeSpeech.current) return
    const current = queue[0]
    const generation = speechGeneration.current
    activeSpeech.current = current.id
    void (async () => {
      const state = await getBuddyAttachment()
      if (state.version !== attachmentVersion || !state.attachment)
        throw new Error("Attachment changed before speech playback.")
      const target = conversations.find((c) => c.id === current.conversationId)
      if (!target) throw new Error("Conversation unavailable for speech.")
      const result = await readBuddyConversation(
        attachment,
        target.id,
        target.workspace_id,
        {
          isCurrent: () =>
            mounted.current && generation === speechGeneration.current
        }
      )
      const message = result.messages.find((item) => item.id === current.id)
      if (
        !mounted.current ||
        generation !== speechGeneration.current ||
        !message
      )
        return
      await speech.current.speak({
        // The authorized read may finish after the locale or title changes.
        utterance: `${latestConversationLabel.current(result.conversation.id, result.conversation.title)}. ${presentBuddyMessage(message)}`,
        saveClip: false
      })
    })()
      .catch((e) => {
        if (generation === speechGeneration.current) setError(describeReadAloudError(e, t))
      })
      .finally(() => {
        activeSpeech.current = null
        if (generation === speechGeneration.current)
          setQueue((q) => q.filter((item) => item.id !== current.id))
        if (mounted.current) setSpeechTick((value) => value + 1)
      })
  }, [
    queue,
    paused,
    readAloud,
    speechTick,
    attachment,
    attachmentVersion,
    conversations,
    conversationLabel,
    t
  ])
  const pause = () => {
    cancelSpeech()
    setPaused((value) => !value)
  }
  const send = async () => {
    if (
      !conversation ||
      !draft.trim() ||
      pendingSend.current ||
      !modelReady ||
      loadError ||
      !visible
    )
      return
    const target = conversation.id
    const text = draft.trim()
    let request = requestKeys.current.get(target)
    if (!request || request.text !== text) {
      request = { text, key: crypto.randomUUID() }
      requestKeys.current.set(target, request)
    }
    pendingSend.current = true
    setSending(true)
    setError(null)
    captureTarget.current = null
    dictation.stopServerDictation()
    try {
      const turn = await acceptBuddyTurn({
        conversation_id: target,
        text,
        client_request_id: request.key,
        expected_attachment_version: attachmentVersion,
        ...(model.trim() ? { model: model.trim() } : {}),
        ...(provider.trim() ? { provider: provider.trim() } : {})
      })
      if (!mounted.current) return
      setTurns((previous) => [
        turn,
        ...previous.filter((t) => t.id !== turn.id)
      ])
      setDrafts((previous) =>
        previous[target]?.trim() === text
          ? { ...previous, [target]: "" }
          : previous
      )
      requestKeys.current.delete(target)
      setRevision((value) => value + 1)
    } catch (e) {
      if (!mounted.current) return
      setError(formatServerRequestErrorToast(
        e, label("sendFailed", "Could not confirm your reply. Your draft is still here."),
        t, "reviewChatSave", { connectionRecovery: "reviewChatSave" }
      ))
    } finally {
      pendingSend.current = false
      if (mounted.current) setSending(false)
    }
  }
  const mainChatThinking = useStoreMessageOption((state) =>
    Boolean(state.streaming || state.isProcessing)
  )
  const isListening = Boolean(dictation.isServerDictating)
  const pending = turns.filter(
    (turn) => turn.status === "queued" || turn.status === "running"
  )
  React.useEffect(() => {
    // Only main chat thinking may defer a cue. A Buddy turn owns the artwork.
    onBuddyBusyChange?.(sending || pending.length > 0)
    onVisualStateChange?.(
      error || loadError
        ? "error"
        : isSpeaking
          ? "speaking"
          : isListening
            ? "listening"
            : pending.length || mainChatThinking
              ? "thinking"
              : "idle"
    )
  }, [
    error,
    loadError,
    isSpeaking,
    isListening,
    pending.length,
    mainChatThinking,
    sending,
    onBuddyBusyChange,
    onVisualStateChange
  ])
  return (
    <section
      className="space-y-3 text-sm text-text"
      aria-label={label("interaction", "Avatar chat")}
    >
      {error ? (
        <p role="alert" className="text-danger">
          {error}
        </p>
      ) : null}
      {loadError ? (
        <p role="alert" className="text-danger">
          {loadError}
        </p>
      ) : null}
      {pending.length ? (
        <div role="status" className="space-y-2">
          {pending.map((turn) => (
            <div
              key={turn.id}
              className="flex items-center justify-between gap-2"
            >
              <span>
                {conversationLabel(
                  turn.conversation_id,
                  turn.conversation_title
                )}
                :{" "}
                {turn.status === "queued"
                  ? label("queued", "Queued")
                  : label("working", "Working")}
              </span>
              <Button
                size="small"
                onClick={() =>
                  void stopBuddyTurn(turn.id)
                    .then(() => setRevision((r) => r + 1))
                    .catch((e) => setError(formatServerRequestErrorToast(
                      e, label("stopFailed", "Could not confirm that the reply stopped."), t
                    )))
                }
              >
                {label("stop", "Stop")}
              </Button>
            </div>
          ))}
        </div>
      ) : null}
      {activity.some((item) => !item.acknowledged) ? (
        <div
          className="space-y-2"
          aria-label={label("newResults", "New chat results")}
        >
          {activity
            .filter((item) => !item.acknowledged)
            .map((item) => (
              <div
                key={item.result.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border p-2"
              >
                <button
                  type="button"
                  className="min-w-0 flex-1 text-left font-medium text-primaryStrong underline"
                  onClick={() => onSelectConversation?.(item.conversation_id)}
                >
                  {conversationLabel(item.conversation_id, item.title)} —{" "}
                  {label("newResult", "New response")}
                </button>
                <Button
                  size="small"
                  onClick={() =>
                    void acknowledgeBuddyResult({
                      conversation_id: item.conversation_id,
                      result_message_id: item.result.id
                    })
                      .then(() => setRevision((r) => r + 1))
                      .catch((e) => setError(formatServerRequestErrorToast(
                        e, label("markReadFailed", "Could not mark the reply as read."), t
                      )))
                  }
                >
                  {label("markRead", "Mark read")}
                </Button>
              </div>
            ))}
        </div>
      ) : null}
      {turns
        .filter((turn) => turn.status === "failed")
        .slice(0, 3)
        .map((turn) => (
          <p key={turn.id} role="status" className="text-danger">
            {conversationLabel(turn.conversation_id, turn.conversation_title)}:{" "}
            {label(
              "turnFailed",
              "The reply did not complete. Some changes may have been saved. Check the chat before trying again."
            )}
          </p>
        ))}
      {moreTurns ? (
        <Button size="small" onClick={() => setTurnPages((pages) => pages + 1)}>
          {label("olderTurns", "Load older reply status")}
        </Button>
      ) : null}
      {conversation ? (
        <>
          {transcript.conversationId === selectedId && (
            <ChatTranscriptLog
              key={selectedId}
              className="max-h-[35dvh] min-h-24 space-y-3 overflow-y-auto rounded-md border border-border p-3"
              label={`${label("transcript", "Chat history")}: ${conversationLabel(conversation.id, conversation.title)}`}
              messages={messages}
              isStreaming={false}
              preserveScroll
            >
              {messages.map((message, index) => {
                const user = message.role === "user"
                const author = user ? label("you", "You") :
                  conversation.assistant_name || label("assistant", "Assistant")
                const meta = message.metadata_extra
                const replyModel = user ? "" : formatChatMessageAuthorName(
                  resolveReplyModel(meta?.model_id, meta?.generation_info, meta?.model_name, meta?.modelId, meta?.modelName)
                )
                const name = replyModel && replyModel !== author ? `${author}, ${replyModel}` : author
                const speaker = user ? author : t("playground:aria.replyFrom", "Reply from {{speaker}}", { speaker: name })
                return (
                  <ChatTranscriptTurn
                    key={message.id}
                    message={{ speaker, timestamp: Date.parse(message.created_at) }}
                    position={index + 1}
                    total={messages.length}
                    className="min-w-0 [overflow-wrap:anywhere]"
                  >
                    <p aria-hidden="true" className="mb-1 font-semibold">{author}</p>
                    <p className="whitespace-pre-wrap break-words leading-6">
                      {presentBuddyMessage(message)}
                    </p>
                  </ChatTranscriptTurn>
                )
              })}
              {!messages.length && (
                <p className="text-text-muted">
                  {label("emptyTranscript", "No messages loaded yet.")}
                </p>
              )}
            </ChatTranscriptLog>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              void send()
            }}
            className="space-y-2"
          >
            <label className="block font-medium" htmlFor="buddy-reply">
              {label("replyTo", "Reply to")}{" "}
              {conversationLabel(conversation.id, conversation.title)}
            </label>
            <textarea
              id="buddy-reply"
              rows={3}
              maxLength={12000}
              className="block w-full resize-y rounded-lg border border-border bg-surface p-3 text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
              value={draft}
              onChange={(e) => {
                const value = e.target.value
                setDrafts((previous) => ({ ...previous, [selectedId]: value }))
              }}
            />
            <p role="status" className="text-text-muted" aria-live="polite">
              {!replySettings
                ? label("checkingReplyModel", "Checking reply model…")
                : !modelReady
                  ? label(
                      "replyModelRequired",
                      "Choose a provider and model below before sending. Your draft stays here."
                    )
                  : `${label("replyModelUsed", "Replies use")} ${effectiveProvider} / ${effectiveModel}`}
            </p>
            <div className="flex flex-wrap items-center justify-between gap-2">
              {attachment.scope_type === "conversation" ? (
                <Button
                  icon={<Mic size={16} />}
                  onClick={() => {
                    if (dictation.isServerDictating) {
                      dictation.stopServerDictation()
                      return
                    }
                    speechGeneration.current++
                    speech.current.cancel()
                    setPaused(true)
                    captureTarget.current = selectedId
                    void dictation.startServerDictation()
                  }}
                >
                  {dictation.isServerDictating
                    ? label("stopDictation", "Finish dictation")
                    : label("dictate", "Dictate a reply")}
                </Button>
              ) : null}
              <Button
                htmlType="submit"
                type="primary"
                icon={<Send size={16} />}
                loading={sending}
                disabled={!draft.trim() || Boolean(loadError) || !modelReady}
              >
                {label("send", "Send")}
              </Button>
            </div>
            <details
              key={selectedId + String(needsSettings)}
              open={needsSettings || undefined}
            >
              <summary className="cursor-pointer text-text-muted">
                {label("replySettings", "Reply model settings")}
              </summary>
              <div className="mt-2 grid gap-2 sm:grid-cols-2">
                <label>
                  {replySettings && !replySettings.model
                    ? label("modelRequired", "Model (required)")
                    : label("modelOverride", "Model override (optional)")}
                  <input
                    className="w-full rounded-lg border border-border bg-surface p-2"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    placeholder={
                      replySettings?.model ||
                      label(
                        "modelExample",
                        "Model ID from your configured provider"
                      )
                    }
                  />
                </label>
                <label>
                  {replySettings && !replySettings.provider
                    ? label("providerRequired", "Provider (required)")
                    : label("providerOverride", "Provider override (optional)")}
                  <input
                    className="w-full rounded-lg border border-border bg-surface p-2"
                    value={provider}
                    onChange={(e) => setProvider(e.target.value)}
                    placeholder={
                      replySettings?.provider ||
                      label(
                        "providerExample",
                        "Provider ID, e.g. custom-openai-api"
                      )
                    }
                  />
                </label>
              </div>
            </details>
          </form>
        </>
      ) : (
        <p>
          {label(
            "selectToReply",
            "Choose a chat above to read it or reply."
          )}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={readAloud}
            onChange={(e) => {
              setReadAloud(e.target.checked)
              if (!e.target.checked) {
                speechGeneration.current++
                speech.current.cancel()
                setQueue([])
              }
            }}
          />
          <Volume2 size={16} aria-hidden="true" />
          {label("readResponses", "Read new responses aloud")}
        </label>
        {readAloud ? (
          <>
            <Button size="small" onClick={pause}>
              {paused
                ? label("resumeSpeech", "Resume speech")
                : label("pauseSpeech", "Pause speech")}
            </Button>
            <Button
              size="small"
              icon={<Square size={14} />}
              disabled={!queue.length}
              onClick={() => {
                speechGeneration.current++
                speech.current.cancel()
                setQueue((q) => q.slice(1))
              }}
            >
              {label("skipSpeech", "Skip")}
            </Button>
            <span role="status">
              {queue.length} {label("speechQueued", "queued")}
            </span>
          </>
        ) : null}
      </div>
    </section>
  )
}
