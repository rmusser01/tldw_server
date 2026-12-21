import { useGeneration, GenerationBlocked } from "./generation"
import { RpgVoice } from "./RpgVoice"
import { ContactNames } from "./NpcCodex"
import { rpg, type RpgEvent, type RpgSession } from "@/services/tldw/rpg"
import { ActionChoices } from "./ActionChoices"
import { newUuid } from "@/utils/uuid"
import { useEffect, useMemo, useRef, useState } from "react"
import { Send } from "lucide-react"
import {
  loadServicePromptSnapshot,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import { getServerCapabilities } from "@/services/tldw/server-capabilities"
import {
  tldwClient,
  type ServerChatMessage
} from "@/services/tldw/TldwApiClient"
import {
  buildRoleplayResumeCompletion,
  parseRoleplayResumeCompletionReceipt,
  parseRoleplayResumeIntent,
  requireRoleplayResumeDetail,
  readRoleplayResumeMetadata,
  sameRoleplayFence,
  type RoleplayResumeCompletionReceipt,
  type RoleplayResumeCompletionRequest,
  type RoleplayResumeFence,
  type RoleplayResumeRecovery
} from "@/services/tldw/roleplay-resume"
import { Roll } from "./Roll"
import {
  checkSummary,
  gmEvidence,
  gmInput,
  parseGmReply,
  savedMessage,
  type GmCheck,
  type GmEvidence
} from "./gm-turn"

type Turn = {
  choices?: string[]
  messageIds?: string[]
  action?: string
  reply: string
  saved: boolean
  evidence?: GmEvidence
  roll?: Record<string, unknown>
}
type Props = {
  opening?: string[]
  suppressChoices?: boolean
  defaultGm?: boolean
  history?: ServerChatMessage[]
  readOnly?: boolean
  sessionId: number
  chatId: string
  onRefresh: (scope?: "reply") => void
}
type GmContext = { session: RpgSession; evidence: GmEvidence }
type Pending = RoleplayResumeRecovery & {
  owner: string
  gm?: GmContext
  watchOnly?: boolean
}
type Write = { key: string; attempted?: boolean }
type Step = GmContext & { owner: string } & (
    | (Write & { kind: "check"; check: GmCheck; fence: RoleplayResumeFence })
    | {
        kind: "narrate"
        result: Record<string, unknown>
        fence: RoleplayResumeFence
      }
    | (Write & { kind: "proposal"; events: RpgEvent[]; messageId: string })
  )

class SessionChanged extends Error {}
class ReplyUnconfirmed extends Error {}

/** Check the linked chat without dispatching a second generation. */
async function readChatFence(
  chatId: string,
  scope: ServicePromptSnapshot,
  onModel?: (model: string) => void
) {
  const { scopeSignal: signal, requestScope } = scope
  const chat = await tldwClient.getChat(chatId, {
    signal,
    requestScope,
    scope: { type: "global" },
    requireRoleplayResume: true
  })
  signal.throwIfAborted()
  const fence = requireRoleplayResumeDetail(chatId, chat)
  onModel?.(
    readRoleplayResumeMetadata(chat).resume_completion?.model ??
      "Linked character chat"
  )
  return fence
}

async function waitForSavedReply(
  chatId: string,
  request: RoleplayResumeCompletionRequest,
  scope: ServicePromptSnapshot
) {
  const { scopeSignal: signal } = scope
  const { expected, assistant_message_id } = request.tldw_roleplay_resume_v1
  const saved = {
    ...expected,
    history_version: expected.history_version + 1,
    tail: { message_id: assistant_message_id, message_version: 1 }
  }
  const deadline = Date.now() + 120_000
  while (Date.now() < deadline) {
    signal.throwIfAborted()
    const actual = await readChatFence(chatId, scope)
    if (sameRoleplayFence(actual, saved)) return
    if (!sameRoleplayFence(actual, expected)) throw new SessionChanged()
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        signal.removeEventListener("abort", stop)
        resolve()
      }, 2000)
      function stop() {
        clearTimeout(timer)
        reject(signal.reason)
      }
      if (signal.aborted) return stop()
      signal.addEventListener("abort", stop, { once: true })
    })
  }
  throw new ReplyUnconfirmed()
}

function submitLabel(step: Step | undefined, retry: boolean) {
  if (step?.kind === "proposal")
    return step.attempted ? "Retry proposal" : "Queue for review"
  if (step?.kind === "check")
    return step.attempted ? "Retry check" : "Roll check"
  return retry || step ? "Retry turn" : "Send action"
}

/** The parent remounts this component on account, session or conversation changes. */
export function RpgTurnComposer({
  sessionId,
  chatId,
  onRefresh,
  history,
  readOnly,
  opening,
  suppressChoices,
  defaultGm = false
}: Props) {
  const { reserve } = useGeneration()
  const linkedModel = useRef("Linked character chat")
  const selectedFrom = useRef<string | null>()
  const [draft, setDraft] = useState("")
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const [watching, setWatching] = useState(false)
  const [error, setError] = useState("")
  const [gmMode, setGmMode] = useState(defaultGm)
  const [step, setStep] = useState<Step>()
  const [notice, setNotice] = useState("")
  const transport = useRef<AbortController | null>(null)
  const pending = useRef<Pending | null>(null)
  const transcript = useRef<HTMLDivElement>(null)
  const visible = useMemo(() => {
    // Keep live receipts (including unsaved replies) through background refreshes.
    // Anchor each local receipt at its first matching server message. Older
    // local rolls and unconfirmed turns keep their position with that receipt.
    const liveIds = new Map<string, number>()
    turns.forEach((turn, index) => {
      turn.messageIds?.forEach((id) => liveIds.set(id, index))
    })
    const saved: Turn[] = []
    let next = 0
    for (const message of history ?? []) {
      const index = liveIds.get(message.id)
      if (index !== undefined) {
        while (next <= index) saved.push(turns[next++])
        continue
      }
      const row = savedMessage(message)
      if (row) saved.push({ ...row, messageIds: [message.id], saved: true })
    }
    return [...saved, ...turns.slice(next)]
  }, [history, turns])

  useEffect(() => {
    const element = transcript.current
    if (element) element.scrollTop = element.scrollHeight
  }, [visible.length])

  useEffect(() => () => transport.current?.abort(), [])

  function resetAction() {
    pending.current = null
    setStep(undefined)
    selectedFrom.current = undefined
    setDraft("")
    setError("")
  }

  async function readSession(signal: AbortSignal, sequence?: number) {
    const session = await rpg.session(sessionId, signal)
    signal.throwIfAborted()
    if (
      session.status !== "active" ||
      session.linked_chat_id !== chatId ||
      (sequence !== undefined && sequence !== session.last_event_sequence)
    )
      throw new SessionChanged()
    return session
  }

  async function prepareTurn(
    current: Step | undefined,
    scope: ServicePromptSnapshot,
    freshSession?: RpgSession
  ): Promise<Pending> {
    const { scopeKey: owner, scopeSignal: signal } = scope
    const continuation = current?.kind === "narrate" ? current : undefined
    const session =
      freshSession ??
      (await readSession(
        signal,
        continuation ? continuation.session.last_event_sequence + 1 : undefined
      ))
    // Only send draft text after validating the link. A continuation must
    // reuse the saved check's evidence and exact history fence.
    const [evidence, expected] = await Promise.all([
      gmMode && !continuation
        ? rpg
            .lookup(sessionId, draft.trim().slice(0, 500), signal)
            .then(gmEvidence)
        : continuation?.evidence,
      continuation?.fence ??
        readChatFence(chatId, scope, (model) => {
          linkedModel.current = model
        })
    ])
    signal.throwIfAborted()
    if (
      !continuation &&
      selectedFrom.current !== undefined &&
      selectedFrom.current !== expected.tail.message_id
    )
      throw new SessionChanged()
    return {
      owner,
      gm: evidence ? { session, evidence } : undefined,
      intent: parseRoleplayResumeIntent({
        version: 1,
        conversation_id: chatId,
        input: {
          message_id: newUuid(),
          content: evidence
            ? gmInput(
                draft,
                session.custom_rules ? "custom" : session.adapter_key,
                evidence,
                continuation?.result
              )
            : draft,
          expected
        },
        assistant_message_id: newUuid()
      })
    }
  }

  function acceptReply(
    turn: Pending,
    current: Step | undefined,
    result: RoleplayResumeCompletionReceipt
  ) {
    const { owner } = turn
    pending.current = null
    const { gm } = turn
    const reply =
      gm &&
      parseGmReply(
        result.assistant_content,
        gm.session.custom_rules ? "custom" : gm.session.adapter_key,
        !!current
      )
    if (gm && !reply) {
      setError(
        "Invalid GM reply. No changes proposed. Check the linked chat or try again."
      )
      if (current?.kind === "narrate" && result.tldw_roleplay_resume_v1.fence)
        setStep({
          ...current,
          fence: result.tldw_roleplay_resume_v1.fence
        })
      return
    }
    setTurns((previous) => [
      ...previous,
      {
        action: current ? undefined : draft,
        messageIds: result.assistant_message_id
          ? [result.user_message_id, result.assistant_message_id]
          : [result.user_message_id],
        choices: reply && "events" in reply ? reply.choices : undefined,
        reply: reply?.narration ?? result.assistant_content,
        evidence: current ? undefined : gm?.evidence,
        saved: result.saved
      }
    ])
    const fence = result.tldw_roleplay_resume_v1.fence
    if (
      gm &&
      reply &&
      result.saved &&
      result.assistant_message_id &&
      fence &&
      "check" in reply
    ) {
      setStep({
        ...gm,
        owner,
        kind: "check",
        key: newUuid(),
        check: reply.check,
        fence
      })
    } else if (
      gm &&
      reply &&
      result.saved &&
      result.assistant_message_id &&
      "events" in reply &&
      reply.events.length
    ) {
      setStep({
        ...gm,
        owner,
        kind: "proposal",
        key: newUuid(),
        events: reply.events,
        messageId: result.assistant_message_id
      })
    } else {
      resetAction()
    }
  }

  async function send() {
    if (!draft.trim() || transport.current) return
    const controller = new AbortController()
    transport.current = controller
    setBusy(true)
    setError("")
    setNotice("")
    let current = step
    try {
      const scope = await loadServicePromptSnapshot([], {
        signal: controller.signal
      })
      try {
        const options = {
          requestScope: scope.requestScope,
          signal: scope.scopeSignal
        }
        const { signal } = options
        const owner = scope.scopeKey
        signal.throwIfAborted()
        if (
          (current && current.owner !== owner) ||
          (pending.current && pending.current.owner !== owner)
        )
          throw new SessionChanged()

        if (current?.kind === "proposal") {
          await readSession(signal, current.session.last_event_sequence)
          setStep({ ...current, attempted: true })
          await rpg.propose(
            current.key,
            current.session,
            chatId,
            current.messageId,
            current.events
          )
          signal.throwIfAborted()
          resetAction()
          setNotice("Queued for review in Pending changes.")
          onRefresh()
          return
        }

        // A fresh GM turn can check the link while negotiating capabilities.
        // Retries and rolls have their own sequence checks below.
        const [capabilities, freshSession] = await Promise.all([
          getServerCapabilities(options),
          gmMode && !current && !pending.current
            ? readSession(signal)
            : undefined
        ])
        signal.throwIfAborted()
        if (!capabilities.hasRoleplayResumeV1)
          throw new Error("resume_unavailable")

        if (current?.kind === "check") {
          // A lost response may already have advanced the session. Replay only
          // the original request, including its key and original event sequence.
          await readSession(
            signal,
            current.attempted ? undefined : current.session.last_event_sequence
          )
          setStep({ ...current, attempted: true })
          const { result } = await rpg.roll(
            current.key,
            current.session,
            current.check
          )
          signal.throwIfAborted()
          current = {
            kind: "narrate",
            owner,
            result,
            session: current.session,
            evidence: current.evidence,
            fence: current.fence
          }
          setStep(current)
          setTurns((previous) => [
            ...previous,
            { reply: "", saved: true, roll: result }
          ])
          onRefresh()
        }

        if (!pending.current) {
          const turn = await prepareTurn(current, scope, freshSession)
          signal.throwIfAborted()
          // A retry uses the same message IDs and the existing reservation.
          if (reserve) {
            await reserve("narration", linkedModel.current, signal)
            if (turn.gm)
              await readSession(signal, turn.gm.session.last_event_sequence)
          }
          signal.throwIfAborted()
          pending.current = turn
        } else if (!pending.current.append || pending.current.gm) {
          await readSession(
            signal,
            pending.current.gm?.session.last_event_sequence
          )
        }
        const turn = pending.current
        turn.append ??= await tldwClient.appendRoleplayResumeInput(
          chatId,
          turn.intent.input,
          options
        )
        signal.throwIfAborted()
        const request = buildRoleplayResumeCompletion(turn.intent, turn.append)
        request.tldw_roleplay_resume_v1.rpg_session_id = sessionId
        const complete = () =>
          tldwClient.completeCharacterChatTurn(chatId, request, options)
        const recover = async () => {
          setWatching(true)
          await waitForSavedReply(chatId, request, scope)
          await readSession(signal, turn.gm?.session.last_event_sequence)
          // Only the exact assistant tail permits replay. The original input
          // fence is now stale, so the server must return its receipt or refuse.
          return complete()
        }
        const raw = turn.watchOnly
          ? await recover()
          : await complete().catch((cause: unknown) => {
              signal.throwIfAborted()
              if (
                !turn.gm ||
                (cause as { code?: string })?.code !== "REQUEST_TIMEOUT"
              )
                throw cause
              turn.watchOnly = true
              return recover()
            })
        signal.throwIfAborted()
        const result = parseRoleplayResumeCompletionReceipt(
          chatId,
          request,
          raw
        )
        acceptReply(turn, current, result)
      } finally {
        scope.release()
      }
      onRefresh("reply")
    } catch (cause) {
      if (controller.signal.aborted) return
      const status = Number((cause as { status?: number })?.status)
      if (cause instanceof GenerationBlocked) {
        setError(cause.message)
      } else if (
        cause instanceof SessionChanged ||
        (current && status === 409)
      ) {
        if (current || pending.current?.watchOnly) resetAction()
        setError("The session or linked chat changed. Refresh before sending.")
        onRefresh()
      } else if (pending.current?.watchOnly) {
        setError(
          cause instanceof ReplyUnconfirmed
            ? "No saved reply yet. Check again or inspect the linked chat before starting over."
            : "Could not confirm the saved reply. Check the linked chat or check again."
        )
      } else if (
        pending.current?.gm &&
        pending.current.append &&
        [502, 503].includes(status)
      ) {
        setError("The GM request failed. Retry with the same saved action.")
      } else if (current?.kind === "proposal" || current?.kind === "check") {
        if ([400, 403, 404, 422].includes(status)) {
          resetAction()
          setError(
            status === 403
              ? "You don’t have permission for this action."
              : "The server rejected the GM suggestion. Try another action."
          )
          return
        }
        setError(
          "Save unconfirmed. Retry the same request or check the session before dismissing."
        )
      } else {
        setError(
          pending.current
            ? "Turn unconfirmed. Retry with the same message IDs or check the linked chat before starting over."
            : current
              ? "Check recorded. Retry narration without rolling again."
              : "Could not open the linked roleplay. Check the connection and saved character setup."
        )
      }
    } finally {
      transport.current = null
      if (!controller.signal.aborted) {
        setBusy(false)
        setWatching(false)
      }
    }
  }

  const last = visible.at(-1)
  const tail = history?.at(-1)
  const messageId = last?.messageIds?.at(-1)
  const newerHistory =
    tail && tail.id !== messageId && history?.some((m) => m.id === messageId)
  const suggestions = last
    ? last.saved && !newerHistory
      ? last.choices
      : undefined
    : history?.length === 0
      ? opening
      : undefined
  const conversation = (
    <div
      ref={transcript}
      aria-live="polite"
      className="max-h-96 space-y-3 overflow-y-auto"
    >
      {visible.map((turn, index) => (
        <div
          key={turn.messageIds?.[0] ?? index}
          className="space-y-2 whitespace-pre-wrap break-words text-sm"
        >
          {turn.action && (
            <p className="ml-auto w-fit max-w-[90%] rounded-lg bg-primary/10 px-3 py-2">
              {turn.action}
            </p>
          )}
          {turn.roll && <Roll result={turn.roll} />}
          {turn.reply && (
            <p>
              <ContactNames text={turn.reply} />
            </p>
          )}
          {turn.evidence &&
            (turn.evidence.length ? (
              <details className="text-xs text-text-muted">
                <summary className="cursor-pointer">
                  Rules shared with the GM ({turn.evidence.length})
                </summary>
                {turn.evidence.map((rule) => (
                  <div key={rule.snippet_id} className="mt-2">
                    <strong>
                      {rule.source_title} · {rule.snippet_id}
                    </strong>
                    <p>{rule.text}</p>
                  </div>
                ))}
              </details>
            ) : (
              <p className="text-xs text-text-muted">
                No matching rules found.
              </p>
            ))}
          {!turn.saved && (
            <p role="alert">
              This reply was not saved. Copy it before leaving.
            </p>
          )}
        </div>
      ))}
      {notice && <p className="text-sm">{notice}</p>}
    </div>
  )
  if (readOnly) return conversation
  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault()
        void send()
      }}
    >
      {conversation}
      {gmMode &&
        !suppressChoices &&
        !step &&
        !busy &&
        !error &&
        !pending.current && (
          <ActionChoices
            choices={suggestions}
            pick={(value) => {
              selectedFrom.current = messageId ?? null
              setDraft(value)
            }}
          />
        )}
      {step?.kind === "check" && (
        <div className="space-y-1 rounded-lg bg-surface2 p-3 text-sm">
          <strong>{checkSummary(step.check)}</strong>
          <p>Rolling records the check and sends the result to the GM.</p>
        </div>
      )}
      {step?.kind === "proposal" && (
        <div className="space-y-1 break-words rounded-lg bg-surface2 p-3 text-sm">
          <strong>Suggested changes</strong>
          {step.events.map(({ event_type, event_payload }, index) => (
            <p key={index}>
              {event_type} · {Object.values(event_payload).join(" · ")}
            </p>
          ))}
          <p>Queue these for a separate Apply or Reject decision.</p>
        </div>
      )}
      {!step && (
        <>
          <label className="flex items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={gmMode}
              disabled={busy || !!pending.current}
              onChange={(event) => setGmMode(event.target.checked)}
            />
            AI GM
          </label>
          <label className="block text-sm font-medium">
            Player action
            <textarea
              rows={3}
              required
              className="mt-1 block w-full rounded-lg border border-border bg-transparent p-3"
              placeholder="What do you do next?"
              value={draft}
              readOnly={busy || !!pending.current}
              onChange={(event) => {
                if (!event.target.value) selectedFrom.current = undefined
                setDraft(event.target.value)
              }}
            />
          </label>
          <p className="text-xs text-muted-foreground">
            Sends your action and committed game state to the linked character’s
            model.
            {gmMode &&
              " GM instructions, matching rule excerpts and confirmed checks are saved in chat. You choose which changes to review."}
          </p>
        </>
      )}
      {!busy && !pending.current && (!step || last?.reply) && (
        <RpgVoice
          key={`${sessionId}-${chatId}`}
          reply={last?.reply}
          insert={
            step
              ? undefined
              : (text) =>
                  setDraft((current) => (current ? `${current} ${text}` : text))
          }
        />
      )}
      {watching && (
        <p role="status" className="text-sm">
          Action saved. Checking for the GM’s saved reply…
        </p>
      )}
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <div className="flex flex-wrap justify-end gap-3">
        {(step || (error && pending.current)) && (
          <button
            type="button"
            className="text-sm underline"
            disabled={busy}
            onClick={resetAction}
          >
            {step ? "Dismiss" : "Start over"}
          </button>
        )}
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
        >
          <Send size={15} aria-hidden="true" />
          {busy
            ? watching
              ? "Checking…"
              : "Sending…"
            : pending.current?.watchOnly
              ? "Check for reply"
              : submitLabel(step, !!pending.current)}
        </button>
      </div>
    </form>
  )
}
