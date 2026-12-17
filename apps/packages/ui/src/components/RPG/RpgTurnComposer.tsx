import { rpg, type RpgEvent, type RpgSession } from "@/services/tldw/rpg"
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
  type RoleplayResumeCompletionReceipt,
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
  messageIds?: string[]
  action?: string
  reply: string
  saved: boolean
  evidence?: GmEvidence
  roll?: Record<string, unknown>
}
type Props = {
  defaultGm?: boolean
  history?: ServerChatMessage[]
  readOnly?: boolean
  sessionId: number
  chatId: string
  onRefresh: () => void
}
type GmContext = { session: RpgSession; evidence: GmEvidence }
type Pending = RoleplayResumeRecovery & { owner: string; gm?: GmContext }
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
  defaultGm = false
}: Props) {
  const [draft, setDraft] = useState("")
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [gmMode, setGmMode] = useState(defaultGm)
  const [step, setStep] = useState<Step>()
  const [notice, setNotice] = useState("")
  const transport = useRef<AbortController | null>(null)
  const pending = useRef<Pending | null>(null)
  const transcript = useRef<HTMLDivElement>(null)
  const visible = useMemo(() => {
    // Keep live receipts (including unsaved replies) through background refreshes.
    const liveIds = new Set(turns.flatMap((turn) => turn.messageIds ?? []))
    const saved: Turn[] = []
    for (const message of history ?? []) {
      if (liveIds.has(message.id)) continue
      const row = savedMessage(message)
      if (row) saved.push({ ...row, messageIds: [message.id], saved: true })
    }
    return [...saved, ...turns]
  }, [history, turns])

  useEffect(() => {
    const element = transcript.current
    if (element) element.scrollTop = element.scrollHeight
  }, [visible.length])

  useEffect(() => () => transport.current?.abort(), [])

  function resetAction() {
    pending.current = null
    setStep(undefined)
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
    scope: ServicePromptSnapshot
  ): Promise<Pending> {
    const { scopeKey: owner, scopeSignal: signal, requestScope } = scope
    const continuation = current?.kind === "narrate" ? current : undefined
    const session = await readSession(
      signal,
      continuation ? continuation.session.last_event_sequence + 1 : undefined
    )
    const evidence = gmMode
      ? (continuation?.evidence ??
        gmEvidence(
          await rpg.lookup(sessionId, draft.trim().slice(0, 500), signal)
        ))
      : undefined
    signal.throwIfAborted()
    // The second input must immediately follow the saved check request.
    const expected =
      continuation?.fence ??
      requireRoleplayResumeDetail(
        chatId,
        await tldwClient.getChat(chatId, {
          signal,
          requestScope,
          scope: { type: "global" },
          requireRoleplayResume: true
        })
      )
    signal.throwIfAborted()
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

        const capabilities = await getServerCapabilities(options)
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
          pending.current = await prepareTurn(current, scope)
          signal.throwIfAborted()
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
        const raw = await tldwClient.completeCharacterChatTurn(
          chatId,
          request,
          options
        )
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
      onRefresh()
    } catch (cause) {
      if (controller.signal.aborted) return
      const status = Number((cause as { status?: number })?.status)
      if (cause instanceof SessionChanged || (current && status === 409)) {
        if (current) resetAction()
        setError("The session or linked chat changed. Refresh before sending.")
        onRefresh()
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
      if (!controller.signal.aborted) setBusy(false)
    }
  }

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
          {turn.reply && <p>{turn.reply}</p>}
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
              onChange={(event) => setDraft(event.target.value)}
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
          {busy ? "Sending…" : submitLabel(step, !!pending.current)}
        </button>
      </div>
    </form>
  )
}
