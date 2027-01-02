import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import { removeReasoning } from "@/libs/reasoning"
import { bgRequest } from "@/services/background-proxy"
import { finalizeHistorySelection, prepareHistoryContext } from "@/services/chat-history-selection"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { getStructuredApiErrorCode } from "@/services/tldw/api-error"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"

export type RewriteModel = { model: string; provider?: string }
export type RewriteTarget = ReturnType<typeof captureRewrite>

type History = Pick<
  HistorySelectionController,
  "status" | "settingsQualified" | "owner" | "capture" | "view"
>

/** Some models omit the opening tag when their template already added it. Restore it before stripping. */
function dialogue(text: string): string {
  const tag = text.match(/<(\/?)(think|reasoning|reason|thought)>/i)
  return removeReasoning(tag?.[1] ? `<${tag[2]}>${text}` : text)
}

/** A rendered row alone is never authority to branch. */
export function rewriteTargets(history: History | null | undefined): Set<string> {
  const eligible = new Set<string>()
  if (
    !history ||
    history.status !== "ready" ||
    !history.settingsQualified ||
    history.owner?.kind !== "native" ||
    history.owner.scope?.type === "workspace" ||
    history.owner.documentTarget ||
    history.capture?.status !== "captured" ||
    history.capture.purpose !== "send" ||
    history.view?.interpretation.kind !== "parent_graph_v1" ||
    history.owner.conversation_id !== history.view.conversation_id ||
    !history.owner.validate_lease()
  )
    return eligible
  const { rows, selected_content } = history.capture
  for (const [index, node] of rows.entries()) {
    const source = selected_content[index]
    const meta = source?.extra_metadata ?? {}
    if (
      node.role === "assistant" &&
      node.settled &&
      !node.comparison &&
      !node.assets?.length &&
      source?.id === node.id &&
      source.revision === node.revision &&
      dialogue(source.message) &&
      !source.images.length &&
      !source.tool_calls?.length &&
      (meta.sender_role === undefined || meta.sender_role === "assistant") &&
      !("tool_call_id" in meta || "function_call" in meta || "content_placeholder_reason" in meta)
    )
      eligible.add(node.id)
  }
  return eligible
}

export function captureRewrite(
  controller: HistorySelectionController,
  id: string,
  model: RewriteModel
) {
  const current = controller.getCurrent()
  const { owner, view, capture } = current
  if (
    owner?.kind !== "native" ||
    !view ||
    capture?.status !== "captured" ||
    !rewriteTargets(current).has(id)
  )
    throw new Error("rewrite_target_changed")
  // Hidden reasoning is never dialogue: keep it out of the request and the saved text.
  const original = dialogue(capture.selected_content.find((row) => row.id === id)!.message)
  const parent = capture.rows.find((row) => row.id === id)!.parent_id
  const fence = controller.fence()
  const stillHere = () => {
    const live = controller.getCurrent()
    return (
      live.owner === owner &&
      live.capture === capture &&
      live.view === view &&
      owner.validate_lease()
    )
  }
  const active = () => fence() && stillHere() && controller.getCurrent().status === "ready"
  const check = (signal: AbortSignal, current = active) => {
    if (signal.aborted || !current()) throw new Error("rewrite_target_changed")
  }
  let sent: { id: string; content: string; selection: unknown } | undefined
  return {
    original,
    parent,
    model,
    active,
    stillHere,
    async preview(direction: string, signal: AbortSignal) {
      check(signal)
      if (!direction.trim() || direction.length > 1000 || !model.model)
        throw new Error("rewrite_direction_required")
      const response = await tldwClient.createChatCompletion(
        {
          model: model.model,
          api_provider: model.provider,
          save_to_db: false,
          stream: false,
          messages: [
            {
              role: "system",
              content:
                "Edit a single fictional character message. Apply the player's direction to the original text in the JSON input. Keep the speaker, language, perspective, facts and literal {{user}} and {{char}} tokens unless directed otherwise. Return only the rewritten message. Do not continue the scene or write the next turn."
            },
            { role: "user", content: JSON.stringify({ original, direction: direction.trim() }) }
          ]
        },
        { signal, requestScope: owner.request_scope }
      )
      const data = await response.json()
      check(signal)
      const choice = data?.choices?.[0]
      const raw = choice?.message?.content
      const text = typeof raw === "string" ? dialogue(raw) : ""
      if (
        !text ||
        text === original ||
        text.length > 32000 ||
        text.includes("\0") ||
        choice.message.tool_calls?.length ||
        (choice.finish_reason && choice.finish_reason !== "stop")
      )
        throw new Error("rewrite_incomplete")
      return { id: crypto.randomUUID(), content: text }
    },
    async accept(candidate: { id: string; content: string }, signal: AbortSignal) {
      if (sent?.id === candidate.id) {
        // The first attempt may have been saved, which marks this view stale. Resend it unchanged.
        check(signal, stillHere)
      } else {
        check(signal)
        try {
          const context = prepareHistoryContext({ alternative_for: id, ...candidate }, active)
          sent = { ...candidate, selection: finalizeHistorySelection(owner, capture, context, view) }
        } catch {
          // Nothing was sent, so there is no save to confirm.
          throw new Error("rewrite_target_changed")
        }
      }
      const scope = requestScopeFields(owner.request_scope)
      const receipt = await bgRequest<{ id: string; parent_message_id: string | null }>({
        path: `/api/v1/chats/${encodeURIComponent(owner.conversation_id)}/messages/${encodeURIComponent(id)}/alternatives`,
        method: "POST",
        ...scope,
        headers: { "Content-Type": "application/json", ...scope.headers },
        body: sent,
        abortSignal: signal
      })
      if (signal.aborted) throw new Error("rewrite_target_changed")
      if (receipt?.id !== candidate.id || receipt.parent_message_id !== parent)
        throw new Error("rewrite_unconfirmed")
      // Saved, but the view is stale or gone by now. The chat has to be reopened.
      if (!active()) return false
      // followResult intentionally advances the selection epoch while loading.
      // Guard its install with the actual owner and original view instead.
      return controller.followResult(view, receipt.id, () => !signal.aborted && stillHere())
    }
  }
}

/** Only an answered refusal is final. Anything else may hide a completed save, so it keeps the retry. */
export function saveRefusal(error: unknown): "sync" | "limit" | "stale" | undefined {
  const status = (error as { status?: unknown } | null)?.status
  if (status === 403) return "limit"
  if (status !== 400 && status !== 404 && status !== 409 && status !== 422) return undefined
  return getStructuredApiErrorCode(error) === "sync_v2_alternatives_unsupported" ? "sync" : "stale"
}
