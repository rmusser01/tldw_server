import { rpg } from "@/services/tldw/rpg";
import { newUuid } from "@/utils/uuid";
import { useEffect, useRef, useState } from "react";
import { Send } from "lucide-react";
import { loadServicePromptSnapshot } from "@/services/service-prompts";
import { getServerCapabilities } from "@/services/tldw/server-capabilities";
import { tldwClient } from "@/services/tldw/TldwApiClient";
import {
  buildRoleplayResumeCompletion,
  parseRoleplayResumeCompletionReceipt,
  parseRoleplayResumeIntent,
  requireRoleplayResumeDetail,
  type RoleplayResumeRecovery,
} from "@/services/tldw/roleplay-resume";

type Turn = { action: string; reply: string; saved: boolean };
type Props = { sessionId: number; chatId: string; onRefresh: () => void };

/** The parent remounts this component on account, session or conversation changes. */
export function RpgTurnComposer({ sessionId, chatId, onRefresh }: Props) {
  const [draft, setDraft] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const transport = useRef<AbortController | null>(null);
  const pending = useRef<(RoleplayResumeRecovery & { owner: string }) | null>(
    null,
  );

  useEffect(() => () => transport.current?.abort(), []);

  async function send() {
    if (!draft.trim() || transport.current) return;
    const controller = new AbortController();
    transport.current = controller;
    setBusy(true);
    setError("");
    try {
      const scope = await loadServicePromptSnapshot([], {
        signal: controller.signal,
      });
      try {
        const options = {
          requestScope: scope.requestScope,
          signal: scope.scopeSignal,
        };
        const capabilities = await getServerCapabilities(options);
        options.signal.throwIfAborted();
        if (!capabilities.hasRoleplayResumeV1)
          throw new Error("resume_unavailable");
        if (!pending.current?.append) {
          const session = await rpg.session(sessionId, options.signal);
          options.signal.throwIfAborted();
          if (
            session.status !== "active" ||
            session.linked_chat_id !== chatId
          ) {
            setError(
              "The session or linked chat changed. Refresh before sending.",
            );
            onRefresh();
            return;
          }
        }
        if (!pending.current) {
          const detail = await tldwClient.getChat(chatId, {
            ...options,
            scope: { type: "global" },
            requireRoleplayResume: true,
          });
          options.signal.throwIfAborted();
          pending.current = {
            owner: scope.scopeKey,
            intent: parseRoleplayResumeIntent({
              version: 1,
              conversation_id: chatId,
              input: {
                message_id: newUuid(),
                content: draft,
                expected: requireRoleplayResumeDetail(chatId, detail),
              },
              assistant_message_id: newUuid(),
            }),
          };
        }
        const turn = pending.current;
        if (turn.owner !== scope.scopeKey) throw new Error("account_changed");
        turn.append ??= await tldwClient.appendRoleplayResumeInput(
          chatId,
          turn.intent.input,
          options,
        );
        options.signal.throwIfAborted();
        const request = buildRoleplayResumeCompletion(turn.intent, turn.append);
        request.tldw_roleplay_resume_v1.rpg_session_id = sessionId;
        const raw = await tldwClient.completeCharacterChatTurn(
          chatId,
          request,
          options,
        );
        options.signal.throwIfAborted();
        const result = parseRoleplayResumeCompletionReceipt(
          chatId,
          request,
          raw,
        );
        pending.current = null;
        setTurns((previous) => [
          ...previous,
          {
            action: turn.intent.input.content,
            reply: result.assistant_content,
            saved: result.saved,
          },
        ]);
        setDraft("");
      } finally {
        scope.release();
      }
      onRefresh();
    } catch {
      if (!controller.signal.aborted) {
        setError(
          pending.current
            ? "Turn unconfirmed. Retry with the same message IDs or check the linked chat before starting over."
            : "Could not open the linked roleplay. Check the connection and saved character setup.",
        );
      }
    } finally {
      transport.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        void send();
      }}
    >
      <div aria-live="polite" className="space-y-3">
        {turns.map((turn, index) => (
          <div
            key={index}
            className="space-y-2 whitespace-pre-wrap break-words text-sm"
          >
            <p className="ml-auto w-fit max-w-[90%] rounded-lg bg-primary/10 px-3 py-2">
              {turn.action}
            </p>
            <p>{turn.reply}</p>
            {!turn.saved && (
              <p role="alert">
                This reply was not saved. Copy it before leaving.
              </p>
            )}
          </div>
        ))}
      </div>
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
      </p>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <div className="flex flex-wrap justify-end gap-3">
        {error && pending.current && (
          <button
            type="button"
            className="text-sm underline"
            onClick={() => {
              pending.current = null;
              setDraft("");
              setError("");
            }}
          >
            Start over
          </button>
        )}
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
        >
          <Send size={15} aria-hidden="true" />
          {busy ? "Sending…" : pending.current ? "Retry turn" : "Send action"}
        </button>
      </div>
    </form>
  );
}
