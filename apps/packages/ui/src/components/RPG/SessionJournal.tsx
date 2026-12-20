import React, { useState } from "react"
import { Link } from "react-router-dom"
import { BookOpenCheck, Link2, MessageSquare, NotebookPen } from "lucide-react"
import { Button } from "@/components/Common/Button"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { rpg, type RpgEvent, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { RpgTurnComposer } from "@/components/RPG/RpgTurnComposer"
import {
  ReadStatus,
  field,
  heading,
  panel,
  useRpgList,
  useRpgRead,
  useRpgRefresh,
  useRpgWrite
} from "./workspace-data"
import { EventContent } from "./SessionTools"

import { ActionChoices } from "./ActionChoices"
type Props = {
  session: RpgSession
  readOnly: boolean
  opening?: string[]
  suppressChoices?: boolean
}
const historyLimit = 50

export function SessionJournal(props: Props & { hosting: boolean }) {
  const { session, readOnly } = props
  return (
    <div id="rpg-log" tabIndex={-1} className="min-w-0 space-y-4">
      {session.pending_proposal_count > 0 && <PendingChanges {...props} />}
      <section className={panel}>
        <h3 className={heading}>
          <NotebookPen size={17} aria-hidden />
          {props.hosting ? "Private DM journal" : "Session journal"}
        </h3>
        {props.hosting && (
          <p className="text-sm text-text-muted">
            Notes and scene changes stay in the owner workspace. Use table chat
            to share narration.
          </p>
        )}
        {!readOnly && <NoteForm opening={props.opening} session={session} />}
        {session.last_event_sequence > 0 ? (
          <JournalEntries key={session.last_event_sequence} session={session} />
        ) : (
          <p className="text-text-muted">
            No entries yet. Notes, rolls and approved changes appear here.
          </p>
        )}
      </section>
    </div>
  )
}

export function CharacterChat({
  session,
  readOnly,
  opening,
  suppressChoices
}: Props) {
  const [choosing, setChoosing] = useState(false)
  const write = useRpgWrite()
  const refresh = useRpgRefresh()
  const id =
    session.linked_chat_id === null ? "" : String(session.linked_chat_id)
  const detail = useRpgRead(
    ["chat", id],
    (signal) => tldwClient.getChat(id, { scope: { type: "global" }, signal }),
    !!id
  )
  const linked = !!id && detail.data?.id === id
  const offset = Math.max(0, (detail.data?.message_count ?? 0) - historyLimit)
  const history = useRpgRead(
    ["chat-messages", id, offset],
    (signal) =>
      tldwClient.listChatMessages(
        id,
        { limit: historyLimit, offset, render_placeholders: false },
        { scope: { type: "global" }, signal, fresh: true }
      ),
    linked
  )
  const link = (linked_chat_id: string | null) =>
    write.save(
      (key) => rpg.updateSession(key, session, { linked_chat_id }),
      () => setChoosing(false)
    )
  return (
    <section id="rpg-play" tabIndex={-1} className={panel}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className={heading}>
          <MessageSquare size={17} aria-hidden />
          Game Master chat
        </h3>
        {id ? (
          <div className="flex flex-wrap items-center gap-3">
            <Link
              className="font-medium text-primary hover:underline"
              to={`/chat?chat=${encodeURIComponent(id)}`}
            >
              Open chat
            </Link>
            {!readOnly && (
              <Button
                variant="ghost"
                disabled={write.busy}
                onClick={() => link(null)}
              >
                Unlink chat
              </Button>
            )}
          </div>
        ) : (
          !choosing &&
          !readOnly && (
            <Button variant="outline" onClick={() => setChoosing(true)}>
              <Link2 size={15} />
              Link chat
            </Button>
          )
        )}
      </div>
      {write.issue}
      {id ? (
        <>
          <ReadStatus query={detail} label="character chat" />
          {detail.data && (
            <p className="text-text-muted">
              {detail.data.character_name ?? detail.data.assistant_name} ·{" "}
              {detail.data.title}
            </p>
          )}
          {linked && <ReadStatus query={history} label="chat history" />}
          <RpgTurnComposer
            key={`${session.id}-${id}`}
            defaultGm
            opening={opening}
            suppressChoices={suppressChoices || !!history.error}
            readOnly={readOnly}
            history={linked ? history.data : undefined}
            sessionId={session.id}
            chatId={id}
            onRefresh={refresh}
          />
        </>
      ) : choosing && !readOnly ? (
        <ChatPicker
          link={link}
          busy={write.busy}
          cancel={() => setChoosing(false)}
        />
      ) : (
        <p className="text-text-muted">
          {readOnly
            ? "No linked chat."
            : "Link a saved character chat to play with the AI GM, or play manually with the journal and dice. This view leaves any existing party access unchanged."}
        </p>
      )}
    </section>
  )
}

function ChatPicker({
  link,
  busy,
  cancel
}: {
  link: (id: string) => void
  busy: boolean
  cancel: () => void
}) {
  const chats = useRpgList(["character-chats"], rpg.chats)
  const [choice, setChoice] = useState("")
  // List items omit resume metadata. Check the selected conversation on demand.
  const selected = useRpgRead(
    ["chat", choice],
    (signal) =>
      tldwClient.getChat(choice, { scope: { type: "global" }, signal }),
    !!choice
  )
  const canLink =
    selected.data?.id === choice &&
    selected.data.resume_eligible === true &&
    !selected.isError
  return (
    <form
      className="space-y-3"
      onSubmit={(e) => {
        e.preventDefault()
        if (choice && canLink) link(choice)
      }}
    >
      <ReadStatus query={chats} label="saved chats" />
      {chats.items.length > 0 && (
        <label className="block font-medium">
          Character chat
          <select
            className={field}
            value={choice}
            onChange={(e) => setChoice(e.target.value)}
            required
          >
            <option value="">Choose a resumable conversation</option>
            {chats.items.map((chat) => (
              <option key={chat.id} value={chat.id}>
                {chat.character_name || chat.assistant_name || "Character"} ·{" "}
                {chat.title}
              </option>
            ))}
          </select>
        </label>
      )}
      {chats.more}
      {choice && <ReadStatus query={selected} label="chat details" />}
      {choice && selected.isSuccess && !canLink && (
        <p role="status">
          This chat can’t be resumed. Choose a different saved roleplay.
        </p>
      )}
      {chats.isSuccess && !chats.items.length && (
        <p role="status">No saved character chats yet.</p>
      )}
      <p className="text-text-muted">
        Only saved character chats with resume support can be linked.{" "}
        <Link className="text-primary hover:underline" to="/characters">
          Browse characters
        </Link>
      </p>
      <div className="flex flex-wrap justify-end gap-2">
        <Button variant="ghost" onClick={cancel}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" disabled={!canLink || busy}>
          Link to session
        </Button>
      </div>
    </form>
  )
}

function PendingChanges({ session, readOnly }: Props) {
  const pending = useRpgList(["proposals", session.id], (offset, signal) =>
    rpg.proposals(session.id, offset, signal)
  )
  const write = useRpgWrite()
  return (
    <section className={panel}>
      <h3 className={heading}>
        <BookOpenCheck size={17} aria-hidden />
        Pending changes ({session.pending_proposal_count})
      </h3>
      <ReadStatus query={pending} label="pending changes" />
      {write.issue}
      {pending.items.map((p) => {
        const stale = p.base_event_sequence !== session.last_event_sequence
        return (
          <article key={p.id} className="space-y-3 border-t border-border pt-3">
            <p className="text-xs text-text-muted">
              {p.source_type} · Proposal #{p.id}
            </p>
            {p.rationale && <p>{p.rationale}</p>}
            {p.proposed_events.map((event, index) => (
              <EventContent key={index} event={event} review />
            ))}
            {stale && (
              <p className="text-warn">
                The session changed after this proposal. Request a new proposal
                to apply these changes.
              </p>
            )}
            {!readOnly && (
              <div className="flex justify-end gap-2">
                <Button
                  variant="outline"
                  disabled={write.busy}
                  onClick={() =>
                    write.save((key) =>
                      rpg.review(key, session, p.id, "reject")
                    )
                  }
                >
                  Reject
                </Button>
                <Button
                  variant="primary"
                  disabled={stale || write.busy}
                  onClick={() =>
                    write.save((key) => rpg.review(key, session, p.id, "apply"))
                  }
                >
                  Apply
                </Button>
              </div>
            )}
          </article>
        )
      })}
      {pending.more}
    </section>
  )
}

function NoteForm({
  session,
  opening
}: {
  session: RpgSession
  opening?: string[]
}) {
  const [text, setText] = useState("")
  const [scene, setScene] = useState(false)
  const write = useRpgWrite()
  return (
    <form
      className="space-y-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (!text.trim()) return
        const event: RpgEvent = scene
          ? {
              event_type: "scene.updated",
              event_payload: {
                scene_id: newUuid(),
                title: text.trim(),
                summary: text.trim()
              }
            }
          : {
              event_type: "note.added",
              event_payload: { note_id: newUuid(), text: text.trim() }
            }
        write.save(
          (key) => rpg.record(key, session, event),
          () => {
            setText("")
            setScene(false)
          }
        )
      }}
    >
      {!write.busy && !scene && (
        <ActionChoices choices={opening} pick={setText} />
      )}
      <label className="block font-medium">
        {scene ? "Scene title" : "Session note"}
        <textarea
          className={field}
          placeholder={
            scene ? "Where is the party now?" : "What happened at the table?"
          }
          maxLength={scene ? 200 : 4000}
          rows={2}
          value={text}
          required
          readOnly={write.busy}
          onChange={(e) => setText(e.target.value)}
        />
      </label>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="flex items-center gap-2 text-text-muted">
          <input
            type="checkbox"
            checked={scene}
            disabled={write.busy}
            onChange={(e) => setScene(e.target.checked)}
          />
          Set the current scene
        </label>
        <Button
          variant="primary"
          type="submit"
          disabled={write.busy || !text.trim() || (scene && text.length > 200)}
        >
          {scene ? "Save scene" : "Save note"}
        </Button>
      </div>
      {write.issue}
    </form>
  )
}

function JournalEntries({ session }: { session: RpgSession }) {
  const [end, setEnd] = useState(session.last_event_sequence)
  const after = Math.max(0, end - 20)
  const entries = useRpgRead(["events", session.id, end], (signal) =>
    rpg.events(session.id, after, end - after, signal)
  )
  return (
    <>
      <ReadStatus query={entries} label="journal entries" />
      <ol className="divide-y divide-border">
        {entries.data?.items
          .slice()
          .reverse()
          .map((entry) => (
            <li key={entry.sequence_number} className="space-y-1 py-3">
              <p className="text-xs text-text-muted">
                #{entry.sequence_number} · {entry.source_type}
              </p>
              <EventContent event={entry} />
            </li>
          ))}
      </ol>
      <div className="flex justify-between gap-2">
        {after > 0 && (
          <Button onClick={() => setEnd(after)}>Older entries</Button>
        )}
        {end < session.last_event_sequence && (
          <Button className="ml-auto" onClick={() => setEnd(end + 20)}>
            Newer entries
          </Button>
        )}
      </div>
    </>
  )
}
