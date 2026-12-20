import React, { useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Button } from "@/components/Common/Button"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import {
  rpg,
  type RpgSession,
  type PartyRoster,
  type PartyView
} from "@/services/tldw/rpg"
import { KnownAtlas } from "./WorldAtlas"
import { SharedExcerpts } from "./AdventureLibrary"
import { TableConversation, PublicMessage } from "./TableConversation"
import { PlayColumns, SceneHeader } from "./PlayLayout"
import { record } from "./Roll"
import {
  field,
  panel,
  ReadStatus,
  useRpgRead,
  useRpgRefresh,
  useRpgWrite
} from "./workspace-data"

function validId(value: string) {
  return /^[1-9]\d*$/.test(value) && Number.isSafeInteger(Number(value))
}

function accessLost(error: unknown) {
  return record(error) && [401, 403, 404].includes(Number(error.status))
}

function Disclosure({
  title,
  children
}: {
  title: string
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(false)
  return (
    <details
      className={panel + " text-sm"}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary className="cursor-pointer font-semibold text-text">
        {title}
      </summary>
      {open && children}
    </details>
  )
}

type ManagerProps = { session: RpgSession; actors: unknown; readOnly: boolean }

export function PartyManager({ session, actors, readOnly }: ManagerProps) {
  if (readOnly) return null
  return (
    <Disclosure title="Manage party">
      <PartySettings key={session.id} session={session} actors={actors} />
    </Disclosure>
  )
}

function PartySettings({
  session,
  actors
}: Pick<ManagerProps, "session" | "actors">) {
  const query = useRpgRead(["party", session.id], (signal) =>
    rpg.party(session.id, signal)
  )
  const names = new Map<string, string>()
  for (const [id, actor] of Object.entries(record(actors) ? actors : {})) {
    if (record(actor))
      names.set(id, typeof actor.name === "string" ? actor.name : id)
  }
  return (
    <>
      <ReadStatus query={query} label="party members" />
      {query.data && !accessLost(query.error) && (
        <AccessEditor roster={query.data} names={names} />
      )}
    </>
  )
}

function AccessEditor({
  roster,
  names
}: {
  roster: PartyRoster
  names: Map<string, string>
}) {
  const write = useRpgWrite()
  const [user, setUser] = useState("")
  const [player, setPlayer] = useState(false)
  const [selected, setSelected] = useState<string[]>([])
  const actorIds = player ? selected.filter((id) => names.has(id)) : []
  const valid =
    validId(user) &&
    Number(user) !== roster.owner_id &&
    (!player || (actorIds.length > 0 && actorIds.length <= 20))
  function save() {
    if (!valid) return
    write.save(
      (key) =>
        rpg.grant(
          key,
          roster,
          Number(user),
          player ? "player" : "spectator",
          actorIds
        ),
      () => {
        setUser("")
        setSelected([])
        setPlayer(false)
      }
    )
  }
  return (
    <>
      <p>
        Join code{" "}
        <code className="select-all">
          {roster.owner_id}/{roster.session_id}
        </code>
      </p>
      <p className="text-text-muted">
        Give this code to invited users. Only people listed here can join.
      </p>
      <fieldset className="min-w-0 space-y-2" disabled={write.busy}>
        {roster.members.map((member) => (
          <div
            key={member.user_id}
            className="flex flex-wrap items-center justify-between gap-2"
          >
            <span>
              User {member.user_id} · {member.role}
              {member.actor_ids.length > 0 &&
                " · " +
                  member.actor_ids.map((id) => names.get(id) ?? id).join(", ")}
            </span>
            <Button
              variant="ghost"
              size="sm"
              ariaLabel={"Revoke access for user " + member.user_id}
              onClick={() =>
                write.save((key) =>
                  rpg.grant(key, roster, member.user_id, "revoke", [])
                )
              }
            >
              Revoke
            </Button>
          </div>
        ))}
        <div className="grid grid-cols-2 gap-2">
          <label>
            User ID
            <input
              className={field}
              inputMode="numeric"
              value={user}
              onChange={(e) => setUser(e.target.value)}
            />
          </label>
          <label>
            Role
            <select
              className={field}
              value={player ? "player" : "spectator"}
              onChange={(e) => setPlayer(e.target.value === "player")}
            >
              <option value="spectator">Spectator</option>
              <option value="player">Player</option>
            </select>
          </label>
        </div>
        {player && (
          <fieldset className="min-w-0 space-y-1">
            <legend>
              {names.size
                ? "Assign 1–20 characters"
                : "Add a character before inviting a player."}
            </legend>
            {[...names].map(([id, name]) => (
              <label key={id} className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={actorIds.includes(id)}
                  disabled={actorIds.length >= 20 && !actorIds.includes(id)}
                  onChange={(e) =>
                    setSelected(
                      e.target.checked
                        ? [...actorIds, id]
                        : actorIds.filter((other) => other !== id)
                    )
                  }
                />
                {name} ({id})
              </label>
            ))}
          </fieldset>
        )}
        <Button size="sm" disabled={!valid} onClick={save}>
          Save access
        </Button>
      </fieldset>
      {write.issue}
    </>
  )
}

type SharedProps = {
  renderBoard?: (
    view: PartyView,
    refresh: () => void,
    action?: ReturnType<typeof rpg.action>
  ) => React.ReactNode
}

export function SharedCampaign({ renderBoard }: SharedProps) {
  const [code, setCode] = useState("")
  const [joined, setJoined] = useState(false)
  const parts = code.trim().split("/")
  const valid = parts.length === 2 && parts.every(validId)
  return (
    <>
      <div
        className={
          joined
            ? "flex flex-wrap items-center justify-between gap-2"
            : panel + " mx-auto max-w-lg sm:mt-10 sm:p-7"
        }
      >
        {!joined && (
          <>
            <h2 className="text-xl font-semibold">Join a shared table</h2>
            <p className="text-text-muted">
              Sign in with the account your GM invited. Enter the two numbers
              from Manage party, including the slash.
            </p>
          </>
        )}
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            if (valid) {
              setJoined(!joined)
            }
          }}
        >
          <label className="min-w-0">
            Join code
            <input
              className={field}
              placeholder="Owner ID/session ID"
              value={code}
              disabled={joined}
              onChange={(e) => setCode(e.target.value)}
            />
          </label>
          <Button type="submit" disabled={!valid}>
            {joined ? "Leave" : "Join"}
          </Button>
        </form>
      </div>
      {joined && (
        <SharedView
          owner={Number(parts[0])}
          session={Number(parts[1])}
          renderBoard={renderBoard}
        />
      )}
    </>
  )
}

function SharedView({
  owner,
  session,
  renderBoard
}: SharedProps & { owner: number; session: number }) {
  const refresh = useRpgRefresh()
  const [denied, setDenied] = useState(false)
  const [action, setAction] = useState<ReturnType<typeof rpg.action>>()
  const client = useQueryClient()
  const queryKey = [
    "rpg",
    getAuthConnectionRevision(),
    "shared",
    owner,
    session
  ]
  const query = useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      try {
        return await rpg.shared(owner, session, signal)
      } catch (error) {
        // Replace any cached projection so a later network error cannot reveal it.
        if (accessLost(error)) return null
        throw error
      }
    },
    enabled: !denied,
    retry: false,
    gcTime: 0,
    refetchInterval: (q) => (q.state.data === null ? false : 5000)
  })
  const view = query.data
  const status = <ReadStatus query={query} label="shared session" />
  if (denied || view === null)
    return (
      <p role="alert">
        This session is unavailable. Leave and check your access with the GM
        before rejoining.
      </p>
    )
  if (!view) return status
  const nameOf = (id: string) =>
    id === "GM" ? "GM" : (view.actors[id]?.name ?? id)
  const assigned = view.actor_ids.filter((id) => Object.hasOwn(view.actors, id))
  return (
    <PlayColumns
      navigation={
        <section className={panel}>
          <h3 className="font-semibold">Your seat</h3>
          <p className="font-medium">
            {view.role === "player" ? "Player" : "Spectator"}
            {view.round !== null && " · Round " + view.round}
            {view.current && " · " + nameOf(view.current) + " to act"}
          </p>
          <p className="text-text-muted">
            {view.role === "spectator"
              ? "You can follow the conversation and the visible map."
              : assigned.length
                ? "Post actions as an assigned character. Everyone at this table can read them."
                : "Ask the GM to assign a character."}
          </p>
          <Button variant="outline" size="sm" onClick={() => void refresh()}>
            Refresh table
          </Button>
        </section>
      }
      tools={
        <aside aria-label="Visible characters" className={panel}>
          <h3 className="font-semibold">At the table</h3>
          <ul className="space-y-3">
            <li className="text-text-muted">Game Master</li>
            {Object.entries(view.actors).map(([id, actor]) => (
              <li
                key={id}
                className="flex flex-wrap items-center justify-between gap-1"
              >
                {actor.name}
                {view.role === "player" && assigned.includes(id) && (
                  <span className="text-xs text-primary">Your character</span>
                )}
              </li>
            ))}
          </ul>
        </aside>
      }
    >
      {status}
      <SceneHeader
        title={view.board?.name || "Shared table"}
        caption={view.role === "player" ? "Player" : "Spectator"}
      />
      {!query.isError && !!view.adventure?.length && (
        <SharedExcerpts sections={view.adventure} />
      )}
      {!query.isError && view.atlas && <KnownAtlas atlas={view.atlas} />}
      <TableConversation messages={view.messages} nameOf={nameOf}>
        {view.role === "player" && assigned.length > 0 && (
          <PublicMessage
            key={JSON.stringify(assigned)}
            actors={assigned.map((id) => ({ id, name: nameOf(id) }))}
            prepare={(text, actor) => async (key) => {
              try {
                const pending = rpg.action(key, view, actor, text)
                setAction(pending)
                await pending
              } catch (error) {
                setAction(undefined)
                // A read-only account may still be a valid participant.
                if (record(error) && Number(error.status) === 403) {
                  void query.refetch()
                } else if (accessLost(error)) setDenied(true)
                throw error
              }
            }}
          />
        )}
      </TableConversation>
      {renderBoard?.(
        view,
        // A denied move may mean revocation. Discard the old projection and
        // cancel any earlier poll before checking whether we can still read.
        () => void client.resetQueries({ queryKey, exact: true }),
        action
      )}
    </PlayColumns>
  )
}
