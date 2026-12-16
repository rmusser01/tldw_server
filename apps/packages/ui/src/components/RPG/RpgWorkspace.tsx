import { TabletopScene } from "./TabletopScene"
import { SharedCampaign } from "./SharedCampaign"
import { CustomRules } from "./CustomRules"
import React, { useState, useSyncExternalStore } from "react"
import {
  Archive,
  ArchiveRestore,
  BookOpen,
  Compass,
  GitBranch,
  Plus,
  RefreshCw
} from "lucide-react"
import { Button } from "@/components/Common/Button"
import { PageShell } from "@/components/Common/PageShell"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { rpg, type RpgCampaign, type RpgSession } from "@/services/tldw/rpg"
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
import { SessionJournal } from "./SessionJournal"
import { SessionTools } from "./SessionTools"

const subscribe = (notify: () => void) =>
  watchChatAccountChanges((changed) => {
    if (changed) notify()
  })

export function RpgWorkspace() {
  const revision = useSyncExternalStore(
    subscribe,
    getAuthConnectionRevision,
    () => 0
  )
  return <Campaigns key={revision} />
}

// REST pages are sorted by recent activity. Keep the initially displayed row
// selected so a background refetch cannot move the player to another journal.
function useSelection<T extends { id: number; status: string }>(items: T[]) {
  const [id, setSelected] = useState<number>()
  const active =
    items.find((item) => item.id === id) ??
    items.find((item) => item.status === "active") ??
    items[0]
  if (id === undefined && active) setSelected(active.id)
  return { active, setSelected }
}

function Campaigns() {
  const campaigns = useRpgList(["campaigns"], rpg.campaigns)
  const { active, setSelected } = useSelection(campaigns.items)
  const [creating, setCreating] = useState(false)
  const refresh = useRpgRefresh()
  const write = useRpgWrite()
  const showCreate = creating || (!active && campaigns.isSuccess)
  return (
    <PageShell
      className="space-y-5 py-5 text-sm text-text [overflow-wrap:anywhere]"
      maxWidthClassName="max-w-7xl"
    >
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="flex items-center gap-2 text-xl font-semibold">
          <Compass aria-hidden className="text-primary" /> RPG
        </h1>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="ghost"
            ariaLabel="Refresh workspace"
            iconOnly
            onClick={() => void refresh()}
          >
            <RefreshCw size={17} />
          </Button>
          {!showCreate && active && (
            <Button variant="outline" onClick={() => setCreating(true)}>
              <Plus size={16} />
              New campaign
            </Button>
          )}
        </div>
      </header>
      <SharedCampaign
        renderBoard={(view, refresh, action) => (
          <TabletopScene view={view} refresh={refresh} action={action} />
        )}
      />
      <ReadStatus query={campaigns} label="campaigns" />
      {showCreate ? (
        <CampaignForm
          cancel={active ? () => setCreating(false) : undefined}
          created={(id) => {
            setCreating(false)
            setSelected(id)
          }}
        />
      ) : (
        active && (
          <>
            <div className="flex flex-wrap items-end gap-2">
              <label className="min-w-0 grow font-medium">
                Campaign
                <select
                  className={field}
                  value={active.id}
                  onChange={(e) => setSelected(Number(e.target.value))}
                >
                  {campaigns.items.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.title}
                      {c.status === "archived" ? " (archived)" : ""}
                    </option>
                  ))}
                </select>
              </label>
              {campaigns.more}
              <Button
                variant="ghost"
                disabled={write.busy}
                onClick={() =>
                  write.save(
                    (key) => rpg.toggleCampaign(key, active),
                    () => setSelected(active.id)
                  )
                }
              >
                {active.status === "active" ? (
                  <>
                    <Archive size={15} />
                    Archive campaign
                  </>
                ) : (
                  <>
                    <ArchiveRestore size={15} />
                    Restore campaign
                  </>
                )}
              </Button>
            </div>
            {active.description && (
              <p className="text-text-muted">{active.description}</p>
            )}
            {write.issue}
            <Sessions key={active.id} campaign={active} />
          </>
        )
      )}
    </PageShell>
  )
}

function CampaignForm({
  created,
  cancel
}: {
  created: (id: number) => void
  cancel?: () => void
}) {
  const adapters = useRpgRead(["adapters"], rpg.adapters)
  const [title, setTitle] = useState("")
  const write = useRpgWrite()
  return (
    <form
      className={panel + " mx-auto max-w-lg sm:mt-12 sm:p-7"}
      onSubmit={(e) => {
        e.preventDefault()
        const adapter = String(
          new FormData(e.currentTarget).get("adapter") ?? ""
        )
        if (title.trim() && adapter)
          write.save(
            (key) => rpg.createCampaign(key, title.trim(), adapter),
            (c) => created(c.id)
          )
      }}
    >
      <div className="grid h-14 w-14 place-items-center rounded-full bg-primary/10 text-primary">
        <BookOpen size={26} aria-hidden />
      </div>
      <h2 className="text-xl font-semibold">Start a campaign</h2>
      <p className="text-text-muted">
        Choose a rules system for your party. Each session can pick up where the
        last one ended.
      </p>
      <label className="block font-medium">
        Campaign title
        <input
          className={field}
          placeholder="The Sunken Isles"
          maxLength={200}
          required
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />
      </label>
      <ReadStatus query={adapters} label="rules systems" />
      {adapters.data && (
        <label className="block font-medium">
          Rules system
          <select name="adapter" required className={field}>
            {adapters.data.adapters.map((a) => (
              <option key={a.adapter_key} value={a.adapter_key}>
                {a.display_name}
              </option>
            ))}
          </select>
        </label>
      )}
      {write.issue}
      <div className="flex flex-wrap justify-end gap-2 pt-2">
        {cancel && (
          <Button variant="ghost" onClick={cancel}>
            Cancel
          </Button>
        )}
        <Button
          type="submit"
          variant="primary"
          disabled={
            !title.trim() || !adapters.data?.adapters.length || write.busy
          }
        >
          Create campaign
        </Button>
      </div>
    </form>
  )
}

function Sessions({ campaign }: { campaign: RpgCampaign }) {
  const sessions = useRpgList(["sessions", campaign.id], (offset, signal) =>
    rpg.sessions(campaign.id, offset, signal)
  )
  const { active, setSelected } = useSelection(sessions.items)
  const [creating, setCreating] = useState<"fresh" | RpgSession>()
  const detail = useRpgRead(
    ["session", active?.id],
    (signal) => rpg.session(active!.id, signal),
    !!active,
    false,
    campaign.status === "active" && active?.status === "active" ? 5000 : false
  )
  const session = detail.data
  const archived = campaign.status === "archived"
  const write = useRpgWrite()
  const showForm = !archived && (creating || (!active && sessions.isSuccess))
  return (
    <>
      <CustomRules campaign={campaign} readOnly={archived} />
      <ReadStatus query={sessions} label="sessions" />
      {archived && (
        <p role="status" className="text-text-muted">
          This campaign is archived. Restore it to play or create sessions.
        </p>
      )}
      {active && (
        <div className="flex flex-wrap items-end gap-2">
          <label className="min-w-0 grow font-medium">
            Session
            <select
              className={field}
              value={active.id}
              onChange={(e) => {
                setCreating(undefined)
                setSelected(Number(e.target.value))
              }}
            >
              {sessions.items.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                  {s.status === "archived" ? " (archived)" : ""}
                </option>
              ))}
            </select>
          </label>
          {sessions.more}
          {!archived && !creating && (
            <Button variant="outline" onClick={() => setCreating("fresh")}>
              <Plus size={15} />
              New session
            </Button>
          )}
        </div>
      )}
      {showForm && (
        <SessionForm
          campaign={campaign}
          source={creating === "fresh" ? undefined : creating}
          latest={session}
          onUseLatest={setCreating}
          cancel={active ? () => setCreating(undefined) : undefined}
          created={(id) => {
            setSelected(id)
            setCreating(undefined)
          }}
        />
      )}
      {active && <ReadStatus query={detail} label="session" />}
      {session && !showForm && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <div className="min-w-0">
              <h2 className="text-2xl font-semibold tracking-tight">
                {session.title}
              </h2>
              <p className="mt-1 text-xs text-text-muted">
                {session.custom_rules?.name ?? session.adapter_key} · Snapshot{" "}
                {session.current_snapshot_version} ·{" "}
                {session.last_event_sequence} events
              </p>
            </div>
            {!archived && (
              <div className="flex flex-wrap gap-2">
                <Button
                  variant="ghost"
                  disabled={write.busy}
                  onClick={() =>
                    write.save(
                      (key) =>
                        rpg.updateSession(key, session, {
                          status:
                            session.status === "active" ? "archived" : "active"
                        }),
                      () => setSelected(session.id)
                    )
                  }
                >
                  {session.status === "active" ? (
                    <>
                      <Archive size={15} />
                      Archive session
                    </>
                  ) : (
                    <>
                      <ArchiveRestore size={15} />
                      Restore session
                    </>
                  )}
                </Button>
                <Button variant="outline" onClick={() => setCreating(session)}>
                  <GitBranch size={15} />
                  Continue in new session
                </Button>
              </div>
            )}
          </div>
          {write.issue}
          <SessionBoard
            key={session.id}
            session={session}
            readOnly={archived || session.status !== "active"}
          />
          <div
            key={"play-" + session.id}
            className="grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,22rem)]"
          >
            <SessionJournal
              session={session}
              readOnly={archived || session.status !== "active"}
            />
            <SessionTools
              session={session}
              readOnly={archived || session.status !== "active"}
            />
          </div>
        </>
      )}
    </>
  )
}

function SessionBoard({
  session,
  readOnly
}: {
  session: RpgSession
  readOnly: boolean
}) {
  const snapshot = useRpgRead(
    ["snapshot", session.id, session.current_snapshot_version],
    (signal) =>
      rpg.snapshot(session.id, session.current_snapshot_version, signal),
    true,
    true
  )
  const state = snapshot.data?.snapshot
  if (!state) return null
  return (
    <fieldset className="min-w-0" disabled={snapshot.isPlaceholderData}>
      <TabletopScene
        session={session}
        actors={state.actors}
        board={state.board}
        encounter={state.encounter}
        readOnly={readOnly}
      />
    </fieldset>
  )
}

function SessionForm({
  campaign,
  source,
  latest,
  onUseLatest,
  cancel,
  created
}: {
  campaign: RpgCampaign
  source?: RpgSession
  latest?: RpgSession
  onUseLatest: (session: RpgSession) => void
  cancel?: () => void
  created: (id: number) => void
}) {
  const [title, setTitle] = useState("")
  const write = useRpgWrite()
  const newer =
    source &&
    latest?.id === source.id &&
    latest.current_snapshot_version !== source.current_snapshot_version
  return (
    <form
      className={panel + " mx-auto max-w-lg sm:p-6"}
      onSubmit={(e) => {
        e.preventDefault()
        if (title.trim() && !newer)
          write.save(
            (key) => rpg.createSession(key, campaign, title.trim(), source),
            (s) => created(s.id)
          )
      }}
    >
      <h2 className={heading}>
        {source ? "Continue the story" : "Start a session"}
      </h2>
      <p className="text-text-muted">
        {source
          ? `Bring the party and world from “${source.title}” at snapshot ${source.current_snapshot_version}. Notes, rolls, pending changes and linked chat stay behind.`
          : "Start fresh with an empty journal and game state."}
      </p>
      <label className="block font-medium">
        Session title
        <input
          className={field}
          maxLength={200}
          placeholder="Arrival at the harbor"
          required
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />
      </label>
      {newer ? (
        <div role="alert" className="space-y-1">
          <p>
            The previous session changed. Continue from snapshot{" "}
            {latest.current_snapshot_version} instead?
          </p>
          <Button
            onClick={() => {
              write.clearError()
              onUseLatest(latest)
            }}
          >
            Use latest snapshot
          </Button>
        </div>
      ) : (
        write.issue
      )}
      <div className="flex flex-wrap justify-end gap-2">
        {cancel && (
          <Button variant="ghost" onClick={cancel}>
            Cancel
          </Button>
        )}
        <Button
          type="submit"
          variant="primary"
          disabled={!title.trim() || write.busy || !!newer}
        >
          Create session
        </Button>
      </div>
    </form>
  )
}
