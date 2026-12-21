import { GenerationProvider, useGeneration } from "./generation"
import { actionChoices } from "./gm-turn"
import { AdventureBriefing } from "./AdventureBriefing"
import { CampaignJournal } from "./CampaignJournal"
import { SoloOracle } from "./SoloOracle"
import { SoloDashboard } from "./SoloDashboard"
import { QuickPlay } from "./QuickPlay"
import { TabletopScene } from "./TabletopScene"
import { PartyManager, SharedCampaign } from "./SharedCampaign"
import { CustomRules } from "./CustomRules"
import React, { useState, useSyncExternalStore } from "react"
import {
  Archive,
  ArchiveRestore,
  BookOpen,
  GitBranch,
  Plus,
  RefreshCw
} from "lucide-react"
import { Button } from "@/components/Common/Button"
import {
  PlayColumns,
  PlayLayout,
  SceneHeader,
  type OwnerMode,
  type PlayMode
} from "./PlayLayout"
import { HostConversation } from "./TableConversation"
import { record } from "./Roll"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import {
  rpg,
  type RpgCampaign,
  type RpgSession,
  type RpgSessionSummary
} from "@/services/tldw/rpg"
import {
  OwnerSession,
  ReadStatus,
  field,
  heading,
  panel,
  useRpgList,
  useRpgRead,
  useRpgRefresh,
  useRpgWrite
} from "./workspace-data"
import { AdventureLibrary } from "./AdventureLibrary"
import { MilestoneCards } from "./MilestoneCards"
import { CampaignExport } from "./CampaignExport"
import { NpcDecisions } from "./NpcDecisions"
import { WorldAtlas } from "./WorldAtlas"
import { TacticalActions } from "./TacticalActions"
import { Inventory } from "./Inventory"
import { WorldCalendar } from "./WorldCalendar"
import { QuestTracker } from "./QuestTracker"
import { ContactBook, NpcCodex } from "./NpcCodex"
import { CharacterChat, SessionJournal } from "./SessionJournal"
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
  return <WorkspaceModes key={revision} />
}

function WorkspaceModes() {
  const [mode, setMode] = useState<PlayMode>("solo")
  return (
    <PlayLayout mode={mode} choose={setMode}>
      {mode === "join" ? (
        <SharedCampaign
          renderBoard={(view, refresh, action) => (
            <TabletopScene view={view} refresh={refresh} action={action} />
          )}
        />
      ) : (
        <Campaigns mode={mode} />
      )}
    </PlayLayout>
  )
}

// REST pages are sorted by recent activity. Keep the initially displayed row
// selected so a background refetch cannot move the player to another journal.
function useSelection<T extends { id: number; status: string }>(items: T[]) {
  const [id, setSelected] = useState<number>()
  // The write receipt arrives before the refetched first page. Keep it selected
  // so the previous owner's table never mounts while the list catches up.
  const [created, setCreated] = useState<T>()
  const confirmed = created && items.some((item) => item.id === created.id)
  if (confirmed) setCreated(undefined)
  const options = created && !confirmed ? [created, ...items] : items
  const active =
    options.find((item) => item.id === id) ??
    options.find((item) => item.status === "active") ??
    options[0]
  if (id === undefined && active) setSelected(active.id)
  return {
    active,
    options,
    setSelected,
    selectCreated: (row: T) => {
      setCreated(row)
      setSelected(row.id)
    }
  }
}

function Campaigns({ mode }: { mode: OwnerMode }) {
  const campaigns = useRpgList(["campaigns"], rpg.campaigns)
  const { active, options, setSelected, selectCreated } = useSelection(
    campaigns.items
  )
  const [creating, setCreating] = useState(false)
  const refresh = useRpgRefresh()
  const write = useRpgWrite()
  const showCreate = creating || (!active && campaigns.isSuccess)

  if (showCreate)
    return (
      <CampaignForm
        mode={mode}
        cancel={active ? () => setCreating(false) : undefined}
        created={(row) => {
          setCreating(false)
          selectCreated(row)
        }}
      />
    )
  if (!active) return <ReadStatus query={campaigns} label="campaigns" />
  const campaignControls = (
    <section className={panel}>
      <ReadStatus query={campaigns} label="campaigns" />
      <div className="flex flex-wrap gap-2">
        <Button
          variant="ghost"
          ariaLabel="Refresh workspace"
          iconOnly
          onClick={() => void refresh()}
        >
          <RefreshCw size={17} />
        </Button>
        <Button variant="outline" onClick={() => setCreating(true)}>
          <Plus size={16} />
          New campaign
        </Button>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <label className="min-w-0 grow font-medium">
          Campaign
          <select
            className={field}
            value={active.id}
            onChange={(e) => setSelected(Number(e.target.value))}
          >
            {options.map((c) => (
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
    </section>
  )
  return (
    <GenerationProvider campaign={active} key={active.id}>
      <Sessions
        campaign={active}
        campaignControls={campaignControls}
        mode={mode}
      />
    </GenerationProvider>
  )
}

function CampaignForm({
  mode,
  created,
  cancel
}: {
  mode: OwnerMode
  created: (row: RpgCampaign) => void
  cancel?: () => void
}) {
  const adapters = useRpgRead(["adapters"], rpg.adapters)
  const [title, setTitle] = useState("")
  const write = useRpgWrite({ refreshOnSuccess: "lists" })
  return (
    <div
      className={
        mode === "solo"
          ? "mx-auto grid max-w-4xl items-start gap-4 sm:mt-8 lg:grid-cols-2"
          : "mx-auto max-w-lg sm:mt-12"
      }
    >
      {mode === "solo" && adapters.data && (
        <QuickPlay adapters={adapters.data.adapters} created={created} />
      )}
      <form
        className={panel + " sm:p-7"}
        onSubmit={(e) => {
          e.preventDefault()
          const adapter = String(
            new FormData(e.currentTarget).get("adapter") ?? ""
          )
          if (title.trim() && adapter)
            write.save(
              (key) => rpg.createCampaign(key, title.trim(), adapter),
              created
            )
        }}
      >
        <div className="grid h-14 w-14 place-items-center rounded-full bg-primary/10 text-primary">
          <BookOpen size={26} aria-hidden />
        </div>
        <h2 className="text-xl font-semibold">Start a campaign</h2>
        <p className="text-text-muted">
          {mode === "host"
            ? "Choose a rules system for your group. Start a session, add characters, then invite accounts through Manage party."
            : "Choose a rules system and start a session. Link a saved roleplay to use the AI GM or begin with your own notes and dice."}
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
    </div>
  )
}

function Sessions({
  campaign,
  mode,
  campaignControls
}: {
  campaign: RpgCampaign
  mode: OwnerMode
  campaignControls: React.ReactNode
}) {
  const sessions = useRpgList(["sessions", campaign.id], (offset, signal) =>
    rpg.sessions(campaign.id, offset, signal)
  )
  const { active, options, setSelected, selectCreated } = useSelection(
    sessions.items
  )
  const [creating, setCreating] = useState<"fresh" | RpgSession>()
  const detail = useRpgRead(
    ["session", active?.id],
    (signal) => rpg.session(active!.id, signal),
    !!active,
    false,
    campaign.status === "active" && active?.status === "active" ? 5000 : false
  )
  const session = detail.data
  const { controls } = useGeneration()
  const archived = campaign.status === "archived"
  const write = useRpgWrite()
  const showForm = !archived && (creating || (!active && sessions.isSuccess))

  const navigation = (
    <>
      {campaignControls}
      <section className={panel}>
        <CustomRules campaign={campaign} readOnly={archived} />
        {controls}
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
                {options.map((s) => (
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

        {session && !showForm && (
          <>
            <p className="text-xs text-text-muted">
              {session.custom_rules?.name ?? session.adapter_key} · Snapshot{" "}
              {session.current_snapshot_version} · {session.last_event_sequence}{" "}
              events
            </p>
            <SessionOrigin key={session.id} id={session.id} />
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
            {write.issue}
          </>
        )}
      </section>
    </>
  )
  if (!session || showForm)
    return (
      <div className="grid items-start gap-4 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <div className="min-w-0 space-y-4">{navigation}</div>
        <div>
          {showForm && (
            <SessionForm
              mode={mode}
              campaign={campaign}
              source={creating === "fresh" ? undefined : creating}
              latest={session}
              onUseLatest={setCreating}
              cancel={active ? () => setCreating(undefined) : undefined}
              created={(row) => {
                selectCreated(row)
                setCreating(undefined)
              }}
            />
          )}
          {active && <ReadStatus query={detail} label="session" />}
        </div>
      </div>
    )
  return (
    <OwnerSession.Provider value={session.id}>
      <OwnerTable
        key={session.id}
        session={session}
        sessionCurrent={detail.isSuccess}
        mode={mode}
        navigation={
          <>
            {navigation}
            <ReadStatus query={detail} label="session" />
          </>
        }
        readOnly={archived || session.status !== "active"}
      />
    </OwnerSession.Provider>
  )
}

function OwnerTable({
  session,
  sessionCurrent,
  mode,
  readOnly,
  navigation
}: {
  session: RpgSession
  sessionCurrent: boolean
  mode: OwnerMode
  readOnly: boolean
  navigation: React.ReactNode
}) {
  const snapshot = useRpgRead(
    ["snapshot", session.id, session.current_snapshot_version],
    (signal) =>
      rpg.snapshot(session.id, session.current_snapshot_version, signal),
    true,
    true
  )
  const state = snapshot.data?.snapshot
  const scene = state?.scene
  const title =
    record(scene) && typeof scene.title === "string" && scene.title.trim()
      ? scene.title
      : session.title
  const hosting = mode === "host"
  const stale = snapshot.isPlaceholderData || snapshot.isError
  const opening =
    !hosting &&
    !stale &&
    !session.pending_proposal_count &&
    record(scene) &&
    scene.scene_id === "opening" &&
    scene.opening_at === session.last_event_sequence
      ? actionChoices.safeParse(scene.opening_choices).data
      : undefined
  return (
    <ContactBook state={hosting ? {} : (state ?? {})}>
      <PlayColumns
        navigation={
          <>
            {navigation}
            {hosting && state && (
              <fieldset className="min-w-0" disabled={stale}>
                <PartyManager
                  session={session}
                  actors={state.actors}
                  readOnly={readOnly}
                />
              </fieldset>
            )}
          </>
        }
        tools={
          <SessionTools
            session={session}
            readOnly={readOnly}
            snapshot={snapshot}
          />
        }
      >
        <SceneHeader
          title={title}
          caption={hosting ? "DM screen" : "Solo adventure"}
        />
        {!hosting && state && (
          <AdventureBriefing session={session} state={state} stale={stale} />
        )}
        {!hosting && state && !stale && (
          <SoloDashboard state={state} readOnly={readOnly} />
        )}
        {hosting ? (
          state && (
            <HostConversation
              session={session}
              state={state}
              readOnly={readOnly}
              stale={stale}
            />
          )
        ) : (
          <CharacterChat
            opening={opening}
            suppressChoices={stale || !!session.pending_proposal_count}
            session={session}
            readOnly={readOnly}
          />
        )}
        {!hosting && state && (
          <SoloOracle
            session={session}
            rolls={state.rolls}
            readOnly={readOnly || stale}
          />
        )}
        {state && (
          <fieldset className={panel} disabled={stale}>
            <TabletopScene
              session={session}
              actors={state.actors}
              board={state.board}
              encounter={state.encounter}
              readOnly={readOnly}
            />
          </fieldset>
        )}
        {!hosting && state && (
          <CampaignJournal
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {state && (
          <AdventureLibrary
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {sessionCurrent &&
          state &&
          !readOnly &&
          !stale &&
          snapshot.data?.snapshot_version ===
            session.current_snapshot_version &&
          snapshot.data.last_event_sequence === session.last_event_sequence && (
            <React.Fragment
              key={`${session.id}-${session.version}-${session.current_snapshot_version}-${session.last_event_sequence}`}
            >
              <MilestoneCards session={session} state={state} />
              <CampaignExport session={session} state={state} />
              <NpcDecisions session={session} state={state} />
            </React.Fragment>
          )}
        {state && (
          <WorldAtlas
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {state && (
          <TacticalActions
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {state && (
          <Inventory
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {!hosting && state && (
          <NpcCodex
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {!hosting && state && (
          <QuestTracker
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        {!hosting && state && (
          <WorldCalendar
            session={session}
            state={state}
            readOnly={readOnly || stale}
          />
        )}
        <SessionJournal
          opening={session.linked_chat_id ? undefined : opening}
          session={session}
          readOnly={readOnly}
          hosting={hosting}
        />
      </PlayColumns>
    </ContactBook>
  )
}
function SessionOrigin({ id }: { id: number }) {
  const [open, toggle] = useState(false)
  const source = useRpgRead(
    ["snapshot", id, 0],
    (signal) => rpg.snapshot(id, 0, signal),
    open
  )
  const origin = source.data?.diagnostics?.branched_from
  const continued = source.data?.diagnostics?.continued_from
  return (
    <div className="text-sm break-words">
      <Button
        variant="ghost"
        aria-expanded={open}
        onClick={() => toggle(!open)}
      >
        Session origin
      </Button>
      {open &&
        (source.isError ? (
          <p role="alert">Unable to read the original checkpoint.</p>
        ) : !source.data ? (
          <p>Reading checkpoint…</p>
        ) : origin ? (
          <div>
            <p>
              Branched from session {origin.session_id} · snapshot{" "}
              {origin.snapshot_version} · event {origin.last_event_sequence}
            </p>
            <p>
              Chat at checkpoint ·{" "}
              {origin.linked_chat_id_at_checkpoint ?? "No recorded link"}
            </p>
            <p>
              Source chat at branching ·{" "}
              {origin.linked_chat_id_at_branch ?? "None"}
            </p>
          </div>
        ) : continued ? (
          <p>
            Continued from session {continued.session_id} · snapshot{" "}
            {continued.snapshot_version}
          </p>
        ) : (
          <p>Started independently.</p>
        ))}
    </div>
  )
}

function SessionForm({
  mode,
  campaign,
  source,
  latest,
  onUseLatest,
  cancel,
  created
}: {
  campaign: RpgCampaign
  mode: OwnerMode
  source?: RpgSession
  latest?: RpgSession
  onUseLatest: (session: RpgSession) => void
  cancel?: () => void
  created: (row: RpgSessionSummary) => void
}) {
  const [title, setTitle] = useState("")
  const [branch, setBranch] = useState(false)
  const [version, setVersion] = useState(
    String(source?.current_snapshot_version ?? 0)
  )
  const invalidVersion =
    branch &&
    (!/^\d+$/.test(version) ||
      Number(version) > (source?.current_snapshot_version ?? 0))
  const write = useRpgWrite({
    preserveRetryOnRefresh: !!source,
    refreshOnSuccess: "lists"
  })
  // Until the original save is reconciled, keep its checkpoint and retry key.
  const newer =
    !branch &&
    !write.busy &&
    source &&
    latest?.id === source.id &&
    latest.current_snapshot_version !== source.current_snapshot_version
  return (
    <form
      className={panel + " mx-auto max-w-lg sm:p-6"}
      onSubmit={(e) => {
        e.preventDefault()
        if (title.trim() && !newer && !invalidVersion)
          write.save(
            (key) =>
              rpg.createSession(
                key,
                campaign,
                title.trim(),
                source,
                branch ? Number(version) : undefined
              ),
            created
          )
      }}
    >
      <h2 className={heading}>
        {source ? "Continue the story" : "Start a session"}
      </h2>
      {source && (
        <fieldset disabled={write.busy} className="space-y-2">
          <label>
            <input
              type="checkbox"
              checked={branch}
              onChange={(e) => {
                write.clearError()
                setBranch(e.target.checked)
              }}
            />{" "}
            Branch from a checkpoint
          </label>
          {branch && (
            <label>
              Checkpoint version
              <input
                className={field}
                type="number"
                min={0}
                max={source.current_snapshot_version}
                step={1}
                required
                value={version}
                onChange={(e) => setVersion(e.target.value)}
              />
            </label>
          )}
        </fieldset>
      )}
      <p className="text-text-muted">
        {source && branch
          ? `Choose snapshot 0 through ${source.current_snapshot_version} of “${source.title}”. The new session keeps the world and rolls. It starts private, without session notes, pending changes, table messages or a live chat. The original stays unchanged.`
          : source
            ? `Bring the party and world from “${source.title}” at snapshot ${source.current_snapshot_version}. Notes, rolls, pending changes, linked chat and party access stay behind.`
            : mode === "host"
              ? "Start with an empty party. Add characters and grant each player access to this session."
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
          disabled={!title.trim() || write.busy || !!newer || invalidVersion}
        >
          Create session
        </Button>
      </div>
    </form>
  )
}
