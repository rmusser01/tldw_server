import React from "react"
import { Button, Input, Modal } from "antd"
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord"
import { readServerChatSettings } from "@/services/chat-settings"
import { resolveDraftPlayer, setDraftPlayer, watchDraftPlayer } from "@/services/player-draft-pin"
import {
  importPlayerProfiles,
  readPlayerLibrary,
  readPlayerPortrait,
  resolvePlayerDefault,
  savePlayerLibrary,
  validatePlayerProfile,
  watchPlayerLibrary,
  type PlayerLibrary,
  type PlayerProfile
} from "@/services/player-personas"
import type { ChatSettingsRecord } from "@/types/chat-session-settings"

type Props = {
  ownerKey: string
  historyId: string | null
  serverChatId: string | null
  characterId: string
  characterName: string
}
const defaultPlayer = { id: "", name: "User", description: "" }
const snapshot = (settings: ChatSettingsRecord | null) => ({
  id: settings?.roleplayPlayerId || "",
  name: settings?.roleplayPlayerName || "User",
  description: settings?.roleplayPlayerDescription || ""
})
const labels = { chat: "This draft", character: "Character default", account: "Account default" }
const Portrait = ({ profile }: { profile: PlayerProfile }) =>
  profile.portrait ? (
    <img
      src={profile.portrait}
      alt=""
      width={36}
      height={36}
      className="size-9 shrink-0 rounded-full object-cover"
    />
  ) : null

/** Mounted with a key for one account, character and chat by the role-play drawer. */
export function PlayerPersonaControl(props: Props) {
  const { ownerKey, characterId, serverChatId } = props
  const {
    target,
    captureTarget,
    isCurrent,
    mode,
    isReady,
    settings,
    updateSettings,
    settingsRecoveryError,
    refreshRecovery
  } = useChatSettingsRecord(props)
  const [library, setLibrary] = React.useState<PlayerLibrary>()
  const [editing, setEditing] = React.useState<PlayerLibrary>()
  const [saved, setSaved] = React.useState<PlayerProfile>()
  const [loadFailed, setLoadFailed] = React.useState(false)
  const [revision, reload] = React.useReducer((n) => n + 1, 0)
  const [, refreshDraft] = React.useReducer((n) => n + 1, 0)
  const current = React.useCallback(() => {
    if (!isCurrent()) return false
    if (mode === "fork") return isReady
    try {
      return captureTarget().validate_lease?.() === true
    } catch {
      return false
    }
  }, [mode, isCurrent, captureTarget, isReady])

  React.useEffect(() => {
    let active = true
    let generation = 0
    const read = async () => {
      const attempt = ++generation
      try {
        const next = await readPlayerLibrary(ownerKey)
        if (active && attempt === generation) setLibrary(next)
      } catch {
        if (active && attempt === generation) setLoadFailed(true)
      }
    }
    void read()
    const stop = watchPlayerLibrary(ownerKey, read)
    const unwatch = watchDraftPlayer(refreshDraft)
    return () => {
      active = false
      stop()
      unwatch()
    }
  }, [ownerKey, revision])

  React.useEffect(() => {
    if (!serverChatId || mode !== "ordinary" || !isReady) return
    let active = true
    // The settings cache can still be empty after first send. Never infer a saved
    // player's identity from a missing cache entry or from a new local default.
    async function load() {
      try {
        const remote = await readServerChatSettings(captureTarget())
        if (active && isCurrent()) setSaved(snapshot(remote))
      } catch {
        if (active && isCurrent()) setLoadFailed(true)
      }
    }
    void load()
    return () => {
      active = false
    }
  }, [serverChatId, mode, isReady, captureTarget, isCurrent, revision])

  if (loadFailed || settingsRecoveryError)
    return (
      <div role="alert" className="text-sm">
        Could not verify the player.{" "}
        <Button
          size="small"
          onClick={() => {
            setLoadFailed(false)
            void refreshRecovery()
            reload()
          }}
        >
          Retry
        </Button>
      </div>
    )
  const frozen = mode === "fork" ? snapshot(settings) : saved
  if (!library || !isReady || (serverChatId && !frozen))
    return (
      <p role="status" className="text-xs">
        Checking player…
      </p>
    )
  const draft = serverChatId
    ? null
    : resolveDraftPlayer(library, ownerKey, characterId, target.draftAddress)
  const player = serverChatId ? frozen! : (draft?.profile ?? defaultPlayer)
  const portrait = library.profiles.find(
    (p) => p.id === player.id && p.name === player.name
  )?.portrait
  const source = serverChatId ? "Saved in this chat" : draft ? labels[draft.source] : "No default"
  const pin = async (choice: PlayerProfile | null) => {
    if (!current()) throw new Error("Chat changed")
    if (serverChatId) {
      const next = choice ?? resolvePlayerDefault(editing!, characterId)?.profile ?? defaultPlayer
      const result = await updateSettings({
        roleplayPlayerId: next.id,
        roleplayPlayerName: next.name,
        roleplayPlayerDescription: next.description
      })
      if (
        !current() ||
        result?.roleplayPlayerName !== next.name ||
        result.roleplayPlayerId !== next.id ||
        result.roleplayPlayerDescription !== next.description
      )
        throw new Error("Unverified player change")
      setSaved(snapshot(result))
    } else {
      if (!target.draftAddress) throw new Error("No active draft")
      setDraftPlayer(ownerKey, characterId, target.draftAddress, choice?.id ?? null)
    }
    setEditing(undefined)
  }
  return (
    <section aria-label="You play" className="space-y-1 text-xs">
      <div className="font-medium">You play</div>
      <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-surface2 p-2">
        <Portrait profile={{ ...player, portrait }} />
        <div className="min-w-0 flex-1" aria-live="polite">
          <strong className="block break-words text-sm">{player.name}</strong>
          <span className="text-text-muted">{source}</span>
        </div>
        <Button onClick={() => setEditing(library)}>Manage player</Button>
      </div>
      {player.description && (
        <p className="line-clamp-3 whitespace-pre-wrap break-words text-text-muted">
          {player.description}
        </p>
      )}
      {editing && (
        <PlayerEditor
          {...props}
          library={editing}
          player={player}
          pinned={draft?.source === "chat"}
          current={current}
          pin={pin}
          onSaved={(value) => {
            setEditing(value)
            setLibrary(value)
          }}
          close={() => setEditing(undefined)}
        />
      )}
    </section>
  )
}

type EditorProps = Props & {
  library: PlayerLibrary
  player: PlayerProfile
  pinned: boolean
  current: () => boolean
  pin: (profile: PlayerProfile | null) => Promise<void>
  onSaved: (library: PlayerLibrary) => void
  close: () => void
}

function PlayerEditor({
  ownerKey,
  serverChatId,
  characterId,
  characterName,
  library,
  player,
  pinned,
  current,
  pin,
  onSaved,
  close
}: EditorProps) {
  const defaults = resolvePlayerDefault(library, characterId)?.profile ?? defaultPlayer
  const [id, select] = React.useState(player.id || defaults.id)
  const [form, edit] = React.useState<PlayerProfile>()
  const [review, setReview] = React.useState<PlayerProfile[]>()
  const [removing, setRemoving] = React.useState(false)
  const [busy, setBusy] = React.useState(false)
  const [error, setError] = React.useState("")
  const [notice, setNotice] = React.useState("")
  const selected = library.profiles.find((p) => p.id === id) ?? library.profiles[0]
  const profileId = React.useId()
  const fileInput = React.useRef<HTMLInputElement>(null)
  const run = async (action: () => Promise<void>, failure?: string) => {
    if (busy || !current()) return
    setBusy(true)
    setError("")
    setNotice("")
    try {
      await action()
    } catch (cause) {
      if (current())
        setError(
          failure || (cause instanceof Error ? cause.message : "Could not save player profiles.")
        )
    } finally {
      setBusy(false)
    }
  }
  const save = async (next: PlayerLibrary, selectedId?: string) => {
    await savePlayerLibrary(ownerKey, next, current)
    const fresh = await readPlayerLibrary(ownerKey)
    if (!current()) return
    onSaved(fresh)
    if (selectedId) select(selectedId)
    edit(undefined)
    setReview(undefined)
    setRemoving(false)
    setNotice("Saved on this device.")
  }
  const setDefault = (character: boolean, active: boolean) => {
    const next = { ...library, characters: { ...library.characters } }
    if (character) {
      if (active) delete next.characters[characterId]
      else next.characters[characterId] = selected.id
    } else if (active) delete next.defaultId
    else next.defaultId = selected.id
    void run(() => save(next))
  }
  const characterDefault = library.characters[characterId] === selected?.id
  const accountDefault = library.defaultId === selected?.id
  const cancel = () => {
    edit(undefined)
    setReview(undefined)
    setRemoving(false)
    setError("")
    setNotice("")
  }
  const change = (profile: PlayerProfile | null) =>
    void run(
      () => pin(profile),
      "Could not confirm the player change. Retry the same choice or reopen the chat to check its saved settings."
    )
  const buttonClass = "!h-auto max-w-full !whitespace-normal break-words !py-1"
  return (
    <Modal
      open
      centered
      title="Manage player"
      footer={null}
      onCancel={close}
      closable={!busy}
      keyboard={!busy}
      maskClosable={!busy}
    >
      <fieldset
        disabled={busy}
        className="min-w-0 max-h-[calc(100dvh-8rem)] space-y-4 overflow-y-auto pr-1 text-sm [&_button]:min-h-9"
        aria-busy={busy}
      >
        <p>
          Playing as <strong className="break-words">{player.name}</strong>. Player changes save
          here, independently of scene settings.
        </p>
        {error && (
          <p role="alert" className="text-danger">
            {error}
          </p>
        )}
        {notice && <p role="status">{notice}</p>}
        {form ? (
          <>
            <label className="block">
              Player name
              <Input value={form.name} onChange={(e) => edit({ ...form, name: e.target.value })} />
            </label>
            <label className="block">
              Description sent to the model
              <Input.TextArea
                rows={4}
                value={form.description}
                onChange={(e) => edit({ ...form, description: e.target.value })}
              />
              <span className="text-xs">{[...form.description].length} / 2000</span>
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <Portrait profile={form} />
              <label>
                Portrait (optional)
                <input
                  type="file"
                  className="block max-w-full"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={(e) => {
                    const file = e.target.files?.[0]
                    e.target.value = ""
                    if (file)
                      void run(async () =>
                        edit({ ...form, portrait: await readPlayerPortrait(file) })
                      )
                  }}
                />
              </label>
              {form.portrait && (
                <Button onClick={() => edit({ ...form, portrait: undefined })}>
                  Remove portrait
                </Button>
              )}
            </div>
            <p className="text-xs">
              PNG, JPEG or WebP up to 512 KiB. Portraits stay on this device.
            </p>
            <div className="flex gap-2">
              <Button
                type="primary"
                onClick={() =>
                  void run(async () => {
                    const next = validatePlayerProfile(form)
                    const profiles = library.profiles.some((p) => p.id === next.id)
                      ? library.profiles.map((p) => (p.id === next.id ? next : p))
                      : [...library.profiles, next]
                    await save({ ...library, profiles }, next.id)
                  })
                }
              >
                Save profile
              </Button>
              <Button onClick={cancel}>Cancel</Button>
            </div>
          </>
        ) : review ? (
          <>
            <p>
              Review the players to add. Your defaults and existing profiles will stay the same.
              SillyTavern avatar files are separate.
            </p>
            <ul className="max-h-64 space-y-2 overflow-y-auto">
              {review.map((item) => (
                <li className="break-words" key={item.id}>
                  <Portrait profile={item} />
                  <strong>{item.name}</strong>
                  <p className="whitespace-pre-wrap">{item.description}</p>
                </li>
              ))}
            </ul>
            <div className="flex gap-2">
              <Button
                type="primary"
                onClick={() =>
                  void run(() =>
                    save({ ...library, profiles: [...library.profiles, ...review] }, review[0].id)
                  )
                }
              >
                Import {review.length} {review.length === 1 ? "profile" : "profiles"}
              </Button>
              <Button onClick={cancel}>Cancel</Button>
            </div>
          </>
        ) : removing && selected ? (
          <>
            <p>
              Remove {selected.name} and its defaults from this device? Saved chats will keep their
              names and descriptions.
            </p>
            <div className="flex gap-2">
              <Button
                danger
                onClick={() =>
                  void run(() =>
                    save({
                      ...library,
                      profiles: library.profiles.filter((p) => p.id !== selected.id)
                    })
                  )
                }
              >
                Confirm removal
              </Button>
              <Button onClick={cancel}>Cancel</Button>
            </div>
          </>
        ) : (
          <>
            {selected && (
              <>
                <div>
                  <label className="block font-medium" htmlFor={profileId}>
                    Player profile
                  </label>
                  <select
                    id={profileId}
                    className="mt-1 block w-full rounded-md border border-border bg-surface2 p-2 text-text"
                    value={selected.id}
                    onChange={(e) => {
                      select(e.target.value)
                      setNotice("")
                      setError("")
                    }}
                  >
                    {library.profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex items-center gap-2">
                  <Portrait profile={selected} />
                  <p className="max-h-32 flex-1 overflow-y-auto whitespace-pre-wrap break-words">
                    {selected.description || "No description"}
                  </p>
                  <Button
                    onClick={() => {
                      cancel()
                      edit(selected)
                    }}
                  >
                    Edit
                  </Button>
                  <Button
                    danger
                    onClick={() => {
                      cancel()
                      setRemoving(true)
                    }}
                  >
                    Remove
                  </Button>
                </div>
              </>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <Button
                onClick={() => {
                  cancel()
                  edit({ id: crypto.randomUUID(), name: "", description: "" })
                }}
              >
                New player
              </Button>
              <Button className={buttonClass} onClick={() => fileInput.current?.click()}>
                Import SillyTavern personas
              </Button>
              <input
                ref={fileInput}
                aria-label="Import SillyTavern personas"
                hidden
                type="file"
                accept=".json,application/json"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  e.target.value = ""
                  if (file) void run(async () => setReview(await importPlayerProfiles(file)))
                }}
              />
            </div>
            <div className="space-y-2 border-t border-border pt-3">
              <h4 className="font-medium">This chat</h4>
              <p className="text-xs">
                {serverChatId
                  ? "A change applies to future turns. Earlier turns keep their names."
                  : "Your choice lasts in this tab until the first send saves it with the chat."}{" "}
                Only the name and description go to the model.
              </p>
              <div className="flex flex-wrap gap-2">
                {selected && (
                  <Button type="primary" onClick={() => change(selected)}>
                    Pin to this chat
                  </Button>
                )}
                {(serverChatId || pinned) && (
                  <Button className={buttonClass} onClick={() => change(null)}>
                    Use current default ({defaults.name})
                  </Button>
                )}
              </div>
            </div>
            {selected && (
              <div className="space-y-2 border-t border-border pt-3">
                <h4 className="font-medium">Defaults on this device</h4>
                <p className="text-xs">
                  New chats use the character default first, then your account default. A chat pin
                  overrides both.
                </p>
                <div className="flex flex-wrap gap-2">
                  <Button
                    className={buttonClass}
                    onClick={() => setDefault(true, characterDefault)}
                  >
                    {characterDefault
                      ? "Clear default for " + characterName
                      : "Use for new chats with " + characterName}
                  </Button>
                  <Button className={buttonClass} onClick={() => setDefault(false, accountDefault)}>
                    {accountDefault ? "Clear my default" : "Use as my default"}
                  </Button>
                </div>
              </div>
            )}
            <Button onClick={close}>Done</Button>
          </>
        )}
      </fieldset>
    </Modal>
  )
}
