import React, { useRef, useEffect, useState } from "react"
import type { RpgCampaign } from "@/services/tldw/rpg"
import { Button } from "@/components/Common/Button"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  field,
  heading,
  panel,
  useRpgRead,
  useRpgRefresh,
  ReadStatus
} from "./workspace-data"
import { launchAdventure, adventures } from "./adventures"

export function QuickPlay({
  created,
  adapters
}: {
  created: (row: RpgCampaign) => void
  adapters: { adapter_key: string; display_name: string }[]
}) {
  const [adventure, setAdventure] = useState(adventures[0])
  const [hero, setHero] = useState(adventure.hero)
  const [title, setTitle] = useState(adventure.title)
  const [ai, setAi] = useState(false)
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const launch = useRef<ReturnType<typeof launchAdventure>>()
  const controller = useRef<AbortController>()
  useEffect(() => () => controller.current?.abort(), [])
  const refresh = useRpgRefresh()
  const characters = useRpgRead(
    ["gm-characters"],
    (signal) => tldwClient.listCharacters({ limit: 100 }, { signal }),
    ai
  )
  async function start(manual = false) {
    if (!launch.current || busy) return
    setBusy(true)
    setFailed(false)
    try {
      const { campaign } = await launch.current(manual)
      created(campaign)
      await refresh("lists")
    } catch {
      setFailed(true)
    } finally {
      setBusy(false)
    }
  }
  return (
    <form
      className={panel + " border-primary/30"}
      onSubmit={(event) => {
        event.preventDefault()
        if (busy || failed || launch.current) return
        const data = new FormData(event.currentTarget)
        const value = (name: string) => String(data.get(name) ?? "").trim()
        controller.current = new AbortController()
        launch.current = launchAdventure(
          {
            adventure,
            title: title.trim(),
            hero: hero.trim(),
            system: value("system"),
            gm: ai
              ? {
                  character_id: Number(value("gm")),
                  provider: value("provider") || undefined,
                  model: value("model") || undefined
                }
              : undefined
          },
          controller.current.signal
        )
        void start()
      }}
    >
      <h2 className={heading}>Quick Play</h2>
      <fieldset disabled={busy || failed} className="min-w-0 space-y-3">
        <label className="block font-medium">
          Starter adventure
          <select
            className={field}
            value={adventure.genre}
            onChange={(event) => {
              const next = adventures[event.target.selectedIndex]
              if (hero === adventure.hero) setHero(next.hero)
              if (title === adventure.title) setTitle(next.title)
              setAdventure(next)
            }}
          >
            {adventures.map((a) => (
              <option key={a.genre} value={a.genre}>
                {a.genre} · {a.title}
              </option>
            ))}
          </select>
        </label>
        <h3 className="font-serif text-xl font-semibold">{adventure.title}</h3>
        <p>{adventure.hook}</p>
        <p className="text-text-muted">{adventure.complication}</p>
        <p>
          <strong>Goal</strong> · {adventure.objective}
        </p>
        <p>
          <strong>Contact</strong> · {adventure.npc}
          <br />
          <strong>Gear</strong> · {adventure.gear.join(", ")}
        </p>
        <details>
          <summary className="cursor-pointer">Opening moves</summary>
          <ul className="list-disc pl-5">
            {adventure.choices.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </details>
        <label className="block">
          Hero name
          <input
            className={field}
            required
            maxLength={80}
            value={hero}
            onChange={(e) => setHero(e.target.value)}
          />
        </label>
        <label className="block">
          Adventure name
          <input
            className={field}
            required
            maxLength={200}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
          />
        </label>
        <label className="block">
          Starter rules
          <select name="system" defaultValue="fate" className={field}>
            {adapters.map((a) => (
              <option key={a.adapter_key} value={a.adapter_key}>
                {a.display_name}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={ai}
            onChange={(e) => setAi(e.target.checked)}
          />
          Create a private AI GM chat
        </label>
        {ai ? (
          <div className="space-y-2">
            <ReadStatus query={characters} label="GM characters" />
            <label className="block">
              GM character
              <select name="gm" required className={field}>
                <option value="">Choose a character</option>
                {characters.data?.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
            {characters.isSuccess && !characters.data?.length && (
              <p>Add a character in Characters or play without a GM.</p>
            )}
            <p>
              Leave both fields blank to use server defaults. The first
              generation happens when you send an action.
            </p>
            <label className="block">
              Provider
              <input name="provider" maxLength={128} className={field} />
            </label>
            <label className="block">
              Model
              <input name="model" maxLength={512} className={field} />
            </label>
          </div>
        ) : (
          <p className="text-text-muted">
            Play with notes and dice. You can link a GM later.
          </p>
        )}
        <Button
          variant="primary"
          type="submit"
          disabled={
            !title.trim() || !hero.trim() || !adapters.length || busy || failed
          }
        >
          {busy ? "Preparing adventure…" : "Start adventure"}
        </Button>
      </fieldset>
      {failed && (
        <div role="alert" className="space-y-2">
          <p>
            Setup stopped. Retry here to keep the same campaign and session.
            {ai &&
              " Check that your character and model support saved roleplay or finish without a GM."}
          </p>
          <Button type="button" onClick={() => void start()}>
            Retry setup
          </Button>
          {ai && (
            <Button
              type="button"
              variant="ghost"
              onClick={() => void start(true)}
            >
              Finish without GM
            </Button>
          )}
        </div>
      )}
    </form>
  )
}
