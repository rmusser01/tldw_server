import React, { useState } from "react"
import { BookOpen, Dices, MapPin } from "lucide-react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession, type RpgEvent } from "@/services/tldw/rpg"
import { safeExternalUrl } from "@/utils/safe-external-url"
import {
  ReadStatus,
  field,
  heading,
  panel,
  useRpgRead,
  useRpgWrite
} from "./workspace-data"

export function SessionTools({
  session,
  readOnly
}: {
  session: RpgSession
  readOnly: boolean
}) {
  return (
    <aside aria-label="Session tools" className="min-w-0 space-y-4">
      {!readOnly && <Dice session={session} />}
      <State session={session} />
      <Rules id={session.id} />
    </aside>
  )
}

function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value))
}

function Roll({ result }: { result: Record<string, unknown> }) {
  const dice = record(result.roll) ? result.roll : result
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-lg bg-primary/10 p-3">
      <strong className="text-2xl tabular-nums">
        {String(dice.total ?? "—")}
      </strong>
      <div className="min-w-0">
        <p className="font-medium">
          {String(result.check_label ?? dice.expression ?? "Roll")}
          {typeof result.success === "boolean" &&
            (result.success ? " · Success" : " · Failure")}
        </p>
        <p className="text-xs text-text-muted">
          {Array.isArray(dice.values) && dice.values.join(" · ")}
          {typeof dice.modifier === "number" &&
            dice.modifier !== 0 &&
            ` (${dice.modifier > 0 ? "+" : ""}${dice.modifier})`}
          {typeof result.target === "number" && ` vs ${result.target}`}
        </p>
      </div>
    </div>
  )
}

export function EventContent({
  event,
  review = false
}: {
  event: RpgEvent
  review?: boolean
}) {
  const { event_payload: data, event_type: type } = event
  if (!review && type === "note.added" && typeof data.text === "string")
    return <p className="whitespace-pre-wrap leading-relaxed">{data.text}</p>
  if (!review && type === "roll.recorded" && record(data.result))
    return <Roll result={data.result} />
  return (
    <div>
      <p className="font-medium capitalize">{type.replaceAll(".", " ")}</p>
      <Fields data={data} />
    </div>
  )
}

function Fields({ data }: { data: Record<string, unknown> }) {
  return (
    <dl className="space-y-1">
      {Object.entries(data).map(([key, value]) => (
        <div key={key} className="flex flex-wrap justify-between gap-x-3">
          <dt className="text-xs capitalize text-text-muted">
            {key.replaceAll("_", " ")}
          </dt>
          <dd className="whitespace-pre-wrap">
            {typeof value === "object" ? JSON.stringify(value) : String(value)}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function State({ session }: { session: RpgSession }) {
  const snapshot = useRpgRead(
    ["snapshot", session.id, session.current_snapshot_version],
    (signal) =>
      rpg.snapshot(session.id, session.current_snapshot_version, signal)
  )
  const data = snapshot.data?.snapshot ?? {}
  const sections = Object.entries(data).filter(
    ([key, value]) =>
      !["scene", "notes", "rolls"].includes(key) &&
      value &&
      Object.keys(value).length > 0
  )
  const scene =
    record(data.scene) && Object.keys(data.scene).length ? data.scene : null
  return (
    <section className={panel}>
      <h3 className={heading}>
        <MapPin size={17} aria-hidden />
        Game state
      </h3>
      <ReadStatus query={snapshot} label="game state" />
      {scene && <Fields data={scene} />}
      {snapshot.isSuccess && !sections.length && !scene && (
        <p className="text-text-muted">
          Set a scene in the journal to start tracking the party’s world.
        </p>
      )}
      {sections.map(([name, values]) => (
        <div key={name} className="space-y-2">
          <h4 className="text-xs font-medium uppercase tracking-wide text-text-muted">
            {name.replaceAll("_", " ")}
          </h4>
          {typeof values === "string" ? (
            <p>{values}</p>
          ) : (
            Object.entries(values ?? {}).map(([id, value]) => (
              <div key={id} className="rounded-lg bg-surface2 p-3">
                {record(value) ? <Fields data={value} /> : String(value)}
              </div>
            ))
          )}
        </div>
      ))}
    </section>
  )
}

function Dice({ session }: { session: RpgSession }) {
  const fate = session.adapter_key === "fate"
  const [check, setCheck] = useState(false)
  const [result, setResult] = useState<Record<string, unknown>>()
  const write = useRpgWrite()
  return (
    <section className={panel}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className={heading}>
          <Dices size={18} aria-hidden />
          Dice
        </h3>
        <div className="inline-flex gap-1 rounded-lg border border-border p-1">
          <Button
            size="sm"
            aria-pressed={!check}
            variant={!check ? "secondary" : "ghost"}
            onClick={() => setCheck(false)}
          >
            Free roll
          </Button>
          <Button
            size="sm"
            aria-pressed={check}
            variant={check ? "secondary" : "ghost"}
            onClick={() => setCheck(true)}
          >
            Check
          </Button>
        </div>
      </div>
      <form
        className="space-y-3"
        onSubmit={(e) => {
          e.preventDefault()
          const form = new FormData(e.currentTarget)
          const label = String(form.get("label") ?? "").trim()
          if (!label) return
          const bonus = Number(form.get("bonus"))
          const target = Number(form.get("target"))
          const command = check
            ? {
                check_label: label,
                ...(fate
                  ? { skill_bonus: bonus, ladder_target: target }
                  : { modifier: bonus, dc: target })
              }
            : { expression: label }
          write.save(
            (key) => rpg.roll(key, session, command),
            (value) => setResult(value.result)
          )
        }}
      >
        <label className="block font-medium">
          {check ? "Check name" : "Dice expression"}
          <input
            className={field}
            key={String(check)}
            required
            name="label"
            maxLength={check ? 160 : 40}
            placeholder={check ? "Perception" : "2d6+3"}
            defaultValue={check ? "" : fate ? "4dF" : "1d20"}
          />
        </label>
        {check && (
          <div className="grid grid-cols-2 gap-2">
            <label>
              Bonus
              <input
                className={field}
                name="bonus"
                type="number"
                required
                min={fate ? -8 : -100}
                max={fate ? 12 : 100}
                defaultValue={0}
              />
            </label>
            <label>
              Target
              <input
                className={field}
                name="target"
                type="number"
                required
                min={fate ? -4 : 0}
                max={fate ? 12 : 100}
                defaultValue={fate ? 2 : 10}
              />
            </label>
          </div>
        )}
        <Button
          className="w-full"
          type="submit"
          variant="primary"
          disabled={write.busy}
        >
          {check ? "Resolve check" : "Roll"}
        </Button>
        {write.issue}
        <div role="status">{result && <Roll result={result} />}</div>
      </form>
    </section>
  )
}

function Rules({ id }: { id: number }) {
  const [query, setQuery] = useState("")
  const search = useRpgRead(
    ["rules", id, query],
    (signal) => rpg.lookup(id, query, signal),
    !!query
  )
  return (
    <section className={panel}>
      <h3 className={heading}>
        <BookOpen size={17} aria-hidden />
        Rules
      </h3>
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          const next = String(
            new FormData(e.currentTarget).get("query") ?? ""
          ).trim()
          if (next === query && query) void search.refetch()
          else setQuery(next)
        }}
      >
        <label className="min-w-0 flex-1">
          Find a rule
          <input
            name="query"
            type="search"
            required
            maxLength={500}
            placeholder="Skill checks"
            className={field}
          />
        </label>
        <Button type="submit" className="min-h-10">
          Search
        </Button>
      </form>
      {query && <ReadStatus query={search} label="rules" />}
      {search.data && !search.data.results.length && (
        <p role="status">No matches for “{query}”.</p>
      )}
      {search.data?.results.map(({ text, citation }) => {
        const href = safeExternalUrl(citation.source_url)
        return (
          <div
            key={citation.snippet_id}
            className="space-y-1 border-t border-border pt-3"
          >
            <p>{text}</p>
            {href ? (
              <a
                href={href}
                className="text-primary underline"
                target="_blank"
                rel="noopener noreferrer"
              >
                {citation.source_title}
              </a>
            ) : (
              <span className="text-text-muted">{citation.source_title}</span>
            )}
          </div>
        )
      })}
    </section>
  )
}
