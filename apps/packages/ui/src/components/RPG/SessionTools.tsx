import { CustomParty } from "./CustomRules"
import { CampaignRecap } from "./CampaignRecap"
import { EncounterTracker } from "./EncounterTracker"
import { CharacterSheets } from "./CharacterSheets"
import { record, Roll } from "./Roll"
import React, { useState } from "react"
import { BookOpen, Dices, MapPin } from "lucide-react"
import { Button } from "@/components/Common/Button"
import {
  rpg,
  type RpgSession,
  type RpgSnapshot,
  type RpgEvent
} from "@/services/tldw/rpg"
import { safeExternalUrl } from "@/utils/safe-external-url"
import {
  ReadStatus,
  field,
  heading,
  panel,
  useRpgRead,
  useRpgWrite
} from "./workspace-data"

type ToolsProps = {
  session: RpgSession
  readOnly: boolean
  snapshot: ReturnType<typeof useRpgRead<RpgSnapshot>>
}
export function SessionTools({ session, readOnly, snapshot }: ToolsProps) {
  return (
    <aside aria-label="Session tools" className="min-w-0 space-y-4">
      <State session={session} readOnly={readOnly} snapshot={snapshot} />
      {!readOnly && <Dice session={session} />}
      <Rules id={session.id} />
    </aside>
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
  if (type === "calendar.scheduled" && data.known === false)
    return <p>Private schedule updated</p>
  if (!review && type === "adventure.published" && record(data.sections)) {
    const count = Object.keys(data.sections).length
    return (
      <p>
        Adventure published · {count} {count === 1 ? "section" : "sections"}
      </p>
    )
  }
  if (!review && type === "atlas.marked") return <p>Waypoint updated</p>
  if (!review && type === "atlas.set") return <p>Regional atlas created</p>
  if (!review && type === "atlas.travel" && Array.isArray(data.route)) {
    const steps = data.route.length
    return (
      <p>
        Travelled {steps} {steps === 1 ? "step" : "steps"}
      </p>
    )
  }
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

function State({ session, readOnly, snapshot }: ToolsProps) {
  const data = snapshot.data?.snapshot ?? {}
  const sections = Object.entries(data).filter(
    ([key, value]) =>
      ![
        "table_messages",
        "custom_rules",
        "scene",
        "notes",
        "rolls",
        "actors",
        "encounter",
        "memory",
        "journal",
        "quest_plans",
        "calendar",
        "adventure",
        "atlas",
        "board"
      ].includes(key) &&
      value &&
      Object.keys(value).length > 0
  )
  const scene =
    record(data.scene) && Object.keys(data.scene).length ? data.scene : null
  return (
    <section id="rpg-sheets" tabIndex={-1} className={panel}>
      <h3 className={heading}>
        <MapPin size={17} aria-hidden />
        Game state
      </h3>
      <ReadStatus query={snapshot} label="game state" />
      {snapshot.data && (
        <fieldset
          className="min-w-0"
          disabled={snapshot.isPlaceholderData || snapshot.isError}
        >
          {session.custom_rules ? (
            <CustomParty
              session={session}
              actors={data.actors}
              rules={session.custom_rules}
              readOnly={readOnly}
            />
          ) : (
            <CharacterSheets
              session={session}
              actors={data.actors}
              readOnly={readOnly}
            />
          )}
          <EncounterTracker
            session={session}
            actors={data.actors}
            encounter={data.encounter}
            readOnly={readOnly}
          />
          <CampaignRecap
            session={session}
            memory={data.memory}
            readOnly={readOnly}
          />
        </fieldset>
      )}
      {scene && <Fields data={scene} />}
      {snapshot.isSuccess &&
        !sections.length &&
        !scene &&
        !(record(data.actors) && Object.keys(data.actors).length) && (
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
  const fate = !session.custom_rules && session.adapter_key === "fate"
  const [check, setCheck] = useState(false)
  const [result, setResult] = useState<Record<string, unknown>>()
  const write = useRpgWrite()
  return (
    <section id="rpg-dice" tabIndex={-1} className={panel}>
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
            defaultValue={
              check
                ? ""
                : (session.custom_rules?.dice ?? (fate ? "4dF" : "1d20"))
            }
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
                max={fate ? 12 : session.custom_rules ? 2100 : 100}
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
