import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { field, heading, useRpgWrite } from "./workspace-data"
import { CharacterGuide } from "./CharacterGuide"
import { record, Roll } from "./Roll"

type Props = { session: RpgSession; actors: unknown; readOnly: boolean }
type Pool = { current: number; maximum: number }
export type Sheet = {
  system: string
  attributes: Record<string, number>
  resources: Record<string, Pool>
  abilities: string[]
  level: number
}
const stats = ["str", "dex", "con", "int", "wis", "cha"]

// Older sessions can contain arbitrary actor metadata.
function isSheet(value: unknown, system: string): value is Sheet {
  return (
    record(value) &&
    value.system === system &&
    Number.isInteger(value.level) &&
    record(value.attributes) &&
    Object.values(value.attributes).every(Number.isInteger) &&
    record(value.resources) &&
    Object.values(value.resources).every(
      (pool) =>
        record(pool) &&
        Number.isInteger(pool.current) &&
        Number.isInteger(pool.maximum)
    ) &&
    Array.isArray(value.abilities) &&
    value.abilities.every((item) => typeof item === "string")
  )
}

export function CharacterSheets({ session, actors, readOnly }: Props) {
  const [creating, setCreating] = useState(false)
  const fate = session.adapter_key === "fate"
  return (
    <section className="space-y-2 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className={heading}>Character sheets</h4>
        {!readOnly && !creating && (
          <Button size="sm" variant="outline" onClick={() => setCreating(true)}>
            New character
          </Button>
        )}
      </div>
      {!readOnly && !creating && <CharacterGuide session={session} />}
      {!readOnly && creating && (
        <Editor session={session} name="" onClose={() => setCreating(false)} />
      )}
      {record(actors) &&
        Object.entries(actors).map(([id, actor]) => {
          if (!record(actor)) return null
          const name = typeof actor.name === "string" ? actor.name : id
          const sheet = isSheet(actor.sheet, session.adapter_key)
            ? actor.sheet
            : undefined
          return (
            <details
              key={id}
              className="space-y-3 rounded-lg border border-border p-3 [overflow-wrap:anywhere]"
            >
              <summary className="cursor-pointer">
                <span className="font-medium">{name}</span>
                {sheet && (
                  <span className="text-text-muted">
                    {" "}
                    · {fate ? "Milestones" : "Level"} {sheet.level}
                  </span>
                )}
              </summary>
              {sheet && (
                <>
                  <dl className="grid grid-cols-3 gap-2">
                    {Object.entries(sheet.attributes).map(([key, value]) => (
                      <div
                        className="rounded-md bg-surface2 p-2 text-center"
                        key={key}
                      >
                        <dt className="text-xs text-text-muted">
                          {fate ? key : key.toUpperCase()}
                        </dt>
                        <dd className="font-medium">{value}</dd>
                      </div>
                    ))}
                  </dl>
                  <dl>
                    {Object.entries(sheet.resources).map(([key, pool]) => (
                      <div key={key} className="flex justify-between gap-2">
                        <dt>{key.replaceAll("_", " ")}</dt>
                        <dd className="shrink-0 tabular-nums">
                          {pool.current} / {pool.maximum}
                        </dd>
                      </div>
                    ))}
                  </dl>
                  {sheet.abilities.length > 0 && (
                    <ul className="list-inside list-disc">
                      {sheet.abilities.map((ability, i) => (
                        <li key={i}>{ability}</li>
                      ))}
                    </ul>
                  )}
                </>
              )}
              {Object.entries(actor)
                .filter(([key]) => !["name", "actor_id", "sheet"].includes(key))
                .map(([key, value]) => (
                  <div key={key} className="flex justify-between gap-2">
                    <span className="text-text-muted">
                      {key.replaceAll("_", " ")}
                    </span>
                    <span>
                      {typeof value === "object"
                        ? JSON.stringify(value)
                        : String(value)}
                    </span>
                  </div>
                ))}
              {actor.sheet != null && !sheet ? (
                <p role="alert">This sheet is incompatible with the session.</p>
              ) : (
                !readOnly && (
                  <SheetActions
                    session={session}
                    id={id}
                    name={name}
                    sheet={sheet}
                  />
                )
              )}
            </details>
          )
        })}
    </section>
  )
}

type Character = {
  session: RpgSession
  id?: string
  name: string
  sheet?: Sheet
}
function SheetActions({ session, id, name, sheet }: Character) {
  const [editing, setEditing] = useState(false)
  const [result, setResult] = useState<Record<string, unknown>>()
  const write = useRpgWrite()
  const fate = session.adapter_key === "fate"
  if (editing)
    return (
      <Editor
        session={session}
        id={id}
        name={name}
        sheet={sheet}
        onClose={() => setEditing(false)}
      />
    )
  return (
    <>
      <Button
        variant="outline"
        size="sm"
        disabled={write.busy}
        onClick={() => setEditing(true)}
      >
        {sheet ? "Edit sheet" : "Add sheet"}
      </Button>
      {sheet && id && (
        <CharacterGuide session={session} existing={{ id, sheet }} />
      )}
      {sheet && id && (
        <form
          className="space-y-2 border-t border-border pt-2"
          onSubmit={(e) => {
            e.preventDefault()
            const data = new FormData(e.currentTarget)
            const attribute = String(data.get("attribute"))
            const target = Number(data.get("target"))
            const command = {
              actor_id: id,
              attribute,
              check_label:
                String(data.get("label")).trim() ||
                `${name} · ${attribute}`.slice(0, 160),
              ...(fate ? { ladder_target: target } : { dc: target })
            }
            setResult(undefined)
            write.save(
              (key) => rpg.roll(key, session, command),
              (value) => setResult(value.result)
            )
          }}
        >
          <div className="grid grid-cols-2 gap-2">
            <label className="min-w-0">
              Sheet attribute
              <select name="attribute" className={field} required>
                {Object.keys(sheet.attributes).map((key) => (
                  <option key={key} value={key}>
                    {fate ? key : key.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
            <NumberInput
              label={fate ? "Ladder target" : "DC"}
              name="target"
              min={fate ? -4 : 0}
              max={fate ? 12 : 100}
              value={fate ? 2 : 10}
            />
          </div>
          <label className="block">
            Check label
            <input
              className={field}
              name="label"
              maxLength={160}
              placeholder="Optional"
            />
          </label>
          <Button type="submit" disabled={write.busy}>
            Roll check
          </Button>
        </form>
      )}
      {write.issue}
      <div role="status">{result && <Roll result={result} />}</div>
    </>
  )
}

type Numeric = {
  label: string
  name: string
  value: number
  min?: number
  max?: number
}
function NumberInput({ label, name, value, min = 0, max = 100000 }: Numeric) {
  return (
    <label className="min-w-0">
      {label}
      <input
        className={field}
        name={name}
        type="number"
        required
        min={min}
        max={max}
        defaultValue={value}
      />
    </label>
  )
}

function Editor({
  session,
  id,
  name,
  sheet,
  onClose
}: Character & { onClose: () => void }) {
  const [base] = useState(session)
  const stale =
    session.id !== base.id ||
    session.last_event_sequence !== base.last_event_sequence
  const write = useRpgWrite()
  const [error, setError] = useState("")
  const fate = session.adapter_key === "fate"
  const scores = session.adapter_key === "dnd5e_srd"
  const core = fate ? "fate_points" : "hp"
  const [skills, setSkills] = useState(() =>
    sheet ? Object.keys(sheet.attributes) : [""]
  )
  const [resources, setResources] = useState(() => [
    core,
    ...Object.keys(sheet?.resources ?? {}).filter((key) => key !== core)
  ])

  function save(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (stale) return
    const data = new FormData(e.currentTarget)
    const text = (key: string) => String(data.get(key) ?? "").trim()
    const number = (key: string) => Number(data.get(key))
    const attributes = fate ? skills.map((_, i) => text("skill" + i)) : stats
    const keys = resources.map((_, i) => text("resource" + i))
    const abilities = text("abilities")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean)
    if (!text("name") || attributes.includes("") || keys.includes(""))
      return setError(
        "Enter a name for the character and each skill and resource."
      )
    if (
      new Set(attributes).size !== attributes.length ||
      new Set(keys).size !== keys.length
    )
      return setError("Use unique skill and resource names.")
    if (abilities.length > 50 || abilities.some((item) => item.length > 80))
      return setError("Use up to 50 abilities of 80 characters each.")
    if (keys.some((_, i) => number("current" + i) > number("maximum" + i)))
      return setError("Current values cannot exceed the maximum.")
    setError("")
    const actor_id = id ?? newUuid()
    const updated: Sheet = {
      system: session.adapter_key,
      level: number("level"),
      abilities,
      attributes: Object.fromEntries(
        attributes.map((key, i) => [key, number("attribute" + i)])
      ),
      resources: Object.fromEntries(
        keys.map((key, i) => [
          key,
          { current: number("current" + i), maximum: number("maximum" + i) }
        ])
      )
    }
    write.save(
      (key) =>
        rpg.record(key, base, {
          event_type: "actor.upserted",
          event_payload: { actor_id, name: text("name"), sheet: updated }
        }),
      onClose
    )
  }
  return (
    <form className="space-y-3" onSubmit={save}>
      <fieldset className="min-w-0 space-y-3" disabled={write.busy || stale}>
        <label className="block">
          Character name
          <input
            className={field}
            name="name"
            required
            maxLength={200}
            defaultValue={name}
          />
        </label>
        <NumberInput
          label={fate ? "Milestones" : "Level"}
          name="level"
          min={fate ? 0 : 1}
          max={fate ? 1000 : 20}
          value={sheet?.level ?? (fate ? 0 : 1)}
        />
        {fate ? (
          <div className="space-y-2">
            {skills.map((key, i) => (
              <div key={key} className="grid grid-cols-2 gap-2">
                <label>
                  Skill {i + 1}
                  <input
                    name={"skill" + i}
                    className={field}
                    required
                    maxLength={80}
                    defaultValue={
                      sheet?.attributes[key] !== undefined ? key : ""
                    }
                  />
                </label>
                <NumberInput
                  label={"Rating " + (i + 1)}
                  name={"attribute" + i}
                  value={sheet?.attributes[key] ?? 0}
                  min={-4}
                  max={12}
                />
                {skills.length > 1 && (
                  <Button
                    size="sm"
                    variant="ghost"
                    className="col-span-2 justify-self-end"
                    onClick={() => setSkills(skills.filter((k) => k !== key))}
                  >
                    Remove skill {i + 1}
                  </Button>
                )}
              </div>
            ))}
            <Button
              size="sm"
              disabled={skills.length >= 50}
              onClick={() => setSkills([...skills, newUuid()])}
            >
              Add skill
            </Button>
          </div>
        ) : (
          <fieldset className="grid grid-cols-3 gap-2">
            <legend>{scores ? "Ability scores" : "Attribute modifiers"}</legend>
            {stats.map((key, i) => (
              <NumberInput
                key={key}
                label={key.toUpperCase()}
                name={"attribute" + i}
                min={scores ? 1 : -5}
                max={scores ? 30 : 10}
                value={sheet?.attributes[key] ?? (scores ? 10 : 0)}
              />
            ))}
          </fieldset>
        )}
        {resources.map((key, i) => {
          const pool = sheet?.resources[key]
          return (
            <div
              key={key}
              className="grid grid-cols-2 gap-2 border-t border-border pt-2"
            >
              <label className="col-span-2">
                Resource {i + 1}
                <input
                  className={field}
                  name={"resource" + i}
                  required
                  maxLength={80}
                  defaultValue={pool || key === core ? key : ""}
                  readOnly={key === core}
                />
              </label>
              <NumberInput
                label={"Current " + (i + 1)}
                name={"current" + i}
                value={pool?.current ?? 0}
              />
              <NumberInput
                label={"Maximum " + (i + 1)}
                name={"maximum" + i}
                value={pool?.maximum ?? 0}
              />
              {key !== core && (
                <Button
                  size="sm"
                  variant="ghost"
                  className="col-span-2 justify-self-end"
                  onClick={() =>
                    setResources(resources.filter((k) => k !== key))
                  }
                >
                  Remove resource {i + 1}
                </Button>
              )}
            </div>
          )
        })}
        <Button
          size="sm"
          disabled={resources.length >= 20}
          onClick={() => setResources([...resources, newUuid()])}
        >
          Add resource
        </Button>
        <label className="block">
          Abilities
          <textarea
            name="abilities"
            className={field}
            placeholder="One per line"
            defaultValue={sheet?.abilities.join("\n")}
          />
        </label>
      </fieldset>
      {stale ? (
        <p role="alert">
          The session changed. Cancel and reopen this sheet to edit the latest
          version.
        </p>
      ) : (
        error && <p role="alert">{error}</p>
      )}
      {write.issue}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" variant="primary" disabled={write.busy || stale}>
          Save sheet
        </Button>
        <Button variant="ghost" disabled={write.busy} onClick={onClose}>
          Cancel
        </Button>
      </div>
    </form>
  )
}
