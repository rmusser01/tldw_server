import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import {
  rpg,
  type CustomDefinition,
  type RpgCampaign,
  type RpgSession
} from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { field, heading, useRpgWrite } from "./workspace-data"
import { record, Roll } from "./Roll"

function Integer({
  label,
  name,
  value,
  min = 0,
  max
}: {
  label: string
  name: string
  value: number
  min?: number
  max: number
}) {
  return (
    <label className="min-w-0">
      {label}
      <input
        name={name}
        className={field}
        type="number"
        required
        min={min}
        max={max}
        defaultValue={value}
      />
    </label>
  )
}

function summary(rules: CustomDefinition) {
  const comparison = rules.comparison === "at_most" ? "at most" : "at least"
  return `${rules.name} v${rules.version} · ${rules.dice} + attribute must be ${comparison} the target`
}

export function CustomRules({
  campaign,
  readOnly
}: {
  campaign: RpgCampaign
  readOnly: boolean
}) {
  const current = campaign.custom_rules
  if (readOnly)
    return current ? (
      <p>
        {summary(current)} · {current.attributes.join(", ")}
      </p>
    ) : null
  return (
    <details
      key={campaign.id}
      className="space-y-3 rounded-lg border border-border p-3 text-sm"
    >
      <summary className="cursor-pointer font-medium">
        Custom rules{current && " · " + summary(current)}
      </summary>
      <p className="text-text-muted">
        Changes apply to new sessions. Existing sessions and their continuations
        keep their original rules. Use a new version number when changing a
        game.
      </p>
      <RuleEditor campaign={campaign} />
    </details>
  )
}

function RuleEditor({ campaign }: { campaign: RpgCampaign }) {
  const [base, setBase] = useState<RpgCampaign>()
  const [error, setError] = useState("")
  const write = useRpgWrite()
  const source = base ?? campaign
  const stale = source.version !== campaign.version
  const rules = source.custom_rules
  function save(config: CustomDefinition | null) {
    if (stale) return
    setError("")
    write.save(
      (key) => rpg.configure(key, source, config),
      () => setBase(undefined)
    )
  }
  function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const data = new FormData(e.currentTarget)
    const name = String(data.get("name")).trim()
    const version = Number(data.get("version"))
    const dice = String(data.get("dice")).trim().toLowerCase()
    const attributes = String(data.get("attributes"))
      .trim()
      .split("\n")
      .map((s) => s.trim())
    if (!name) return setError("Enter a game name.")
    if (rules?.name === name && rules.version === version)
      return setError("Choose a new version number for this game.")
    const match = /^([1-9]\d?)d([1-9]\d{0,2})$/.exec(dice)
    if (
      !match ||
      Number(match[1]) > 20 ||
      Number(match[2]) < 2 ||
      Number(match[2]) > 100
    )
      return setError("Use 1–20 dice with 2–100 sides each, for example 2d6.")
    if (
      attributes.length > 12 ||
      attributes.some((s) => !s || s.length > 40) ||
      new Set(attributes).size !== attributes.length
    )
      return setError(
        "Enter 1–12 distinct attributes, each up to 40 characters."
      )
    save({
      name,
      version,
      dice,
      attributes,
      comparison: data.get("comparison") === "at_most" ? "at_most" : "at_least"
    })
  }
  return (
    <form
      className="space-y-2"
      key={source.version}
      onChange={() => setBase(source)}
      onSubmit={submit}
    >
      <fieldset
        className="grid min-w-0 grid-cols-2 gap-2"
        disabled={write.busy || stale}
      >
        <label className="min-w-0">
          Game name
          <input
            name="name"
            className={field}
            required
            maxLength={80}
            defaultValue={rules?.name}
          />
        </label>
        <Integer
          name="version"
          label="Version"
          min={1}
          max={1000000}
          value={rules ? Math.min(rules.version + 1, 1000000) : 1}
        />
        <label className="min-w-0">
          Dice
          <input
            className={field}
            name="dice"
            required
            defaultValue={rules?.dice ?? "2d6"}
          />
        </label>
        <label className="min-w-0">
          Success
          <select
            name="comparison"
            className={field}
            defaultValue={rules?.comparison}
          >
            <option value="at_least">At least the target</option>
            <option value="at_most">At most the target</option>
          </select>
        </label>
        <label className="col-span-2">
          Attributes
          <textarea
            className={field}
            required
            name="attributes"
            rows={3}
            placeholder="One attribute per line"
            defaultValue={rules?.attributes.join("\n")}
          />
        </label>
      </fieldset>
      {stale ? (
        <p role="alert">
          The campaign changed. Discard this draft to load the latest rules.
        </p>
      ) : (
        error && <p role="alert">{error}</p>
      )}
      {write.issue}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" size="sm" disabled={write.busy || stale}>
          Save rules
        </Button>
        {rules && (
          <Button
            size="sm"
            variant="outline"
            disabled={write.busy || stale}
            onClick={() => save(null)}
          >
            Use bundled rules
          </Button>
        )}
        {stale && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              setBase(undefined)
              setError("")
              write.clearError()
            }}
          >
            Discard draft
          </Button>
        )}
      </div>
    </form>
  )
}

type Party = { session: RpgSession; rules: CustomDefinition }
type Sheet = {
  level: number
  attributes: Record<string, number>
  resources: {
    points: { current: number; maximum: number }
    ammo?: { current: number; maximum: number }
  }
  abilities: string[]
}

function isSheet(value: unknown, rules: CustomDefinition): value is Sheet {
  if (
    !record(value) ||
    value.system !== "custom" ||
    !Number.isInteger(value.level)
  )
    return false
  const attributes = value.attributes
  const points = record(value.resources) && value.resources.points
  return (
    Array.isArray(value.abilities) &&
    value.abilities.every((item) => typeof item === "string") &&
    record(attributes) &&
    Object.keys(attributes).length === rules.attributes.length &&
    rules.attributes.every((name) => Number.isInteger(attributes[name])) &&
    record(points) &&
    Number.isInteger(points.current) &&
    Number.isInteger(points.maximum) &&
    record(value.resources) &&
    (value.resources.ammo === undefined ||
      (record(value.resources.ammo) &&
        Number.isInteger(value.resources.ammo.current) &&
        Number.isInteger(value.resources.ammo.maximum)))
  )
}

export function CustomParty({
  session,
  actors,
  rules,
  readOnly
}: Party & { actors: unknown; readOnly: boolean }) {
  const [creating, setCreating] = useState(false)
  return (
    <section className="space-y-2 text-sm [overflow-wrap:anywhere]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className={heading}>Character sheets</h4>
        {!readOnly && !creating && (
          <Button variant="outline" size="sm" onClick={() => setCreating(true)}>
            New character
          </Button>
        )}
      </div>
      <p className="text-text-muted">{summary(rules)}</p>
      {!readOnly && creating && (
        <Editor
          session={session}
          rules={rules}
          name=""
          close={() => setCreating(false)}
        />
      )}
      {record(actors) &&
        Object.entries(actors).map(([id, actor]) => {
          if (!record(actor)) return null
          const name = typeof actor.name === "string" ? actor.name : id
          const sheet = isSheet(actor.sheet, rules) ? actor.sheet : undefined
          return (
            <details
              key={id}
              className="space-y-3 rounded-lg border border-border p-3"
            >
              <summary className="cursor-pointer">
                <span className="font-medium">{name}</span>
                {sheet && " · Level " + sheet.level}
              </summary>
              {sheet && (
                <>
                  <dl className="grid grid-cols-2 gap-2">
                    {rules.attributes.map((key) => (
                      <div
                        key={key}
                        className="rounded-md bg-surface2 p-2 text-center"
                      >
                        <dt className="text-xs text-text-muted">{key}</dt>
                        <dd>{sheet.attributes[key]}</dd>
                      </div>
                    ))}
                  </dl>
                  <p>
                    Points · {sheet.resources.points.current} /{" "}
                    {sheet.resources.points.maximum}
                  </p>
                  {sheet.resources.ammo && (
                    <p>
                      Ammo · {sheet.resources.ammo.current} /{" "}
                      {sheet.resources.ammo.maximum}
                    </p>
                  )}
                </>
              )}
              {actor.sheet != null && !sheet ? (
                <p role="alert">This sheet is incompatible with the session.</p>
              ) : (
                !readOnly && (
                  <Actions
                    session={session}
                    rules={rules}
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

type Character = Party & { name: string; sheet?: Sheet }
function Actions({
  session,
  rules,
  id,
  name,
  sheet
}: Character & { id: string }) {
  const [editing, setEditing] = useState(false)
  const [result, setResult] = useState<Record<string, unknown>>()
  const write = useRpgWrite()
  if (editing)
    return (
      <Editor
        session={session}
        rules={rules}
        id={id}
        name={name}
        sheet={sheet}
        close={() => setEditing(false)}
      />
    )
  function check(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const data = new FormData(e.currentTarget)
    const attribute = String(data.get("attribute"))
    const check_label =
      String(data.get("label")).trim() ||
      (name + " · " + attribute).slice(0, 160)
    setResult(undefined)
    write.save(
      (key) =>
        rpg.roll(key, session, {
          actor_id: id,
          attribute,
          dc: Number(data.get("target")),
          check_label
        }),
      (value) => setResult(value.result)
    )
  }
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
      {sheet && (
        <form className="grid grid-cols-2 gap-2" onSubmit={check}>
          <label className="min-w-0">
            Sheet attribute
            <select name="attribute" className={field}>
              {rules.attributes.map((key) => (
                <option key={key} value={key}>
                  {key}
                </option>
              ))}
            </select>
          </label>
          <Integer label="Target" name="target" max={2100} value={10} />
          <label className="col-span-2">
            Check label
            <input
              name="label"
              className={field}
              maxLength={160}
              placeholder="Optional"
            />
          </label>
          <Button
            type="submit"
            className="col-span-2 justify-self-start"
            disabled={write.busy}
          >
            Roll check
          </Button>
        </form>
      )}
      {write.issue}
      <div role="status">{result && <Roll result={result} />}</div>
    </>
  )
}

function Editor({
  session,
  rules,
  id,
  name,
  sheet,
  close
}: Character & { id?: string; close: () => void }) {
  const [base] = useState(session)
  const [error, setError] = useState("")
  const stale =
    base.id !== session.id ||
    base.last_event_sequence !== session.last_event_sequence
  const write = useRpgWrite()
  const points = sheet?.resources.points
  function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (stale) return
    const data = new FormData(e.currentTarget)
    const numeric = (key: string) => Number(data.get(key))
    const name = String(data.get("name")).trim()
    const current = numeric("current")
    const maximum = numeric("maximum")
    const ammo = { current: numeric("ammo"), maximum: numeric("ammoMax") }
    if (ammo.current > ammo.maximum)
      return setError("Current ammo cannot exceed the maximum.")
    if (!name) return setError("Enter a character name.")
    if (current > maximum)
      return setError("Current points cannot exceed the maximum.")
    const attributes = Object.fromEntries(
      rules.attributes.map((key, i) => [key, numeric("attribute" + i)])
    )
    const actor_id = id ?? newUuid()
    setError("")
    write.save(
      (key) =>
        rpg.record(key, base, {
          event_type: "actor.upserted",
          event_payload: {
            actor_id,
            name,
            sheet: {
              system: "custom",
              level: numeric("level"),
              attributes,
              resources: {
                ...sheet?.resources,
                points: { current, maximum },
                ...(ammo.maximum || sheet?.resources.ammo ? { ammo } : {})
              },
              abilities: sheet?.abilities ?? []
            }
          }
        }),
      close
    )
  }
  return (
    <form className="space-y-2" onSubmit={submit}>
      <fieldset
        disabled={write.busy || stale}
        className="grid min-w-0 grid-cols-2 gap-2"
      >
        <label className="min-w-0">
          Character name
          <input
            name="name"
            className={field}
            maxLength={200}
            required
            defaultValue={name}
          />
        </label>
        <Integer
          name="level"
          label="Level"
          max={1000}
          value={sheet?.level ?? 0}
        />
        {rules.attributes.map((key, i) => (
          <Integer
            key={key}
            label={key}
            name={"attribute" + i}
            min={-20}
            max={20}
            value={sheet?.attributes[key] ?? 0}
          />
        ))}
        <Integer
          label="Current points"
          name="current"
          value={points?.current ?? 0}
          max={100000}
        />
        <Integer
          label="Maximum points"
          name="maximum"
          value={points?.maximum ?? 0}
          max={100000}
        />
        <Integer
          label="Current ammo"
          name="ammo"
          value={sheet?.resources.ammo?.current ?? 0}
          max={100000}
        />
        <Integer
          label="Maximum ammo"
          name="ammoMax"
          value={sheet?.resources.ammo?.maximum ?? 0}
          max={100000}
        />
      </fieldset>
      {stale ? (
        <p role="alert">
          The session changed. Cancel and reopen the sheet to load its latest
          values.
        </p>
      ) : (
        error && <p role="alert">{error}</p>
      )}
      {write.issue}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" disabled={write.busy || stale}>
          Save sheet
        </Button>
        <Button variant="ghost" disabled={write.busy} onClick={close}>
          Cancel
        </Button>
      </div>
    </form>
  )
}
