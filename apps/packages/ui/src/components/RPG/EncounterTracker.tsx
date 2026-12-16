import React, { useState } from "react"
import { ArrowDown, ArrowUp } from "lucide-react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { record } from "./Roll"
import { field, heading, useRpgWrite } from "./workspace-data"

type Props = {
  session: RpgSession
  actors: unknown
  encounter: unknown
  readOnly: boolean
}
type Encounter = {
  encounter_id: string
  order: string[]
  current: string
  round: number
  unavailable: string[]
  conditions: { actor_id: string; name: string; expires_round: number }[]
}

function isActive(value: unknown): value is Encounter {
  return (
    record(value) &&
    value.active === true &&
    typeof value.encounter_id === "string" &&
    Array.isArray(value.order) &&
    value.order.every((id) => typeof id === "string") &&
    typeof value.current === "string" &&
    value.order.includes(value.current) &&
    Number.isInteger(value.round) &&
    Array.isArray(value.unavailable) &&
    value.unavailable.every((id) => typeof id === "string") &&
    Array.isArray(value.conditions) &&
    value.conditions.every(
      (item) =>
        record(item) &&
        typeof item.actor_id === "string" &&
        typeof item.name === "string" &&
        Number.isInteger(item.expires_round)
    )
  )
}

export function EncounterTracker({
  session,
  actors,
  encounter,
  readOnly
}: Props) {
  const write = useRpgWrite()
  const party = new Map(
    Object.entries(record(actors) ? actors : {}).filter(([, actor]) =>
      record(actor)
    )
  )
  const nameOf = (id: string) => {
    const actor = party.get(id)
    return record(actor) && typeof actor.name === "string" ? actor.name : id
  }
  const ids = [...party.keys()]
  const active = isActive(encounter) ? encounter : null
  if (!active && record(encounter) && encounter.active === true)
    return <p role="alert">The saved encounter could not be read.</p>
  if (!active && (readOnly || !ids.length)) return null

  function save(
    event_type: string,
    event_payload: Record<string, unknown>,
    done?: () => void
  ) {
    write.save(
      (key) => rpg.record(key, session, { event_type, event_payload }),
      done
    )
  }
  return (
    <section className="space-y-2 text-sm [overflow-wrap:anywhere]">
      <h4 className={heading}>Encounter</h4>
      <fieldset className="min-w-0 space-y-2" disabled={write.busy}>
        {active ? (
          <Turns
            key={JSON.stringify([
              session.id,
              active.encounter_id,
              active.round,
              active.current
            ])}
            encounter={active}
            nameOf={nameOf}
            party={party}
            readOnly={readOnly}
            update={(type, data, done) =>
              save(type, { encounter_id: active.encounter_id, ...data }, done)
            }
          />
        ) : (
          <Setup
            key={JSON.stringify([session.id, ...ids])}
            ids={ids}
            nameOf={nameOf}
            start={(order) =>
              save("encounter.started", { encounter_id: newUuid(), order })
            }
          />
        )}
      </fieldset>
      {!readOnly && write.issue}
    </section>
  )
}

function Setup({
  ids,
  nameOf,
  start
}: {
  ids: string[]
  nameOf: (id: string) => string
  start: (order: string[]) => void
}) {
  const [order, setOrder] = useState(ids)
  const [excluded, setExcluded] = useState<string[]>([])
  const selected = order.filter((id) => !excluded.includes(id))
  function move(from: number, to: number) {
    const next = [...order]
    next.splice(to, 0, ...next.splice(from, 1))
    setOrder(next)
  }
  return (
    <>
      <p className="text-xs text-text-muted">
        Choose participants and use the arrows to set turn order.
      </p>
      <ol aria-label="Turn order" className="space-y-1">
        {order.map((id, i) => (
          <li key={id} className="flex items-center gap-1">
            <label className="flex min-w-0 flex-1 items-center gap-2">
              <input
                type="checkbox"
                checked={!excluded.includes(id)}
                onChange={(e) =>
                  setExcluded(
                    e.target.checked
                      ? excluded.filter((other) => other !== id)
                      : [...excluded, id]
                  )
                }
              />
              {nameOf(id)}
            </label>
            <Button
              size="sm"
              iconOnly
              variant="ghost"
              ariaLabel={`Move ${nameOf(id)} up`}
              disabled={i === 0}
              onClick={() => move(i, i - 1)}
            >
              <ArrowUp size={15} aria-hidden />
            </Button>
            <Button
              size="sm"
              iconOnly
              variant="ghost"
              ariaLabel={`Move ${nameOf(id)} down`}
              disabled={i === order.length - 1}
              onClick={() => move(i, i + 1)}
            >
              <ArrowDown size={15} aria-hidden />
            </Button>
          </li>
        ))}
      </ol>
      {selected.length > 100 && (
        <p role="alert">Choose up to 100 participants.</p>
      )}
      <Button
        size="sm"
        variant="primary"
        disabled={!selected.length || selected.length > 100}
        onClick={() => start(selected)}
      >
        Start encounter
      </Button>
    </>
  )
}

function Turns({
  encounter,
  nameOf,
  party,
  readOnly,
  update
}: {
  encounter: Encounter
  nameOf: (id: string) => string
  party: Map<string, unknown>
  readOnly: boolean
  update: (
    type: string,
    data?: Record<string, unknown>,
    done?: () => void
  ) => void
}) {
  const { order, round, current, unavailable, conditions } = encounter
  const [actor_id, selectActor] = useState(current)
  const available = order.filter((id) => !unavailable.includes(id))
  const actor = party.get(actor_id)
  const sheet = record(actor) ? actor.sheet : null
  return (
    <>
      <p role="status" className="rounded-lg bg-primary/10 p-2 font-medium">
        Round {round} · {nameOf(current)}’s turn
      </p>
      <ol aria-label="Turn order" className="space-y-1">
        {order.map((id, i) => {
          const absent = unavailable.includes(id)
          return (
            <li key={id} aria-current={id === current ? "step" : undefined}>
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span
                  className={
                    id === current ? "font-semibold" : "text-text-muted"
                  }
                >
                  {i + 1}. {nameOf(id)}
                  {absent && " · Unavailable"}
                </span>
                {!readOnly && (
                  <Button
                    size="sm"
                    variant="outline"
                    ariaLabel={
                      absent
                        ? `Return ${nameOf(id)}`
                        : `Mark ${nameOf(id)} unavailable`
                    }
                    disabled={!absent && available.length === 1}
                    onClick={() =>
                      update("encounter.availability", {
                        actor_id: id,
                        available: absent
                      })
                    }
                  >
                    {absent ? "Return" : "Mark unavailable"}
                  </Button>
                )}
              </div>
              {conditions
                .filter((c) => c.actor_id === id)
                .map((c, index) => (
                  <p className="text-xs text-text-muted" key={index}>
                    {c.name} · expires in round {c.expires_round}
                  </p>
                ))}
            </li>
          )
        })}
      </ol>
      {!readOnly && (
        <>
          <div className="flex flex-wrap justify-between gap-2">
            <Button
              size="sm"
              variant="primary"
              onClick={() => update("encounter.advanced")}
            >
              Next turn
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => update("encounter.ended")}
            >
              End encounter
            </Button>
          </div>
          <label className="block border-t border-border pt-2">
            Participant
            <select
              className={field}
              value={actor_id}
              onChange={(event) => selectActor(event.target.value)}
            >
              {order.map((id) => (
                <option key={id} value={id}>
                  {nameOf(id)}
                </option>
              ))}
            </select>
          </label>
          <form
            key={`condition-${actor_id}`}
            className="space-y-2"
            onSubmit={(e) => {
              e.preventDefault()
              const form = e.currentTarget
              const data = new FormData(form)
              const name = String(data.get("condition") ?? "").trim()
              if (name)
                update(
                  "encounter.condition",
                  { actor_id, name, rounds: Number(data.get("rounds")) },
                  () => form.reset()
                )
            }}
          >
            <div className="flex gap-2">
              <label className="min-w-0 flex-1">
                Condition
                <input
                  name="condition"
                  className={field}
                  required
                  maxLength={80}
                  pattern=".*\S.*"
                />
              </label>
              <label className="w-20">
                Rounds
                <input
                  type="number"
                  name="rounds"
                  className={field}
                  required
                  min={1}
                  max={100}
                  defaultValue={1}
                />
              </label>
            </div>
            <Button variant="outline" size="sm" type="submit">
              Add condition
            </Button>
          </form>
          {record(sheet) && record(sheet.resources) && (
            <Spend
              key={`resource-${actor_id}`}
              resources={sheet.resources}
              spend={(resource, amount) =>
                update("encounter.spend", { actor_id, resource, amount })
              }
            />
          )}
        </>
      )}
    </>
  )
}

function Spend({
  resources,
  spend
}: {
  resources: Record<string, unknown>
  spend: (resource: string, amount: number) => void
}) {
  const pools = Object.entries(resources).flatMap(([name, value]) =>
    record(value) &&
    typeof value.current === "number" &&
    Number.isInteger(value.current)
      ? [{ name, current: value.current }]
      : []
  )
  const [choice, setChoice] = useState("")
  const selected = pools.find((pool) => pool.name === choice) ?? pools[0]
  if (!selected) return null
  return (
    <form
      className="space-y-2"
      onSubmit={(e) => {
        e.preventDefault()
        const amount = Number(new FormData(e.currentTarget).get("amount"))
        spend(selected.name, amount)
      }}
    >
      <div className="flex gap-2">
        <label className="min-w-0 flex-1">
          Resource
          <select
            className={field}
            value={selected.name}
            onChange={(e) => setChoice(e.target.value)}
          >
            {pools.map((pool) => (
              <option key={pool.name} value={pool.name}>
                {pool.name.replaceAll("_", " ")} ({pool.current} left)
              </option>
            ))}
          </select>
        </label>
        <label className="w-20">
          Amount
          <input
            key={selected.name}
            className={field}
            name="amount"
            type="number"
            min={1}
            max={selected.current}
            required
            defaultValue={1}
          />
        </label>
      </div>
      <Button
        variant="outline"
        size="sm"
        type="submit"
        disabled={selected.current < 1}
      >
        Spend resource
      </Button>
    </form>
  )
}
