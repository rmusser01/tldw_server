import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { field, useRpgWrite } from "./workspace-data"
import type { Sheet } from "./CharacterSheets"

const origins = {
  Courier: ["Travel satchel", "Pathfinding"],
  Warden: ["Signal horn", "Watch duty"],
  Scholar: ["Field journal", "Research"]
}
const focuses = {
  Scout: ["dex", "wis", "con", "int", "cha", "str"],
  Guardian: ["str", "con", "dex", "wis", "cha", "int"],
  Envoy: ["cha", "int", "wis", "dex", "con", "str"]
}
const skills = {
  Scout: ["Notice", "Athletics", "Stealth", "Rapport"],
  Guardian: ["Fight", "Physique", "Notice", "Will"],
  Envoy: ["Rapport", "Empathy", "Contacts", "Notice"]
}

function modifier(system: string, value: number) {
  return system === "dnd5e_srd" ? Math.floor((value - 10) / 2) : value
}

function generate(
  system: string,
  focus: keyof typeof focuses,
  origin: keyof typeof origins
): Sheet {
  const fate = system === "fate"
  const pf = system === "pf2e"
  const keys = fate ? skills[focus] : focuses[focus]
  const values = fate
    ? [3, 2, 2, 1]
    : pf
      ? [3, 2, 2, 1, 0, 0]
      : [15, 14, 13, 12, 10, 8]
  const attributes = Object.fromEntries(keys.map((key, i) => [key, values[i]]))
  const maximum = fate ? 3 : (pf ? 16 : 9) + modifier(system, attributes.con)
  return {
    system,
    level: fate ? 0 : 1,
    attributes,
    abilities: [origins[origin][1]],
    resources: { [fate ? "fate_points" : "hp"]: { current: maximum, maximum } }
  }
}

type Props = { session: RpgSession; existing?: { id: string; sheet: Sheet } }

export function CharacterGuide({ session, existing }: Props) {
  const [base, open] = useState<RpgSession>()
  const fate = session.adapter_key === "fate"
  if (
    session.custom_rules ||
    !["dnd5e_srd", "pf2e", "fate"].includes(session.adapter_key)
  )
    return null
  if (!base)
    return (
      <Button size="sm" variant="outline" onClick={() => open(session)}>
        {existing
          ? fate
            ? "Advance milestone"
            : "Advance level"
          : "Guided creation"}
      </Button>
    )
  return (
    <Workshop
      base={base}
      session={session}
      existing={existing}
      close={() => open(undefined)}
    />
  )
}

function Workshop({
  base,
  session,
  existing,
  close
}: Props & { base: RpgSession; close: () => void }) {
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const [name, setName] = useState("")
  const [origin, setOrigin] = useState<keyof typeof origins>("Courier")
  const [focus, setFocus] = useState<keyof typeof focuses>("Scout")
  const [gear, setGear] = useState(origins.Courier[0])
  const [review, setReview] = useState(!!existing)
  const [ability, setAbility] = useState("")
  const system = base.adapter_key
  const fate = system === "fate"
  const old = existing?.sheet
  const stat = fate ? "fate_points" : "hp"
  const capacity = old?.resources[stat]
  const [gain, setGain] = useState(
    fate
      ? 0
      : Math.max(
          1,
          (system === "pf2e" ? 8 : 6) +
            modifier(system, old?.attributes.con ?? 10)
        )
  )
  const stale = session.last_event_sequence !== base.last_event_sequence
  const skill = ability.trim()
  const level = old ? old.level + 1 : fate ? 0 : 1
  const invalid = old
    ? !capacity ||
      level > (fate ? 1000 : 20) ||
      !Number.isInteger(gain) ||
      gain < 0 ||
      capacity.maximum + gain > 100000 ||
      (!!skill && (old.abilities.length >= 50 || old.abilities.includes(skill)))
    : !name.trim() || !gear.trim()
  const sheet =
    old && capacity
      ? {
          ...old,
          level,
          abilities: skill ? [...old.abilities, skill] : old.abilities,
          resources: {
            ...old.resources,
            [stat]: {
              current: capacity.current + gain,
              maximum: capacity.maximum + gain
            }
          }
        }
      : generate(system, focus, origin)
  function save() {
    if (invalid || stale || write.busy) return
    const actor_id = existing?.id ?? newUuid()
    const events = [
      {
        event_type: "actor.upserted",
        event_payload: {
          actor_id,
          sheet,
          ...(existing ? {} : { name: name.trim(), origin })
        }
      }
    ]
    const kit = {
      event_type: "inventory.item.upserted",
      event_payload: {
        actor_id,
        item_id: newUuid(),
        name: gear.trim(),
        quantity: 1
      }
    }
    write.save(
      (key) => rpg.recordBatch(key, base, existing ? events : [...events, kit]),
      close
    )
  }
  return (
    <section
      className="mt-2 space-y-3 rounded-lg bg-surface2 p-3"
      aria-label="Character workshop"
    >
      <strong>
        {existing
          ? "Advancement"
          : review
            ? "Review your character"
            : "Create an adventurer"}
      </strong>
      <fieldset className="min-w-0 space-y-2" disabled={write.busy || stale}>
        {old ? (
          <>
            <label className="block">
              New ability
              <input
                className={field}
                maxLength={80}
                value={ability}
                onChange={(e) => setAbility(e.target.value)}
              />
            </label>
            <label className="block">
              {fate ? "Fate points gained" : "Hit points gained"}
              <input
                className={field}
                type="number"
                min={0}
                value={Number.isNaN(gain) ? "" : gain}
                onChange={(e) => setGain(e.target.valueAsNumber)}
              />
            </label>
            <p>
              Adjust the suggested gain for your table. Spent points stay spent.
            </p>
          </>
        ) : !review ? (
          <>
            <label className="block">
              Adventurer name
              <input
                className={field}
                maxLength={80}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <label className="block">
              Origin
              <select
                className={field}
                value={origin}
                onChange={(e) => {
                  const next = e.target.value as keyof typeof origins
                  setOrigin(next)
                  setGear(origins[next][0])
                }}
              >
                {Object.keys(origins).map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </label>
            <label className="block">
              Specialty
              <select
                className={field}
                value={focus}
                onChange={(e) =>
                  setFocus(e.target.value as keyof typeof focuses)
                }
              >
                {Object.keys(focuses).map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </label>
            <label className="block">
              Starting equipment
              <input
                className={field}
                maxLength={80}
                value={gear}
                onChange={(e) => setGear(e.target.value)}
              />
            </label>
          </>
        ) : (
          <p>
            {name} · {origin} · {gear}
          </p>
        )}
        {review && !invalid && (
          <>
            <p>
              {fate ? "Milestones" : "Level"} {level} ·{" "}
              {fate ? "Fate points" : "HP"} {sheet.resources[stat].current}/
              {sheet.resources[stat].maximum}
            </p>
            <dl className="grid grid-cols-2 gap-1">
              {Object.entries(sheet.attributes).map(([key, value]) => (
                <div key={key}>
                  <dt className="font-medium">
                    {fate ? key : key.toUpperCase()}
                  </dt>
                  <dd>
                    {value}
                    {system === "dnd5e_srd" &&
                      " (modifier " + modifier(system, value) + ")"}
                  </dd>
                </div>
              ))}
            </dl>
            <p>{sheet.abilities.join(" · ")}</p>
            {!old && (
              <p>
                These are suggested starting values. Use Edit sheet to customize
                them after creation.
              </p>
            )}
          </>
        )}
        {invalid && (
          <p role="status">
            {old
              ? "Check the level limit, resource gain and ability name. Abilities must be unique."
              : "Enter a name and starting equipment."}
          </p>
        )}
        <div className="flex flex-wrap gap-2">
          {review && !old && (
            <Button variant="ghost" onClick={() => setReview(false)}>
              Back
            </Button>
          )}
          <Button
            variant="primary"
            disabled={invalid || stale || write.busy}
            onClick={() => (review ? save() : setReview(true))}
          >
            {old
              ? "Confirm advancement"
              : review
                ? "Create character"
                : "Review character"}
          </Button>
        </div>
      </fieldset>
      {stale && (
        <p role="alert">
          The party changed. Reopen the workshop to review the latest sheet.
        </p>
      )}
      {write.issue}
      <Button variant="ghost" disabled={write.busy} onClick={close}>
        Cancel
      </Button>
    </section>
  )
}
