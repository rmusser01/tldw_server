import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { active, entities, label, type World } from "./solo-state"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

type Props = { state: World; session: RpgSession; readOnly: boolean }
export function QuestTracker({ state, session, readOnly }: Props) {
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const quests = entities(state.quests)
  const plans = entities(state.quest_plans).map((plan) => ({
    ...plan,
    name: quests.find((q) => q.id === plan.id)?.name ?? plan.name
  }))
  const groups = entities(state.factions).filter(
    (g) => g.item.discovered !== false
  )
  const [quest, select] = useState("")
  const [title, setTitle] = useState("")
  const [requires, requireQuest] = useState("")
  const [steps, edit] = useState("")
  const [group, choose] = useState("")
  const [reward, setReward] = useState(1)
  const [name, setName] = useState("")
  const [target, setTarget] = useState("")
  const [delta, setDelta] = useState(1)
  const [reason, setReason] = useState("")
  const lines = steps
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean)
  const choices = active(state.quests).filter(
    (q) => !plans.some((p) => p.id === q.id)
  )
  const questTitle = quest
    ? choices.find((q) => q.id === quest)?.name
    : title.trim()
  const valid = (n: number) =>
    Number.isInteger(n) && n !== 0 && Math.abs(n) <= 100
  const factions = groups.map((g) => (
    <option key={g.id} value={g.id}>
      {g.name}
    </option>
  ))
  function send(event_type: string, event_payload: World, done?: () => void) {
    write.save(
      (key) => rpg.record(key, session, { event_type, event_payload }),
      done
    )
  }
  return (
    <section
      aria-label="Objectives and reputation"
      id="rpg-objectives"
      className={panel + " text-sm break-words"}
    >
      <h3 className={heading}>Objectives and reputation</h3>
      {plans.map(({ id, item, name }) => {
        const steps = Array.isArray(item.steps) ? item.steps.map(label) : []
        const index = Number(item.completed)
        const prereq = plans.find((p) => p.id === item.requires)
        const blocked =
          prereq &&
          Array.isArray(prereq.item.steps) &&
          prereq.item.completed !== prereq.item.steps.length
        const group = groups.find((g) => g.id === item.faction_id)
        const status = quests.find((q) => q.id === id)?.item.status
        return (
          <article key={id} className="space-y-2 rounded-lg bg-surface2 p-3">
            <h4 className="font-medium">
              {name} · {index}/{steps.length} · {label(status)}
            </h4>
            {blocked && <p>Requires {prereq.name}</p>}
            <ol>
              {steps.map((text, i) => (
                <li
                  key={i}
                  className={i < index ? "line-through text-text-muted" : ""}
                >
                  {i < index ? "✓" : i + 1 + "."} {text}
                </li>
              ))}
            </ol>
            {group && (
              <p>
                {status === "failed"
                  ? "Forfeited"
                  : index === steps.length
                    ? "Earned"
                    : "On completion"}{" "}
                · {group.name} · {Number(item.reward) > 0 ? "+" : ""}
                {label(item.reward)} reputation
              </p>
            )}
            {!readOnly &&
              !blocked &&
              status === "active" &&
              index < steps.length && (
                <Button
                  disabled={write.busy}
                  size="sm"
                  onClick={() =>
                    send("quest.step.completed", { quest_id: id, step: index })
                  }
                >
                  Complete {steps[index]}
                </Button>
              )}
          </article>
        )
      })}
      {groups.length > 0 && (
        <dl className="flex flex-wrap gap-3">
          {groups.map((g) => (
            <div
              key={g.id}
              className="rounded-md border border-border px-3 py-1"
            >
              <dt>{g.name}</dt>
              <dd>Standing · {label(g.item.reputation) || 0}</dd>
            </div>
          ))}
        </dl>
      )}
      {!readOnly && (
        <fieldset disabled={write.busy} className="min-w-0 space-y-3">
          <details className="space-y-2">
            <summary className="cursor-pointer font-medium">
              Plan a quest
            </summary>
            <p>
              Complete objectives in order. A saved plan locks its prerequisites
              and pays the reward once.
            </p>
            <label className="block">
              Quest to plan
              <select
                className={field}
                value={quest}
                onChange={(e) => select(e.target.value)}
              >
                <option value="">New quest</option>
                {choices.map((q) => (
                  <option key={q.id} value={q.id}>
                    {q.name}
                  </option>
                ))}
              </select>
            </label>
            {!quest && (
              <label className="block">
                Quest title
                <input
                  maxLength={200}
                  className={field}
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                />
              </label>
            )}
            <label className="block">
              Objectives, one per line
              <textarea
                className={field}
                value={steps}
                onChange={(e) => edit(e.target.value)}
              />
            </label>
            <label className="block">
              Required quest
              <select
                className={field}
                value={requires}
                onChange={(e) => requireQuest(e.target.value)}
              >
                <option value="">None</option>
                {plans.map((q) => (
                  <option value={q.id} key={q.id}>
                    {q.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="block">
              Reward faction
              <select
                className={field}
                value={group}
                onChange={(e) => choose(e.target.value)}
              >
                <option value="">No reward</option>
                {factions}
              </select>
            </label>
            {group && (
              <label className="block">
                Reputation reward
                <input
                  type="number"
                  min={-100}
                  max={100}
                  className={field}
                  value={reward || ""}
                  onChange={(e) => setReward(Number(e.target.value))}
                />
              </label>
            )}
            <p>
              Use 1–20 steps, up to 200 characters each. Reputation changes
              range from −100 to +100 and cannot be zero.
            </p>
            <Button
              disabled={
                !questTitle ||
                !lines.length ||
                lines.length > 20 ||
                lines.some((s) => s.length > 200) ||
                (!!group && !valid(reward))
              }
              onClick={() =>
                send(
                  "quest.planned",
                  {
                    quest_id: quest || newUuid(),
                    title: questTitle,
                    steps: lines,
                    ...(requires ? { requires } : {}),
                    ...(group ? { faction_id: group, reward } : {})
                  },
                  () => {
                    select("")
                    setTitle("")
                    edit("")
                    requireQuest("")
                    choose("")
                  }
                )
              }
            >
              Save objectives
            </Button>
          </details>
          <details className="space-y-2">
            <summary className="cursor-pointer font-medium">
              Manage factions
            </summary>
            <label className="block">
              Faction name
              <input
                className={field}
                maxLength={120}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <Button
              disabled={!name.trim()}
              onClick={() =>
                send(
                  "faction.upserted",
                  { faction_id: newUuid(), name: name.trim() },
                  () => setName("")
                )
              }
            >
              Add faction
            </Button>
            {groups.length > 0 && (
              <>
                <label className="block">
                  Change standing with
                  <select
                    className={field}
                    value={target}
                    onChange={(e) => setTarget(e.target.value)}
                  >
                    <option value="">Choose faction</option>
                    {factions}
                  </select>
                </label>
                <label className="block">
                  Reputation change
                  <input
                    type="number"
                    min={-100}
                    max={100}
                    className={field}
                    value={delta || ""}
                    onChange={(e) => setDelta(Number(e.target.value))}
                  />
                </label>
                <label className="block">
                  Reason
                  <input
                    className={field}
                    maxLength={200}
                    value={reason}
                    onChange={(e) => setReason(e.target.value)}
                  />
                </label>
                <Button
                  disabled={!target || !reason.trim() || !valid(delta)}
                  onClick={() =>
                    send(
                      "faction.reputation.changed",
                      { faction_id: target, delta, reason: reason.trim() },
                      () => setReason("")
                    )
                  }
                >
                  Record standing
                </Button>
              </>
            )}
          </details>
        </fieldset>
      )}
      {write.issue}
    </section>
  )
}
