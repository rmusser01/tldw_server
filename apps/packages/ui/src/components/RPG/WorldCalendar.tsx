import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { entities, label, type World } from "./solo-state"
import { record } from "./Roll"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

type Props = { session: RpgSession; state: World; readOnly: boolean }
export function WorldCalendar({ session, state, readOnly }: Props) {
  const calendar = record(state.calendar) ? state.calendar : {}
  const day = Number(calendar.day ?? 1)
  const months: string[] = Array.isArray(calendar.months)
    ? calendar.months
    : ["Dawn", "Highsun", "Dusk", "Frost"]
  const length = Number(calendar.month_length ?? 30)
  const [names, setNames] = useState(months.join(", "))
  const [duration, setDuration] = useState(length)
  const [reason, setReason] = useState("Travel")
  const [elapsed, setElapsed] = useState(1)
  const [title, setTitle] = useState("")
  const [date, setDate] = useState(day + 1)
  const [quest, setQuest] = useState("")
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const valid =
    Number.isInteger(elapsed) &&
    elapsed >= 1 &&
    elapsed <= 10000 &&
    day + elapsed <= 10000000
  const next = day + elapsed
  const schedule = entities(calendar.schedule)
    .filter((row) => row.item.known === true)
    .sort((a, b) => Number(a.item.day) - Number(b.item.day))
  const upcoming = schedule.filter((row) => !row.item.resolved_day)
  const due = upcoming.filter((row) => Number(row.item.day) <= next)
  const quests = entities(state.quests).filter(
    (q) => q.item.status === "active"
  )
  const newMonths = names.split(",").map((s) => s.trim())
  function display(value: number) {
    const month = Math.floor((value - 1) / length)
    return (
      months[month % months.length] +
      " " +
      (((value - 1) % length) + 1) +
      ", year " +
      (Math.floor(month / months.length) + 1)
    )
  }
  function send(event_type: string, event_payload: World, done?: () => void) {
    write.save(
      (key) => rpg.record(key, session, { event_type, event_payload }),
      done
    )
  }
  return (
    <section
      className={panel + " text-sm break-words"}
      id="rpg-calendar"
      aria-label="World calendar"
    >
      <h3 className={heading}>World calendar</h3>
      <p className="text-base font-medium">
        {display(day)} · Day {day}
      </p>
      {upcoming.length > 0 && (
        <ol>
          {upcoming.map(({ item, id, name }) => (
            <li key={id}>
              Day {label(item.day)} · {name}
              {item.quest_id ? " · Deadline" : ""}
            </li>
          ))}
        </ol>
      )}
      {!readOnly && (
        <fieldset className="min-w-0 space-y-3" disabled={write.busy}>
          <div className="grid grid-cols-2 gap-2">
            <label>
              Activity
              <select
                value={reason}
                className={field}
                onChange={(e) => setReason(e.target.value)}
              >
                <option>Travel</option>
                <option>Rest</option>
                <option>Decision</option>
              </select>
            </label>
            <label>
              Days elapsed
              <input
                className={field}
                type="number"
                min={1}
                max={10000}
                value={elapsed || ""}
                onChange={(e) => setElapsed(Number(e.target.value))}
              />
            </label>
          </div>
          <div role="status" className="rounded-lg bg-surface2 p-3">
            {valid ? (
              <>
                <p>
                  {reason} · {elapsed} {elapsed === 1 ? "day" : "days"} →{" "}
                  {display(next)} · Day {next}
                </p>
                {due.map(({ item, id, name }) => {
                  const active = quests.find((q) => q.id === item.quest_id)
                  return (
                    <p key={id}>
                      Day {label(item.day)} · {name}
                      {active
                        ? " · " +
                          active.name +
                          " will fail unless completed first"
                        : ""}
                    </p>
                  )
                })}
                {!due.length && <p>No known events in this interval.</p>}
              </>
            ) : (
              <p>Choose 1 to 10,000 whole days within the calendar.</p>
            )}
          </div>
          <Button
            variant="primary"
            disabled={!valid}
            onClick={() =>
              send(
                "calendar.advanced",
                { advance_id: newUuid(), reason, from_day: day, days: elapsed },
                () => setDate(next + 1)
              )
            }
          >
            Advance time
          </Button>
          <details className="space-y-2">
            <summary className="cursor-pointer font-medium">
              Schedule an event
            </summary>
            <label className="block">
              Scheduled event
              <input
                className={field}
                value={title}
                maxLength={200}
                onChange={(e) => setTitle(e.target.value)}
              />
            </label>
            <label className="block">
              Due on day
              <input
                className={field}
                type="number"
                value={date || ""}
                min={day + 1}
                max={10000000}
                onChange={(e) => setDate(Number(e.target.value))}
              />
            </label>
            <label className="block">
              Quest deadline
              <select
                value={quest}
                className={field}
                onChange={(e) => setQuest(e.target.value)}
              >
                <option value="">Reminder only</option>
                {quests.map((q) => (
                  <option key={q.id} value={q.id}>
                    {q.name}
                  </option>
                ))}
              </select>
            </label>
            {quest && (
              <p>
                Advancing to this day fails the quest if it is still active.
              </p>
            )}
            <Button
              disabled={
                !title.trim() ||
                !Number.isInteger(date) ||
                date <= day ||
                date > 10000000 ||
                (!!quest && !quests.some((q) => q.id === quest))
              }
              onClick={() =>
                send(
                  "calendar.scheduled",
                  {
                    schedule_id: newUuid(),
                    title: title.trim(),
                    day: date,
                    ...(quest ? { quest_id: quest } : {})
                  },
                  () => {
                    setTitle("")
                    setQuest("")
                  }
                )
              }
            >
              Schedule
            </Button>
          </details>
          <details className="space-y-2">
            <summary className="cursor-pointer font-medium">
              Calendar settings
            </summary>
            <p>
              Enter up to 24 distinct month names. Changing the calendar keeps
              each event on the same absolute day.
            </p>
            <label className="block">
              Month names, separated by commas
              <input
                className={field}
                value={names}
                onChange={(e) => setNames(e.target.value)}
              />
            </label>
            <label className="block">
              Days per month
              <input
                className={field}
                type="number"
                min={1}
                max={100}
                value={duration || ""}
                onChange={(e) => setDuration(Number(e.target.value))}
              />
            </label>
            <Button
              disabled={
                newMonths.length > 24 ||
                newMonths.some((s) => !s || s.length > 32) ||
                new Set(newMonths).size !== newMonths.length ||
                !Number.isInteger(duration) ||
                duration < 1 ||
                duration > 100
              }
              onClick={() =>
                send("calendar.configured", {
                  calendar_id: "world",
                  months: newMonths,
                  month_length: duration
                })
              }
            >
              Save calendar
            </Button>
          </details>
        </fieldset>
      )}
      {write.issue}
      {schedule.some((row) => row.item.resolved_day) && (
        <details>
          <summary>Past events</summary>
          {schedule
            .filter((row) => row.item.resolved_day)
            .map((row) => (
              <p key={row.id}>
                Day {label(row.item.resolved_day)} · {row.name}
              </p>
            ))}
        </details>
      )}
    </section>
  )
}
