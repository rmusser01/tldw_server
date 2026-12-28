import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession, type OracleInput } from "@/services/tldw/rpg"
import { field, heading, panel, useRpgWrite } from "./workspace-data"
import { record, Roll } from "./Roll"

const tables = {
  "Unexpected visitors": [
    "A former ally",
    "A courier with no address",
    "A witness in hiding",
    "A rival bearing a gift",
    "An inspector",
    "A guide who knows a shortcut"
  ],
  "Scene complications": [
    "The way back closes",
    "A tool fails",
    "An old debt comes due",
    "The weather changes",
    "An ally changes sides",
    "Someone arrives early"
  ]
}
export function SoloOracle({
  session,
  rolls,
  readOnly
}: {
  session: RpgSession
  rolls: unknown
  readOnly: boolean
}) {
  const [mode, setMode] = useState("question")
  const [question, ask] = useState("")
  const [chance, setChance] = useState(50)
  const [chaos, setChaos] = useState(5)
  const [rows, setRows] = useState(tables["Unexpected visitors"].join("\n"))
  const [last, show] = useState<Awaited<ReturnType<typeof rpg.roll>>>()
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const odds = Math.max(5, Math.min(95, chance + (chaos - 5) * 5))
  const entries = rows
    .split("\n")
    .map((row) => row.trim())
    .filter(Boolean)
  const valid =
    mode === "question"
      ? !!question.trim()
      : mode !== "table" ||
        (entries.length >= 2 &&
          entries.length <= 100 &&
          entries.every((row) => row.length <= 120))
  const history = Array.isArray(rolls)
    ? rolls
        .filter(
          (row) =>
            record(row) && record(row.result) && record(row.result.oracle)
        )
        .reverse()
    : []
  if (
    last &&
    (!last.roll_id || !history.some((r) => r.roll_id === last.roll_id))
  )
    history.unshift(last)
  if (readOnly && !history.length) return null
  return (
    <section id="rpg-oracle" tabIndex={-1} className={panel + " text-sm"}>
      <h3 className={heading}>Solo oracle</h3>
      {!readOnly && (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (!valid || write.busy) return
            const oracle: OracleInput =
              mode === "question"
                ? { kind: "question", prompt: question.trim(), chance, chaos }
                : mode === "scene"
                  ? { kind: "scene", chaos }
                  : { kind: "table", entries }
            const expression =
              mode === "question"
                ? "1d100"
                : mode === "scene"
                  ? "1d10"
                  : "1d" + entries.length
            write.save(
              (key) => rpg.roll(key, session, { expression, oracle }),
              show
            )
          }}
        >
          <fieldset className="min-w-0 space-y-3" disabled={write.busy}>
            <p>One server roll, saved to this session. No model needed.</p>
            <label className="block">
              Oracle mode
              <select
                className={field}
                value={mode}
                onChange={(e) => setMode(e.target.value)}
              >
                <option value="question">Yes or no</option>
                <option value="scene">Scene check</option>
                <option value="table">Random table</option>
              </select>
            </label>
            {mode === "question" && (
              <>
                <label className="block">
                  Oracle question
                  <input
                    required
                    maxLength={500}
                    className={field}
                    value={question}
                    onChange={(e) => ask(e.target.value)}
                    placeholder="Is the gate open?"
                  />
                </label>
                <label className="block">
                  Likelihood
                  <select
                    className={field}
                    value={chance}
                    onChange={(e) => setChance(Number(e.target.value))}
                  >
                    {[5, 15, 30, 50, 70, 85, 95].map((n) => (
                      <option key={n} value={n}>
                        {n}%
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}
            {mode !== "table" ? (
              <>
                <label className="block">
                  Chaos
                  <select
                    className={field}
                    value={chaos}
                    onChange={(e) => setChaos(Number(e.target.value))}
                  >
                    {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => (
                      <option key={n} value={n}>
                        Level {n}
                      </option>
                    ))}
                  </select>
                </label>
                {mode === "question" ? (
                  <p>
                    {odds}% yes · {100 - odds}% no. The outer fifth of each
                    range is exceptional. Doubles up to {chaos * 11} add a
                    twist.
                  </p>
                ) : (
                  <p>
                    {chaos * 10}% change. Roll at or below chaos on 1d10. Odd
                    alters the scene, even interrupts it.
                  </p>
                )}
              </>
            ) : (
              <>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(tables).map(([name, items]) => (
                    <Button
                      key={name}
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => setRows(items.join("\n"))}
                    >
                      {name}
                    </Button>
                  ))}
                </div>
                <label className="block">
                  Table rows
                  <textarea
                    rows={5}
                    maxLength={12100}
                    className={field}
                    value={rows}
                    onChange={(e) => setRows(e.target.value)}
                  />
                </label>
                <p>
                  {valid
                    ? "1 in " + entries.length + " per row"
                    : "Enter 2–100 rows of up to 120 characters each."}
                </p>
              </>
            )}
            <Button
              type="submit"
              variant="primary"
              disabled={!valid || write.busy}
            >
              {mode === "question"
                ? "Ask oracle"
                : mode === "scene"
                  ? "Check scene"
                  : "Roll on table"}
            </Button>
          </fieldset>
          {write.issue}
        </form>
      )}
      {history.length > 0 && (
        <div aria-live="polite" className="space-y-2">
          <p className="font-medium">Recent answers</p>
          {history.slice(0, 5).map((row, i) => (
            <Roll key={row.roll_id ?? i} result={row.result} />
          ))}
        </div>
      )}
    </section>
  )
}
