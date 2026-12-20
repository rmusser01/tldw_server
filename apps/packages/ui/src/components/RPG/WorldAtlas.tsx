import React, { useState } from "react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgSession, type Atlas } from "@/services/tldw/rpg"
import { type World } from "./solo-state"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

const tiles: Record<string, [string, number, string]> = {
  ".": ["plain", 1, "bg-emerald-100 text-emerald-900"],
  "^": ["hills", 2, "bg-amber-100 text-amber-950"],
  "~": ["river", 3, "bg-blue-100 text-blue-900"],
  "#": ["blocked", 0, "bg-slate-600 text-white"],
  "?": ["unknown", 0, "bg-slate-200 text-slate-500"]
}
type Cell = { x: number; y: number }
const coord = ({ x, y }: Cell) => [x + 1, y + 1].join(", ")
const id = ({ x, y }: Cell) => [x, y].join(",")
function Grid({
  atlas,
  route = [],
  choose
}: {
  atlas: Atlas
  route?: Cell[]
  choose?: (p: Cell) => void
}) {
  const path = new Set(route.map(id))
  return (
    <div className="space-y-2">
      <p>
        <strong>{atlas.atlas_id}</strong> · Party at {coord(atlas.position)} ·
        Total cost {atlas.cost}
      </p>
      <div className="overflow-x-auto">
        {atlas.terrain.map((line, y) => (
          <div className="flex w-max" key={y}>
            {Array.from(line).map((tile, x) => {
              const p = { x, y },
                key = id(p),
                [name, , color] = tiles[tile],
                title = coord(p) + " " + name
              const mark = atlas.marks[key]
              const symbol =
                key === id(atlas.position)
                  ? "◎"
                  : path.has(key)
                    ? "•"
                    : mark
                      ? "⚑"
                      : tile
              const style =
                "grid h-9 w-9 place-items-center border font-mono " + color
              return choose ? (
                <button
                  type="button"
                  key={x}
                  className={style}
                  title={title}
                  aria-label={title}
                  onClick={() => choose(p)}
                >
                  {symbol}
                </button>
              ) : (
                <span
                  key={x}
                  className={style}
                  title={title}
                  aria-label={title}
                >
                  {symbol}
                </span>
              )
            })}
          </div>
        ))}
      </div>
      <p>
        ◎ Party · ⚑ Waypoint · . Plain 1 · ^ Hills 2 · ~ River 3 · # Blocked · ?
        Unexplored
      </p>
      {!!atlas.route.length && (
        <p>Last route {atlas.route.map(coord).join(" → ")}</p>
      )}
      {Object.entries(atlas.marks).map(([key, m]) => (
        <p key={key}>
          <strong>{m.label}</strong> ({coord(m)}) {m.note}{" "}
          {m.public === false && " · GM only"}
        </p>
      ))}
    </div>
  )
}

export function KnownAtlas({ atlas }: { atlas: Atlas }) {
  return (
    <section
      className={panel + " text-sm break-words"}
      aria-label="Known region"
    >
      <Grid atlas={atlas} />
    </section>
  )
}

export function WorldAtlas({
  session,
  state,
  readOnly
}: {
  session: RpgSession
  state: World
  readOnly: boolean
}) {
  const atlas = state.atlas as Atlas | undefined
  const [name, setName] = useState("")
  const [terrain, setTerrain] = useState("...^\n.~..\n..##")
  const [route, plan] = useState<Cell[]>([])
  const [warning, warn] = useState("")
  const [mark, edit] = useState<Atlas["marks"][string]>()
  const write = useRpgWrite({ preserveRetryOnRefresh: true })
  const [waypointCursor, setWaypointCursor] = useState<number>()
  const staleMark = waypointCursor !== session.last_event_sequence
  const rows = terrain.trim().split("\n")
  function send(event_type: string, event_payload: World) {
    write.save(
      (key) => rpg.record(key, session, { event_type, event_payload }),
      () => {
        plan([])
        edit(undefined)
        warn("")
      }
    )
  }
  function choose(p: Cell) {
    if (!atlas) return
    warn("")
    if (mark) {
      edit(atlas.marks[id(p)] ?? { ...p, label: "", note: "", public: false })
      return
    }
    const last = route.at(-1) ?? atlas.position
    if (
      Math.abs(last.x - p.x) + Math.abs(last.y - p.y) !== 1 ||
      !tiles[atlas.terrain[p.y][p.x]][1] ||
      route.length >= 100
    ) {
      warn(
        "Choose an adjacent passable cell. Each route can have up to 100 steps."
      )
      return
    }
    plan([...route, p])
  }
  return (
    <section
      className={panel + " text-sm break-words"}
      aria-label="Regional atlas"
    >
      <h3 className={heading}>Regional atlas</h3>
      <fieldset disabled={write.busy} className="space-y-2">
        {!atlas?.terrain ? (
          !readOnly && (
            <details>
              <summary>Create an overworld</summary>
              <p>
                Start in the top left. Use . for plains, ^ for hills, ~ for
                rivers and # for walls. The region stays with this campaign when
                you continue.
              </p>
              <label>
                Region name
                <input
                  className={field}
                  maxLength={120}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </label>
              <label>
                Terrain
                <textarea
                  className={field + " font-mono"}
                  value={terrain}
                  onChange={(e) => setTerrain(e.target.value)}
                />
              </label>
              <Button
                disabled={
                  !name.trim() ||
                  rows.length < 2 ||
                  rows.length > 20 ||
                  rows[0].startsWith("#") ||
                  !rows.every(
                    (r) =>
                      /^[.~^#]{2,20}$/.test(r) && r.length === rows[0].length
                  )
                }
                onClick={() =>
                  send("atlas.set", { atlas_id: name.trim(), terrain: rows })
                }
              >
                Create atlas
              </Button>
            </details>
          )
        ) : (
          <>
            <Grid
              atlas={atlas}
              route={route}
              choose={readOnly ? undefined : choose}
            />
            {!readOnly &&
              (mark ? (
                <>
                  <p>
                    Select a cell to edit its waypoint. Editing {coord(mark)}.
                  </p>
                  <label>
                    Waypoint
                    <input
                      value={mark.label}
                      className={field}
                      maxLength={60}
                      onChange={(e) => edit({ ...mark, label: e.target.value })}
                    />
                  </label>
                  <label>
                    Annotation
                    <textarea
                      className={field}
                      value={mark.note}
                      maxLength={400}
                      onChange={(e) => edit({ ...mark, note: e.target.value })}
                    />
                  </label>
                  <label>
                    <input
                      type="checkbox"
                      checked={!!mark.public}
                      onChange={(e) =>
                        edit({ ...mark, public: e.target.checked })
                      }
                    />{" "}
                    Show once explored
                  </label>
                  {staleMark && (
                    <p role="alert">
                      The session changed. Cancel and reopen the waypoint before
                      saving.
                    </p>
                  )}
                  <Button
                    disabled={staleMark || !mark.label.trim()}
                    onClick={() =>
                      send("atlas.marked", {
                        ...mark,
                        atlas_id: atlas.atlas_id
                      })
                    }
                  >
                    Save waypoint
                  </Button>
                  <Button variant="ghost" onClick={() => edit(undefined)}>
                    Cancel waypoint
                  </Button>
                </>
              ) : (
                <>
                  <p>
                    Select adjacent cells to plot a route. Route cost{" "}
                    {route.reduce(
                      (sum, p) => sum + tiles[atlas.terrain[p.y][p.x]][1],
                      0
                    )}
                  </p>
                  <p>{route.map(coord).join(" → ")}</p>
                  <Button
                    disabled={!route.length}
                    onClick={() =>
                      send("atlas.travel", { atlas_id: atlas.atlas_id, route })
                    }
                  >
                    Travel
                  </Button>
                  <Button
                    disabled={!route.length}
                    variant="ghost"
                    onClick={() => {
                      plan(route.slice(0, -1))
                      warn("")
                    }}
                  >
                    Undo step
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => {
                      setWaypointCursor(session.last_event_sequence)
                      edit(
                        atlas.marks[id(atlas.position)] ?? {
                          ...atlas.position,
                          label: "",
                          note: "",
                          public: false
                        }
                      )
                    }}
                  >
                    Edit waypoints
                  </Button>
                </>
              ))}
          </>
        )}
        {warning && <p role="alert">{warning}</p>}
      </fieldset>
      {write.issue}
    </section>
  )
}
