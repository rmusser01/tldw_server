import React, { useRef, useState } from "react"
import {
  BrickWall,
  EyeOff,
  Map as MapIcon,
  MountainSnow,
  Sprout,
  Waves
} from "lucide-react"
import { Button } from "@/components/Common/Button"
import {
  rpg,
  type PartyView,
  type RpgSession,
  type SceneBoard
} from "@/services/tldw/rpg"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { newUuid } from "@/utils/uuid"
import { record } from "./Roll"
import { field, heading, useRpgWrite } from "./workspace-data"

type Owner = {
  session: RpgSession
  actors: unknown
  encounter: unknown
  board: unknown
  readOnly: boolean
}
type Guest = {
  view: PartyView
  refresh: () => void
  action?: ReturnType<typeof rpg.action>
}
type Props = Owner | Guest

const tiles = {
  ".": { name: "Grass", icon: Sprout, color: "bg-lime-200 text-lime-800" },
  "~": { name: "Water", icon: Waves, color: "bg-cyan-300 text-cyan-900" },
  "^": {
    name: "Mountain",
    icon: MountainSnow,
    color: "bg-amber-200 text-amber-900"
  },
  "#": { name: "Wall", icon: BrickWall, color: "bg-slate-600 text-slate-100" }
}

function isBoard(value: unknown): value is SceneBoard {
  if (!record(value)) return false
  const { width, height, terrain, tokens } = value
  const validSize = (n: unknown): n is number =>
    typeof n === "number" && Number.isInteger(n) && n >= 3 && n <= 20
  if (!validSize(width) || !validSize(height)) return false
  return (
    typeof value.board_id === "string" &&
    typeof value.name === "string" &&
    Array.isArray(terrain) &&
    terrain.length === height &&
    terrain.every(
      (row) =>
        typeof row === "string" && row.length === width && /^[.~^#]+$/.test(row)
    ) &&
    Array.isArray(tokens) &&
    tokens.length <= 50 &&
    tokens.every(
      (t) =>
        record(t) &&
        typeof t.actor_id === "string" &&
        typeof t.label === "string" &&
        typeof t.hidden === "boolean" &&
        typeof t.x === "number" &&
        Number.isInteger(t.x) &&
        t.x >= 0 &&
        t.x < width &&
        typeof t.y === "number" &&
        Number.isInteger(t.y) &&
        t.y >= 0 &&
        t.y < height
    )
  )
}

function coordinate(x: number, y: number) {
  return String.fromCharCode(65 + x) + (y + 1)
}

const elevation = { ".": 4, "~": 1, "^": 12, "#": 16 }
const preserveDepth: React.CSSProperties = { transformStyle: "preserve-3d" }

function Grid({
  board,
  current,
  choose,
  selected,
  allowDepth = false
}: {
  board: SceneBoard
  current: string | null
  choose?: (x: number, y: number) => void
  selected?: string
  allowDepth?: boolean
}) {
  const { width, height } = board
  const [supported, setSupported] = useState(false)
  const [raised, setRaised] = useState(false)
  const [angle, setAngle] = useState(35)
  const small = width <= 12 && height <= 12
  React.useEffect(() => {
    setSupported(
      typeof CSS !== "undefined" &&
        !!CSS.supports?.("transform-style", "preserve-3d") &&
        CSS.supports("transform", "perspective(2400px) rotateX(35deg)")
    )
  }, [])
  const available = allowDepth && small && supported
  const depth = available && raised
  const grid = useRef<HTMLDivElement>(null)
  const [focus, setFocus] = useState(0)
  const tabStop = Math.min(focus, width * height - 1)
  return (
    <>
      {available ? (
        <div className="flex flex-wrap items-center gap-3">
          <Button
            size="sm"
            aria-pressed={depth}
            variant={depth ? "primary" : "outline"}
            onClick={() => setRaised(!raised)}
          >
            3D view
          </Button>
          {depth && (
            <label className="flex items-center gap-2 text-xs">
              Viewing angle
              <input
                type="range"
                aria-label="Viewing angle"
                min={20}
                max={50}
                step={5}
                value={angle}
                aria-valuetext={angle + " degrees"}
                onChange={(e) => setAngle(e.target.valueAsNumber)}
              />
              <span aria-hidden>{angle}°</span>
            </label>
          )}
        </div>
      ) : allowDepth && !small ? (
        <p className="text-xs text-text-muted">
          3D view is available on maps up to 12 × 12. This map uses 2D.
        </p>
      ) : null}
      <div
        className="mx-auto overflow-auto rounded-lg border-2 border-slate-700 bg-slate-700"
        style={{
          maxWidth: width * 66 + 4,
          ...(depth && {
            padding: "22px 6% 12px",
            background: "radial-gradient(ellipse at center, #475569, #0f172a)"
          })
        }}
      >
        <div
          role="grid"
          aria-label={board.name || "Map draft"}
          aria-readonly={!choose}
          ref={grid}
          className="space-y-px"
          style={{
            minWidth: width * (depth ? 42 : 30),
            ...(depth && {
              ...preserveDepth,
              transform: "perspective(2400px) rotateX(" + angle + "deg)",
              boxShadow: "0 18px 26px rgb(0 0 0 / 35%)"
            })
          }}
        >
          {board.terrain.map((row, y) => (
            <div
              key={y}
              role="row"
              className="flex gap-px"
              style={depth ? preserveDepth : undefined}
            >
              {Array.from(row, (code, x) => {
                const index = y * width + x
                const {
                  name,
                  icon: Icon,
                  color
                } = tiles[code as keyof typeof tiles]
                const rise = elevation[code as keyof typeof elevation]
                const stack = board.tokens.filter((t) => t.x === x && t.y === y)
                const active = stack.find((t) => t.actor_id === current)
                const moving = stack.find((t) => t.actor_id === selected)
                const top = moving ?? active ?? stack[0]
                const label = [
                  coordinate(x, y),
                  name,
                  ...stack.map(
                    (t) =>
                      t.label +
                      (t.hidden ? " (hidden)" : "") +
                      (t === active ? " (current turn)" : "")
                  )
                ].join(", ")
                return (
                  <button
                    key={x}
                    type="button"
                    role="gridcell"
                    title={label}
                    aria-label={label}
                    aria-selected={!!moving}
                    tabIndex={tabStop === index ? 0 : -1}
                    onFocus={() => setFocus(index)}
                    onClick={() => choose?.(x, y)}
                    onKeyDown={(e) => {
                      const targets: Record<string, number> = {
                        ArrowDown: y === height - 1 ? index : index + width,
                        ArrowUp: y === 0 ? index : index - width,
                        ArrowLeft: x === 0 ? index : index - 1,
                        ArrowRight: x === width - 1 ? index : index + 1,
                        Home: index - x,
                        End: index - x + width - 1
                      }
                      if (!Object.hasOwn(targets, e.key)) return
                      e.preventDefault()
                      const cells = grid.current?.querySelectorAll("button")
                      cells?.[targets[e.key]]?.focus()
                    }}
                    style={
                      depth
                        ? {
                            ...preserveDepth,
                            transform: "translateZ(" + rise + "px)"
                          }
                        : undefined
                    }
                    className={
                      "relative grid aspect-square min-w-0 flex-1 place-items-center bg-gradient-to-br from-white/20 to-black/10 focus-visible:z-10 focus-visible:outline focus-visible:-outline-offset-4 focus-visible:outline-indigo-600 " +
                      color +
                      (depth
                        ? " overflow-visible hover:ring-2 hover:ring-inset hover:ring-indigo-600"
                        : " overflow-hidden") +
                      (choose ? " cursor-pointer" : " cursor-default") +
                      (choose && !depth ? " hover:brightness-110" : "")
                    }
                  >
                    {depth && (
                      <span
                        aria-hidden
                        className={
                          "pointer-events-none absolute inset-x-0 top-full origin-top brightness-50 " +
                          color
                        }
                        style={{ height: rise, transform: "rotateX(-90deg)" }}
                      />
                    )}
                    <Icon
                      aria-hidden
                      className={
                        code === "."
                          ? "absolute h-1/3 w-1/3 opacity-30"
                          : "absolute h-3/5 w-3/5 opacity-75"
                      }
                    />
                    {top && (
                      <span
                        aria-hidden
                        style={
                          depth
                            ? {
                                transform:
                                  "translateZ(10px) rotateX(-" +
                                  angle / 2 +
                                  "deg)",
                                boxShadow:
                                  "0 3px 0 #475569, 0 6px 0 #1e293b, 0 10px 6px rgb(0 0 0 / 40%)"
                              }
                            : undefined
                        }
                        className={
                          "absolute inset-[12%] grid place-items-center rounded-full border-2 text-xs font-bold text-white shadow-md " +
                          (active
                            ? "border-amber-300 bg-amber-950"
                            : "border-white bg-slate-800") +
                          (moving ? " ring-2 ring-indigo-500" : "")
                        }
                      >
                        {Array.from(top.label)[0]?.toUpperCase()}
                        {top.hidden && (
                          <EyeOff
                            size={13}
                            className="absolute -bottom-1 -left-1 rounded-full bg-slate-800"
                          />
                        )}
                        {stack.length > 1 && (
                          <span className="absolute -right-1 -top-1 rounded-full bg-indigo-700 px-1 text-[10px] leading-3">
                            {stack.length}
                          </span>
                        )}
                      </span>
                    )}
                  </button>
                )
              })}
            </div>
          ))}
        </div>
      </div>
    </>
  )
}

export function TabletopScene(props: Props) {
  const guest = "view" in props
  const raw = guest ? props.view.board : props.board
  const board = isBoard(raw) ? raw : null
  // An empty owner snapshot has board = {}, older sessions may omit it.
  if (!board && raw != null && !(record(raw) && Object.keys(raw).length === 0))
    return <p role="alert">The saved map could not be read.</p>
  if (!board && (guest || props.readOnly)) return null
  const current = guest
    ? props.view.current
    : record(props.encounter) &&
        props.encounter.active === true &&
        typeof props.encounter.current === "string"
      ? props.encounter.current
      : null
  const identity = guest
    ? "shared-" + props.view.owner_id + "-" + props.view.session_id
    : "gm-" + props.session.id
  return (
    <section
      aria-label="Tabletop"
      className="min-w-0 space-y-2 text-sm [overflow-wrap:anywhere]"
    >
      <Scene key={identity} access={props} board={board} current={current} />
    </section>
  )
}

type SceneProps = {
  board: SceneBoard | null
  current: string | null
  access: Props
}
function Scene({ access, board, current }: SceneProps) {
  const write = useRpgWrite()
  const [editing, edit] = useState(false)
  const [selection, select] = useState("")
  const mounted = useRef(true)
  React.useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  const locked =
    "view" in access
      ? access.view.tactical
      : record(access.encounter) &&
        access.encounter.active === true &&
        access.encounter.tactical === true
  const owner =
    "session" in access && !access.readOnly && !locked ? access : null
  if (editing && owner)
    return (
      <MapEditor
        owner={owner}
        current={current}
        saved={board}
        close={() => edit(false)}
      />
    )
  const tokens = (board?.tokens ?? []).filter(
    (t) => !("view" in access) || !t.hidden
  )
  const movable = tokens.filter((t) => {
    if (locked) return false
    if ("session" in access) return !access.readOnly
    const { view } = access
    return (
      view.role === "player" &&
      view.actor_ids.includes(t.actor_id) &&
      Object.hasOwn(view.actors, t.actor_id) &&
      (view.round == null || view.current === t.actor_id)
    )
  })
  const selected = movable.find((t) => t.actor_id === selection)
  function choose(x: number, y: number) {
    if (write.busy || !board) return
    if (!selected) {
      const target = movable.find((t) => t.x === x && t.y === y)
      if (target) select(target.actor_id)
      return
    }
    select("")
    if (selected.x === x && selected.y === y) return
    const actor_id = selected.actor_id
    const revision = getAuthConnectionRevision()
    write.save(async (key) => {
      if ("view" in access) {
        // Wait for our own post, never rebase a move onto an unseen third-party edit.
        let view = access.view
        if (access.action) {
          const receipt = await access.action.catch(() => null)
          if (
            !receipt ||
            !mounted.current ||
            revision !== getAuthConnectionRevision()
          )
            return
          if (receipt.sequence_number > view.last_event_sequence) {
            view = { ...view, last_event_sequence: receipt.sequence_number }
          }
        }
        try {
          await rpg.move(key, view, actor_id, x, y)
        } catch (error) {
          if (record(error) && [401, 403, 404].includes(Number(error.status)))
            access.refresh()
          throw error
        }
      } else {
        await rpg.record(key, access.session, {
          event_type: "board.moved",
          event_payload: { board_id: board.board_id, actor_id, x, y }
        })
      }
    })
  }
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className={heading}>
          <MapIcon size={16} aria-hidden />
          {board?.name ?? "Tabletop"}
        </h4>
        {owner && (
          <Button
            size="sm"
            variant="outline"
            disabled={write.busy}
            onClick={() => {
              select("")
              write.clearError()
              edit(true)
            }}
          >
            {board ? "Edit map" : "Create map"}
          </Button>
        )}
      </div>
      {board && (
        <>
          <div className="flex flex-wrap gap-1">
            {tokens.map((token) => {
              const { actor_id, label, x, y } = token
              const text = (
                <>
                  {label} · {coordinate(x, y)}
                  {token.hidden && " · hidden"}
                  {actor_id === current && " · current turn"}
                </>
              )
              return movable.includes(token) ? (
                <Button
                  key={actor_id}
                  size="sm"
                  disabled={write.busy}
                  ariaLabel={"Move " + label}
                  variant={token === selected ? "primary" : "outline"}
                  aria-pressed={token === selected}
                  onClick={() => select(token === selected ? "" : actor_id)}
                >
                  {text}
                </Button>
              ) : (
                <span
                  className="rounded-md bg-surface2 px-2 py-1 text-xs"
                  key={actor_id}
                >
                  {text}
                </span>
              )
            })}
          </div>
          {movable.length > 0 && (
            <p role="status" className="text-xs text-text-muted">
              {selected
                ? "Choose a square for " + selected.label + "."
                : "Select a token to move."}{" "}
              Use arrow keys and Enter on the map.
            </p>
          )}
          <Grid
            key={board.board_id}
            allowDepth
            board={{ ...board, tokens }}
            current={current}
            selected={selected?.actor_id}
            choose={movable.length && !write.busy ? choose : undefined}
          />
        </>
      )}
      {write.issue}
    </>
  )
}

function MapEditor({
  owner,
  current,
  saved,
  close
}: {
  owner: Owner
  current: string | null
  saved: SceneBoard | null
  close: () => void
}) {
  const write = useRpgWrite()
  const [original] = useState(saved)
  const [board, set] = useState<SceneBoard>(
    () =>
      saved ?? {
        board_id: newUuid(),
        name: "",
        width: 8,
        height: 6,
        terrain: Array(6).fill("........"),
        tokens: []
      }
  )
  const [brush, paint] = useState(".")
  const [actorId, place] = useState("")
  const actors = new Map<string, string>()
  for (const [id, actor] of Object.entries(
    record(owner.actors) ? owner.actors : {}
  )) {
    if (record(actor))
      actors.set(
        id,
        typeof actor.name === "string" && actor.name.trim()
          ? actor.name.trim()
          : id
      )
  }
  const { width, height, tokens, terrain } = board
  // Unrelated events may advance the session cursor while the GM paints.
  const changed = JSON.stringify(original) !== JSON.stringify(saved)
  const valid =
    !!board.name.trim() &&
    !changed &&
    tokens.every((t) => actors.has(t.actor_id))
  function choose(x: number, y: number) {
    if (!actorId) {
      const next = [...terrain]
      next[y] = next[y].slice(0, x) + brush + next[y].slice(x + 1)
      set({ ...board, terrain: next })
      return
    }
    const name = actors.get(actorId)
    if (!name) return
    const existing = tokens.find((t) => t.actor_id === actorId)
    if (existing) {
      set({
        ...board,
        tokens: tokens.map((t) => (t === existing ? { ...t, x, y } : t))
      })
    } else if (tokens.length < 50) {
      const label = Array.from(name).slice(0, 40).join("").trim()
      set({
        ...board,
        tokens: [...tokens, { actor_id: actorId, label, x, y, hidden: false }]
      })
    }
  }
  return (
    <>
      <fieldset className="min-w-0 space-y-2" disabled={write.busy}>
        <legend className={heading}>Map editor</legend>
        <label className="block">
          Map name
          <input
            className={field}
            maxLength={80}
            required
            value={board.name}
            onChange={(e) => set({ ...board, name: e.target.value })}
          />
        </label>
        <div className="grid grid-cols-2 gap-2">
          {(["width", "height"] as const).map((axis) => (
            <label key={axis}>
              {axis === "width" ? "Columns" : "Rows"}
              <select
                className={field}
                value={board[axis]}
                onChange={(e) => {
                  const size = Number(e.target.value)
                  const w = axis === "width" ? size : width
                  const h = axis === "height" ? size : height
                  set({
                    ...board,
                    width: w,
                    height: h,
                    terrain: Array.from({ length: h }, (_, i) =>
                      (terrain[i] ?? "").slice(0, w).padEnd(w, ".")
                    )
                  })
                }}
              >
                {Array.from({ length: 18 }, (_, i) => i + 3).map((n) => (
                  <option
                    key={n}
                    disabled={tokens.some(
                      (t) => (axis === "width" ? t.x : t.y) >= n
                    )}
                  >
                    {n}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>
        <div
          role="group"
          aria-label="Paint terrain"
          className="flex flex-wrap gap-1"
        >
          {Object.entries(tiles).map(([key, { name, icon: Icon }]) => {
            const active = !actorId && key === brush
            return (
              <Button
                key={key}
                size="sm"
                aria-pressed={active}
                variant={active ? "primary" : "outline"}
                onClick={() => {
                  paint(key)
                  place("")
                }}
              >
                <Icon size={15} aria-hidden />
                {name}
              </Button>
            )
          })}
        </div>
        {actors.size > 0 ? (
          <label className="block">
            Place token
            <select
              className={field}
              value={actorId}
              onChange={(e) => place(e.target.value)}
            >
              <option value="">Paint terrain</option>
              {[...actors].map(([id, name]) => (
                <option
                  value={id}
                  key={id}
                  disabled={
                    tokens.length >= 50 &&
                    !tokens.some((t) => t.actor_id === id)
                  }
                >
                  {name} ({id})
                </option>
              ))}
            </select>
          </label>
        ) : (
          <p>Add a character to place tokens.</p>
        )}
        <p className="text-xs text-text-muted">
          Choose a square to{" "}
          {actorId ? "place " + actors.get(actorId) : "paint terrain"}. Use
          arrow keys and Enter.
        </p>
        <Grid
          board={board}
          current={current}
          selected={actorId}
          choose={choose}
        />
        {tokens.map((token) => (
          <div
            className="flex flex-wrap items-center gap-1"
            key={token.actor_id}
          >
            <span className="mr-auto">
              {token.label} · {coordinate(token.x, token.y)}
              {token.hidden && " · hidden"}
            </span>
            <Button
              size="sm"
              variant="outline"
              ariaLabel={(token.hidden ? "Reveal " : "Hide ") + token.label}
              onClick={() =>
                set({
                  ...board,
                  tokens: tokens.map((t) =>
                    t === token ? { ...t, hidden: !t.hidden } : t
                  )
                })
              }
            >
              {token.hidden ? "Reveal" : "Hide"}
            </Button>
            <Button
              size="sm"
              variant="ghost"
              ariaLabel={"Remove " + token.label}
              onClick={() =>
                set({ ...board, tokens: tokens.filter((t) => t !== token) })
              }
            >
              Remove
            </Button>
          </div>
        ))}
        {changed && (
          <p role="alert">
            The map changed. Discard this draft to see the latest positions.
          </p>
        )}
        {tokens.some((t) => !actors.has(t.actor_id)) && (
          <p role="alert">
            Remove tokens for missing characters before saving.
          </p>
        )}
        <div className="flex flex-wrap gap-2">
          <Button
            size="sm"
            variant="primary"
            disabled={!valid}
            onClick={() =>
              write.save(
                (key) =>
                  rpg.record(key, owner.session, {
                    event_type: "board.set",
                    event_payload: { ...board, name: board.name.trim() }
                  }),
                close
              )
            }
          >
            Save map
          </Button>
          <Button size="sm" variant="ghost" onClick={close}>
            Discard draft
          </Button>
        </div>
      </fieldset>
      {write.issue}
    </>
  )
}
