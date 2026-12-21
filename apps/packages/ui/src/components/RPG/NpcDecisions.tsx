import { GenerationBlocked, useGeneration, useCampaignModel } from "./generation"
import { useEffect, useRef, useState } from "react"
import { ChevronDown } from "lucide-react"
import { Button } from "@/components/Common/Button"
import { rpg, type RpgEvent, type RpgSession } from "@/services/tldw/rpg"
import { generateIntent, npcProfile } from "./npc-agent"
import { record } from "./Roll"
import { entities, label, type World } from "./solo-state"
import { field, heading, panel, useRpgWrite } from "./workspace-data"

type Props = { session: RpgSession; state: World }

export function NpcDecisions({ session, state }: Props) {
  const [open, setOpen] = useState(false)
  const [id, select] = useState("")
  const write = useRpgWrite()
  const contacts = open
    ? entities(state.npcs).filter(
        ({ item }) =>
          (item.discovered === undefined || item.discovered === true) &&
          typeof item.name === "string" &&
          item.name.trim()
      )
    : []
  const npc = contacts.find((row) => row.id === id) ?? contacts[0]
  const profile =
    npc &&
    record(state.npc_profiles) &&
    Object.hasOwn(state.npc_profiles, npc.id)
      ? state.npc_profiles[npc.id]
      : null

  return (
    <section className={panel + " text-sm"}>
      <button
        type="button"
        className={heading}
        aria-expanded={open}
        disabled={!open && write.busy}
        onClick={() => setOpen(!open)}
      >
        <ChevronDown
          size={16}
          aria-hidden
          className={open ? "" : "-rotate-90"}
        />
        NPC decisions
      </button>
      {open &&
        (npc ? (
          <fieldset
            className="min-w-0 space-y-3"
            disabled={write.busy}
            onChange={write.clearError}
          >
            <label className="block">
              NPC
              <select
                className={field}
                value={npc.id}
                onChange={(e) => select(e.target.value)}
              >
                {contacts.map(({ id, name }) => (
                  <option key={id} value={id}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <DecisionEditor
              key={JSON.stringify([npc.id, npc.name, profile])}
              session={session}
              state={state}
              npcId={npc.id}
              profile={profile}
              save={(event, done) =>
                write.save((key) => rpg.record(key, session, event), done)
              }
            />
          </fieldset>
        ) : (
          <p>Add a known contact to the NPC codex first.</p>
        ))}
      {write.issue}
    </section>
  )
}

function DecisionEditor({
  session,
  state,
  npcId,
  profile,
  save
}: Props & {
  npcId: string
  profile: unknown
  save: (event: RpgEvent, done?: () => void) => void
}) {
  const parsed = npcProfile.safeParse(profile).data
  const saved = parsed?.npc_id === npcId ? parsed : undefined
  const last = saved && record(profile) ? profile.last_intent : null
  const [draft, setDraft] = useState<ReturnType<typeof npcProfile.parse>>(
    saved ?? {
      npc_id: npcId,
      goal: "",
      voice: "",
      memory: "",
      actions: ["speak"],
      max_tokens: 256
    }
  )
  const [direction, setDirection] = useState("")
  const { reserve } = useGeneration()
  const [model, setModel] = useCampaignModel("extraction_model")
  const [provider, setProvider] = useState("")
  const [intent, setIntent] = useState<RpgEvent>()
  const [status, setStatus] = useState<
    "idle" | "generating" | "queued" | "failed"
  >("idle")
  const request = useRef<AbortController>()
  useEffect(() => () => request.current?.abort(), [])

  const candidate = npcProfile.safeParse(draft).data
  const ready = saved && JSON.stringify(draft) === JSON.stringify(saved)
  const allowed =
    ready &&
    model.trim() &&
    model.length <= 200 &&
    provider.length <= 120 &&
    direction.trim() &&
    direction.length <= 500

  function cancel() {
    request.current?.abort()
    request.current = undefined
    setStatus("idle")
    setIntent(undefined)
  }

  async function generate() {
    if (!allowed || request.current) return
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    setIntent(undefined)
    setStatus("generating")
    try {
      const result = await generateIntent(
        session,
        state,
        {
          npcId,
          direction: direction.trim(),
          model: model.trim(),
          ...(reserve ? { reserve } : {}),
          provider: provider.trim()
        },
        signal
      )
      if (!signal.aborted) {
        setIntent(result)
        setStatus("idle")
      }
    } catch (error) {
      // A reservation failure already has an actionable campaign notice.
      if (!signal.aborted)
        setStatus(error instanceof GenerationBlocked ? "idle" : "failed")
    } finally {
      if (request.current === controller) request.current = undefined
    }
  }

  return (
    <div className="space-y-3" onChange={cancel}>
      {record(last) && (
        <p className="break-words">
          Last approved decision · {label(last.action)} · {label(last.text)}
        </p>
      )}
      <div className="grid gap-3 sm:grid-cols-2">
        {(
          [
            ["goal", "Goal", 300],
            ["voice", "Speaking style", 120]
          ] as const
        ).map(([key, title, limit]) => (
          <label key={key}>
            {title}
            <input
              className={field}
              required
              maxLength={limit}
              value={draft[key]}
              onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}
            />
          </label>
        ))}
      </div>
      <label className="block">
        Memory
        <textarea
          className={field}
          maxLength={700}
          value={draft.memory}
          onChange={(e) => setDraft({ ...draft, memory: e.target.value })}
        />
      </label>
      <div className="flex flex-wrap items-center gap-4">
        <fieldset className="flex grow flex-wrap gap-4">
          <legend className="mb-2">
            Allowed actions (choose at least one)
          </legend>
          {(["speak", "act", "wait"] as const).map((action) => (
            <label key={action}>
              <input
                type="checkbox"
                checked={draft.actions.includes(action)}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    actions: e.target.checked
                      ? [...draft.actions, action]
                      : draft.actions.filter((a) => a !== action)
                  })
                }
              />{" "}
              {action[0].toUpperCase() + action.slice(1)}
            </label>
          ))}
        </fieldset>
        <label>
          Max tokens
          <input
            className={field}
            type="number"
            min={64}
            max={512}
            placeholder="64–512"
            value={draft.max_tokens || ""}
            onChange={(e) =>
              setDraft({ ...draft, max_tokens: Number(e.target.value) })
            }
          />
        </label>
        <Button
          disabled={!candidate || !!ready}
          onClick={() =>
            candidate &&
            save({ event_type: "npc.configured", event_payload: candidate })
          }
        >
          Save profile
        </Button>
      </div>
      <p className="border-t border-border pt-3 text-text-muted">
        {ready
          ? "One draft sends the NPC’s name, goal, speaking style, memory, allowed actions and your direction to the provider. Charges may apply even if you cancel."
          : "Save the profile before drafting a decision."}
      </p>
      <fieldset className="min-w-0 space-y-3" disabled={!ready}>
        <label className="block">
          Direction
          <textarea
            className={field}
            required
            maxLength={500}
            value={direction}
            onChange={(e) => setDirection(e.target.value)}
          />
        </label>
        <div className="grid gap-3 sm:grid-cols-2">
          <label>
            Decision model
            <input
              className={field}
              required
              maxLength={200}
              value={model}
              onChange={(e) => setModel(e.target.value)}
            />
          </label>
          <label>
            Provider (optional)
            <input
              className={field}
              maxLength={120}
              value={provider}
              onChange={(e) => setProvider(e.target.value)}
            />
          </label>
        </div>
        {status === "generating" ? (
          <Button onClick={cancel}>Cancel draft</Button>
        ) : (
          <Button disabled={!allowed} onClick={generate}>
            Draft decision
          </Button>
        )}
      </fieldset>
      {status === "failed" && (
        <p role="alert">
          Could not draft a decision. Check the model and refresh the session
          before trying again.
        </p>
      )}
      {status === "queued" && <p role="status">Queued for GM review.</p>}
      {intent && (
        <>
          <p className="rounded-lg bg-surface2 p-3 whitespace-pre-wrap break-words">
            <strong>{label(intent.event_payload.action)}</strong> ·{" "}
            {label(intent.event_payload.text)}
          </p>
          <p>Only GM approval adds this decision to the session.</p>
          <Button
            variant="primary"
            onClick={() =>
              save(intent, () => {
                setIntent(undefined)
                setStatus("queued")
              })
            }
          >
            Queue for GM review
          </Button>
        </>
      )}
    </div>
  )
}
