import { useGeneration, useCampaignModel } from "./generation"
import { useEffect, useRef, useState } from "react"
import { ChevronDown } from "lucide-react"
import { Button } from "@/components/Common/Button"
import type { RpgSession } from "@/services/tldw/rpg"
import { downloadBlob } from "@/utils/download-blob"
import {
  previewEdition,
  renderEdition,
  narrateEdition,
  type EditionRow,
  type EditionFormat
} from "./edition"
import { assertCurrent } from "./publication"
import type { World } from "./solo-state"
import { field, heading, panel } from "./workspace-data"

type Props = { session: RpgSession; state: World }

export function CampaignExport({ session, state }: Props) {
  const [open, setOpen] = useState(false)
  return (
    <section className={panel + " text-sm"}>
      <button
        type="button"
        className={heading}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronDown
          size={16}
          aria-hidden
          className={open ? "" : "-rotate-90"}
        />
        Campaign export
      </button>
      {open &&
        (session.last_event_sequence > 0 ? (
          <ExportControls session={session} state={state} />
        ) : (
          <p>This session has no events to export yet.</p>
        ))}
    </section>
  )
}

function ExportControls({ session, state }: Props) {
  const head = session.last_event_sequence
  const [first, setFirst] = useState("1")
  const [last, setLast] = useState(String(head))
  const [format, setFormat] = useState<EditionFormat>("journal")
  const { reserve } = useGeneration()
  const [model, setModel] = useCampaignModel("speech_model")
  const [voice, setVoice] = useState("")
  const [rows, setRows] = useState<EditionRow[]>()
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const request = useRef<AbortController>()
  useEffect(() => () => request.current?.abort(), [])

  const start = Number(first)
  const end = Number(last)
  const valid =
    Number.isSafeInteger(start) &&
    Number.isSafeInteger(end) &&
    start >= 1 &&
    start <= end &&
    end <= head
  const audio = format === "audio"
  const preview = rows?.length ? renderEdition(rows, format) : ""

  function cancel() {
    request.current?.abort()
    request.current = undefined
    setBusy(false)
    setError("")
  }

  async function run() {
    if (!valid || request.current) return
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    setBusy(true)
    setError("")
    try {
      if (!rows?.length) {
        const result = await previewEdition(session, state, start, end, signal)
        if (!signal.aborted) setRows(result)
        return
      }
      const archive = format === "archive"
      const file = audio
        ? await narrateEdition(
            session,
            rows,
            { model, voice, ...(reserve ? { reserve } : {}) },
            signal
          )
        : new Blob([preview], {
            type: archive ? "application/json" : "text/plain;charset=utf-8"
          })
      if (signal.aborted) return
      await assertCurrent(session, signal)
      if (signal.aborted) return
      const extension = audio ? "wav" : archive ? "json" : "txt"
      downloadBlob(file, `campaign-${format}-${start}-${end}.${extension}`)
    } catch {
      if (!signal.aborted)
        setError(
          audio && rows?.length
            ? "Could not save the recording. Check the model and voice or try a shorter range."
            : "Could not export this range. Check your connection and refresh if the session changed."
        )
    } finally {
      if (!signal.aborted) {
        request.current = undefined
        setBusy(false)
      }
    }
  }

  return (
    <>
      <p>
        Choose events 1–{head} in this session. Both ends are included. Only
        scenes shared with the table and milestones released for export appear.
      </p>
      <div className="grid grid-cols-2 gap-3">
        {(
          [
            ["First event", first, setFirst],
            ["Last event", last, setLast]
          ] as const
        ).map(([label, value, update]) => (
          <label key={label}>
            {label}
            <input
              className={field}
              type="number"
              min={1}
              max={head}
              value={value}
              onChange={(event) => {
                cancel()
                setRows(undefined)
                update(event.target.value)
              }}
            />
          </label>
        ))}
      </div>
      {!valid && (
        <p role="alert">Enter whole event numbers in order from 1 to {head}.</p>
      )}
      <label className="block">
        Export format
        <select
          className={field}
          value={format}
          onChange={(event) => {
            cancel()
            setFormat(event.target.value as EditionFormat)
          }}
        >
          <option value="journal">Journal (.txt)</option>
          <option value="book">Book (.txt)</option>
          <option value="archive">Archive (.json)</option>
          <option value="audio">Narration (.wav)</option>
        </select>
      </label>
      {rows?.length === 0 && (
        <p role="status">No eligible entries in this range.</p>
      )}
      {rows && rows.length > 0 && (
        <>
          <div>
            <p className="font-medium">
              {audio ? "Narration script" : "File preview"}
            </p>
            <pre
              aria-label="Export preview"
              className="mt-1 max-h-72 overflow-auto rounded-lg bg-surface2 p-3 font-sans whitespace-pre-wrap break-words"
            >
              {preview}
            </pre>
          </div>
          {audio && (
            <>
              <div>
                <p className="font-medium">Chapter sources</p>
                <ol className="max-h-40 list-decimal overflow-auto pl-6">
                  {rows.map((row, index) => (
                    <li key={index}>
                      Event {row.sequence} · {row.attribution}
                    </li>
                  ))}
                </ol>
              </div>
              <label className="block">
                Narration model
                <input
                  className={field}
                  disabled={busy}
                  value={model}
                  onChange={(event) => setModel(event.target.value)}
                />
              </label>
              <label className="block">
                Narration voice
                <input
                  className={field}
                  disabled={busy}
                  value={voice}
                  placeholder="Server default"
                  onChange={(event) => setVoice(event.target.value)}
                />
              </label>
              <p>
                Generating sends this script to your speech provider in{" "}
                {rows.length} {rows.length === 1 ? "request" : "requests"}. You
                may be charged even if you cancel.
              </p>
            </>
          )}
        </>
      )}
      {busy ? (
        <Button onClick={cancel}>
          {preview && audio ? "Cancel narration" : "Cancel export"}
        </Button>
      ) : (
        <Button
          variant="primary"
          disabled={!valid || (!!preview && audio && !model.trim())}
          onClick={run}
        >
          {!preview
            ? "Preview export"
            : audio
              ? "Generate and download WAV"
              : "Download " + format}
        </Button>
      )}
      {error && <p role="alert">{error}</p>}
    </>
  )
}
