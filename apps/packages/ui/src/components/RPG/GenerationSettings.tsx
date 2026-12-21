import { useState, type FormEvent } from "react"
import { Button } from "@/components/Common/Button"
import type {
  GenerationConfig,
  GenerationKind,
  GenerationUsage
} from "@/services/tldw/rpg"
import { field, panel } from "./workspace-data"

type Props = {
  config: GenerationConfig
  usage: GenerationUsage
  readOnly: boolean
  save: (config: GenerationConfig) => Promise<void>
}

const categories: [GenerationKind, string][] = [
  ["narration", "Narration"],
  ["extraction", "Extraction"],
  ["imagery", "Imagery"],
  ["voice", "Voice"]
]
const models = [
  ["extraction_model", "Default extraction model"],
  ["image_backend", "Default image backend"],
  ["speech_model", "Default speech model"],
  ["transcription_model", "Default transcription model"]
] as const

const usd = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD"
})
const dollars = (cents: number) => usd.format(cents / 100)

export function GenerationSettings({ config, usage, readOnly, save }: Props) {
  const [status, setStatus] = useState<"idle" | "saving" | "saved" | "failed">(
    "idle"
  )
  const [error, setError] = useState("")
  const spent = categories.reduce(
    (sum, [kind]) => sum + (usage[kind]?.estimated_cents ?? 0),
    0
  )
  const budget = config.budget_cents
  const busy = status === "saving"

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (readOnly || busy || !event.currentTarget.checkValidity()) return
    const data = new FormData(event.currentTarget)
    const value = (name: string) => String(data.get(name) ?? "").trim()
    if (
      !value("speech_model") ||
      models.some(([name]) => value(name).length > 200)
    ) {
      setError(
        "Enter a speech model and keep each model or backend ID within 200 characters."
      )
      return
    }
    setStatus("saving")
    try {
      await save({
        extraction_model: value("extraction_model"),
        image_backend: value("image_backend"),
        speech_model: value("speech_model"),
        transcription_model: value("transcription_model"),
        rates: {
          narration: Number(value("narration")),
          extraction: Number(value("extraction")),
          imagery: Number(value("imagery")),
          voice: Number(value("voice"))
        },
        budget_cents: value("budget") === "" ? null : Number(value("budget"))
      })
      setStatus("saved")
    } catch {
      setStatus("failed")
    }
  }

  return (
    <details className={panel + " text-sm"}>
      <summary className="cursor-pointer font-semibold text-text">
        Generation settings
      </summary>
      <p className="font-medium tabular-nums">
        {dollars(spent)} estimated ·{" "}
        {budget === null
          ? "No budget limit"
          : dollars(Math.max(0, budget - spent)) + " remaining"}
      </p>
      <p className="text-text-muted">
        This campaign total includes every RPG workspace reservation, even if
        the request fails or you cancel. Actual provider charges may differ.
      </p>
      <form
        key={JSON.stringify([config, readOnly])}
        onSubmit={submit}
        onChange={() => {
          setStatus("idle")
          setError("")
        }}
      >
        <fieldset className="min-w-0 space-y-3" disabled={readOnly || busy}>
          <label className="block">
            Campaign budget (USD cents)
            <input
              name="budget"
              className={field}
              type="number"
              min={0}
              max={1_000_000_000}
              defaultValue={budget ?? ""}
              placeholder="No budget limit"
            />
          </label>
          <p className="text-text-muted">
            Leave blank for no limit. At the limit you can still play in text
            and use requests set to 0 cents, such as local models.
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            {categories.map(([kind, title]) => {
              const entry = usage[kind]
              const count = entry?.requests ?? 0
              return (
                <div className="min-w-0" key={kind}>
                  <label>
                    {title} (cents per request)
                    <input
                      className={field}
                      name={kind}
                      type="number"
                      min={0}
                      max={1_000_000}
                      required
                      defaultValue={config.rates[kind]}
                    />
                  </label>
                  <p className="mt-1 break-words text-xs text-text-muted">
                    {count} {count === 1 ? "request" : "requests"} ·{" "}
                    {dollars(entry?.estimated_cents ?? 0)}
                    {entry?.last_model && " · Last used " + entry.last_model}
                  </p>
                </div>
              )
            })}
          </div>
          <p className="text-text-muted">
            Enter your estimates in whole USD cents. Changes apply to future
            requests. Imagery covers card illustrations. Voice covers
            transcription, spoken replies and each narrated export chapter.
          </p>
          <p className="border-t border-border pt-3">
            The linked chat sets the narration model. Structured NPC actions use
            extraction. You can override the defaults below per request. Only
            the speech model is required.
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            {models.map(([name, title]) => (
              <label key={name}>
                {title}
                <input
                  name={name}
                  className={field}
                  maxLength={200}
                  required={name === "speech_model"}
                  defaultValue={config[name]}
                  placeholder={
                    name === "transcription_model"
                      ? "Audio service default"
                      : undefined
                  }
                />
              </label>
            ))}
          </div>
          {!readOnly && (
            <Button type="submit" variant="primary" loading={busy}>
              Save generation settings
            </Button>
          )}
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
      {status === "failed" && (
        <p role="alert">
          Could not save generation settings. Refresh the workspace and review
          the latest settings before retrying.
        </p>
      )}
      {status === "saved" && <p role="status">Generation settings saved.</p>}
    </details>
  )
}
