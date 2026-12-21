import { useGeneration, useCampaignModel } from "./generation"
import { useEffect, useRef, useState } from "react"
import { ChevronDown } from "lucide-react"
import { Button } from "@/components/Common/Button"
import {
  loadServicePromptSnapshot,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import { tldwClient, type ImageBackend } from "@/services/tldw/TldwApiClient"
import type { RpgSession } from "@/services/tldw/rpg"
import { downloadBlob } from "@/utils/download-blob"
import { validateAndCreateImageDataUrl } from "@/utils/image-utils"
import { assertCurrent, cardSources, type CardSource } from "./publication"
import type { World } from "./solo-state"
import { field, heading, panel } from "./workspace-data"

type Card = { session: RpgSession; source: CardSource }

export function MilestoneCards({
  session,
  state
}: {
  session: RpgSession
  state: World
}) {
  const [open, setOpen] = useState(false)
  const [id, select] = useState("")
  const sources = open ? cardSources(state) : []
  const source = sources.find((row) => row.id === id) ?? sources[0]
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
        Milestone cards
      </button>
      {open &&
        (source ? (
          <>
            <label className="block">
              Card source
              <select
                className={field}
                value={source.id}
                onChange={(event) => select(event.target.value)}
              >
                {sources.map((row) => (
                  <option key={row.id} value={row.id}>
                    {row.kind} · {row.attribution}
                  </option>
                ))}
              </select>
            </label>
            <CardPreview
              key={JSON.stringify(source)}
              session={session}
              source={source}
            />
          </>
        ) : (
          <p>
            Share a scene with the table or release a milestone to create a
            card.
          </p>
        ))}
    </section>
  )
}

function CardPreview({ session, source }: Card) {
  const [illustrate, setIllustrate] = useState(false)
  return (
    <div className="space-y-3">
      <p className="rounded-lg bg-surface2 p-3 whitespace-pre-wrap break-words">
        {source.text}
      </p>
      <div className="flex flex-wrap gap-2">
        <DownloadCard session={session} source={source} />
        <Button
          aria-expanded={illustrate}
          onClick={() => setIllustrate(!illustrate)}
        >
          {illustrate ? "Close illustration" : "Illustrate card"}
        </Button>
      </div>
      {illustrate && <Illustration session={session} source={source} />}
    </div>
  )
}

function DownloadCard({ session, source, image }: Card & { image?: string }) {
  const request = useRef<AbortController>()
  const [failed, setFailed] = useState(false)
  useEffect(
    () => () => {
      request.current?.abort()
      request.current = undefined
    },
    [image]
  )
  async function save() {
    if (request.current) return
    const controller = new AbortController()
    request.current = controller
    setFailed(false)
    try {
      await assertCurrent(session, controller.signal)
      if (controller.signal.aborted) return
      const caption =
        source.kind + " · " + source.attribution + "\n\n" + source.text
      if (!image) {
        downloadBlob(
          new Blob([caption], { type: "text/plain;charset=utf-8" }),
          "card.txt"
        )
        return
      }
      // Escape the caption as text. Only a validated, inline PNG goes into the card.
      const text = document.createElement("p")
      text.textContent = caption
      const html = `<!doctype html><meta charset="utf-8"><title>Milestone card</title>
        <style>body{max-width:36rem;margin:2rem auto;padding:1rem;font:1.2rem/1.5 Georgia,serif}img{width:100%}p{white-space:pre-wrap;overflow-wrap:anywhere}</style>
        <img alt="Card illustration" src="${image}">${text.outerHTML}`
      downloadBlob(
        new Blob([html], { type: "text/html;charset=utf-8" }),
        "card.html"
      )
    } catch {
      if (!controller.signal.aborted) setFailed(true)
    } finally {
      if (request.current === controller) request.current = undefined
    }
  }
  return (
    <>
      <Button variant="outline" onClick={save}>
        {image ? "Download illustrated card" : "Download text card"}
      </Button>
      {failed && (
        <p role="alert">
          Could not save the card. Refresh the session and review its source.
        </p>
      )}
    </>
  )
}

type Provider = { scope: ServicePromptSnapshot; models: ImageBackend[] }

function Illustration({ session, source }: Card) {
  const [provider, setProvider] = useState<Provider | null>()
  const { reserve } = useGeneration()
  const [backend, choose] = useCampaignModel("image_backend")
  const [approvedBackend, approve] = useState<string>()
  const approved = approvedBackend === backend
  const configured = provider?.models.some((model) => model.id === backend)
  const [busy, setBusy] = useState(false)
  const [image, setImage] = useState("")
  const [error, setError] = useState("")
  const request = useRef<AbortController>()
  const prompt =
    // Match the file adapter's spacing and give explicit composition guidance
    // so auto-refinement leaves the approved text unchanged even for a single word.
    "Paint a storybook illustration of this adventure moment with natural lighting, a clear composition and no lettering. " +
    source.text.replace(/\p{White_Space}+/gu, " ").trim()

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let scope: ServicePromptSnapshot | undefined
    function invalidate() {
      request.current?.abort()
      setProvider(null)
    }
    async function connect() {
      scope = await loadServicePromptSnapshot([], { signal })
      if (signal.aborted || scope.scopeSignal.aborted) {
        scope.release()
        if (!signal.aborted) invalidate()
        return
      }
      scope.scopeSignal.addEventListener("abort", invalidate)
      const models = (await tldwClient.getImageBackends()).filter(
        (model) =>
          model.is_configured &&
          model.id &&
          (!model.supported_formats?.length ||
            model.supported_formats.includes("png"))
      )
      if (!signal.aborted && !scope.scopeSignal.aborted)
        setProvider(models.length ? { scope, models } : null)
    }
    connect().catch(() => {
      if (!signal.aborted) invalidate()
    })
    return () => {
      scope?.scopeSignal.removeEventListener("abort", invalidate)
      controller.abort()
      scope?.release()
      request.current?.abort()
    }
  }, [])

  function cancel() {
    request.current?.abort()
    request.current = undefined
    setBusy(false)
  }

  const allowed = configured && approved && !busy
  async function generate() {
    if (
      !allowed ||
      !provider ||
      provider.scope.scopeSignal.aborted ||
      request.current
    )
      return
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    setBusy(true)
    approve(undefined)
    setError("")
    try {
      await assertCurrent(session, signal)
      if (signal.aborted) return
      if (reserve) {
        await reserve("imagery", backend, signal)
        await assertCurrent(session, signal)
      }
      signal.throwIfAborted()
      const result = await tldwClient.createImageArtifact(
        { backend, prompt, persist: false, format: "png" },
        { requestScope: provider.scope.requestScope, signal }
      )
      if (signal.aborted) return
      const output = result.artifact?.export
      const url = validateAndCreateImageDataUrl(output?.content_b64)
      if (
        !url.startsWith("data:image/png;base64,") ||
        (output?.content_type && output.content_type !== "image/png")
      )
        throw new Error("Expected inline PNG")
      await assertCurrent(session, signal)
      if (!signal.aborted) setImage(url)
    } catch {
      if (!signal.aborted)
        setError(
          "Could not illustrate this card. Check your provider and refresh the session before trying again."
        )
    } finally {
      if (!signal.aborted) {
        request.current = undefined
        setBusy(false)
      }
    }
  }

  if (provider === undefined)
    return <p role="status">Checking image backends…</p>
  if (!provider)
    return (
      <p role="alert">
        No configured PNG image backend is available. You can still download the
        text card.
      </p>
    )
  return (
    <div className="space-y-3">
      <label className="block">
        Image prompt
        <textarea className={field} rows={4} value={prompt} readOnly />
      </label>
      <label className="block">
        Image backend
        <select
          className={field}
          value={backend}
          disabled={busy}
          onChange={(event) => {
            choose(event.target.value)
            approve(undefined)
          }}
        >
          <option value="">Choose a backend</option>
          {provider.models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </label>
      <label className="block">
        <input
          type="checkbox"
          checked={approved}
          disabled={!configured || busy}
          onChange={(event) =>
            approve(event.target.checked ? backend : undefined)
          }
        />{" "}
        I approve sending this prompt for one image. The provider may charge me
        even if I cancel.
      </label>
      {busy ? (
        <Button onClick={cancel}>Cancel generation</Button>
      ) : (
        <Button variant="primary" disabled={!allowed} onClick={generate}>
          Generate image
        </Button>
      )}
      {error && <p role="alert">{error}</p>}
      {image && (
        <>
          <img
            className="max-h-96 max-w-full rounded-lg"
            src={image}
            alt="Card illustration"
            onError={() => {
              setImage("")
              setError(
                "Could not display this image. The text card is still available."
              )
            }}
          />
          <DownloadCard session={session} source={source} image={image} />
        </>
      )}
    </div>
  )
}
