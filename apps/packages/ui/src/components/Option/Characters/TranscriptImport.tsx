import React from "react"
import { Button, Modal } from "antd"
import { Link } from "react-router-dom"
import { buildServerChatPath } from "@/hooks/chat/server-chat-route"
import { useVerifiedChatOwner } from "@/hooks/useChatDraftOwner"
import {
  getCanonicalModelKey,
  getModelId,
  getModelProvider,
  isConfiguredUsableModel,
  type ModelSelectorDescriptor
} from "@/hooks/playground/modelSelectorUtils"
import {
  importCharacterTranscript,
  type CharacterTranscriptCopy
} from "@/services/tldw/domains/characters"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import {
  inspectTranscript,
  makeTranscriptCopy,
  type TranscriptPreview
} from "./sillytavern-transcript"
import { MAX_IMPORT_FILE_BYTES } from "./utils"

type Props = {
  models: ModelSelectorDescriptor[]
  autoOpen?: boolean
  onSaved: (isCurrent: () => boolean) => void
}
const inputClass = "block w-full rounded-md border border-border bg-surface px-2 py-1.5 text-text"

function reviewError(error: unknown) {
  return sanitizeServerErrorMessage(error, "Unable to complete this import.")
}

function TranscriptReview({
  models,
  requestScope,
  isCurrent,
  onSaved,
  saving,
  setSaving
}: Pick<Props, "models" | "onSaved"> & {
  saving: boolean
  setSaving: (busy: boolean) => void
  requestScope: ServicePromptRequestScope
  isCurrent: () => boolean
}) {
  const [characters, setCharacters] = React.useState<{ id: number; name: string }[]>([])
  const [characterId, setCharacterId] = React.useState("")
  const [modelKey, setModelKey] = React.useState("")
  const [title, setTitle] = React.useState("")
  const [preview, setPreview] = React.useState<TranscriptPreview>()
  const [reviewed, setReviewed] = React.useState(false)
  const [reading, setReading] = React.useState(false)
  const [page, setPage] = React.useState(0)
  const [warningLimit, setWarningLimit] = React.useState(20)
  const [error, setError] = React.useState("")
  const [saved, setSaved] = React.useState("")
  const loadingFile = React.useRef<FileReader | null>(null)
  const inFlight = React.useRef<AbortController | null>(null)
  const pendingCopy = React.useRef<CharacterTranscriptCopy | null>(null)
  const [charactersReady, setCharactersReady] = React.useState(false)
  const [reload, setReload] = React.useState(0)
  const character = characters.find((row) => String(row.id) === characterId)
  const modelChoices = models.filter(
    (model) => isConfiguredUsableModel(model) && getModelProvider(model) !== "other"
  )
  const model = modelChoices.find((item) => getCanonicalModelKey(item) === modelKey)

  React.useEffect(() => {
    const controller = new AbortController()
    setCharactersReady(false)
    void tldwClient
      .listAllCharacters({ signal: controller.signal, requestScope })
      .then((rows) => {
        if (!controller.signal.aborted && isCurrent()) {
          setCharacters(
            rows.filter(
              (row) =>
                Number.isSafeInteger(Number(row?.id)) &&
                Number(row.id) > 0 &&
                typeof row.name === "string"
            )
          )
          setCharactersReady(true)
        }
      })
      .catch((reason) => {
        if (!controller.signal.aborted && isCurrent())
          setError("Could not load the characters. " + reviewError(reason))
      })
    return () => controller.abort()
  }, [requestScope, isCurrent, reload])
  React.useEffect(
    () => () => {
      loadingFile.current?.abort()
      inFlight.current?.abort()
    },
    []
  )

  function resetReview() {
    setReviewed(false)
    setError("")
    pendingCopy.current = null
  }

  function load(file?: File) {
    loadingFile.current?.abort()
    resetReview()
    setPreview(undefined)
    setReading(false)
    setPage(0)
    setWarningLimit(20)
    if (!file || !isCurrent()) return
    if (file.size > MAX_IMPORT_FILE_BYTES) {
      setError("Choose a JSONL transcript up to " + MAX_IMPORT_FILE_BYTES / 1024 / 1024 + " MB.")
      return
    }
    setTitle(file.name.replace(/\.jsonl$/i, "") || "Imported scene")
    const reader = new FileReader()
    loadingFile.current = reader
    reader.onerror = () => {
      if (loadingFile.current === reader && isCurrent())
        setError("Could not read this file. Choose it again.")
    }
    reader.onload = () => {
      if (!isCurrent() || loadingFile.current !== reader) return
      try {
        setPreview(inspectTranscript(String(reader.result)))
      } catch (reason) {
        setError(reviewError(reason))
      }
    }
    reader.readAsText(file)
  }

  async function save() {
    if (
      !isCurrent() ||
      !preview ||
      !character ||
      !model ||
      !title.trim() ||
      !reviewed ||
      inFlight.current ||
      saved
    )
      return
    const controller = new AbortController()
    inFlight.current = controller
    setSaving(true)
    setError("")
    try {
      const copy =
        pendingCopy.current ??
        makeTranscriptCopy(preview, title.trim(), Number(character.id), {
          provider: model.provider || getModelProvider(model),
          model: getModelId(model)
        })
      pendingCopy.current = copy
      const reply = await importCharacterTranscript(copy, requestScope, controller.signal)
      if (!isCurrent() || controller.signal.aborted) return
      if (
        reply?.id !== copy.id ||
        reply.character_id !== copy.character_id ||
        reply.resume_eligible !== true ||
        reply.tail?.message_id !== copy.messages.at(-1)?.id
      ) {
        throw new Error(
          "The server did not confirm the character and final reply. Check this account’s chat history before starting another copy."
        )
      }
      setSaved(reply.id)
      onSaved(isCurrent)
    } catch (reason) {
      if (isCurrent() && !controller.signal.aborted)
        setError(
          "Import unconfirmed. Retry this copy with the same settings. " + reviewError(reason)
        )
    } finally {
      inFlight.current = null
      if (!controller.signal.aborted && isCurrent()) setSaving(false)
    }
  }

  if (saved)
    return (
      <div className="space-y-3">
        <p>
          Saved “{title}” with {character?.name} in your chat history.
        </p>
        <Link className="text-primary underline" to={buildServerChatPath(saved)}>
          Open imported chat
        </Link>
        <p>
          To remove this copy, use Move to trash in chat history. Your original export stays
          unchanged.
        </p>
      </div>
    )
  const last = preview?.turns.at(-1)
  const alternativeCount = preview?.turns.reduce((n, turn) => n + turn.alternatives.length, 0) ?? 0
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label>
          Character for this copy
          <select
            className={inputClass}
            disabled={saving}
            value={characterId}
            onChange={(event) => {
              resetReview()
              setCharacterId(event.target.value)
            }}
          >
            <option value="">Choose a character</option>
            {characters.map((row) => (
              <option value={row.id} key={row.id}>
                {row.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Model for future replies
          <select
            className={inputClass}
            disabled={saving}
            value={modelKey}
            onChange={(event) => {
              resetReview()
              setModelKey(event.target.value)
            }}
          >
            <option value="">Choose a model</option>
            {modelChoices.map((row) => (
              <option value={getCanonicalModelKey(row)} key={getCanonicalModelKey(row)}>
                {getModelId(row)} ({getModelProvider(row)})
              </option>
            ))}
          </select>
        </label>
      </div>
      {charactersReady && !characters.length && (
        <p>Create or import a character card in Characters first.</p>
      )}
      {!charactersReady && error && (
        <Button
          onClick={() => {
            setReload((n) => n + 1)
            setError("")
          }}
        >
          Reload characters
        </Button>
      )}
      {!modelChoices.length && (
        <p>Configure a chat model on this server to continue the imported scene.</p>
      )}
      <label className="block">
        SillyTavern JSONL file
        <input
          className="block"
          disabled={saving}
          type="file"
          accept=".jsonl,application/x-ndjson"
          onChange={(event) => load(event.target.files?.[0])}
        />
      </label>
      {error && (
        <p role="alert" className="text-danger">
          {error}
        </p>
      )}
      {preview && last && (
        <div className="space-y-3">
          <label className="block">
            Name for this copy
            <input
              className={inputClass}
              disabled={saving}
              value={title}
              onChange={(event) => {
                resetReview()
                setTitle(event.target.value)
              }}
            />
          </label>
          <p>
            Character “{preview.character}” maps to {character?.name || "the character you choose"}.
            Future replies use the selected card and model.
          </p>
          <p>
            Player “{preview.player}” maps to the user role and supplies the name for future{" "}
            {"{{user}}"} placeholders.
          </p>
          <p>
            This saved character chat continues with one AI speaker. Live scene edits and speaker
            switching are unavailable here.
          </p>
          <p>
            {preview.turns.length} visible turns · {alternativeCount} alternate{" "}
            {alternativeCount === 1 ? "reply" : "replies"}
          </p>
          <div>
            <p className="font-medium">
              Resume after {last.role === "assistant" ? preview.character : preview.player}
            </p>
            <blockquote className="max-h-32 overflow-auto whitespace-pre-wrap break-words border-l-2 border-border pl-3">
              {last.text}
            </blockquote>
          </div>
          <Button aria-expanded={reading} onClick={() => setReading(!reading)}>
            {reading ? "Hide transcript" : "Read transcript"}
          </Button>
          {reading && (
            <div className="space-y-2">
              <ol start={page * 20 + 1} className="max-h-64 space-y-3 overflow-auto">
                {preview.turns.slice(page * 20, (page + 1) * 20).map((turn, index) => (
                  <li key={index}>
                    <strong>
                      {turn.role === "assistant" ? preview.character : preview.player}
                    </strong>
                    <p className="whitespace-pre-wrap break-words">{turn.text}</p>
                    {!!turn.alternatives.length && (
                      <details>
                        <summary>Alternate replies ({turn.alternatives.length})</summary>
                        <ul>
                          {turn.alternatives.map((text, i) => (
                            <li className="whitespace-pre-wrap break-words" key={i}>
                              {text}
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}
                  </li>
                ))}
              </ol>
              {preview.turns.length > 20 && (
                <div className="flex items-center gap-2">
                  <Button disabled={!page} onClick={() => setPage(page - 1)}>
                    Previous turns
                  </Button>
                  <span>
                    {page * 20 + 1}–{Math.min((page + 1) * 20, preview.turns.length)} of{" "}
                    {preview.turns.length}
                  </span>
                  <Button
                    disabled={(page + 1) * 20 >= preview.turns.length}
                    onClick={() => setPage(page + 1)}
                  >
                    Next turns
                  </Button>
                </div>
              )}
            </div>
          )}
          {!!preview.warnings.length && (
            <details open>
              <summary>Import changes ({preview.warnings.length})</summary>
              <ul className="max-h-44 list-disc overflow-auto pl-5">
                {preview.warnings.slice(0, warningLimit).map((warning, index) => (
                  <li key={index}>{warning}</li>
                ))}
              </ul>
              {warningLimit < preview.warnings.length && (
                <Button onClick={() => setWarningLimit((limit) => limit + 20)}>
                  Show more changes
                </Button>
              )}
            </details>
          )}
          <label className="flex items-start gap-2">
            <input
              type="checkbox"
              disabled={saving}
              checked={reviewed}
              onChange={(event) => setReviewed(event.target.checked)}
            />
            I reviewed the speakers, final turn and import changes.
          </label>
          <Button
            type="primary"
            loading={saving}
            disabled={!character || !model || !title.trim() || !reviewed}
            onClick={() => void save()}
          >
            Import a new copy
          </Button>
        </div>
      )}
    </div>
  )
}

function TranscriptDialog({
  models,
  onSaved,
  onClose
}: Pick<Props, "models" | "onSaved"> & { onClose: () => void }) {
  const owner = useVerifiedChatOwner({ verifyBrowserPrincipal: true })
  const [saving, setSaving] = React.useState(false)
  React.useEffect(() => {
    setSaving(false)
  }, [owner.ownerKey])
  return (
    <Modal
      open
      title="Bring a SillyTavern chat"
      closable={!saving}
      keyboard={!saving}
      maskClosable={!saving}
      onCancel={() => {
        if (!saving) onClose()
      }}
      footer={null}
    >
      {owner.requestScope && owner.ownerKey ? (
        <TranscriptReview
          key={owner.ownerKey}
          models={models}
          requestScope={owner.requestScope}
          isCurrent={owner.isCurrent}
          onSaved={onSaved}
          saving={saving}
          setSaving={setSaving}
        />
      ) : (
        <p>
          Verifying your server account.{" "}
          {owner.verificationState === "error" && (
            <Button onClick={owner.retryVerification}>Retry</Button>
          )}
        </p>
      )}
    </Modal>
  )
}

export function TranscriptImport({ autoOpen = false, ...props }: Props) {
  const [open, setOpen] = React.useState(autoOpen)
  React.useEffect(() => {
    if (autoOpen) setOpen(true)
  }, [autoOpen])
  return (
    <>
      <Button onClick={() => setOpen(true)}>Bring a SillyTavern chat</Button>
      {open && <TranscriptDialog {...props} onClose={() => setOpen(false)} />}
    </>
  )
}
