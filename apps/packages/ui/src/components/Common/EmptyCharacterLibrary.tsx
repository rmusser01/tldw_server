import React from "react"
import { useTranslation } from "react-i18next"
import { useQueryClient } from "@tanstack/react-query"
import { tldwClient, type ScopedRequestOptions } from "@/services/tldw/TldwApiClient"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { openCharactersWorkspace } from "@/utils/characters-route"
import {
  getCharacterImportErrorDetail,
  parseCharacterImportPreview,
  type CharacterImportPreview
} from "@/components/Option/Characters/utils"
import { CharacterImportReview } from "@/components/Option/Characters/CharacterImportReview"

type Props = {
  requestScope?: ScopedRequestOptions["requestScope"] | null
  isCurrent?: () => boolean
  onImported: (character: { id: number; name: string }) => void
  onRefresh: () => void
}

/** Review a single card without navigating away from the current draft. */
export function EmptyCharacterLibrary({ requestScope, isCurrent, onImported, onRefresh }: Props) {
  const { t } = useTranslation(["option", "settings", "common"])
  const qc = useQueryClient()
  const [preview, setPreview] = React.useState<CharacterImportPreview | null>(null)
  const [message, setMessage] = React.useState("")
  const [saving, setSaving] = React.useState(false)
  const [openedLibrary, setOpenedLibrary] = React.useState(false)
  const input = React.useRef<HTMLInputElement>(null)
  const reading = React.useRef(0)
  const pending = React.useRef<AbortController | null>(null)
  React.useEffect(
    () => () => {
      reading.current++
      pending.current?.abort()
    },
    []
  )
  React.useEffect(
    () => () => {
      if (preview?.avatarUrl?.startsWith("blob:")) URL.revokeObjectURL(preview.avatarUrl)
    },
    [preview]
  )

  const choose = async (file?: File) => {
    const generation = ++reading.current
    setPreview(null)
    setMessage("")
    if (!file) {
      if (input.current) input.current.value = ""
      return
    }
    if (!isCurrent?.()) return
    try {
      const next = await parseCharacterImportPreview(file, 0)
      if (reading.current !== generation || !isCurrent()) {
        if (next.avatarUrl?.startsWith("blob:")) URL.revokeObjectURL(next.avatarUrl)
        return
      }
      setPreview(next)
    } catch {
      if (generation === reading.current && isCurrent())
        setMessage(
          t(
            "option:assistant.unreadableCard",
            "Could not read this card. Choose the original PNG or JSON file."
          )
        )
    }
  }

  const save = async () => {
    if (!preview || preview.parseError || !requestScope || !isCurrent?.() || pending.current) return
    const controller = new AbortController()
    pending.current = controller
    setSaving(true)
    setMessage("")
    try {
      const result = await tldwClient.importCharacterFile(preview.file, {
        requestScope,
        signal: controller.signal
      })
      if (controller.signal.aborted || !isCurrent()) return
      void qc.invalidateQueries({ queryKey: ["tldw:listCharacters"] })
      if (!Number.isSafeInteger(result?.id) || result.id <= 0 || !result.name?.trim())
        throw new Error("Missing character confirmation")
      onImported({ ...result.character, id: result.id, name: result.name })
    } catch (error) {
      if (!controller.signal.aborted && isCurrent()) {
        if (getCharacterImportErrorDetail(error)?.code === "missing_character_data") {
          setMessage(t("option:assistant.missingCardData", "This portrait has no embedded card. Choose a PNG with embedded character data or export the character as JSON from SillyTavern."))
          return
        }
        const recovery = t(
          "option:assistant.importUnconfirmed",
          "Could not confirm the import. Refresh the library before trying again."
        )
        const detail = sanitizeServerErrorMessage(error, "")
        setMessage(detail ? recovery + " " + detail : recovery)
        setOpenedLibrary(true)
      }
    } finally {
      if (pending.current === controller) pending.current = null
      if (!controller.signal.aborted && isCurrent()) setSaving(false)
    }
  }

  return (
    <div className="mt-2 space-y-3 text-left">
      <p>
        {t(
          "option:assistant.emptyLibraryHelp",
          "Bring a SillyTavern PNG or JSON card. You can review it before saving. Import chat history separately in Characters."
        )}
      </p>
      <label className="block rounded-md border border-border p-2 font-medium text-text focus-within:ring-2">
        {t("option:assistant.importCard", "Import character card")}
        <input
          ref={input}
          type="file"
          accept=".png,.json"
          disabled={saving || !requestScope}
          className="mt-1 block w-full min-w-0 text-xs"
          onChange={(event) => void choose(event.currentTarget.files?.[0])}
        />
      </label>
      {!requestScope && (
        <p role="status">
          {t(
            "option:assistant.verifyingImport",
            "Waiting for account verification before importing."
          )}
        </p>
      )}
      {preview && (
        <div className="space-y-2 rounded-md border border-border p-2">
          <p className="break-words font-medium">
            {preview.name} · {preview.fileName}
          </p>
          {preview.parseError ? (
            <p role="alert">
              {t(preview.parseError.key, {
                defaultValue: preview.parseError.fallback,
                ...preview.parseError.values
              })}
            </p>
          ) : (
            <CharacterImportReview preview={preview} />
          )}
          <div className="flex flex-wrap gap-2">
            {!preview.parseError && (
              <button
                type="button"
                disabled={saving || !requestScope}
                onClick={() => void save()}
                className="min-h-9 rounded-md bg-primary px-3 text-primary-foreground"
              >
                {saving
                  ? t("option:assistant.savingCard", "Saving card…")
                  : t("option:assistant.saveCard", "Save card to library")}
              </button>
            )}
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                void choose()
                input.current?.focus()
              }}
            >
              {t("common:cancel", "Cancel")}
            </button>
          </div>
        </div>
      )}
      {message && (
        <p role="alert" className="break-words">
          {message}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          disabled={saving}
          className="min-h-9 rounded-md border border-border px-2"
          onClick={() => {
            setOpenedLibrary(true)
            void openCharactersWorkspace({ from: "header-select", create: true })
          }}
        >
          {t("option:assistant.createCharacter", "Create a character")}
        </button>
        <button
          type="button"
          disabled={saving}
          className="min-h-9 rounded-md border border-border px-2"
          onClick={() => void openCharactersWorkspace({ from: "roleplay", focus: "transcript" })}
        >
          {t("option:assistant.bringSavedChat", "Bring a saved chat")}
        </button>
        {openedLibrary && (
          <button type="button" disabled={saving} onClick={onRefresh}>
            {t("option:assistant.refreshCharacters", "Refresh characters")}
          </button>
        )}
      </div>
    </div>
  )
}
