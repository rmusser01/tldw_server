import React from "react"
import { describeSavedChatFileError } from "./saved-chat-file-feedback"
import { useTranslation } from "react-i18next"
import { Paperclip } from "lucide-react"
import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import {
  appendSelectedUser,
  finalizeHistorySelection,
  prepareHistoryContext
} from "@/services/chat-history-selection"
import {
  prepareSavedChatFiles,
  supportsSavedChatDownloads,
  useSavedChatFileIndex
} from "@/services/saved-chat-files"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { tldwClient } from "@/services/tldw/TldwApiClient"

export function SavedChatFileComposer({
  chatId,
  controller,
  busy
}: {
  chatId: string
  controller: HistorySelectionController
  busy: boolean
}) {
  const { t } = useTranslation(["playground", "common"])
  const input = React.useRef<HTMLInputElement>(null)
  const [draft, setDraft] = React.useState<{
    files: File[]
    id: string
    ownerKey: string
  } | null>(null)
  const [progress, setProgress] = React.useState(false)
  const [error, setError] = React.useState("")
  const [receipt, setReceipt] = React.useState("")
  const state = controller.getCurrent()
  const owner = state.owner
  if (
    owner?.kind !== "native" ||
    owner.conversation_id !== chatId ||
    owner.scope?.type === "workspace" ||
    owner.documentTarget ||
    !owner.validate_lease()
  )
    return null
  const ownerKey = serverChatMirrorOwnerKey({
    requestScope: owner.request_scope
  })
  const selected = draft?.ownerKey === ownerKey ? draft : null
  async function save() {
    if (!selected || progress || busy || owner?.kind !== "native") return
    const current = controller.fence()
    if (!current?.() || !state.view || state.capture?.status !== "captured")
      return
    let stage: "prepare" | "save" = "prepare"
    setProgress(true)
    setError("")
    setReceipt("")
    try {
      const spec = await tldwClient.getOpenAPISpec({
        requestScope: owner.request_scope
      })
      if (!current()) return
      if (!supportsSavedChatDownloads(spec)) {
        setError(t("common:requestError.originalsUnsupported", {
          defaultValue: "This server does not support saving original files in Chat."
        }))
        return
      }
      const { inputs, metadata } = await prepareSavedChatFiles(selected.files)
      if (!current()) return
      const selection = finalizeHistorySelection(
        owner,
        state.capture,
        prepareHistoryContext(
          { action: "save_chat_originals", files: metadata },
          current
        ),
        state.view
      )
      stage = "save"
      await appendSelectedUser(
        owner,
        selection,
        {
          id: selected.id,
          history_id: chatId,
          role: "user",
          name: "You",
          content: "",
          createdAt: Date.now()
        },
        { originalFiles: inputs, validate_lease: current }
      )
      if (!current()) return
      useSavedChatFileIndex.setState((previous) => ({
        chatId,
        ownerKey,
        files: {
          ...(previous.chatId === chatId && previous.ownerKey === ownerKey
            ? previous.files
            : {}),
          [selected.id]: metadata
        }
      }))
      setDraft(null)
      if (input.current) input.current.value = ""
      setReceipt(t("chat.originalsSaved", "Originals saved to Chat."))
      await controller.choose({
        kind: "after_message",
        message_id: selected.id
      })
    } catch (e) {
      if (current()) setError(describeSavedChatFileError(e, stage, t))
    } finally {
      setProgress(false)
    }
  }
  return (
    <div className="flex w-full min-w-0 flex-wrap items-center gap-2 [overflow-wrap:anywhere] text-control text-text-muted">
      <input
        type="file"
        multiple
        ref={input}
        aria-label={t("chat.selectOriginals", "Select original files")}
        className="sr-only"
        tabIndex={-1}
        onChange={(event) => {
          const files = Array.from(event.target.files ?? [])
          setDraft(
            files.length ? { files, id: crypto.randomUUID(), ownerKey } : null
          )
          setError("")
          setReceipt("")
        }}
      />
      <button
        type="button"
        className="inline-flex min-h-8 items-center gap-1 rounded-lg px-2 py-1 hover:bg-surface"
        disabled={busy || progress}
        onClick={() => input.current?.click()}
      >
        <Paperclip className="h-4 w-4 shrink-0" aria-hidden="true" />
        {t("chat.attachOriginals", "Attach original files")}
      </button>
      {selected && (
        <>
          <span className="min-w-0 [overflow-wrap:anywhere]">{selected.files.map((f) => f.name).join(", ")}</span>
          <button
            type="button"
            className="min-h-8 rounded-lg border border-border px-2 py-1 text-text"
            disabled={busy || progress || state.capture?.status !== "captured"}
            onClick={() => void save()}
          >
            {t("chat.saveOriginals", "Save originals to Chat")}
          </button>
          <button
            type="button"
            className="min-h-8"
            disabled={progress}
            onClick={() => {
              setDraft(null)
              setError("")
              if (input.current) input.current.value = ""
            }}
          >
            {t("common:cancel", "Cancel")}
          </button>
        </>
      )}
      {error && (
        <span role="alert" className="text-danger">
          {error}
        </span>
      )}
      {receipt && <span role="status">{receipt}</span>}
    </div>
  )
}
