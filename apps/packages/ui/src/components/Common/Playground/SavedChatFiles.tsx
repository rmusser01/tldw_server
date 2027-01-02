import React from "react"
import { describeSavedChatFileError } from "./saved-chat-file-feedback"
import { useTranslation } from "react-i18next"
import { Download } from "lucide-react"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import {
  downloadSavedChatFile,
  useSavedChatFileIndex,
  type SavedChatFileSet,
  type SavedChatFile
} from "@/services/saved-chat-files"
import { downloadBlob } from "@/utils/download-blob"
import type { ChatScope } from "@/types/chat-scope"

export function SavedChatFiles({
  chatId,
  messageId,
  supplied,
  scope
}: {
  chatId?: string | null
  messageId?: string | null
  supplied?: SavedChatFileSet
  scope?: ChatScope
}) {
  const { t } = useTranslation(["playground", "common"])
  const owner = useHistorySelectionContext()?.getCurrent().owner
  const scoped =
    owner?.kind === "native" &&
    owner.conversation_id === chatId &&
    owner.validate_lease()
  const ownerKey = scoped
    ? serverChatMirrorOwnerKey({ requestScope: owner.request_scope })
    : supplied?.ownerKey
  const cached = useSavedChatFileIndex((state) =>
    state.ownerKey === ownerKey && state.chatId === chatId && messageId
      ? state.files[messageId]
      : undefined
  )
  const files =
    cached ?? (supplied?.ownerKey === ownerKey ? supplied?.files : undefined)
  const [pending, setPending] = React.useState<number | null>(null)
  const [error, setError] = React.useState("")
  if (!chatId || !messageId || !ownerKey || !files?.length) return null
  async function download(file: SavedChatFile, name: string) {
    setPending(file.position)
    setError("")
    try {
      const blob = await downloadSavedChatFile(
        chatId!,
        messageId!,
        scoped ? owner.scope : scope,
        ownerKey!,
        file
      )
      downloadBlob(blob, name)
    } catch (e) {
      setError(describeSavedChatFileError(e, "download", t))
    } finally {
      setPending(null)
    }
  }
  return (
    <div
      className="flex min-w-0 max-w-full flex-wrap items-center gap-2"
      aria-label={t("chat.savedOriginals", "Saved originals")}
    >
      {files.map((file) => {
        const name =
          file.display_name ??
          t("chat.unnamedOriginal", {
            defaultValue: "Attachment {{number}}",
            number: file.position + 1
          })
        return (
          <button
            key={file.position}
            type="button"
            className="inline-flex min-h-8 min-w-0 max-w-full items-center gap-1.5 rounded-lg border border-border bg-surface px-2 py-1 text-start text-control text-text"
            aria-label={t("chat.downloadOriginal", {
              defaultValue: "Download {{name}}",
              name
            })}
            title={file.mime_type + " · " + file.size_bytes + " B"}
            disabled={pending !== null}
            onClick={() => void download(file, name)}
          >
            <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="min-w-0 [overflow-wrap:anywhere]">{name}</span>
          </button>
        )
      })}
      {error && (
        <span role="alert" className="text-control text-danger [overflow-wrap:anywhere]">
          {error}
        </span>
      )}
    </div>
  )
}
