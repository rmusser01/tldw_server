import React from "react"
import { MetaText } from "@/components/Common/MetaText"
import { Button, Input, Spin } from "antd"
import { Paperclip, RotateCcw, Trash2, Pencil } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { useUndoNotification } from "@/hooks/useUndoNotification"
import {
  deleteCanonicalNoteAttachment,
  listCanonicalNoteAttachments,
  renameCanonicalNoteAttachment,
  restoreCanonicalNoteAttachment,
  type CanonicalAttachmentState,
  type CanonicalNoteAttachment,
} from "@/services/notes-attachments"

export interface NotesAttachmentsPanelProps {
  noteId: string | number | null
  isOnline: boolean
  disabled?: boolean
  onUploadAttachment?: () => void
}

const formatBytes = (bytes?: number | null): string => {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return ""
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export const NotesAttachmentsPanel: React.FC<NotesAttachmentsPanelProps> = ({
  noteId,
  isOnline,
  disabled = false,
  onUploadAttachment,
}) => {
  const { t } = useTranslation(["option", "common"])
  const { showUndoNotification } = useUndoNotification()
  const queryClient = useQueryClient()
  const [stateFilter, setStateFilter] = React.useState<CanonicalAttachmentState>("live")
  const [renamingId, setRenamingId] = React.useState<string | null>(null)
  const [renameDraft, setRenameDraft] = React.useState("")
  const [busyId, setBusyId] = React.useState<string | null>(null)
  const [actionError, setActionError] = React.useState<string | null>(null)
  const [extraItems, setExtraItems] = React.useState<CanonicalNoteAttachment[]>([])
  const [extraCursor, setExtraCursor] = React.useState<string | null>(null)
  const [extraHasMore, setExtraHasMore] = React.useState<boolean | null>(null)
  const [loadingMore, setLoadingMore] = React.useState(false)

  React.useEffect(() => {
    setExtraItems([])
    setExtraCursor(null)
    setExtraHasMore(null)
  }, [noteId, stateFilter])

  const queryKey = ["notes-canonical-attachments", noteId, stateFilter]
  const { data, isLoading, error, refetch } = useQuery({
    queryKey,
    enabled: Boolean(noteId != null && isOnline),
    retry: false,
    refetchOnWindowFocus: false,
    queryFn: () => listCanonicalNoteAttachments(noteId!, { state: stateFilter, limit: 50 }),
  })

  const errorObj = error as {
    status?: number
    message?: string
    detail?: { error_code?: string; message?: string } | string
    details?: { detail?: { error_code?: string; message?: string } | string }
  } | null
  const errorStatus = errorObj?.status
  const errorText = [
    errorObj?.message,
    typeof errorObj?.detail === "string" ? errorObj.detail : errorObj?.detail?.error_code,
    typeof errorObj?.detail === "object" ? errorObj?.detail?.message : "",
    typeof errorObj?.details?.detail === "string"
      ? errorObj.details.detail
      : errorObj?.details?.detail?.error_code,
    typeof errorObj?.details?.detail === "object" ? errorObj?.details?.detail?.message : "",
  ]
    .filter(Boolean)
    .join(" ")
  const permissionDenied = Boolean(error && errorStatus === 403)
  const syncUnavailable = Boolean(
    error &&
      !permissionDenied &&
      (errorStatus === 404 ||
        errorStatus === 409 ||
        errorStatus === 501 ||
        errorStatus === 503 ||
        /sync|unavailable|not enabled|not active|inactive/i.test(errorText))
  )

  const reportWriteError = (cause: unknown, summary: string) => {
    setActionError(formatServerRequestErrorToast(cause, summary, t, "reviewNoteAttachments", {
      connectionRecovery: "reviewNoteAttachments"
    }))
  }

  const invalidate = async () => {
    await queryClient.invalidateQueries({ queryKey: ["notes-canonical-attachments", noteId] })
  }

  const handleRenameSubmit = async (item: CanonicalNoteAttachment) => {
    const nextName = renameDraft.trim()
    if (!noteId || !nextName) return
    setBusyId(item.attachment_id)
    setActionError(null)
    try {
      await renameCanonicalNoteAttachment(noteId, item.attachment_id, nextName, item.etag)
      setRenamingId(null)
      setRenameDraft("")
      await invalidate()
    } catch (cause) {
      reportWriteError(cause, t("option:notesSearch.requestErrors.attachmentRenameUnconfirmed", { defaultValue: "Could not confirm the attachment was renamed." }))
    } finally {
      setBusyId(null)
    }
  }

  const handleDelete = async (item: CanonicalNoteAttachment) => {
    if (!noteId) return
    setBusyId(item.attachment_id)
    setActionError(null)
    try {
      const deleted = await deleteCanonicalNoteAttachment(noteId, item.attachment_id, item.etag)
      await invalidate()
      // Undo here, not only through the Deleted filter (R2-SAF-05).
      showUndoNotification({
        title: t("option:notesSearch.attachmentDeletedUndoTitle", {
          defaultValue: "Deleted {{name}}",
          name: item.file_name,
        }),
        onUndo: async () => {
          await restoreCanonicalNoteAttachment(noteId, item.attachment_id, deleted?.etag ?? deleted?.item?.etag)
          await invalidate()
        },
      })
    } catch (cause) {
      reportWriteError(cause, t("option:notesSearch.requestErrors.attachmentDeleteUnconfirmed", { defaultValue: "Could not confirm the attachment was deleted." }))
    } finally {
      setBusyId(null)
    }
  }

  const handleRestore = async (item: CanonicalNoteAttachment) => {
    if (!noteId) return
    setBusyId(item.attachment_id)
    setActionError(null)
    try {
      await restoreCanonicalNoteAttachment(noteId, item.attachment_id, item.etag)
      await invalidate()
    } catch (cause) {
      reportWriteError(cause, t("option:notesSearch.requestErrors.attachmentRestoreUnconfirmed", { defaultValue: "Could not confirm the attachment was restored." }))
    } finally {
      setBusyId(null)
    }
  }

  const firstPageItems = React.useMemo(
    () => (Array.isArray(data?.items) ? data.items : []),
    [data?.items]
  )
  const items = React.useMemo(() => {
    if (extraItems.length === 0) return firstPageItems
    const seen = new Set(firstPageItems.map((entry) => entry.attachment_id))
    return [...firstPageItems, ...extraItems.filter((entry) => !seen.has(entry.attachment_id))]
  }, [extraItems, firstPageItems])

  if (noteId == null) return null

  const nextCursor = extraHasMore === null ? (data?.next_cursor ?? null) : extraCursor
  const hasMore = extraHasMore === null ? Boolean(data?.has_more && data?.next_cursor) : extraHasMore

  const handleLoadMore = async () => {
    if (!noteId || !nextCursor || loadingMore) return
    setLoadingMore(true)
    setActionError(null)
    try {
      const nextPage = await listCanonicalNoteAttachments(noteId, {
        state: stateFilter,
        limit: 50,
        cursor: nextCursor,
      })
      const nextRows = Array.isArray(nextPage?.items) ? nextPage.items : []
      setExtraItems((prev) => [...prev, ...nextRows])
      setExtraCursor(nextPage?.next_cursor ?? null)
      setExtraHasMore(Boolean(nextPage?.has_more && nextPage?.next_cursor))
    } catch (cause) {
      setActionError(formatServerRequestErrorToast(
        cause,
        t("option:notesSearch.requestErrors.loadMoreAttachments", { defaultValue: "Could not load more attachments." }),
        t
      ))
    } finally {
      setLoadingMore(false)
    }
  }

  return (
    <div
      className="rounded-lg border border-border bg-surface2 p-3 space-y-2"
      data-testid="notes-attachments-panel"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-label uppercase tracking-[0.08em] text-text-muted">
          {t("option:notesSearch.attachmentsHeading", { defaultValue: "Attachments" })}
        </span>
        {onUploadAttachment && (
          <Button
            size="small"
            icon={<Paperclip className="h-3.5 w-3.5" />}
            onClick={onUploadAttachment}
            disabled={disabled || !isOnline}
            data-testid="notes-attachments-upload"
          >
            {t("option:notesSearch.attachmentsUpload", { defaultValue: "Attach" })}
          </Button>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Attachment filter">
        {(["live", "tombstoned"] as const).map((filter) => (
          <button
            key={filter}
            type="button"
            aria-pressed={stateFilter === filter}
            onClick={() => setStateFilter(filter)}
            className={`min-h-7 rounded-lg px-2 py-0.5 text-control font-medium ${
              stateFilter === filter
                ? "bg-primary text-primary-foreground"
                : "bg-surface text-text-muted hover:text-text"
            }`}
            data-testid={`notes-attachments-filter-${filter}`}
          >
            {filter === "live"
              ? t("option:notesSearch.attachmentsLive", { defaultValue: "Active" })
              : t("option:notesSearch.attachmentsDeleted", { defaultValue: "Deleted" })}
          </button>
        ))}
      </div>

      {actionError && (
        <div
          className="rounded border border-danger/40 bg-danger/10 px-2 py-1 text-caption text-danger"
          role="alert"
        >
          {actionError}
        </div>
      )}

      {!isOnline ? (
        <MetaText className="block">
          {t("option:notesSearch.attachmentsOffline", {
            defaultValue: "Connect to manage note attachments.",
          })}
        </MetaText>
      ) : isLoading ? (
        <div className="flex items-center gap-2 py-2 text-caption text-text-muted">
          <Spin size="small" />
          <span>{t("common:loading.title", { defaultValue: "Loading..." })}</span>
        </div>
      ) : syncUnavailable ? (
        <MetaText className="block" data-testid="notes-attachments-sync-readonly">
          {t("option:notesSearch.attachmentsSyncUnavailable", {
            defaultValue:
              "This list needs Sync file storage, which isn't set up on this server. You can still add files from the editor toolbar.",
          })}
        </MetaText>
      ) : permissionDenied ? (
        <div className="text-caption text-danger" role="alert" data-testid="notes-attachments-permission-denied">
          <span>
            {t("option:notesSearch.attachmentsPermissionDenied", {
              defaultValue: "You do not have permission to view attachments for this note.",
            })}
          </span>
        </div>
      ) : error ? (
        <div className="text-caption text-danger">
          <span role="alert">
            {formatServerRequestErrorToast(
              error,
              t("option:notesSearch.requestErrors.loadAttachments", { defaultValue: "Could not load attachments." }),
              t
            )}
          </span>
          <Button size="small" type="link" onClick={() => void refetch()}>
            {t("option:notesSearch.relatedNotesRetry", { defaultValue: "Retry" })}
          </Button>
        </div>
      ) : items.length === 0 ? (
        <MetaText className="block" data-testid="notes-attachments-empty">
          {stateFilter === "tombstoned"
            ? t("option:notesSearch.attachmentsEmptyDeleted", {
                defaultValue: "No deleted attachments.",
              })
            : t("option:notesSearch.attachmentsEmpty", {
                defaultValue: "No attachments on this note yet.",
              })}
        </MetaText>
      ) : (
        <>
        <ul className="space-y-2" data-testid="notes-attachments-list">
          {items.map((item) => {
            const isTombstoned = Boolean(
              item.deleted || item.state === "tombstoned" || stateFilter === "tombstoned"
            )
            const availability = item.availability ?? (
              item.blob_available === false
                ? "metadata_only"
                : item.blob_status != null && item.blob_status !== "available"
                  ? item.blob_status
                  : "available"
            )
            const blobUnavailable = !isTombstoned && availability !== "available"
            const availabilityLabel =
              availability === "missing"
                ? t("option:notesSearch.attachmentBlobMissing", { defaultValue: "File missing" })
                : availability === "failed"
                  ? t("option:notesSearch.attachmentBlobFailed", { defaultValue: "Upload failed" })
                  : availability === "quarantined"
                    ? t("option:notesSearch.attachmentBlobQuarantined", { defaultValue: "Quarantined" })
                    : t("option:notesSearch.attachmentBlobPending", {
                        defaultValue: "Metadata only (blob pending)",
                      })
            const isRenaming = renamingId === item.attachment_id
            const isBusy = busyId === item.attachment_id
            return (
              <li
                key={item.attachment_id}
                className="rounded border border-border bg-surface p-2 text-caption"
                data-testid={`notes-attachment-item-${item.attachment_id}`}
              >
                {isRenaming ? (
                  <div className="flex items-center gap-1">
                    <Input
                      size="small"
                      aria-label={t("option:notesSearch.attachmentRenameAria", { defaultValue: "Rename attachment" })}
                      value={renameDraft}
                      onChange={(e) => setRenameDraft(e.target.value)}
                      onPressEnter={() => void handleRenameSubmit(item)}
                      data-testid="notes-attachment-rename-input"
                    />
                    <Button
                      size="small"
                      type="primary"
                      loading={isBusy}
                      onClick={() => void handleRenameSubmit(item)}
                    >
                      {t("common:save", { defaultValue: "Save" })}
                    </Button>
                    <Button size="small" onClick={() => setRenamingId(null)}>
                      {t("common:cancel", { defaultValue: "Cancel" })}
                    </Button>
                  </div>
                ) : (
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate font-medium text-text">{item.file_name}</div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-1.5 [overflow-wrap:anywhere] text-caption text-text-muted">
                        {item.size_bytes != null && <span>{formatBytes(item.size_bytes)}</span>}
                        {item.content_type && <span>{item.content_type}</span>}
                        {blobUnavailable && (
                          <span
                            className="rounded border border-warn/40 bg-warn/10 px-1.5 py-0.5 text-caption text-warn"
                            data-testid="notes-attachment-blob-pending"
                          >
                            {availabilityLabel}
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      {!isTombstoned ? (
                        <>
                          <Button
                            size="small"
                            type="text"
                            icon={<Pencil className="h-3.5 w-3.5" />}
                            aria-label={t("option:notesSearch.attachmentRenameAria", {
                              defaultValue: "Rename attachment",
                            })}
                            disabled={disabled || isBusy}
                            onClick={() => {
                              setRenamingId(item.attachment_id)
                              setRenameDraft(item.file_name)
                            }}
                          />
                          <Button
                            size="small"
                            type="text"
                            danger
                            icon={<Trash2 className="h-3.5 w-3.5" />}
                            aria-label={t("option:notesSearch.attachmentDeleteAria", {
                              defaultValue: "Delete attachment",
                            })}
                            disabled={disabled || isBusy}
                            onClick={() => void handleDelete(item)}
                          />
                        </>
                      ) : (
                        <Button
                          size="small"
                          type="text"
                          icon={<RotateCcw className="h-3.5 w-3.5" />}
                          disabled={disabled || isBusy}
                          onClick={() => void handleRestore(item)}
                        >
                          {t("option:notesSearch.restoreAction", { defaultValue: "Restore" })}
                        </Button>
                      )}
                    </div>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
        {hasMore && (
          <div className="pt-1">
            <Button
              size="small"
              block
              loading={loadingMore}
              onClick={() => void handleLoadMore()}
              data-testid="notes-attachments-load-more"
            >
              {t("option:notesSearch.attachmentsLoadMore", { defaultValue: "Load more attachments" })}
            </Button>
          </div>
        )}
        </>
      )}
    </div>
  )
}

export default NotesAttachmentsPanel
