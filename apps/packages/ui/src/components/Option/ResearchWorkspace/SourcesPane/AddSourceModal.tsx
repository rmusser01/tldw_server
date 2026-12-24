import React from "react"
import { useTranslation } from "react-i18next"
import {
  Modal,
  Tabs,
  Upload,
  Input,
  Button,
  Spin,
  Checkbox,
  Empty,
  message,
  Progress
} from "antd"
import type { UploadProps } from "antd"
import {
  Upload as UploadIcon,
  Link,
  FileText,
  Search,
  Database,
  BookOpen,
  X,
  Loader2
} from "lucide-react"
import { ProductStateAlert as Alert } from "@/components/Option/productStatePrimitives"
import { DiscoverPapersTab } from "./DiscoverPapersTab"
import { ZoteroLibrarySection } from "./ZoteroLibrarySection"
import { useWorkspaceStore } from "@/store/workspace"
import { useMobile } from "@/hooks/useMediaQuery"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { inferUploadMediaTypeFromFile } from "@/services/tldw/media-routing"
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { dismissWorkspacePdfUpload, hasWorkspacePdfUploads, ingestWorkspacePdf, listWorkspacePdfUploads, markWorkspacePdfAttached, type WorkspacePdfUpload } from "@/services/tldw/workspace-pdf-ingest"
import type {
  AddSourceTab,
  WorkspaceSourceStatus,
  WorkspaceSourceType
} from "@/types/workspace"
import {
  buildSourceUploadAccept,
  formatSourceUploadSizeLimit,
  getConfiguredSourceUploadMaxSizeBytes,
  mapSourceIngestionError,
  parseSourceCreatedAt,
  validateSourceUploadFile
} from "./source-ingestion-utils"
import {
  getMediaLibraryItemKey,
  normalizeMediaLibraryResponse
} from "./media-library-normalization"
import {
  getCapability,
  getCapabilityCopy,
  type ResearchWorkspaceCapability,
  type ResearchWorkspaceCapabilitiesResponse
} from "../research-workspace-capabilities"

const { TextArea } = Input
const { Dragger } = Upload
const ADD_SOURCE_TAB_USAGE_STORAGE_KEY =
  "tldw:research-workspace:add-source-tab-usage:v1"
const DEFAULT_ADD_SOURCE_TAB_ORDER: AddSourceTab[] = [
  "upload",
  "existing",
  "discover",
  "url",
  "paste",
  "search"
]
const WORKSPACE_RAG_INGEST_FIELDS = {
  perform_chunking: "true",
  generate_embeddings: "true",
  embedding_dispatch_mode: "background"
} as const
const WORKSPACE_UPLOAD_INGEST_FIELDS = {
  overwrite: "false",
  ...WORKSPACE_RAG_INGEST_FIELDS
} as const

type AddSourceCandidate = {
  mediaId: number
  title: string
  type: WorkspaceSourceType
  status?: WorkspaceSourceStatus
  statusMessage?: string
  url?: string
  fileSize?: number
  duration?: number
  pageCount?: number
  sourceCreatedAt?: Date
  thumbnailUrl?: string
}

type AddSourceHandler = (
  sources: AddSourceCandidate[],
  options?: {
    closeModal?: boolean
    needsReview?: boolean
    assertCurrent?: () => void
    requestScope?: ServicePromptRequestScope
  }
) => Promise<void>

type UploadProgressStatus = "uploading" | "queued" | "processing" | "saved" | "ready" | "completed" | "unconfirmed" | "error"

type UploadProgressEntry = {
  id: string
  fileName: string
  bytesUploaded: number | null
  totalBytes: number
  status: UploadProgressStatus
  message?: string
  progressPercent?: number
  receipt?: WorkspacePdfUpload
  /** Kept for "Upload again"; gone after a reload, when the user chooses the file again. */
  file?: File
  /** This page is uploading the file or following its job now. */
  running?: boolean
}

type AddSourceTabUsage = Record<AddSourceTab, number>

type ExistingMediaSortBy =
  | "relevance"
  | "date_desc"
  | "date_asc"
  | "title_asc"
  | "title_desc"

type ExistingMediaFilters = {
  query: string
  mediaType: string
  keywords: string
  sortBy: ExistingMediaSortBy
}

type MediaLibraryItem = Record<string, unknown>
type SearchResultImportState =
  | {
      status: "imported"
      mediaId: number
    }
  | {
      status: "failed"
      reason: string
    }

export type AddSourceModalProps = {
  researchWorkspaceCapabilities?: ResearchWorkspaceCapabilitiesResponse
}

const DEFAULT_EXISTING_MEDIA_FILTERS: ExistingMediaFilters = {
  query: "",
  mediaType: "all",
  keywords: "",
  sortBy: "relevance"
}

const EXISTING_MEDIA_TYPE_FILTERS = [
  { value: "all", label: "All types" },
  { value: "pdf", label: "PDF" },
  { value: "video", label: "Video" },
  { value: "audio", label: "Audio" },
  { value: "website", label: "Website" },
  { value: "document", label: "Document" },
  { value: "text", label: "Text" },
  { value: "email", label: "Email" }
] as const

const EXISTING_MEDIA_SORT_OPTIONS: Array<{
  value: ExistingMediaSortBy
  label: string
}> = [
  { value: "relevance", label: "Relevance" },
  { value: "date_desc", label: "Newest" },
  { value: "date_asc", label: "Oldest" },
  { value: "title_asc", label: "Title A-Z" },
  { value: "title_desc", label: "Title Z-A" }
]

const buildDefaultAddSourceTabUsage = (): AddSourceTabUsage => ({
  upload: 0,
  existing: 0,
  discover: 0,
  url: 0,
  paste: 0,
  search: 0
})

const normalizeAddSourceTabUsage = (raw: unknown): AddSourceTabUsage => {
  const next = buildDefaultAddSourceTabUsage()
  if (!raw || typeof raw !== "object") {
    return next
  }

  for (const tab of DEFAULT_ADD_SOURCE_TAB_ORDER) {
    const value = (raw as Record<string, unknown>)[tab]
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
      next[tab] = Math.trunc(value)
    }
  }

  return next
}

const readAddSourceTabUsage = (): AddSourceTabUsage => {
  if (typeof window === "undefined") {
    return buildDefaultAddSourceTabUsage()
  }
  try {
    const raw = window.localStorage.getItem(ADD_SOURCE_TAB_USAGE_STORAGE_KEY)
    if (!raw) return buildDefaultAddSourceTabUsage()
    return normalizeAddSourceTabUsage(JSON.parse(raw))
  } catch {
    return buildDefaultAddSourceTabUsage()
  }
}

const persistAddSourceTabUsage = (usage: AddSourceTabUsage) => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(
      ADD_SOURCE_TAB_USAGE_STORAGE_KEY,
      JSON.stringify(usage)
    )
  } catch {
    // Ignore storage write errors.
  }
}

const isAddSourceTab = (value: string): value is AddSourceTab =>
  DEFAULT_ADD_SOURCE_TAB_ORDER.includes(value as AddSourceTab)


const toMediaId = (value: unknown): number | null => {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return null
  if (parsed <= 0) return null
  return Math.trunc(parsed)
}

const toOptionalNumber = (value: unknown): number | undefined => {
  if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
    return value
  }
  if (typeof value === "string") {
    const parsed = Number(value)
    if (Number.isFinite(parsed) && parsed >= 0) {
      return parsed
    }
  }
  return undefined
}

const toOptionalString = (value: unknown): string | undefined => {
  if (typeof value !== "string") return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const isAuthRecoveryError = (error: unknown): boolean => {
  const maybeError = error as { status?: unknown; message?: unknown } | null
  const status = Number(maybeError?.status)
  if (status === 401 || status === 403) return true

  const messageText =
    error instanceof Error
      ? error.message
      : typeof maybeError?.message === "string"
        ? maybeError.message
        : typeof error === "string"
          ? error
          : ""

  return /unauthori[sz]ed|forbidden|api key|auth|sign in|permission/i.test(
    messageText
  )
}

const asMediaLibraryItem = (value: unknown): MediaLibraryItem | null =>
  isRecord(value) ? value : null

const getMediaLibraryIdNumber = (item: MediaLibraryItem): number | null =>
  toMediaId(item.media_id ?? item.id)

const getMediaLibraryTitle = (item: MediaLibraryItem): string =>
  toOptionalString(item.title) || toOptionalString(item.name) || "Untitled"

const getMediaLibraryTypeLabel = (item: MediaLibraryItem): string =>
  toOptionalString(item.type) || toOptionalString(item.media_type) || "document"

const getMediaLibraryKeywords = (item: MediaLibraryItem): string[] => {
  const raw = item.keywords
  if (Array.isArray(raw)) {
    return raw
      .map((keyword) => String(keyword).trim())
      .filter(Boolean)
      .slice(0, 8)
  }
  if (typeof raw === "string") {
    return raw
      .split(",")
      .map((keyword) => keyword.trim())
      .filter(Boolean)
      .slice(0, 8)
  }
  return []
}

const parseKeywordFilterInput = (value: string): string[] =>
  Array.from(
    new Set(
      value
        .split(",")
        .map((keyword) => keyword.trim())
        .filter(Boolean)
    )
  )

const hasActiveExistingMediaFilters = (filters: ExistingMediaFilters): boolean =>
  Boolean(filters.query.trim()) ||
  filters.mediaType !== "all" ||
  parseKeywordFilterInput(filters.keywords).length > 0 ||
  filters.sortBy !== "relevance"

const isValidSourceUrl = (rawUrl: string): boolean => {
  try {
    const parsed = new URL(rawUrl)
    return parsed.protocol === "http:" || parsed.protocol === "https:"
  } catch {
    return false
  }
}

const buildMediaSearchPayload = (filters: ExistingMediaFilters) => {
  const payload: {
    query?: string
    fields: string[]
    media_types?: string[]
    must_have?: string[]
    sort_by: ExistingMediaSortBy
  } = {
    fields: ["title", "content"],
    sort_by: filters.sortBy
  }
  const trimmedQuery = filters.query.trim()
  if (trimmedQuery) {
    payload.query = trimmedQuery
  }
  if (filters.mediaType !== "all") {
    payload.media_types = [filters.mediaType]
  }
  const keywords = parseKeywordFilterInput(filters.keywords)
  if (keywords.length > 0) {
    payload.must_have = keywords
  }
  return payload
}

const extractCandidateMetadata = (candidate: Record<string, unknown>) => ({
  sourceCreatedAt:
    parseSourceCreatedAt(candidate.created_at) ||
    parseSourceCreatedAt(candidate.createdAt) ||
    parseSourceCreatedAt(candidate.created) ||
    parseSourceCreatedAt(candidate.date_added) ||
    parseSourceCreatedAt(candidate.dateAdded) ||
    parseSourceCreatedAt(candidate.ingested_at),
  url:
    toOptionalString(candidate.url) ||
    toOptionalString(candidate.source_url) ||
    toOptionalString(candidate.link),
  fileSize:
    toOptionalNumber(candidate.file_size) ||
    toOptionalNumber(candidate.filesize) ||
    toOptionalNumber(candidate.size),
  duration:
    toOptionalNumber(candidate.duration_seconds) ||
    toOptionalNumber(candidate.duration),
  pageCount:
    toOptionalNumber(candidate.page_count) ||
    toOptionalNumber(candidate.pages),
  thumbnailUrl:
    toOptionalString(candidate.thumbnail_url) ||
    toOptionalString(candidate.thumbnail)
})

const extractMediaFromAddResponse = (
  response: unknown
): {
  mediaId: number | null
  title?: string
  url?: string
  fileSize?: number
  duration?: number
  pageCount?: number
  sourceCreatedAt?: Date
  thumbnailUrl?: string
  mediaType?: string
} => {
  if (!response || typeof response !== "object") {
    return { mediaId: null }
  }
  const root = response as Record<string, unknown>
  const rootTitle =
    typeof root.title === "string" && root.title.trim() ? root.title : undefined
  const failed = (candidate: Record<string, unknown>) =>
    Boolean(candidate.error) ||
    (typeof candidate.status === "string" &&
      ["error", "failed", "cancelled"].includes(
        candidate.status.trim().toLowerCase()
      ))
  if (failed(root)) return { mediaId: null, title: rootTitle }
  const candidates: Array<Record<string, unknown>> = []
  if (Array.isArray(root.results)) {
    for (const item of root.results) {
      if (item && typeof item === "object") {
        candidates.push(item as Record<string, unknown>)
      }
    }
  }
  if (root.result && typeof root.result === "object") {
    candidates.push(root.result as Record<string, unknown>)
  }
  if (!candidates.some(failed)) candidates.push(root)

  for (const candidate of candidates) {
    if (failed(candidate)) continue
    const mediaId = toMediaId(
      candidate.media_id ?? candidate.db_id ?? candidate.id
    )
    if (mediaId == null) {
      continue
    }
    const title =
      typeof candidate.title === "string" && candidate.title.trim()
        ? candidate.title
        : rootTitle
    const metadata = extractCandidateMetadata(candidate)
    return {
      mediaId,
      title,
      ...metadata,
      mediaType:
        toOptionalString(candidate.type) ||
        toOptionalString(candidate.media_type)
    }
  }
  return {
    mediaId: null,
    title: rootTitle
  }
}

/**
 * SourceImportExpectations - Clarifies current source import scope
 */
const SourceImportExpectations: React.FC = () => {
  const { t } = useTranslation(["playground", "common"])

  return (
    <div className="rounded-md border border-border bg-surface2/40 p-3 text-xs text-text-muted">
      <p className="font-semibold text-text">
        {t("playground:sources.importExpectationsTitle", "Supported now")}
      </p>
      <ul className="mt-1 list-disc space-y-1 pl-4">
        <li>
          {t(
            "playground:sources.importExpectationsFiles",
            "Files: PDF, DOCX, TXT/Markdown, ePub, HTML, XML, JSON, audio and video files."
          )}
        </li>
        <li>
          {t(
            "playground:sources.importExpectationsUrls",
            "URLs: URL imports use server extraction; YouTube/direct media links depend on server support and may import extracted text or transcripts."
          )}
        </li>
        <li>
          {t(
            "playground:sources.importExpectationsSkips",
            "Not included here: Google Drive sync, Google Docs/Slides/Sheets autosync, images, CSV, and PPTX."
          )}
        </li>
      </ul>
    </div>
  )
}

/**
 * Uploads live in the modal shell, which stays mounted: closing the dialog hides the list
 * but does not stop an upload or the job that the server is running for it.
 */
const useSourceUploads = ({ isOpen, needsReview, onAddSources, setProcessing, setError }: {
  isOpen: boolean
  needsReview: boolean
  onAddSources: AddSourceHandler
  setProcessing: (p: boolean) => void
  setError: (e: string | null) => void
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [uploadProgressEntries, setUploadProgressEntries] = React.useState<
    UploadProgressEntry[]
  >([])
  const activeUploadCountRef = React.useRef(0)
  const workspaceId = useWorkspaceStore(state => state.workspaceId)
  const pdfControllers = React.useRef(new Map<string, AbortController>())
  // A job can finish hours later, so its result goes through the current handlers.
  const latest = React.useRef({ onAddSources, needsReview })
  React.useEffect(() => { latest.current = { onAddSources, needsReview } })

  const beginProcessing = React.useCallback(() => {
    activeUploadCountRef.current += 1
    setProcessing(true)
  }, [setProcessing])

  const endProcessing = React.useCallback(() => {
    activeUploadCountRef.current = Math.max(0, activeUploadCountRef.current - 1)
    if (activeUploadCountRef.current === 0) {
      setProcessing(false)
    }
  }, [setProcessing])

  const upsertUploadEntry = React.useCallback(
    (
      entryId: string,
      updater: (previous: UploadProgressEntry | null) => UploadProgressEntry,
      receiptId?: string
    ) => {
      setUploadProgressEntries((previous) => {
        const index = previous.findIndex((entry) => entry.id === entryId ||
          Boolean(receiptId && entry.receipt?.id === receiptId))
        const existing = index >= 0 ? previous[index] : null
        const nextEntry = { ...updater(existing), id: existing?.id ?? entryId }
        if (index < 0) {
          return [nextEntry, ...previous].slice(0, 20)
        }
        return previous.map((entry, currentIndex) =>
          currentIndex === index ? nextEntry : entry
        )
      })
    },
    []
  )

  const unconfirmedMessage = t("playground:sources.pdfUnconfirmed",
    "The server did not confirm this upload, so it may already have this PDF. Check My Media, or upload it again. Uploading again does not create a second copy.")

  const showPdfProgress = React.useCallback((entryId: string, receipt: WorkspacePdfUpload, run?: { file?: File; running: boolean }) => {
    // Without a run this only lists a saved receipt, so an entry already shown is newer.
    upsertUploadEntry(entryId, previous => !run && previous ? previous : ({ id: entryId, fileName: receipt.fileName,
      totalBytes: receipt.fileSize, bytesUploaded: null, receipt, file: run?.file ?? previous?.file, running: run?.running,
      message: receipt.status === "interrupted" ? "Check saved upload to view current progress."
        : receipt.status === "unknown" ? unconfirmedMessage : receipt.message,
      progressPercent: receipt.progressPercent,
      status: receipt.status === "submitting" ? "uploading" : receipt.status === "queued" ? "queued" : receipt.status === "processing" ? "processing" : receipt.status === "interrupted" ? "saved" : receipt.status === "completed" ? "ready" : receipt.status === "attached" ? "completed" : receipt.status === "unknown" ? "unconfirmed" : "error" }), receipt.id)
  }, [unconfirmedMessage, upsertUploadEntry])

  const handlePdfUpload = React.useCallback(async (
    { file, receipt, uploadAgain, inBackground }: { file?: File; receipt?: WorkspacePdfUpload; uploadAgain?: boolean; inBackground?: boolean }
  ) => {
    const entryId = receipt?.id || `${file!.name}-${file!.size}-${file!.lastModified}`
    if (pdfControllers.current.has(entryId)) return
    const controller = new AbortController()
    pdfControllers.current.set(entryId, controller)
    const markForReview = latest.current.needsReview
    // The dialog is blocked only until the server accepts the file, not while it prepares it.
    let blocking = !inBackground
    const stopBlocking = () => {
      if (!blocking) return
      blocking = false
      if (!controller.signal.aborted) endProcessing()
    }
    if (blocking) {
      beginProcessing()
      setError(null)
    }
    let snapshot: ServicePromptSnapshot | undefined
    let latestReceipt = receipt
    const isDialogOpen = () => useWorkspaceStore.getState().addSourceModalOpen
    const assertCurrent = () => {
      controller.signal.throwIfAborted()
      snapshot?.scopeSignal.throwIfAborted()
      snapshot?.scopeInvalidatedSignal.throwIfAborted()
      if (!workspaceId || useWorkspaceStore.getState().workspaceId !== workspaceId) throw new DOMException("Workspace changed", "AbortError")
    }
    try {
      assertCurrent()
      snapshot = await loadServicePromptSnapshot([], { signal: controller.signal })
      assertCurrent()
      const context = { workspaceId: workspaceId!, requestScope: snapshot.requestScope, assertCurrent,
        signal: AbortSignal.any([controller.signal, snapshot.scopeSignal, snapshot.scopeInvalidatedSignal]) }
      const result = await ingestWorkspacePdf({ ...context, file, receipt, uploadAgain,
        onProgress: value => {
          assertCurrent()
          latestReceipt = value
          pdfControllers.current.set(value.id, controller)
          if (value.tracking) stopBlocking()
          showPdfProgress(entryId, value, { file, running: true })
        } })
      assertCurrent()
      const added = extractMediaFromAddResponse(result.data)
      const isNew = !useWorkspaceStore.getState().sources?.some(source => source.mediaId === result.mediaId)
      const title = added.title || file?.name || receipt?.fileName || "PDF"
      await latest.current.onAddSources([{ mediaId: result.mediaId, title,
        type: "pdf", status: "processing", statusMessage: result.warning, pageCount: added.pageCount,
        fileSize: file?.size || receipt?.fileSize, sourceCreatedAt: added.sourceCreatedAt }],
      { closeModal: false, needsReview: markForReview, assertCurrent, requestScope: snapshot.requestScope })
      assertCurrent()
      markWorkspacePdfAttached(context, result.receipt)
      showPdfProgress(entryId, { ...result.receipt, status: "attached" }, { running: false })
      if (isNew && !isDialogOpen())
        message.success(t("playground:sources.pdfAddedAfterClose", "“{{name}}” was added to your sources.", { name: title }))
    } catch (error) {
      if (controller.signal.aborted || snapshot?.scopeInvalidatedSignal.aborted || useWorkspaceStore.getState().workspaceId !== workspaceId) return
      const jobSaved = Boolean(latestReceipt?.tracking?.jobIds?.length) && latestReceipt!.status !== "failed"
      const unconfirmed = latestReceipt?.status === "unknown"
      const friendlyError = unconfirmed
        ? unconfirmedMessage
        : jobSaved
          ? "The PDF job is saved. Use Check saved upload to reconnect; do not upload it again."
          : mapSourceIngestionError(error)
      if (isDialogOpen()) setError(friendlyError)
      else message.error(t("playground:sources.pdfNeedsAttention", "“{{name}}” was not added. Open Add Sources to continue.",
        { name: file?.name || receipt?.fileName || "PDF" }))
      upsertUploadEntry(entryId, previous => ({ ...previous, id: entryId, fileName: file?.name || receipt?.fileName || "PDF",
        totalBytes: file?.size || receipt?.fileSize || 0, bytesUploaded: null, running: false,
        status: unconfirmed ? "unconfirmed" : jobSaved ? "saved" : "error", message: friendlyError }), latestReceipt?.id)
    } finally {
      snapshot?.release()
      for (const [key, value] of pdfControllers.current) if (value === controller) pdfControllers.current.delete(key)
      stopBlocking()
    }
  }, [workspaceId, beginProcessing, endProcessing, setError, showPdfProgress, t, unconfirmedMessage, upsertUploadEntry])

  const dismissPdfUpload = React.useCallback(async (receiptId: string) => {
    let snapshot: ServicePromptSnapshot | undefined
    try {
      snapshot = await loadServicePromptSnapshot([])
      if (!workspaceId || useWorkspaceStore.getState().workspaceId !== workspaceId) return
      dismissWorkspacePdfUpload({ workspaceId, requestScope: snapshot.requestScope }, receiptId)
      setUploadProgressEntries(previous => previous.filter(entry => entry.receipt?.id !== receiptId))
      setError(null)
    } catch (error) {
      setError(mapSourceIngestionError(error))
    } finally { snapshot?.release() }
  }, [workspaceId, setError])

  // Work stops, and its file names disappear, when the workspace or the account changes.
  React.useEffect(() => {
    const uploads = pdfControllers.current
    const stopAll = () => {
      uploads.forEach(item => item.abort())
      uploads.clear()
      if (activeUploadCountRef.current > 0) setProcessing(false)
      activeUploadCountRef.current = 0
      setUploadProgressEntries([])
    }
    const stopWatching = watchChatAccountChanges(invalidated => { if (invalidated) stopAll() })
    return () => { stopWatching(); stopAll() }
  }, [workspaceId, setProcessing])

  // Opening the dialog lists saved uploads; while it is closed, accepted jobs are followed to the end.
  const resume = React.useRef(handlePdfUpload)
  React.useEffect(() => { resume.current = handlePdfUpload })
  React.useEffect(() => {
    if (isOpen) setUploadProgressEntries(previous => previous.filter(entry =>
      entry.running || entry.status === "uploading" || (entry.receipt && entry.status !== "completed")))
    if (!workspaceId || !hasWorkspacePdfUploads(workspaceId)) return
    const controller = new AbortController()
    void loadServicePromptSnapshot([], { signal: controller.signal }).then(snapshot => {
      try {
        if (controller.signal.aborted || snapshot.scopeInvalidatedSignal.aborted || useWorkspaceStore.getState().workspaceId !== workspaceId) return
        for (const receipt of listWorkspacePdfUploads({ workspaceId, requestScope: snapshot.requestScope })) {
          if (receipt.status === "attached") continue
          if (isOpen) showPdfProgress(receipt.id, receipt)
          else if (receipt.tracking && receipt.status !== "failed") void resume.current({ receipt, inBackground: true })
        }
      } finally { snapshot.release() }
    }).catch(() => { /* Recovery remains available after connection/sign-in is restored. */ })
    return () => controller.abort()
  }, [workspaceId, isOpen, showPdfProgress])

  const handleUpload = React.useCallback(
    async (file: File, uploadAgain = false) => {
      if (inferUploadMediaTypeFromFile(file.name, file.type) === "pdf") {
        await handlePdfUpload({ file, uploadAgain })
        return
      }
      const entryId = `${file.name}-${file.size}-${file.lastModified}`
      const markForReview = latest.current.needsReview
      beginProcessing()
      setError(null)
      upsertUploadEntry(entryId, () => ({
        id: entryId,
        fileName: file.name,
        bytesUploaded: null,
        totalBytes: file.size,
        status: "uploading"
      }))

      try {
        const uploadMediaType = inferUploadMediaTypeFromFile(file.name, file.type)
        const response = await tldwClient.uploadMedia(file, {
          media_type: uploadMediaType,
          ...WORKSPACE_UPLOAD_INGEST_FIELDS
        })
        if (useWorkspaceStore.getState().workspaceId !== workspaceId) return
        const added = extractMediaFromAddResponse(response)

        if (added.mediaId != null) {
          const type = added.mediaType
            ? getSourceTypeFromMediaType(added.mediaType)
            : getSourceTypeFromFile(file)
          await latest.current.onAddSources([
            {
              mediaId: added.mediaId,
              title: added.title || file.name,
              type,
              status: "processing",
              url: added.url,
              fileSize: added.fileSize,
              duration: added.duration,
              pageCount: added.pageCount,
              sourceCreatedAt: added.sourceCreatedAt,
              thumbnailUrl: added.thumbnailUrl
            }
          ], { needsReview: markForReview })
          upsertUploadEntry(entryId, (previous) => ({
            id: entryId,
            fileName: file.name,
            bytesUploaded: previous?.totalBytes ?? file.size,
            totalBytes: file.size,
            status: "processing",
            message: t(
              "playground:sources.processingInBackground",
              "Uploaded. Processing in background."
            )
          }))
        } else {
          const friendlyError = t(
            "playground:sources.uploadNoMediaId",
            "Upload completed but no media ID was returned. Please retry."
          )
          setError(friendlyError)
          upsertUploadEntry(entryId, (previous) => ({
            id: entryId,
            fileName: file.name,
            bytesUploaded: previous?.bytesUploaded ?? null,
            totalBytes: file.size,
            status: "error",
            message: friendlyError
          }))
        }
      } catch (err) {
        if (useWorkspaceStore.getState().workspaceId !== workspaceId) return
        const friendlyError = mapSourceIngestionError(err)
        setError(friendlyError)
        upsertUploadEntry(entryId, (previous) => ({
          id: entryId,
          fileName: file.name,
          bytesUploaded: previous?.bytesUploaded ?? null,
          totalBytes: file.size,
          status: "error",
          message: friendlyError
        }))
      } finally {
        endProcessing()
      }
    },
    [workspaceId, beginProcessing, endProcessing, handlePdfUpload, setError, t, upsertUploadEntry]
  )

  return { uploadProgressEntries, upsertUploadEntry, handlePdfUpload, dismissPdfUpload, handleUpload }
}

/**
 * UploadTab - Upload files via drag-and-drop
 */
const UploadTab: React.FC<{
  uploads: ReturnType<typeof useSourceUploads>
  setError: (e: string | null) => void
}> = ({ uploads, setError }) => {
  const { t } = useTranslation(["playground", "common"])
  const isMobile = useMobile()
  const { uploadProgressEntries, upsertUploadEntry, handlePdfUpload, dismissPdfUpload, handleUpload } = uploads
  const draggerContainerRef = React.useRef<HTMLDivElement | null>(null)
  const chooseAgainRef = React.useRef<WorkspacePdfUpload | undefined>(undefined)
  const uploadSizeLimitBytes = React.useMemo(
    () => getConfiguredSourceUploadMaxSizeBytes(),
    []
  )
  const uploadSizeLimitLabel = React.useMemo(
    () => formatSourceUploadSizeLimit(uploadSizeLimitBytes),
    [uploadSizeLimitBytes]
  )
  const uploadSourceFilesLabel = t(
    "playground:sources.uploadSourceFilesLabel",
    "Upload source files"
  )
  const browseSourceFilesLabel = t(
    "playground:sources.browseSourceFilesLabel",
    "Browse source files"
  )

  React.useEffect(() => {
    const uploadButton = draggerContainerRef.current?.querySelector<HTMLElement>(
      ".ant-upload-btn[role='button']"
    )
    uploadButton?.setAttribute("aria-label", uploadSourceFilesLabel)
  }, [uploadSourceFilesLabel])

  const openFilePicker = React.useCallback(() => {
    const fileInput = draggerContainerRef.current?.querySelector(
      "input[type='file']"
    ) as HTMLInputElement | null
    fileInput?.click()
  }, [])

  // The pressed button disappears, so focus moves to the entry whose progress replaces it.
  const focusEntry = (button: HTMLElement) => button.closest<HTMLElement>("[data-upload-entry]")?.focus()
  const uploadAgain = (entry: UploadProgressEntry, button: HTMLElement) => {
    if (entry.file) {
      focusEntry(button)
      void handlePdfUpload({ file: entry.file, uploadAgain: true })
    } else {
      chooseAgainRef.current = entry.receipt
      openFilePicker()
    }
  }

  const uploadProps: UploadProps = {
    name: "file",
    multiple: true,
    showUploadList: false,
    beforeUpload: (file) => {
      const validation = validateSourceUploadFile(file, uploadSizeLimitBytes)
      if (validation.valid === false) {
        const extension = file.name.split(".").pop()?.toLowerCase()
        const friendlyValidationError =
          validation.code === "file_too_large"
            ? t(
                "playground:sources.uploadTooLarge",
                "{{name}} is too large. Maximum size is {{limit}}.",
                {
                  name: validation.fileName,
                  limit: uploadSizeLimitLabel
                }
              )
            : t(
                "playground:sources.uploadUnsupportedType",
                "{{name}} is not a supported file type. Upload PDF, DOCX, text, audio, or video.",
                {
                  name:
                    extension && extension.length > 0
                      ? `${validation.fileName} (.${extension})`
                      : validation.fileName
                }
              )
        setError(friendlyValidationError)
        const entryId = `${file.name}-${file.size}-${file.lastModified}`
        upsertUploadEntry(entryId, () => ({
          id: entryId,
          fileName: file.name,
          bytesUploaded: null,
          totalBytes: file.size,
          status: "error",
          message: friendlyValidationError
        }))
        return Upload.LIST_IGNORE
      }
      void handleUpload(file, chooseAgainRef.current?.fileName === file.name && chooseAgainRef.current.fileSize === file.size)
      return Upload.LIST_IGNORE
    },
    accept: buildSourceUploadAccept()
  }

  return (
    <div className="space-y-4">
      <div ref={draggerContainerRef}>
        <Dragger
          {...uploadProps}
          aria-label={uploadSourceFilesLabel}
          className="bg-surface"
        >
          <p className="ant-upload-drag-icon">
            <UploadIcon className="mx-auto h-12 w-12 text-primary" />
          </p>
          <p className="ant-upload-text">
            {isMobile
              ? t("playground:sources.uploadTapText", "Tap to select files")
              : t(
                  "playground:sources.uploadDragText",
                  "Click or drag files to upload"
                )}
          </p>
          <p className="ant-upload-hint text-text-muted">
            {t(
              "playground:sources.uploadHint",
              "Supports PDF, documents, audio, and video files. Max {{limit}} per file.",
              { limit: uploadSizeLimitLabel }
            )}
          </p>
        </Dragger>
      </div>
      <SourceImportExpectations />
      {isMobile && (
        <Button
          type="default"
          className="w-full"
          onClick={openFilePicker}
          data-testid="mobile-browse-files-button"
          aria-label={browseSourceFilesLabel}
        >
          {t("playground:sources.browseFiles", "Browse files")}
        </Button>
      )}
      {uploadProgressEntries.length > 0 && (
        <div
          className="space-y-2 rounded border border-border bg-surface2/40 p-3"
          data-testid="upload-progress-list"
        >
          {uploadProgressEntries.map((entry) => {
            const hasNumericProgress = entry.progressPercent != null ||
              entry.bytesUploaded != null && entry.totalBytes > 0
            const percent = hasNumericProgress
              ? Math.min(
                  100,
                  Math.max(0, entry.progressPercent ?? Math.round((entry.bytesUploaded! / entry.totalBytes) * 100))
                )
              : undefined
            return (
              <div
                key={entry.id}
                role="group"
                aria-label={entry.fileName}
                tabIndex={-1}
                data-upload-entry
                className="rounded border border-border bg-surface p-2"
                data-testid={`upload-progress-item-${entry.id}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-medium text-text">
                    {entry.fileName}
                  </span>
                  {entry.status === "uploading" && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-primary">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      {t("playground:sources.uploading", "Uploading")}
                    </span>
                  )}
                  {entry.status === "processing" && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-primary">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      {t("playground:sources.processing", "Processing")}
                    </span>
                  )}
                  {entry.status === "queued" && <span className="text-[11px] text-primary">Queued</span>}
                  {entry.status === "saved" && <span className="text-[11px] text-text-muted">Saved upload</span>}
                  {entry.status === "ready" && <span className="text-[11px] text-primary">Ready to add</span>}
                  {entry.status === "completed" && <span className="text-[11px] text-success">Added</span>}
                  {entry.status === "unconfirmed" && <span className="text-[11px] text-text-muted">{t("playground:sources.pdfUnconfirmedLabel", "Not confirmed")}</span>}
                  {entry.status === "error" && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-error">
                      <X className="h-3 w-3" />
                      {t("common:error.label", "Error")}
                    </span>
                  )}
                </div>
                {hasNumericProgress && percent != null ? (
                  <Progress
                    percent={percent}
                    size="small"
                    status={entry.status === "error" ? "exception" : entry.status === "completed" ? "success" : "active"}
                    className="mt-1"
                    showInfo={false}
                  />
                ) : (
                  <p className="mt-1 text-[11px] text-text-muted">
                    {entry.message || (entry.status === "uploading"
                      ? t(
                          "playground:sources.uploadProgressFallback",
                          "Uploading…"
                        )
                      : entry.status === "processing"
                        ? t(
                            "playground:sources.uploadQueuedProcessing",
                            "Upload complete. Processing…"
                          )
                        : entry.message ||
                          t(
                            "playground:sources.uploadProgressErrorFallback",
                            "Upload failed."
                          ))}
                  </p>
                )}
                {hasNumericProgress && entry.message && (
                  <p className="mt-1 text-[11px] text-text-muted">{entry.message}</p>
                )}
                {entry.receipt && entry.status !== "completed" && !entry.running && (
                  <div className="mt-1 flex flex-wrap gap-2">
                    {entry.status === "error" || entry.status === "unconfirmed" ? (
                      <Button size="small" onClick={event => uploadAgain(entry, event.currentTarget)}>
                        {t("playground:sources.pdfUploadAgain", "Upload again")}
                      </Button>
                    ) : (
                      <Button size="small" onClick={event => {
                        focusEntry(event.currentTarget)
                        void handlePdfUpload({ receipt: entry.receipt })
                      }}>Check saved upload</Button>
                    )}
                    <Button size="small" onClick={() => {
                      draggerContainerRef.current?.querySelector<HTMLElement>(".ant-upload-btn[role='button']")?.focus()
                      void dismissPdfUpload(entry.receipt!.id)
                    }}>{t("playground:sources.pdfDismiss", "Dismiss")}</Button>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

/**
 * UrlTab - Add content from URL
 */
const UrlTab: React.FC<{
  onAddSources: AddSourceHandler
  setProcessing: (p: boolean) => void
  setError: (e: string | null) => void
}> = ({ onAddSources, setProcessing, setError }) => {
  const { t } = useTranslation(["playground", "common"])
  const [inputMode, setInputMode] = React.useState<"single" | "batch">("single")
  const [url, setUrl] = React.useState("")
  const [batchUrls, setBatchUrls] = React.useState("")
  const [urlValidationError, setUrlValidationError] = React.useState<
    string | null
  >(null)
  const [batchResults, setBatchResults] = React.useState<
    Array<{
      url: string
      status: "added" | "error"
      message: string
    }>
  >([])

  const parseBatchUrls = React.useCallback((raw: string) => {
    const unique = new Set<string>()
    return raw
      .split(/\r?\n/g)
      .map((line) => line.trim())
      .filter((line) => {
        if (!line) return false
        if (unique.has(line)) return false
        unique.add(line)
        return true
      })
  }, [])

  const buildSourceFromUrlResponse = React.useCallback(
    (rawUrl: string, added: ReturnType<typeof extractMediaFromAddResponse>) => {
      if (added.mediaId == null) return null
      const type = added.mediaType
        ? getSourceTypeFromMediaType(added.mediaType)
        : getSourceTypeFromUrl(rawUrl)
      return {
        mediaId: added.mediaId,
        title: added.title || rawUrl,
        type,
        status: "processing" as const,
        url: added.url || rawUrl,
        fileSize: added.fileSize,
        duration: added.duration,
        pageCount: added.pageCount,
        sourceCreatedAt: added.sourceCreatedAt,
        thumbnailUrl: added.thumbnailUrl
      }
    },
    []
  )

  const invalidUrlMessage = t(
    "playground:sources.invalidUrl",
    "Enter a valid URL starting with http:// or https://."
  )

  const handleAddUrl = async () => {
    const singleUrl = url.trim()
    const batchUrlList = parseBatchUrls(batchUrls)
    if (inputMode === "single" && !singleUrl) return
    if (inputMode === "batch" && batchUrlList.length === 0) return

    setError(null)
    setUrlValidationError(null)
    setBatchResults([])

    if (inputMode === "single" && !isValidSourceUrl(singleUrl)) {
      setUrlValidationError(invalidUrlMessage)
      return
    }

    setProcessing(true)

    try {
      if (inputMode === "single") {
        // Use the media/add endpoint with URL
        const response = await tldwClient.addMedia(singleUrl, {
          ...WORKSPACE_RAG_INGEST_FIELDS
        })
        const added = extractMediaFromAddResponse(response)
        const source = buildSourceFromUrlResponse(singleUrl, added)

        if (source) {
          await onAddSources([source])
          setUrl("")
          return
        }

        setError(t("playground:sources.urlError", "Failed to add URL"))
        return
      }

      const addedSources: AddSourceCandidate[] = []
      const results: Array<{
        url: string
        status: "added" | "error"
        message: string
      }> = []

      for (const rawUrl of batchUrlList) {
        if (!isValidSourceUrl(rawUrl)) {
          setUrlValidationError(invalidUrlMessage)
          results.push({
            url: rawUrl,
            status: "error",
            message: invalidUrlMessage
          })
          continue
        }

        try {
          const response = await tldwClient.addMedia(rawUrl, {
            ...WORKSPACE_RAG_INGEST_FIELDS
          })
          const added = extractMediaFromAddResponse(response)
          const source = buildSourceFromUrlResponse(rawUrl, added)
          if (!source) {
            results.push({
              url: rawUrl,
              status: "error",
              message: t(
                "playground:sources.batchResultInvalid",
                "No media ID returned"
              )
            })
            continue
          }

          addedSources.push(source)
          results.push({
            url: rawUrl,
            status: "added",
            message: t("playground:sources.batchUrlAdded", "Added")
          })
        } catch (error) {
          results.push({
            url: rawUrl,
            status: "error",
            message: mapSourceIngestionError(error)
          })
        }
      }

      setBatchResults(results)

      if (addedSources.length > 0) {
        const hasFailures = results.some((entry) => entry.status === "error")
        await onAddSources(addedSources, { closeModal: !hasFailures })
        if (!hasFailures) {
          setBatchUrls("")
        }
      }

      const failedCount = results.filter((entry) => entry.status === "error").length
      if (failedCount > 0) {
        setError(
          t(
            "playground:sources.batchUrlSummary",
            "Added {{added}} of {{total}} URLs. {{failed}} failed.",
            {
              added: addedSources.length,
              total: results.length,
              failed: failedCount
            }
          )
        )
      }
    } catch (err) {
      setError(mapSourceIngestionError(err))
    } finally {
      setProcessing(false)
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <div className="mb-2 inline-flex rounded border border-border bg-surface2 p-0.5">
          <button
            type="button"
            onClick={() => setInputMode("single")}
            className={`rounded px-2 py-1 text-xs font-medium ${
              inputMode === "single"
                ? "bg-surface text-text shadow-sm"
                : "text-text-muted hover:text-text"
            }`}
          >
            {t("playground:sources.urlModeSingle", "Single URL")}
          </button>
          <button
            type="button"
            onClick={() => setInputMode("batch")}
            className={`rounded px-2 py-1 text-xs font-medium ${
              inputMode === "batch"
                ? "bg-surface text-text shadow-sm"
                : "text-text-muted hover:text-text"
            }`}
          >
            {t("playground:sources.urlModeBatch", "Batch (one per line)")}
          </button>
        </div>

        {inputMode === "single" ? (
          <>
            <label className="mb-1 block text-sm font-medium text-text">
              {t("playground:sources.urlLabel", "Enter URL")}
            </label>
            <Input
              prefix={<Link className="h-4 w-4 text-text-muted" />}
              aria-label={t("playground:sources.sourceUrlLabel", "Source URL")}
              value={url}
              onChange={(e) => {
                setUrl(e.target.value)
                setUrlValidationError(null)
              }}
              onPressEnter={handleAddUrl}
              placeholder={t(
                "playground:sources.urlPlaceholder",
                "https://example.com/article or YouTube URL"
              )}
              size="large"
              status={urlValidationError ? "error" : undefined}
              aria-describedby={
                urlValidationError ? "workspace-url-validation-error" : undefined
              }
              aria-invalid={Boolean(urlValidationError)}
            />
            {urlValidationError && (
              <p
                id="workspace-url-validation-error"
                className="mt-1 text-xs text-error"
              >
                {urlValidationError}
              </p>
            )}
          </>
        ) : (
          <>
            <label className="mb-1 block text-sm font-medium text-text">
              {t("playground:sources.urlBatchLabel", "Add one URL per line")}
            </label>
            <TextArea
              aria-label={t("playground:sources.sourceUrlsLabel", "Source URLs")}
              value={batchUrls}
              onChange={(event) => {
                setBatchUrls(event.target.value)
                setUrlValidationError(null)
              }}
              rows={7}
              placeholder={t(
                "playground:sources.urlBatchPlaceholder",
                "https://example.com/article-1\nhttps://example.com/article-2"
              )}
              status={urlValidationError ? "error" : undefined}
              aria-describedby={
                urlValidationError ? "workspace-url-validation-error" : undefined
              }
              aria-invalid={Boolean(urlValidationError)}
            />
            {urlValidationError && (
              <p
                id="workspace-url-validation-error"
                className="mt-1 text-xs text-error"
              >
                {urlValidationError}
              </p>
            )}
          </>
        )}
      </div>
      <p className="text-xs text-text-muted">
        {t(
          "playground:sources.urlSupportHint",
          "Supports websites, YouTube videos, and direct file links"
        )}
      </p>
      <Button
        type="primary"
        onClick={handleAddUrl}
        disabled={
          inputMode === "single"
            ? !url.trim()
            : parseBatchUrls(batchUrls).length === 0
        }
        className="w-full"
      >
        {inputMode === "single"
          ? t("playground:sources.addUrl", "Add URL")
          : t("playground:sources.addUrlBatch", "Add URLs")}
      </Button>
      {inputMode === "batch" && batchResults.length > 0 && (
        <div className="max-h-40 overflow-y-auto rounded border border-border bg-surface2/30 p-2">
          {batchResults.map((entry) => (
            <div
              key={`${entry.url}-${entry.status}`}
              className="flex items-start justify-between gap-2 border-b border-border/60 py-1 text-xs last:border-b-0"
            >
              <span className="truncate text-text" title={entry.url}>
                {entry.url}
              </span>
              <span
                className={
                  entry.status === "added" ? "text-success" : "text-error"
                }
              >
                {entry.status === "added"
                  ? t("common:added", "Added")
                  : entry.message}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

/**
 * PasteTab - Paste text content
 */
const PasteTab: React.FC<{
  onAddSources: AddSourceHandler
  setProcessing: (p: boolean) => void
  setError: (e: string | null) => void
  error?: string | null
}> = ({ onAddSources, setProcessing, setError, error }) => {
  const { t } = useTranslation(["playground", "common"])
  const [title, setTitle] = React.useState("")
  const [content, setContent] = React.useState("")
  const pasteAuthRecoveryError = t(
    "playground:sources.pasteAuthRecoveryError",
    "You need to finish server setup or sign in before adding sources. Your pasted text is still here."
  )

  const handleAddText = async () => {
    if (!content.trim()) return

    setProcessing(true)
    setError(null)

    try {
      // Create a text file and upload it
      const blob = new Blob([content], { type: "text/plain" })
      const file = new File([blob], `${title || "Pasted Text"}.txt`, {
        type: "text/plain"
      })

      const uploadMediaType = inferUploadMediaTypeFromFile(file.name, file.type)
      const response = await tldwClient.uploadMedia(file, {
        media_type: uploadMediaType,
        title: title || "Pasted Text",
        ...WORKSPACE_UPLOAD_INGEST_FIELDS
      })
      const added = extractMediaFromAddResponse(response)

      if (added.mediaId != null) {
        await onAddSources([
          {
            mediaId: added.mediaId,
            title: added.title || title || "Pasted Text",
            type: "text",
            status: "processing",
            fileSize: added.fileSize,
            duration: added.duration,
            pageCount: added.pageCount,
            sourceCreatedAt: added.sourceCreatedAt,
            thumbnailUrl: added.thumbnailUrl
          }
        ])
        setTitle("")
        setContent("")
      } else {
        setError(t("playground:sources.pasteError", "Failed to add text"))
      }
    } catch (err) {
      setError(
        isAuthRecoveryError(err)
          ? pasteAuthRecoveryError
          : mapSourceIngestionError(err)
      )
    } finally {
      setProcessing(false)
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <label className="mb-1 block text-sm font-medium text-text">
          {t("playground:sources.titleLabel", "Title (optional)")}
        </label>
        <Input
          aria-label={t(
            "playground:sources.pastedSourceTitleLabel",
            "Pasted source title"
          )}
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder={t("playground:sources.titlePlaceholder", "Give your content a title")}
        />
      </div>
      <div>
        <label className="mb-1 block text-sm font-medium text-text">
          {t("playground:sources.contentLabel", "Content")}
        </label>
        <TextArea
          aria-label={t(
            "playground:sources.pastedSourceContentLabel",
            "Pasted source content"
          )}
          value={content}
          onChange={(e) => setContent(e.target.value)}
          placeholder={t(
            "playground:sources.pastePlaceholder",
            "Paste your text content here..."
          )}
          rows={8}
        />
      </div>
      <div className="flex items-center justify-between text-xs text-text-muted">
        <span>
          {t("playground:sources.charCount", "{{count}} characters", {
            count: content.length
          })}
        </span>
      </div>
      <Button
        type="primary"
        onClick={handleAddText}
        disabled={!content.trim()}
        className="w-full"
      >
        {t("playground:sources.addText", "Add Text")}
      </Button>
      {error === pasteAuthRecoveryError && (
        <Button onClick={handleAddText} disabled={!content.trim()} className="w-full">
          {t("playground:sources.retryAfterSetup", "Retry after setup")}
        </Button>
      )}
    </div>
  )
}

/**
 * SearchTab - Web search and add results
 */
const SearchTab: React.FC<{
  onAddSources: AddSourceHandler
  setProcessing: (p: boolean) => void
  setError: (e: string | null) => void
  sourceBrowseCapability?: ResearchWorkspaceCapability
}> = ({ onAddSources, setProcessing, setError, sourceBrowseCapability }) => {
  const { t } = useTranslation(["playground", "common"])
  const [query, setQuery] = React.useState("")
  const [results, setResults] = React.useState<any[]>([])
  const [selectedResults, setSelectedResults] = React.useState<Set<number>>(
    new Set()
  )
  const [importStates, setImportStates] = React.useState<
    Record<number, SearchResultImportState>
  >({})
  const [isSearching, setIsSearching] = React.useState(false)
  const searchBlocked = sourceBrowseCapability?.mode === "block"
  const capabilityCopy = sourceBrowseCapability
    ? getCapabilityCopy(
        sourceBrowseCapability,
        t("playground:sources.webSearchAction", "Web Search")
      )
    : null

  const getResultUrl = React.useCallback(
    (item: Record<string, unknown>) =>
      (item.url || item.link || item.source_url || "") as string,
    []
  )

  const getResultSnippet = React.useCallback(
    (item: Record<string, unknown>) =>
      (item.snippet ||
        item.content ||
        item.description ||
        item.summary ||
        "") as string,
    []
  )

  // ADR-145: Never send third-party requests to external favicon services (e.g., google.com/s2/favicons).
  const getDomainMonogram = React.useCallback((rawUrl: string): string => {
    if (!rawUrl) return "W"
    try {
      const host = new URL(rawUrl).hostname.replace(/^www\./i, "")
      return (host[0] || "W").toUpperCase()
    } catch {
      return "W"
    }
  }, [])

  const handleSearch = async () => {
    if (!query.trim() || searchBlocked) return

    setIsSearching(true)
    setError(null)
    setResults([])
    setSelectedResults(new Set())
    setImportStates({})

    try {
      const response = await tldwClient.webSearch({
        query: query.trim(),
        engine: "searx",
        result_count: 10
      })

      const resultsFromResponse = Array.isArray(
        response?.web_search_results_dict?.results
      )
        ? response.web_search_results_dict.results
        : Array.isArray(response?.results)
          ? response.results
          : []

      setResults(resultsFromResponse)
    } catch (err) {
      setError(mapSourceIngestionError(err))
    } finally {
      setIsSearching(false)
    }
  }

  const handleAddSelected = async () => {
    if (selectedResults.size === 0) return

    setProcessing(true)
    try {
      const selectedUrls = results
        .map((result, idx) => ({ result, idx }))
        .filter(({ idx }) => selectedResults.has(idx))
      const addedSources: AddSourceCandidate[] = []
      const failures: Array<{ idx: number; url: string; reason: string }> = []
      const nextImportStates: Record<number, SearchResultImportState> = {}

      for (const { result, idx } of selectedUrls) {
        const resultUrl =
          getResultUrl(result as Record<string, unknown>) || "unknown url"
        try {
          const response = await tldwClient.addMedia(resultUrl, {
            ...WORKSPACE_RAG_INGEST_FIELDS
          })
          const added = extractMediaFromAddResponse(response)
          if (added.mediaId != null) {
            addedSources.push({
              mediaId: added.mediaId,
              title: added.title || result.title || resultUrl,
              type: "website",
              status: "processing",
              url: added.url || resultUrl,
              fileSize: added.fileSize,
              duration: added.duration,
              pageCount: added.pageCount,
              sourceCreatedAt: added.sourceCreatedAt,
              thumbnailUrl: added.thumbnailUrl
            })
            nextImportStates[idx] = {
              status: "imported",
              mediaId: added.mediaId
            }
          } else {
            const reason = t(
              "playground:sources.batchResultInvalid",
              "No media ID returned"
            )
            nextImportStates[idx] = {
              status: "failed",
              reason
            }
            failures.push({
              idx,
              url: resultUrl,
              reason
            })
          }
        } catch (error) {
          const reason = mapSourceIngestionError(error)
          nextImportStates[idx] = {
            status: "failed",
            reason
          }
          failures.push({
            idx,
            url: resultUrl,
            reason
          })
        }
      }

      setImportStates((previous) => ({
        ...previous,
        ...nextImportStates
      }))
      setSelectedResults(new Set(failures.map((failure) => failure.idx)))

      if (addedSources.length > 0) {
        await onAddSources(addedSources, { closeModal: false })
      }

      if (failures.length > 0) {
        const totalCount = selectedUrls.length
        const addedCount = addedSources.length
        const details = failures
          .slice(0, 2)
          .map((failure) => `${failure.url}: ${failure.reason}`)
          .join("; ")
        const overflowCount = failures.length - 2
        const detailSuffix =
          overflowCount > 0
            ? `${details}; +${overflowCount} more`
            : details

        const summary = t(
          "playground:sources.batchResultSummary",
          "Added {{added}} of {{total}} sources. {{failed}} failed: {{details}}",
          {
            added: addedCount,
            total: totalCount,
            failed: failures.length,
            details: detailSuffix
          }
        )

        setError(summary)
      }
    } finally {
      setProcessing(false)
    }
  }

  const toggleResult = (idx: number) => {
    if (importStates[idx]?.status === "imported") return
    const newSelected = new Set(selectedResults)
    if (newSelected.has(idx)) {
      newSelected.delete(idx)
    } else {
      newSelected.add(idx)
    }
    setSelectedResults(newSelected)
  }

  return (
    <div className="space-y-4">
      {capabilityCopy ? (
        <Alert
          type={searchBlocked ? "warning" : "info"}
          title={capabilityCopy}
        />
      ) : null}
      <p className="text-xs text-text-muted">
        {t(
          "playground:sources.webSearchEgressNotice",
          "Queries your server's configured Searx web search engine (ADR-090). Select results to ingest into this workspace."
        )}
      </p>
      <div className="flex gap-2">
        <Input
          prefix={<Search className="h-4 w-4 text-text-muted" />}
          aria-label={t("playground:sources.searchWebLabel", "Search the web")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onPressEnter={handleSearch}
          placeholder={t("playground:sources.searchPlaceholder", "Search the web...")}
          size="large"
          className="flex-1"
        />
        <Button
          type="primary"
          onClick={handleSearch}
          loading={isSearching}
          disabled={!query.trim() || searchBlocked}
        >
          {t("common:search", "Search")}
        </Button>
      </div>

      {results.length > 0 && (
        <>
          <div
            className="max-h-64 overflow-y-auto rounded border border-border"
            role="listbox"
            aria-multiselectable="true"
            aria-label={t("playground:sources.webSearchResults", "Web search results")}
          >
            {results.map((item, idx) => {
              const record = item as Record<string, unknown>
              const resultUrl = getResultUrl(record)
              const resultSnippet = getResultSnippet(record)
              const domainMonogram = getDomainMonogram(resultUrl)
              const resultTitle = item.title || resultUrl || `Result ${idx + 1}`
              const importState = importStates[idx]
              const isImported = importState?.status === "imported"

              return (
                <div
                  key={`${resultUrl || resultTitle}-${idx}`}
                  role="option"
                  className={`p-3 transition hover:bg-surface2 ${
                    isImported ? "cursor-default" : "cursor-pointer"
                  } ${
                    selectedResults.has(idx) ? "bg-primary/10" : ""
                  }`}
                  tabIndex={0}
                  aria-selected={selectedResults.has(idx)}
                  onClick={() => toggleResult(idx)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault()
                      toggleResult(idx)
                    }
                  }}
                >
                  <div className="flex items-start gap-2">
                    <Checkbox
                      aria-label={t(
                        "playground:sources.selectResult",
                        "Select {{title}}",
                        { title: resultTitle }
                      )}
                      checked={selectedResults.has(idx)}
                      disabled={isImported}
                      onClick={(event) => event.stopPropagation()}
                      onChange={() => toggleResult(idx)}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-start gap-2">
                        <span
                          aria-hidden="true"
                          data-testid={`search-result-monogram-${idx}`}
                          className="mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded bg-surface2 text-[10px] font-semibold text-text-muted"
                        >
                          {domainMonogram}
                        </span>
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-sm font-medium text-text">
                            {resultTitle}
                          </p>
                          <p className="truncate text-xs text-text-muted">
                            {resultUrl}
                          </p>
                          {resultSnippet ? (
                            <p className="mt-0.5 line-clamp-2 text-xs text-text-subtle">
                              {resultSnippet}
                            </p>
                          ) : null}
                          {importState ? (
                            <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
                              {importState.status === "imported" ? (
                                <>
                                  <span className="rounded border border-success/30 bg-success/10 px-2 py-0.5 font-medium text-success">
                                    {t(
                                      "playground:sources.searchResultQueued",
                                      "Queued as workspace source"
                                    )}
                                  </span>
                                  <span className="text-text-muted">
                                    {t(
                                      "playground:sources.searchResultMediaId",
                                      "Media #{{mediaId}}",
                                      { mediaId: importState.mediaId }
                                    )}
                                  </span>
                                </>
                              ) : (
                                <>
                                  <span className="rounded border border-danger/30 bg-danger/10 px-2 py-0.5 font-medium text-danger">
                                    {t(
                                      "playground:sources.searchResultFailed",
                                      "Failed to import"
                                    )}
                                  </span>
                                  <span className="text-danger">
                                    {importState.reason}
                                  </span>
                                </>
                              )}
                            </div>
                          ) : null}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
          <Button
            type="primary"
            onClick={handleAddSelected}
            disabled={selectedResults.size === 0}
            className="w-full"
          >
            {t("playground:sources.addSelected", "Add {{count}} selected", {
              count: selectedResults.size
            })}
          </Button>
        </>
      )}

      {isSearching && (
        <div className="flex justify-center py-8">
          <Spin />
        </div>
      )}
    </div>
  )
}

/**
 * ExistingTab - Pick from already-ingested media
 */
const ExistingTab: React.FC<{
  onAddSources: AddSourceHandler
  setProcessing: (p: boolean) => void
  setError: (e: string | null) => void
}> = ({ onAddSources, setProcessing, setError }) => {
  const { t } = useTranslation(["playground", "common"])
  const tRef = React.useRef(t)
  React.useEffect(() => {
    tRef.current = t
  }, [t])
  const [searchQuery, setSearchQuery] = React.useState("")
  const [mediaTypeFilter, setMediaTypeFilter] = React.useState("all")
  const [keywordFilterInput, setKeywordFilterInput] = React.useState("")
  const [sortBy, setSortBy] = React.useState<ExistingMediaSortBy>("relevance")
  const [media, setMedia] = React.useState<MediaLibraryItem[]>([])
  const [isLoading, setIsLoading] = React.useState(false)
  const [loadError, setLoadError] = React.useState<string | null>(null)
  const [selectedMediaKeys, setSelectedMediaKeys] = React.useState<Set<string>>(
    new Set()
  )
  const [currentPage, setCurrentPage] = React.useState(1)
  const [totalCount, setTotalCount] = React.useState(0)
  const [hasMore, setHasMore] = React.useState(false)
  const mediaRef = React.useRef<any[]>([])

  // Already added source media IDs
  const sources = useWorkspaceStore((s) => s.sources)
  const existingMediaIds = React.useMemo(
    () => new Set(sources.map((s) => String(s.mediaId))),
    [sources]
  )

  const setMediaList = React.useCallback((items: any[]) => {
    mediaRef.current = items
    setMedia(items)
  }, [])

  const dedupeMediaItems = React.useCallback((items: unknown[]) => {
    const itemMap = new Map<string, any>()
    for (const item of items) {
      const key = getMediaLibraryItemKey(item)
      if (key == null) continue
      itemMap.set(key, item)
    }
    return Array.from(itemMap.values())
  }, [])

  const fetchMediaFromServer = React.useCallback(
    async (
      filters: ExistingMediaFilters,
      options?: { silent?: boolean; page?: number; append?: boolean }
    ) => {
      const shouldShowLoading = !options?.silent
      if (shouldShowLoading) {
        setIsLoading(true)
      }
      setLoadError(null)
      const page = options?.page || 1
      const append = Boolean(options?.append)

      try {
        let response
        if (hasActiveExistingMediaFilters(filters)) {
          response = await tldwClient.searchMedia(
            buildMediaSearchPayload(filters),
            { page, results_per_page: 50 }
          )
        } else {
          response = await tldwClient.listMedia({
            page,
            results_per_page: 50,
            include_keywords: true
          })
        }

        const normalized = normalizeMediaLibraryResponse(
          response,
          append ? mediaRef.current.length : undefined
        )
        const nextItems = append
          ? [...mediaRef.current, ...normalized.items]
          : normalized.items
        const dedupedItems = dedupeMediaItems(nextItems)
        const normalizedTotal = Math.max(normalized.totalCount, dedupedItems.length)

        setMediaList(dedupedItems)
        setSelectedMediaKeys((previous) => {
          const availableKeys = new Set(dedupedItems.map(getMediaLibraryItemKey))
          return new Set(
            Array.from(previous).filter((key) => availableKeys.has(key))
          )
        })
        setTotalCount(normalizedTotal)
        setCurrentPage(page)
        setHasMore(dedupedItems.length < normalizedTotal)

      } catch (err) {
        setLoadError(
          isAuthRecoveryError(err)
            ? tRef.current(
                "playground:sources.mediaLibraryAuthRecovery",
                "Sign in or finish server setup to browse your media library."
              )
            : tRef.current(
                "playground:sources.mediaLibraryLoadError",
                "Unable to load media. Please try again."
              )
        )
      } finally {
        if (shouldShowLoading) {
          setIsLoading(false)
        }
      }
    },
    [dedupeMediaItems, setMediaList]
  )

  const loadMedia = React.useCallback(
    async (filters: ExistingMediaFilters = DEFAULT_EXISTING_MEDIA_FILTERS) => {
      setCurrentPage(1)
      setSelectedMediaKeys(new Set())
      await fetchMediaFromServer(filters, { page: 1 })
    },
    [fetchMediaFromServer]
  )

  React.useEffect(() => {
    void loadMedia(DEFAULT_EXISTING_MEDIA_FILTERS)
  }, [loadMedia])

  const currentFilters = React.useMemo<ExistingMediaFilters>(
    () => ({
      query: searchQuery,
      mediaType: mediaTypeFilter,
      keywords: keywordFilterInput,
      sortBy
    }),
    [keywordFilterInput, mediaTypeFilter, searchQuery, sortBy]
  )
  const filtersActive = hasActiveExistingMediaFilters(currentFilters)

  const handleSearch = () => {
    setCurrentPage(1)
    void loadMedia(currentFilters)
  }

  const handleClearFilters = () => {
    setSearchQuery("")
    setMediaTypeFilter("all")
    setKeywordFilterInput("")
    setSortBy("relevance")
    setCurrentPage(1)
    setSelectedMediaKeys(new Set())
    void fetchMediaFromServer(DEFAULT_EXISTING_MEDIA_FILTERS, { page: 1 })
  }

  const handleLoadMore = () => {
    if (isLoading || !hasMore) return
    void fetchMediaFromServer(currentFilters, {
      page: currentPage + 1,
      append: true
    })
  }

  const handleAddSelected = () => {
    const selectedItems = media.filter((m) => {
      const key = getMediaLibraryItemKey(m)
      const mediaId = Number(m.media_id ?? m.id)
      return (
        key != null &&
        Number.isFinite(mediaId) &&
        selectedMediaKeys.has(key) &&
        !existingMediaIds.has(key)
      )
    })

    const newSources: AddSourceCandidate[] = selectedItems.map((m) => ({
      mediaId: Number(m.media_id ?? m.id),
      title: getMediaLibraryTitle(m),
      type: getSourceTypeFromMediaType(getMediaLibraryTypeLabel(m)) as WorkspaceSourceType,
      status: "ready" as const,
      url: toOptionalString(m.url) || toOptionalString(m.source_url),
      fileSize: toOptionalNumber(m.file_size ?? m.filesize ?? m.size),
      duration: toOptionalNumber(m.duration_seconds ?? m.duration),
      pageCount: toOptionalNumber(m.page_count ?? m.pages),
      sourceCreatedAt:
        parseSourceCreatedAt(m.created_at ?? m.createdAt ?? m.date_added) ||
        undefined,
      thumbnailUrl: toOptionalString(m.thumbnail_url) || toOptionalString(m.thumbnail)
    }))

    if (newSources.length > 0) {
      void onAddSources(newSources)
    }
  }

  const toggleMedia = (key: string) => {
    const newSelected = new Set(selectedMediaKeys)
    if (newSelected.has(key)) {
      newSelected.delete(key)
    } else {
      newSelected.add(key)
    }
    setSelectedMediaKeys(newSelected)
  }

  const availableMedia = media.filter((m) => {
    const key = getMediaLibraryItemKey(m)
    return key != null && !existingMediaIds.has(key)
  })
  const visibleTotalCount =
    totalCount > 0
      ? Math.max(totalCount - existingMediaIds.size, availableMedia.length)
      : availableMedia.length
  const allVisibleMediaAlreadyAdded =
    media.length > 0 && availableMedia.length === 0
  const alreadyAddedVisibleCount = Math.max(
    0,
    media.length - availableMedia.length
  )
  const allVisibleMediaAlreadyAddedDescription = filtersActive
    ? t(
        "playground:sources.matchingMediaAlreadyAdded",
        alreadyAddedVisibleCount === 1
          ? "{{count}} matching media item is already in this workspace"
          : "{{count}} matching media items are already in this workspace",
        { count: alreadyAddedVisibleCount }
      )
    : t(
        "playground:sources.allVisibleMediaAlreadyAdded",
        "All visible media are already in this workspace"
      )

  return (
    <div className="space-y-4">
      <div className="space-y-2 rounded border border-border bg-surface2/30 p-2">
        <div className="flex gap-2">
          <Input
            aria-label={t("playground:sources.searchMediaLabel", "Search media")}
            prefix={<Search className="h-4 w-4 text-text-muted" />}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onPressEnter={handleSearch}
            placeholder={t("playground:sources.searchExisting", "Search your media library...")}
            className="flex-1"
          />
          <Button
            aria-label={t("common:search", "Search")}
            onClick={handleSearch}
            loading={isLoading}
          >
            {t("common:search", "Search")}
          </Button>
        </div>
        <div className="grid gap-2 sm:grid-cols-[1fr_1fr_auto]">
          <label className="min-w-0">
            <span className="mb-1 block text-[11px] font-medium text-text-muted">
              {t("playground:sources.mediaTypeFilter", "Media type")}
            </span>
            <select
              aria-label={t("playground:sources.mediaTypeFilter", "Media type")}
              value={mediaTypeFilter}
              onChange={(event) => setMediaTypeFilter(event.target.value)}
              className="h-8 w-full rounded border border-border bg-surface px-2 text-xs text-text"
            >
              {EXISTING_MEDIA_TYPE_FILTERS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="min-w-0">
            <span className="mb-1 block text-[11px] font-medium text-text-muted">
              {t("playground:sources.sortMedia", "Sort media")}
            </span>
            <select
              aria-label={t("playground:sources.sortMedia", "Sort media")}
              value={sortBy}
              onChange={(event) => setSortBy(event.target.value as ExistingMediaSortBy)}
              className="h-8 w-full rounded border border-border bg-surface px-2 text-xs text-text"
            >
              {EXISTING_MEDIA_SORT_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          {filtersActive && (
            <Button onClick={handleClearFilters} className="self-end">
              {t("playground:sources.clearFilters", "Clear filters")}
            </Button>
          )}
        </div>
        <Input
          aria-label={t("playground:sources.keywordFilter", "Keywords")}
          value={keywordFilterInput}
          onChange={(event) => setKeywordFilterInput(event.target.value)}
          onPressEnter={handleSearch}
          placeholder={t(
            "playground:sources.keywordFilterPlaceholder",
            "Filter keywords, comma-separated"
          )}
        />
      </div>

      {isLoading ? (
        <div className="flex justify-center py-8">
          <Spin />
        </div>
      ) : loadError ? (
        <Alert type="error" title={loadError} showIcon />
      ) : allVisibleMediaAlreadyAdded ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={allVisibleMediaAlreadyAddedDescription}
        />
      ) : availableMedia.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={t(
            "playground:sources.noMediaFound",
            "No available media found"
          )}
        />
      ) : (
        <>
          <p className="text-xs text-text-muted">
            {t(
              "playground:sources.libraryCount",
              "Showing {{shown}} of {{total}}",
              {
                shown: availableMedia.length,
                total: visibleTotalCount
              }
            )}
          </p>
          <div
            className="max-h-64 overflow-y-auto rounded border border-border"
            role="listbox"
            aria-multiselectable="true"
            aria-label={t("playground:sources.mediaLibraryResults", "Media library items")}
          >
            {availableMedia.map((item) => {
                const key = getMediaLibraryItemKey(item)
                if (key == null) return null
                const title = getMediaLibraryTitle(item)
                const keywords = getMediaLibraryKeywords(item)
                return (
                  <div
                    key={key}
                    role="option"
                    className={`cursor-pointer p-3 transition hover:bg-surface2 ${
                      selectedMediaKeys.has(key) ? "bg-primary/10" : ""
                    }`}
                    tabIndex={0}
                    aria-selected={selectedMediaKeys.has(key)}
                    onClick={() => toggleMedia(key)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault()
                        toggleMedia(key)
                      }
                    }}
                  >
                    <div className="flex items-start gap-2">
                      <Checkbox
                        aria-label={t(
                          "playground:sources.selectLibraryItem",
                          "Select {{title}}",
                          { title }
                        )}
                        checked={selectedMediaKeys.has(key)}
                        onClick={(event) => event.stopPropagation()}
                        onChange={() => toggleMedia(key)}
                      />
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-text">
                          {title}
                        </p>
                        <p className="text-xs text-text-muted capitalize">
                          {getMediaLibraryTypeLabel(item)}
                        </p>
                        {keywords.length > 0 && (
                          <div className="mt-1 flex flex-wrap gap-1">
                            {keywords.map((keyword) => (
                              <span
                                key={keyword}
                                className="rounded bg-surface2 px-1.5 py-0.5 text-[10px] text-text-muted"
                              >
                                {keyword}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
          </div>
          <Button
            type="primary"
            onClick={handleAddSelected}
            disabled={selectedMediaKeys.size === 0}
            className="w-full"
          >
            {t("playground:sources.addSelected", "Add {{count}} selected", {
              count: selectedMediaKeys.size
            })}
          </Button>
          {hasMore && (
            <Button onClick={handleLoadMore} loading={isLoading} className="w-full">
              {t("playground:sources.loadMore", "Load more")}
            </Button>
          )}
        </>
      )}
      <ZoteroLibrarySection
        setError={setError}
        onImported={() => void loadMedia(currentFilters)}
      />
    </div>
  )
}

const VIDEO_SOURCE_HOSTS = ["youtube.com", "youtu.be", "vimeo.com"] as const

const hostnameMatchesDomain = (hostname: string, domain: string): boolean =>
  hostname === domain || hostname.endsWith(`.${domain}`)

// Helper functions
function getSourceTypeFromFile(file: File): WorkspaceSourceType {
  const ext = file.name.split(".").pop()?.toLowerCase() || ""
  const mimeType = file.type.toLowerCase()

  if (ext === "pdf" || mimeType === "application/pdf") return "pdf"
  if (["mp4", "webm", "mkv", "ogm", "avi", "mov"].includes(ext) || mimeType.startsWith("video/"))
    return "video"
  if (["mp3", "wav", "m4a", "ogg", "flac"].includes(ext) || mimeType.startsWith("audio/"))
    return "audio"
  if (["docx", "odt", "rtf", "epub", "xhtml", "xml", "json"].includes(ext))
    return "document"
  if (["txt", "md", "markdown"].includes(ext)) return "text"
  if (["html", "htm"].includes(ext)) return "website"

  return ext ? "text" : "document"
}

function getSourceTypeFromUrl(url: string): WorkspaceSourceType {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return "website"
  }

  const hostname = parsed.hostname.toLowerCase()
  if (VIDEO_SOURCE_HOSTS.some((domain) => hostnameMatchesDomain(hostname, domain))) {
    return "video"
  }

  const pathname = parsed.pathname.toLowerCase()
  if (pathname.endsWith(".pdf")) return "pdf"
  if (pathname.match(/\.(mp3|wav|m4a|ogg|flac)$/)) return "audio"
  if (pathname.match(/\.(mp4|webm|mkv|ogm|avi|mov)$/)) return "video"

  return "website"
}

function getSourceTypeFromMediaType(mediaType: string): WorkspaceSourceType {
  const type = mediaType?.toLowerCase() || ""
  if (type.includes("pdf")) return "pdf"
  if (type.includes("video")) return "video"
  if (type.includes("audio")) return "audio"
  if (type.includes("website") || type.includes("web") || type.includes("url"))
    return "website"
  if (type.includes("text")) return "text"
  return "document"
}

/**
 * AddSourceModal - Modal for adding sources to workspace
 */
export const AddSourceModal: React.FC<AddSourceModalProps> = ({
  researchWorkspaceCapabilities
}) => {
  const { t } = useTranslation(["playground", "common"])
  const isMobile = useMobile()

  // Store state
  const isOpen = useWorkspaceStore((s) => s.addSourceModalOpen)
  const activeTab = useWorkspaceStore((s) => s.addSourceModalTab)
  const isProcessing = useWorkspaceStore((s) => s.addSourceProcessing)
  const error = useWorkspaceStore((s) => s.addSourceError)

  // Store actions
  const closeModal = useWorkspaceStore((s) => s.closeAddSourceModal)
  const setTab = useWorkspaceStore((s) => s.setAddSourceModalTab)
  const setProcessing = useWorkspaceStore((s) => s.setAddSourceProcessing)
  const setError = useWorkspaceStore((s) => s.setAddSourceError)
  const addSource = useWorkspaceStore((s) => s.addSource)
  const sources = useWorkspaceStore((s) => s.sources)
  const workspaceTag = useWorkspaceStore((s) => s.workspaceTag)
  const [addToNeedsReview, setAddToNeedsReview] = React.useState(false)
  const [tabUsage, setTabUsage] = React.useState<AddSourceTabUsage>(() =>
    readAddSourceTabUsage()
  )
  const sourceBrowseCapability = React.useMemo(
    () =>
      researchWorkspaceCapabilities
        ? getCapability(researchWorkspaceCapabilities, "source_browse")
        : undefined,
    [researchWorkspaceCapabilities]
  )

  React.useEffect(() => {
    if (!isOpen) return
    setAddToNeedsReview(false)
    setTabUsage(readAddSourceTabUsage())
  }, [isOpen])

  React.useEffect(() => {
    persistAddSourceTabUsage(tabUsage)
  }, [tabUsage])

  const handleAddSources: AddSourceHandler = async (
    sourceCandidates,
    options
  ) => {
    options?.assertCurrent?.()
    // Check for duplicates before adding
    const existingMediaIds = new Set((sources || []).map((s) => s.mediaId))
    const duplicates = sourceCandidates.filter((s) =>
      existingMediaIds.has(s.mediaId)
    )
    const newSources = sourceCandidates.filter(
      (s) => !existingMediaIds.has(s.mediaId)
    )

    if (duplicates.length > 0 && newSources.length === 0) {
      message.warning(
        t(
          "playground:sources.allDuplicates",
          duplicates.length === 1
            ? "This source is already in your workspace"
            : "These sources are already in your workspace"
        )
      )
      return
    }

    if (duplicates.length > 0) {
      message.info(
        t("playground:sources.someDuplicatesSkipped", {
          defaultValue: "{{count}} duplicate source(s) skipped",
          count: duplicates.length
        })
      )
    }

    // Add only new sources to workspace
    for (const source of newSources) {
      options?.assertCurrent?.()
      addSource(
        options?.needsReview ?? addToNeedsReview
          ? { ...source, reviewState: "needs_review" as const }
          : source
      )

      // Tag media with workspace tag
      if (workspaceTag) {
        void tldwClient
          .updateMediaKeywords(
            source.mediaId,
            {
              keywords: [workspaceTag],
              mode: "add"
            },
            {
              suppressBackendUnavailableEvent: true,
              ...(options?.requestScope ? { requestScope: options.requestScope } : {})
            }
          )
          .catch(() => {
            // Continue even if best-effort workspace tagging fails.
          })
      }
    }

    if (options?.closeModal ?? true) {
      // Close modal after successful add
      closeModal()
    }
  }

  const uploads = useSourceUploads({
    isOpen, needsReview: addToNeedsReview, onAddSources: handleAddSources, setProcessing, setError
  })
  const handleCancel = () => {
    if (uploads.uploadProgressEntries.some(entry => entry.running))
      message.info(t("playground:sources.pdfContinuesAfterClose",
        "Your PDF is still being prepared. It will be added to your sources when it is ready."))
    closeModal()
  }

  const tabItems = [
    {
      key: "upload",
      label: (
        <span className="flex items-center gap-1.5">
          <UploadIcon className="h-4 w-4" />
          {t("playground:sources.tabUpload", "Upload")}
        </span>
      ),
      children: (
        <UploadTab uploads={uploads} setError={setError} />
      )
    },
    {
      key: "existing",
      label: (
        <span className="flex items-center gap-1.5">
          <Database className="h-4 w-4" />
          {t("playground:sources.tabExisting", "My Media")}
        </span>
      ),
      children: (
        <ExistingTab
          onAddSources={handleAddSources}
          setProcessing={setProcessing}
          setError={setError}
        />
      )
    },
    {
      key: "discover",
      label: (
        <span className="flex items-center gap-1.5">
          <BookOpen className="h-4 w-4" />
          {t("playground:sources.tabDiscoverPapers", "Discover Papers")}
        </span>
      ),
      children: (
        <DiscoverPapersTab
          onAddSources={handleAddSources}
          setProcessing={setProcessing}
          setError={setError}
        />
      )
    },
    {
      key: "url",
      label: (
        <span className="flex items-center gap-1.5">
          <Link className="h-4 w-4" />
          {t("playground:sources.tabUrl", "URL")}
        </span>
      ),
      children: (
        <UrlTab
          onAddSources={handleAddSources}
          setProcessing={setProcessing}
          setError={setError}
        />
      )
    },
    {
      key: "paste",
      label: (
        <span className="flex items-center gap-1.5">
          <FileText className="h-4 w-4" />
          {t("playground:sources.tabPaste", "Paste")}
        </span>
      ),
      children: (
        <PasteTab
          onAddSources={handleAddSources}
          setProcessing={setProcessing}
          setError={setError}
          error={error}
        />
      )
    },
    {
      key: "search",
      label: (
        <span className="flex items-center gap-1.5">
          <Search className="h-4 w-4" />
          {t("playground:sources.tabWebSearch", "Web Search")}
        </span>
      ),
      children: (
        <SearchTab
          onAddSources={handleAddSources}
          setProcessing={setProcessing}
          setError={setError}
          sourceBrowseCapability={sourceBrowseCapability}
        />
      )
    }
  ]

  // Use a fixed tab order so tabs don't shift based on usage frequency.
  // Tab usage is still tracked (for potential analytics) but no longer
  // drives the rendered order.
  const orderedTabItems = React.useMemo(() => {
    const itemMap = new Map<AddSourceTab, (typeof tabItems)[number]>(
      tabItems.map((item) => [item.key as AddSourceTab, item])
    )
    return DEFAULT_ADD_SOURCE_TAB_ORDER
      .map((tab) => itemMap.get(tab))
      .filter((item): item is (typeof tabItems)[number] => Boolean(item))
  }, [tabItems])

  const handleTabChange = React.useCallback(
    (key: string) => {
      if (!isAddSourceTab(key)) return
      setTab(key)
      setTabUsage((previous) => ({
        ...previous,
        [key]: previous[key] + 1
      }))
    },
    [setTab]
  )

  return (
    <Modal
      open={isOpen}
      onCancel={handleCancel}
      title={t("playground:sources.addSourceTitle", "Add Sources")}
      footer={null}
      width={isMobile ? "100%" : 740}
      style={isMobile ? { top: 0, paddingBottom: 0 } : undefined}
      styles={
        isMobile
          ? {
              body: {
                maxHeight: "70vh",
                overflowY: "auto"
              }
            }
          : undefined
      }
      destroyOnHidden
    >
      <Spin spinning={isProcessing}>
        {error && (
          <Alert
            type="error"
            title={error}
            closable
            onClose={() => setError(null)}
            className="mb-4"
          />
        )}
        <label className="mb-3 flex cursor-pointer items-center gap-2 text-sm font-medium text-text">
          <input
            type="checkbox"
            checked={addToNeedsReview}
            onChange={(event) => setAddToNeedsReview(event.target.checked)}
          />
          <span>{t("playground:sources.addToNeedsReview", "Add to Needs Review")}</span>
        </label>
        <Tabs
          activeKey={activeTab}
          onChange={handleTabChange}
          items={orderedTabItems}
        />
      </Spin>
    </Modal>
  )
}

export default AddSourceModal
