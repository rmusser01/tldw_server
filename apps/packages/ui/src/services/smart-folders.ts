import { bgRequest } from "@/services/background-proxy"
import type {
  ArticleGroup, ExceptionChange, ExceptionPage, FilingBatch, Folder, FolderCapabilities, FolderDraft, FolderOperation, FolderPage, FolderPause,
  FolderProvider, FolderSelectors, FolderSummary, Grant, GrantRequest, Preview
} from "@/types/smart-folders"
import type { ReadResult } from "@/types/watchlists"

const base = "/api/v1/watchlists/smart-folders"
const folderPath = (uid: string) => `${base}/${encodeURIComponent(uid)}` as const

// A fresh signal isolates each observation from the proxy's path-only in-flight GET cache.
export const folderCapabilities = (abortSignal?: AbortSignal) =>
  bgRequest<FolderCapabilities>({ method: "GET", path: `${base}/capabilities`, expectedStatuses: [404], abortSignal })

export const folderSelectors = (abortSignal?: AbortSignal) =>
  bgRequest<FolderSelectors>({ method: "GET", path: `${base}/selectors`, abortSignal })

export const listFolders = (abortSignal?: AbortSignal) =>
  bgRequest<{ folders: FolderSummary[] }>({ method: "GET", path: base, abortSignal })

export const folderExceptions = (uid: string, cursor: string | null, abortSignal: AbortSignal) => {
  const query = new URLSearchParams({ limit: "50" })
  if (cursor) query.set("cursor", cursor)
  return bgRequest<ExceptionPage>({ method: "GET", path: `${folderPath(uid)}/exceptions?${query}`, abortSignal })
}

export const setFolderException = (uid: string, input: ExceptionChange): Promise<Folder> => {
  const { target_uid, expected_revision, kind } = input
  return bgRequest<Folder>({
    method: "PUT", path: `${folderPath(uid)}/exceptions/${encodeURIComponent(target_uid)}?expected_revision=${expected_revision}`,
    body: { kind }
  })
}

export const folderProviders = (abortSignal: AbortSignal) =>
  bgRequest<FolderProvider[]>({ method: "GET", path: `${base}/providers`, abortSignal })

export const grantFolderProcessing = (input: GrantRequest): Promise<Grant> =>
  bgRequest<Grant>({ method: "POST", path: `${base}/grants`, body: input })

export const revokeFolderProcessing = (uid: string, abortSignal?: AbortSignal): Promise<void> =>
  bgRequest<void>({ method: "DELETE", path: `${base}/grants/${encodeURIComponent(uid)}`, abortSignal })

const withGrant = (query: string, grantUid?: string) =>
  grantUid ? `${query}${query ? "&" : "?"}grant_uid=${encodeURIComponent(grantUid)}` : query

export const saveFolder = (draft: FolderDraft, revision?: number, grantUid?: string) => draft.uid
  ? bgRequest<FolderSummary>({
    method: "PATCH", path: `${folderPath(draft.uid)}${withGrant(`?expected_revision=${revision}`, grantUid)}`, body: draft
  })
  : bgRequest<FolderSummary>({ method: "POST", path: `${base}${withGrant("", grantUid)}`, body: draft })

export const deleteFolder = ({ uid, revision }: FolderSummary, abortSignal?: AbortSignal, latestBatchUid?: string) => {
  const latest = latestBatchUid ? `&expected_latest_batch_uid=${encodeURIComponent(latestBatchUid)}` : ""
  return bgRequest<void>({ method: "DELETE", path: `${folderPath(uid)}?expected_revision=${revision}${latest}`, abortSignal })
}

export const pauseFolder = ({ uid, revision }: FolderSummary, pause: FolderPause, abortSignal: AbortSignal) =>
  bgRequest<FolderSummary>({
    method: "PATCH", path: `${folderPath(uid)}?expected_revision=${revision}`, body: { pause }, abortSignal
  })

const filingPath = (uid: string) => `${folderPath(uid)}/filing` as const

export const previewFiling = ({ uid, revision }: FolderSummary, abortSignal: AbortSignal, grantUid?: string) =>
  bgRequest<FolderOperation>({
    method: "POST", path: `${filingPath(uid)}/preview${withGrant(`?expected_revision=${revision}`, grantUid)}`, abortSignal
  })

export const confirmFiling = (uid: string, preview_uid: string, include_protected: boolean, abortSignal: AbortSignal) =>
  bgRequest<FilingBatch>({
    method: "POST", path: filingPath(uid), body: { preview_uid, include_protected }, abortSignal
  })

export const filingHistory = (uid: string, offset: number, abortSignal: AbortSignal) =>
  bgRequest<FilingBatch[]>({ method: "GET", path: `${filingPath(uid)}?limit=20&offset=${offset}`, abortSignal })

export const filingDetail = (uid: string, batch: string, offset: number, abortSignal: AbortSignal) =>
  bgRequest<FilingBatch>({
    method: "GET", path: `${filingPath(uid)}/${encodeURIComponent(batch)}?offset=${offset}`, abortSignal
  })

export const undoFiling = (uid: string, batch: string, abortSignal: AbortSignal) =>
  bgRequest<ReadResult>({
    method: "POST", path: `${filingPath(uid)}/${encodeURIComponent(batch)}/undo`, abortSignal
  })

export const rebuildFolder = (uid: string) =>
  bgRequest<FolderOperation>({ method: "POST", path: `${folderPath(uid)}/rebuild` })

export const previewFolder = (
  draft: FolderDraft,
  test?: { entry_uid: string } | { full: true },
  grantUid?: string,
  abortSignal?: AbortSignal
): Promise<Preview> => {
  const query = !test ? "" : "full" in test ? "?full=true" : `?entry_uid=${encodeURIComponent(test.entry_uid)}`
  return bgRequest<Preview>({ method: "POST", path: `${base}/preview${withGrant(query, grantUid)}`, body: draft, abortSignal })
}

export const folderOperation = (uid: string, action?: "cancel" | "retry", abortSignal?: AbortSignal) =>
  bgRequest<FolderOperation>({
    method: action ? "POST" : "GET",
    abortSignal,
    path: `${base}/operations/${encodeURIComponent(uid)}${action ? "/" + action : ""}`
  })

export const loadFolderPage = (uid: string, cursor?: string, unreadOnly = false, abortSignal?: AbortSignal): Promise<FolderPage> => {
  const query = new URLSearchParams({ limit: "50", unread_only: String(unreadOnly) })
  if (cursor) query.set("cursor", cursor)
  return bgRequest<FolderPage>({ method: "GET", path: `${folderPath(uid)}/items?${query}`, abortSignal })
}

export const loadFolderCopies = (uid: string, groupUid: string, version: string, cursor: string, abortSignal?: AbortSignal) => {
  const query = new URLSearchParams({ version, cursor, limit: "50" })
  return bgRequest<ArticleGroup>({
    method: "GET",
    abortSignal,
    path: `${folderPath(uid)}/groups/${encodeURIComponent(groupUid)}/copies?${query}`
  })
}
