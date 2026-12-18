import type { NotePurgeResult, NotesEmptyTrashResult } from "./notes-trash-types"
import { bgRequest, type BgRequestInit } from "@/services/background-proxy"
import type { AllowedPath } from "@/services/tldw/openapi-guard"
import { appendPathQuery, toAllowedPath } from "@/services/tldw/path-utils"

export type NoteDetailSummary = {
  id?: string | number
  title?: string
  content?: string
  version?: number
  last_modified?: string | null
}

/** Pins a request to one account, as the Notes Dock does for its notes. */
export type NoteRequestScope = Pick<BgRequestInit, "servicePromptConfig" | "abortSignal" | "headers">

export type NoteSearchOptionRow = {
  id: string
  title: string
}

export type { NotePurgeResult, NotesEmptyTrashResult } from "./notes-trash-types"

const encodeId = (value: string | number): string => encodeURIComponent(String(value))

export const fetchNoteDetailSummary = async (
  noteId: string | number,
  scope: NoteRequestScope = {}
): Promise<NoteDetailSummary> =>
  bgRequest<NoteDetailSummary, AllowedPath, "GET">({
    ...scope,
    path: toAllowedPath(`/api/v1/notes/${encodeId(noteId)}`),
    method: "GET"
  })

/** The live note with the most note links: where the Graph opens when no note is open (R2-LNK-04). */
export const fetchGraphHubNoteId = async (): Promise<string | null> => {
  const response = await bgRequest<{ note_id?: string | null }, AllowedPath, "GET">({
    path: toAllowedPath("/api/v1/notes/graph/hub"),
    method: "GET"
  })
  return response?.note_id == null ? null : String(response.note_id)
}

export const fetchGraphOrphanNoteIds = async (limit = 200): Promise<Set<string>> => {
  const response = await bgRequest<{
    items?: Array<{ id?: string | number; note_id?: string | number }>
    notes?: Array<{ id?: string | number; note_id?: string | number }>
    orphan_note_ids?: Array<string | number>
  }, AllowedPath, "GET">({
    path: appendPathQuery(toAllowedPath("/api/v1/notes/graph/orphans"), `?limit=${encodeURIComponent(String(limit))}`),
    method: "GET"
  })
  const ids = new Set<string>()
  const rows = response?.items ?? response?.notes ?? []
  for (const row of rows) {
    const raw = row?.note_id ?? row?.id
    const normalized = raw == null ? "" : String(raw).trim().replace(/^note:/i, "")
    if (normalized) ids.add(`note:${normalized}`)
  }
  if (Array.isArray(response?.orphan_note_ids)) {
    for (const rawId of response.orphan_note_ids) {
      const normalized = rawId == null ? "" : String(rawId).trim().replace(/^note:/i, "")
      if (normalized) ids.add(`note:${normalized}`)
    }
  }
  return ids
}

export const searchNotesByTitle = async (
  searchText: string,
  limit = 20,
  scope: NoteRequestScope = {}
): Promise<NoteSearchOptionRow[]> => {
  const trimmed = searchText.trim()
  const path = trimmed
    ? appendPathQuery(
        toAllowedPath("/api/v1/notes/search/"),
        `?query=${encodeURIComponent(trimmed)}&title_only=true&limit=${encodeURIComponent(String(limit))}`
      )
    : appendPathQuery(
        toAllowedPath("/api/v1/notes/"),
        `?limit=${encodeURIComponent(String(limit))}`
      )
  const response = await bgRequest<
    | Array<{ id?: string | number; title?: string }>
    | {
        items?: Array<{ id?: string | number; title?: string }>
        notes?: Array<{ id?: string | number; title?: string }>
        results?: Array<{ id?: string | number; title?: string }>
      },
    AllowedPath,
    "GET"
  >({
    ...scope,
    path,
    method: "GET"
  })
  const rows = Array.isArray(response)
    ? response
    : Array.isArray(response?.items)
      ? response.items
      : Array.isArray(response?.notes)
        ? response.notes
        : Array.isArray(response?.results)
          ? response.results
          : []
  return rows
    .filter((row) => row?.id != null)
    .map((row) => ({
      id: String(row.id).trim(),
      title: String(row.title || "").trim()
    }))
    .filter((row) => Boolean(row.id))
}

export const deleteManualNoteLink = async (edgeId: string, abortSignal?: AbortSignal): Promise<void> => {
  let expectedVersion: number | null = null
  try {
    const linkDetail = await bgRequest<{ version?: number; edge?: { version?: number } }, AllowedPath, "GET">({
      abortSignal,
      path: toAllowedPath(`/api/v1/notes/links/${encodeId(edgeId)}`),
      method: "GET"
    })
    const candidate = linkDetail?.version ?? linkDetail?.edge?.version
    if (typeof candidate === "number" && Number.isFinite(candidate)) {
      expectedVersion = candidate
    }
  } catch {
    // Legacy servers without GET /links/{id} proceed without expected_version.
  }
  abortSignal?.throwIfAborted()
  const basePath = toAllowedPath(`/api/v1/notes/links/${encodeId(edgeId)}`)
  const deletePath =
    expectedVersion != null
      ? appendPathQuery(basePath, `?expected_version=${encodeURIComponent(String(expectedVersion))}`)
      : basePath
  await bgRequest<unknown, AllowedPath, "DELETE">({
    abortSignal,
    path: deletePath,
    method: "DELETE"
  })
}

export const purgeDeletedNote = async (
  noteId: string | number,
  expectedVersion: number,
  requestOptions?: Record<string, unknown>
): Promise<NotePurgeResult> => {
  const existingHeaders =
    requestOptions && typeof requestOptions.headers === "object" && requestOptions.headers !== null
      ? (requestOptions.headers as Record<string, string>)
      : {}
  return bgRequest<NotePurgeResult, AllowedPath, "DELETE">({
    ...(requestOptions || {}),
    path: toAllowedPath(`/api/v1/notes/${encodeId(noteId)}/purge`),
    method: "DELETE",
    headers: {
      ...existingHeaders,
      "expected-version": String(expectedVersion)
    }
  })
}

export const emptyNotesTrash = async (
  requestOptions?: Record<string, unknown>
): Promise<NotesEmptyTrashResult> =>
  bgRequest<NotesEmptyTrashResult, AllowedPath, "POST">({
    ...(requestOptions || {}),
    path: toAllowedPath("/api/v1/notes/trash/empty"),
    method: "POST"
  })

export const removeNoteFromMoodboardApi = async (
  moodboardId: string | number,
  noteId: string | number
): Promise<void> => {
  await bgRequest<unknown, AllowedPath, "DELETE">({
    path: toAllowedPath(`/api/v1/notes/moodboards/${encodeId(moodboardId)}/notes/${encodeId(noteId)}`),
    method: "DELETE"
  })
}

export const updateMoodboardRulesApi = async (
  moodboardId: string | number,
  expectedVersion: number,
  updates: { description?: string | null; smartRule?: Record<string, unknown> | null }
): Promise<void> => {
  await bgRequest<unknown, AllowedPath, "PATCH">({
    path: toAllowedPath(`/api/v1/notes/moodboards/${encodeId(moodboardId)}`),
    method: "PATCH",
    headers: { "expected-version": String(expectedVersion) },
    body: {
      ...(updates.description !== undefined ? { description: updates.description } : {}),
      ...(updates.smartRule !== undefined ? { smart_rule: updates.smartRule } : {})
    }
  })
}

export const createSmartMoodboardApi = async (body: {
  name: string
  description: string | null
  smart_rule: Record<string, unknown> | null
}): Promise<{ id?: number | string }> =>
  bgRequest<{ id?: number | string }, AllowedPath, "POST">({
    path: toAllowedPath("/api/v1/notes/moodboards"),
    method: "POST",
    body
  })
