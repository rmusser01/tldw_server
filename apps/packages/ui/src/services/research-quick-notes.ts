import type { AllowedPath } from "@/services/tldw/openapi-guard"
import type { WorkspaceNote } from "@/types/workspace"

export interface ResearchQuickNoteLinkFields {
  workspace_tags?: string[]
  workspace_message_ids?: string[]
  workspace_link_version?: number | null
  research_workspace_link?: { workspace_id: string; tags: string[]; message_ids?: string[]; version: number } | null
}

export const researchQuickNoteTagBase = (
  workspaceId: string,
  note: ResearchQuickNoteLinkFields,
  authority: string | undefined,
): WorkspaceNote["workspaceTagBase"] => {
  const link = note.research_workspace_link
  if (link?.workspace_id === workspaceId) return { workspaceId, authority, tags: link.tags, version: link.version }
  if (note.workspace_link_version != null && note.workspace_tags) {
    return { workspaceId, authority, tags: note.workspace_tags, version: note.workspace_link_version }
  }
}

export const researchQuickNotesPath = (workspaceId: string, tag: string, limit: number, query = ""): AllowedPath => {
  const params = new URLSearchParams({ tag, limit: String(limit) })
  if (query.trim()) params.set("query", query.trim())
  return `/api/v1/notes/research-workspace/${encodeURIComponent(workspaceId)}?${params}` as AllowedPath
}

export const researchQuickNoteUnlinkPath = (workspaceId: string, nativeNoteId: number, version: number): AllowedPath =>
  `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/notes/${nativeNoteId}/versions/${version}`
