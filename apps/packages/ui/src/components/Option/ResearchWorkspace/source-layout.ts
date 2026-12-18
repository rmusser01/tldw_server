import type { WorkspaceSourceApiResponse } from "@/services/tldw/domains/workspace-api"
import type { WorkspaceSource } from "@/types/workspace"

type NativeSource = Pick<WorkspaceSourceApiResponse, "id" | "media_id" | "selected">
type LocalSource = Pick<WorkspaceSource, "id" | "mediaId">

export interface SourceLayoutWitness {
  scopeKey: string
  workspaceId: string
  local: LocalSource[]
  selected: string[]
  native: NativeSource[]
}

export function planSourceLayout(
  previous: SourceLayoutWitness, sources: LocalSource[], current: NativeSource[]
) {
  // Only associations individually observed in the browser can be removed or moved.
  // A new remote source keeps its place and a reused ID cannot authorize a removal.
  const before = new Map(previous.native.map(row => [row.id, row]))
  const byMedia = new Map<number, NativeSource | null>()
  for (const row of previous.native) byMedia.set(row.media_id, byMedia.has(row.media_id) ? null : row)
  const aliases = new Map<string, string>()
  for (const source of previous.local) {
    const row = before.get(source.id) ?? byMedia.get(source.mediaId)
    if (row && row.media_id === source.mediaId) aliases.set(source.id, row.id)
  }
  const retained = new Set(sources.map(source => source.id))
  const remaining = sources.flatMap(source => {
    const id = aliases.get(source.id)
    return id ? [id] : []
  })
  const removed = previous.local.flatMap(source => {
    const id = aliases.get(source.id)
    return !retained.has(source.id) && id ? [id] : []
  })
  const previouslyRetained = previous.local.flatMap(source => {
    const id = aliases.get(source.id)
    return retained.has(source.id) && id ? [id] : []
  })
  const moved = remaining.some((id, i) => id !== previouslyRetained[i])
  if (!moved && !removed.length) return null
  const visible = new Set([...remaining, ...removed])
  const native = current.filter(row => visible.has(row.id))
  const witnessed = previous.native.filter(row => visible.has(row.id))
  if (
    new Set(remaining).size !== remaining.length || new Set(removed).size !== removed.length ||
    native.length !== witnessed.length ||
    native.some((row, i) => row.id !== witnessed[i].id || row.media_id !== witnessed[i].media_id)
  ) throw new Error("The source list changed on the server. Reopen the workspace before editing it.")
  const remove = new Set(removed)
  let index = 0
  const ordered = current.filter(row => !remove.has(row.id)).map(row =>
    moved && visible.has(row.id) ? remaining[index++] : row.id
  )
  return { ordered_ids: ordered, remove_ids: removed }
}
