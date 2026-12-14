import type { ScopedRequestOptions } from "@/services/tldw/TldwApiClient"
import { planSourceLayout, type SourceLayoutWitness } from "./source-layout"
import type {
  WorkspaceApiResponse,
  WorkspaceSourceApiResponse,
  WorkspaceSourceCreateRequest,
  WorkspaceUpsertRequest
} from "@/services/tldw/domains/workspace-api"
import type { WorkspaceSource } from "@/types/workspace"

export interface ResearchWorkspaceServerClient {
  getWorkspace?: (workspaceId: string, options?: ScopedRequestOptions) => Promise<WorkspaceApiResponse>
  upsertWorkspace: (
    workspaceId: string,
    data: WorkspaceUpsertRequest, options?: ScopedRequestOptions
  ) => Promise<WorkspaceApiResponse>
  getWorkspaceSources: (workspaceId: string, options?: ScopedRequestOptions) => Promise<WorkspaceSourceApiResponse[]>
  addWorkspaceSource: (
    workspaceId: string,
    data: WorkspaceSourceCreateRequest, options?: ScopedRequestOptions
  ) => Promise<WorkspaceSourceApiResponse>
  applyWorkspaceSourceLayout?: (
    workspaceId: string, layout: { expected_revision: string; ordered_ids: string[]; remove_ids: string[] },
    options: ScopedRequestOptions
  ) => Promise<void>
  updateWorkspaceSourceSelection?: (
    workspaceId: string,
    selectedSourceIds: string[], options?: ScopedRequestOptions & { expectedRevision?: string }
  ) => Promise<unknown>
}

export interface ResearchWorkspaceServerReconcileResult {
  workspaceReady: boolean
  sourceRowsChecked: boolean
  sourceSelectionChanged: boolean
  addedSourceIds: string[]
  skippedSourceIds: string[]
  errors: string[]
}

export interface ResearchWorkspaceServerReconcileInput {
  client: ResearchWorkspaceServerClient
  workspaceId: string
  workspaceName?: string | null
  sources: WorkspaceSource[]
  selectedSourceIds?: string[]
  layout?: {
    scopeKey: string
    options: ScopedRequestOptions
    previous: SourceLayoutWitness | null
    restored: boolean
    remember: (witness: SourceLayoutWitness) => void
  }
  onWorkspaceReady?: () => void
  isCurrent?: () => boolean
}

const DEFAULT_RESEARCH_WORKSPACE_NAME = "Research Workspace"
const MAX_RECONCILE_ERROR_MESSAGES = 5
const OMITTED_RECONCILE_ERRORS_MESSAGE =
  "Additional workspace sync errors omitted."

const describeReconcileError = (error: unknown): string => {
  if (error instanceof Error && error.message.trim()) {
    return error.message.trim()
  }
  if (typeof error === "string" && error.trim()) {
    return error.trim()
  }
  return "Unknown workspace sync error"
}

const isValidMediaId = (mediaId: unknown): mediaId is number =>
  typeof mediaId === "number" && Number.isInteger(mediaId) && mediaId > 0

const normalizeWorkspaceName = (workspaceName?: string | null): string => {
  if (typeof workspaceName === "string" && workspaceName.trim()) {
    return workspaceName.trim()
  }
  return DEFAULT_RESEARCH_WORKSPACE_NAME
}

const appendReconcileError = (
  result: ResearchWorkspaceServerReconcileResult,
  message: string
) => {
  if (result.errors.length < MAX_RECONCILE_ERROR_MESSAGES - 1) {
    result.errors.push(message)
    return
  }
  if (!result.errors.includes(OMITTED_RECONCILE_ERRORS_MESSAGE)) {
    result.errors.push(OMITTED_RECONCILE_ERRORS_MESSAGE)
  }
}

const buildSourceCreateRequest = (
  source: WorkspaceSource,
  position: number,
  selectedSourceIds?: Set<string>
): WorkspaceSourceCreateRequest | null => {
  if (!source.id.trim() || !isValidMediaId(source.mediaId)) {
    return null
  }

  return {
    id: source.id,
    media_id: source.mediaId,
    title: source.title.trim() || "Untitled source",
    source_type: source.type,
    url: source.url || null,
    position,
    selected: selectedSourceIds ? selectedSourceIds.has(source.id) : true,
    ...(source.reviewState === "needs_review"
      ? { review_state: "needs_review" as const }
      : {})
  }
}

export const buildResearchWorkspaceServerSourceSignature = (
  sources: WorkspaceSource[]
): string =>
  sources
    .map((source, index) =>
      [
        index,
        source.id,
        Number.isFinite(source.mediaId) ? source.mediaId : "invalid-media",
        source.title,
        source.type,
        source.url || ""
      ].join(":")
    )
    .join("|")

export const reconcileResearchWorkspaceServerState = async ({
  client,
  workspaceId,
  workspaceName,
  sources,
  selectedSourceIds,
  layout,
  onWorkspaceReady,
  isCurrent = () => true
}: ResearchWorkspaceServerReconcileInput): Promise<ResearchWorkspaceServerReconcileResult> => {
  const result: ResearchWorkspaceServerReconcileResult = {
    workspaceReady: false,
    sourceRowsChecked: false,
    sourceSelectionChanged: false,
    addedSourceIds: [],
    skippedSourceIds: [],
    errors: []
  }

  if (!isCurrent()) return result
  const scopedArgs: [] | [ScopedRequestOptions] = layout ? [layout.options] : []
  const previous = layout?.previous
  if (previous && (previous.workspaceId !== workspaceId || previous.scopeKey !== layout?.scopeKey)) {
    result.errors.push("The workspace account changed. Reopen the workspace.")
    return result
  }
  let workspace: WorkspaceApiResponse
  try {
    workspace = layout?.restored && client.getWorkspace
      ? await client.getWorkspace(workspaceId, layout.options)
      : await client.upsertWorkspace(workspaceId, {
          name: normalizeWorkspaceName(workspaceName),
          study_materials_policy: "workspace"
        }, ...scopedArgs)
    if (!isCurrent()) return result
    result.workspaceReady = true
    onWorkspaceReady?.()
  } catch (error) {
    appendReconcileError(
      result,
      `Failed to sync workspace: ${describeReconcileError(error)}`
    )
    return result
  }

  let existingSources: WorkspaceSourceApiResponse[] = []
  if (!isCurrent()) return result
  try {
    existingSources = await client.getWorkspaceSources(workspaceId, ...scopedArgs)
    if (!isCurrent()) return result
    result.sourceRowsChecked = true
  } catch (error) {
    appendReconcileError(
      result,
      `Failed to inspect workspace sources: ${describeReconcileError(error)}`
    )
    return result
  }

  const remember = (rows: WorkspaceSourceApiResponse[]) => layout?.remember({
    workspaceId, scopeKey: layout.scopeKey,
    local: sources.map(({ id, mediaId }) => ({ id, mediaId })),
    selected: [...(selectedSourceIds ?? [])],
    native: rows.map(({ id, media_id, selected }) => ({ id, media_id, selected })),
  })
  if (layout?.restored && !previous) {
    // Opening a canonical server workspace is a read, including when readiness
    // or device-only display filters hide a source from the current browser view.
    remember(existingSources)
    return result
  }
  if (layout && previous) {
    try {
      const change = planSourceLayout(previous, sources, existingSources)
      if (change) {
        if (!workspace.source_revision || !client.applyWorkspaceSourceLayout)
          throw new Error("This server cannot confirm source removal or order.")
        await client.applyWorkspaceSourceLayout(
          workspaceId, { expected_revision: workspace.source_revision, ...change }, layout.options
        )
        const byId = new Map(existingSources.map(row => [row.id, row]))
        existingSources = change.ordered_ids.map(id => byId.get(id)!)
      }
    } catch (error) {
      appendReconcileError(result, describeReconcileError(error))
      return result
    }
  }
  const selectionBefore = new Set(previous?.selected)
  const oldLocal = new Set(previous?.local.map(source => source.id))
  const selectedNow = new Set(selectedSourceIds)
  const editedSelection = !previous || sources.some(source => oldLocal.has(source.id)
    ? selectionBefore.has(source.id) !== selectedNow.has(source.id)
    : selectedNow.has(source.id))
  let observed = [...existingSources]
  const serverIdBySourceId = new Map(existingSources.map(({ id }) => [id, id]))
  const serverIdByMediaId = new Map<number, string>()
  const selectedServerIds = new Set(
    existingSources.filter((source) => source.selected).map(({ id }) => id)
  )
  for (const source of existingSources) {
    if (!isValidMediaId(source.media_id)) continue
    const previousId = serverIdByMediaId.get(source.media_id)
    if (previousId === undefined || (source.selected && !selectedServerIds.has(previousId))) {
      serverIdByMediaId.set(source.media_id, source.id)
    }
  }
  const selectedSourceIdSet = Array.isArray(selectedSourceIds)
    ? new Set(selectedSourceIds)
    : undefined

  for (const [position, source] of sources.entries()) {
    if (!isCurrent()) return result
    const sourceRequest = buildSourceCreateRequest(
      source,
      position,
      selectedSourceIdSet
    )
    if (
      sourceRequest === null ||
      serverIdBySourceId.has(source.id) ||
      serverIdByMediaId.has(source.mediaId)
    ) {
      result.skippedSourceIds.push(source.id)
      continue
    }

    if (oldLocal.has(source.id)) {
      appendReconcileError(result, "A previously observed source is missing on the server. Reopen the workspace.")
      continue
    }
    if (previous && !selectedNow.has(source.id)) delete sourceRequest.selected
    try {
      const created = await client.addWorkspaceSource(workspaceId, sourceRequest, ...scopedArgs)
      if (created) observed.push(created)
      const serverId = created?.id || source.id
      result.addedSourceIds.push(source.id)
      result.sourceSelectionChanged ||= sourceRequest.selected === true
      serverIdBySourceId.set(source.id, serverId)
      serverIdBySourceId.set(serverId, serverId)
      serverIdByMediaId.set(source.mediaId, serverId)
    } catch (error) {
      appendReconcileError(
        result,
        `Failed to add source ${source.id}: ${describeReconcileError(error)}`
      )
    }
  }

  if (!isCurrent()) return result
  if (!selectedSourceIdSet || !client.updateWorkspaceSourceSelection || !editedSelection) {
    if (!result.errors.length) remember(observed)
    return result
  }

  // A later successful addition can resolve an earlier local alias for the same media.
  for (const source of sources) {
    if (!selectedSourceIdSet.has(source.id) || serverIdBySourceId.has(source.id) || !source.id.trim()) {
      continue
    }
    const serverId = serverIdByMediaId.get(source.mediaId)
    if (serverId !== undefined) serverIdBySourceId.set(source.id, serverId)
  }
  const selectedIds = new Set(
    Array.from(selectedSourceIdSet, (id) => serverIdBySourceId.get(id) ?? id)
  )
  let expectedRevision = workspace.source_revision
  if (layout && client.getWorkspace && (result.addedSourceIds.length || previous)) {
    // Capture the revision before the list so a concurrent change is detected by the PUT.
    const currentWorkspace = await client.getWorkspace(workspaceId, layout.options)
    expectedRevision = currentWorkspace.source_revision
    observed = await client.getWorkspaceSources(workspaceId, layout.options)
    selectedServerIds.clear()
    for (const row of observed) if (row.selected) selectedServerIds.add(row.id)
    const liveIds = new Set(observed.map(row => row.id))
    for (const id of selectedIds) {
      if (!liveIds.has(id)) {
        result.errors.push("A selected source is missing. Reopen the workspace.")
        return result
      }
    }
  }
  if (previous) {
    // Keep independently selected sources until the browser explicitly changes them.
    const localById = new Map(sources.map(source => [source.id, source]))
    const localByMedia = new Map(sources.map(source => [source.mediaId, source]))
    for (const row of observed) {
      const local = localById.get(row.id) ?? localByMedia.get(row.media_id)
      if (!local || (oldLocal.has(local.id) && selectionBefore.has(local.id) === selectedNow.has(local.id))) {
        if (row.selected) selectedIds.add(row.id)
        else selectedIds.delete(row.id)
      }
    }
  }
  const selectionChanged =
    selectedServerIds.size !== selectedIds.size ||
    Array.from(selectedServerIds).some((id) => !selectedIds.has(id))
  if (result.addedSourceIds.length > 0 || selectionChanged) {
    try {
      if (layout && expectedRevision) {
        await client.updateWorkspaceSourceSelection(workspaceId, Array.from(selectedIds), {
          ...layout.options, expectedRevision,
        })
      } else {
        await client.updateWorkspaceSourceSelection(workspaceId, Array.from(selectedIds), ...scopedArgs)
      }
      result.sourceSelectionChanged ||= selectionChanged
    } catch (error) {
      appendReconcileError(
        result,
        `Failed to update source selection: ${describeReconcileError(error)}`
      )
    }
  }

  if (!result.errors.length) remember(observed)
  return result
}
