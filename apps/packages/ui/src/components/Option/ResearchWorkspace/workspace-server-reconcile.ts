import type {
  WorkspaceApiResponse,
  WorkspaceSourceApiResponse,
  WorkspaceSourceCreateRequest,
  WorkspaceUpsertRequest
} from "@/services/tldw/domains/workspace-api"
import type { StudyMaterialsPolicy, WorkspaceSource } from "@/types/workspace"
import type { ServerWorkspaceCache } from "@/store/workspace-api"
export { buildResearchWorkspaceServerSourceSignature } from "@/store/workspace-api"

export interface ResearchWorkspaceServerClient {
  upsertWorkspace: (
    workspaceId: string,
    data: WorkspaceUpsertRequest
  ) => Promise<WorkspaceApiResponse>
  getWorkspaceSources: (workspaceId: string) => Promise<WorkspaceSourceApiResponse[]>
  addWorkspaceSource: (
    workspaceId: string,
    data: WorkspaceSourceCreateRequest
  ) => Promise<WorkspaceSourceApiResponse>
  updateWorkspaceSourceSelection?: (
    workspaceId: string,
    selectedSourceIds: string[]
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
  studyMaterialsPolicy?: StudyMaterialsPolicy | null
  sources: WorkspaceSource[]
  selectedSourceIds?: string[]
  onWorkspaceReady?: () => void
}

const DEFAULT_RESEARCH_WORKSPACE_NAME = "Research Workspace"
const MAX_RECONCILE_ERROR_MESSAGES = 5
const OMITTED_RECONCILE_ERRORS_MESSAGE = "Additional workspace sync errors omitted."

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

export const matchesHydratedWorkspaceBaseline = (input: {
  workspaceId: string
  workspaceName: string
  studyMaterialsPolicy: StudyMaterialsPolicy | null
  sourceSignature: string
  selectedSourceSignature: string
  baseline?: ServerWorkspaceCache | null
}): boolean => Boolean(input.baseline &&
  input.baseline.metadata.id === input.workspaceId &&
  (input.baseline.metadata.name || "Untitled Workspace") === input.workspaceName &&
  input.baseline.metadata.study_materials_policy === input.studyMaterialsPolicy &&
  input.baseline.sourceSignature === input.sourceSignature &&
  input.baseline.selectedSourceSignature === input.selectedSourceSignature)

export const reconcileResearchWorkspaceServerState = async ({
  client,
  workspaceId,
  workspaceName,
  studyMaterialsPolicy,
  sources,
  selectedSourceIds,
  onWorkspaceReady
}: ResearchWorkspaceServerReconcileInput): Promise<ResearchWorkspaceServerReconcileResult> => {
  const result: ResearchWorkspaceServerReconcileResult = {
    workspaceReady: false,
    sourceRowsChecked: false,
    sourceSelectionChanged: false,
    addedSourceIds: [],
    skippedSourceIds: [],
    errors: []
  }

  try {
    await client.upsertWorkspace(workspaceId, {
      name: normalizeWorkspaceName(workspaceName),
      study_materials_policy: studyMaterialsPolicy ?? "workspace"
    })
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
  try {
    existingSources = await client.getWorkspaceSources(workspaceId)
    result.sourceRowsChecked = true
  } catch (error) {
    appendReconcileError(
      result,
      `Failed to inspect workspace sources: ${describeReconcileError(error)}`
    )
    return result
  }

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

    try {
      const created = await client.addWorkspaceSource(workspaceId, sourceRequest)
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

  if (!selectedSourceIdSet || !client.updateWorkspaceSourceSelection) return result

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
  const selectionChanged =
    selectedServerIds.size !== selectedIds.size ||
    Array.from(selectedServerIds).some((id) => !selectedIds.has(id))
  if (result.addedSourceIds.length > 0 || selectionChanged) {
    try {
      await client.updateWorkspaceSourceSelection(workspaceId, Array.from(selectedIds))
      result.sourceSelectionChanged ||= selectionChanged
    } catch (error) {
      appendReconcileError(
        result,
        `Failed to update source selection: ${describeReconcileError(error)}`
      )
    }
  }

  return result
}
