import {
  RESEARCH_RETURN_RUN_ID_PARAM,
  SETTINGS_SERVER_CHAT_ID_PARAM
} from "@/utils/settings-return"

export const CHAT_PATH = "/chat"
export const CHAT_WORKSPACE_PATH = "/chat-workspace"
export const CHAT_WORKSPACE_MODE = "workspace"

export const isChatWorkspaceMode = (search: string | URLSearchParams): boolean =>
  (typeof search === "string" ? new URLSearchParams(search) : search).get("mode") === CHAT_WORKSPACE_MODE

export const RESEARCH_PATH = "/research"
export const WORKSPACES_PATH = "/workspaces"
export const RESEARCH_WORKSPACE_PATH = "/research-workspace"
export const DOCUMENT_WORKSPACE_PATH = "/document-workspace"

/** A Document Workspace link that opens a document at a PDF page or EPUB location. */
export const buildDocumentWorkspacePath = (target: {
  mediaId: number | string
  page?: number | null
  cfi?: string | null
}): string => {
  const params = new URLSearchParams({ open: String(target.mediaId) })
  if (Number.isInteger(target.page) && Number(target.page) > 0) params.set("page", String(target.page))
  if (target.cfi?.startsWith("epubcfi(")) params.set("cfi", target.cfi)
  return `${DOCUMENT_WORKSPACE_PATH}?${params.toString()}`
}
export const CLAIMS_REVIEW_PATH = "/claims-review"
export const MODERATION_REVIEW_PATH = "/moderation"
export const MODERATION_RULES_PATH = "/moderation/rules"
export const MODERATION_PLAYGROUND_LEGACY_PATH = "/moderation-playground"
export const PRESENTATION_STUDIO_PATH = "/presentation-studio"
export const PRESENTATION_STUDIO_NEW_PATH = "/presentation-studio/new"
export const PRESENTATION_STUDIO_DETAIL_PATH = "/presentation-studio/:projectId"
export const PRESENTATION_STUDIO_START_PATH = "/presentation-studio/start"
export const AUDIO_STUDIO_PATH = "/audio-studio"
export const AUDIOBOOK_STUDIO_LEGACY_PATH = "/audiobook-studio"
export const REPO2TXT_PATH = "/repo2txt"
export const SOURCES_PATH = "/sources"
export const SOURCES_NEW_PATH = "/sources/new"
export const SOURCES_DETAIL_PATH = "/sources/:sourceId"
export const ADMIN_SOURCES_PATH = "/admin/sources"
export const MEDIA_COLLECTIONS_PATH = "/media-collections"
export const MEDIA_COLLECTION_REVIEW_PATH = `${MEDIA_COLLECTIONS_PATH}/:collectionId`

export type SourcesNewPreset = "notes-folder-sync"

type BuildSourcesNewPathOptions = {
  preset?: SourcesNewPreset
}

export const VIEWPORT_CONSTRAINED_PATHS = [
  CHAT_PATH,
  CHAT_WORKSPACE_PATH,
  DOCUMENT_WORKSPACE_PATH,
  RESEARCH_WORKSPACE_PATH,
  "/media",
  "/media-multi",
  // Notes is a fixed-height app frame: list and editor scroll inside their
  // panes, so the app header never scrolls away (NO-01).
  "/notes",
] as const

export const LOREBOOK_DEBUG_FOCUS = "lorebook-debug"

type BuildChatLorebookDebugPathOptions = {
  from?: string | null
}

export const buildChatLorebookDebugPath = (
  options: BuildChatLorebookDebugPathOptions = {}
): string => {
  const params = new URLSearchParams({
    focus: LOREBOOK_DEBUG_FOCUS
  })
  const from = options.from?.trim()
  if (from) {
    params.set("from", from)
  }
  return `${CHAT_PATH}?${params.toString()}`
}

type BuildResearchLaunchPathOptions = {
  query?: string | null
  sourcePolicy?: string | null
  autonomyMode?: string | null
  autorun?: boolean
  from?: string | null
  run?: string | null
  chatId?: string | null
  launchMessageId?: string | null
  sourceWorkspaceId?: string | null
  sourceArtifactId?: string | null
  sourceArtifactTemplate?: string | null
  sourceArtifactTitle?: string | null
  followUp?: Record<string, unknown> | null
}

type BuildResearchWorkspaceReturnPathOptions = {
  sourceWorkspaceId?: string | null
  sourceArtifactId?: string | null
  sourceArtifactTemplate?: string | null
  sourceArtifactTitle?: string | null
  researchRunId?: string | null
}

type BuildChatThreadPathOptions = {
  serverChatId?: string | null
  researchReturnRunId?: string | null
}

type BuildCharacterChatPathOptions = {
  characterId?: string | number | null
}

const MAX_RESEARCH_FOLLOW_UP_SEARCH_PARAM_LENGTH = 4096
const MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH = 128
const MAX_RESEARCH_SOURCE_TITLE_SEARCH_PARAM_LENGTH = 240

const setTrimmedSearchParam = (
  params: URLSearchParams,
  key: string,
  value: string | null | undefined
) => {
  const trimmed = value?.trim()
  if (trimmed) {
    params.set(key, trimmed)
  }
}

const setBoundedTrimmedSearchParam = (
  params: URLSearchParams,
  key: string,
  value: string | null | undefined,
  maxLength: number
) => {
  if (maxLength <= 0) {
    return
  }
  const trimmed = value?.trim()
  if (trimmed) {
    const bounded = trimmed.slice(0, maxLength).trim()
    if (bounded) {
      params.set(key, bounded)
    }
  }
}

const setJsonSearchParam = (
  params: URLSearchParams,
  key: string,
  value: Record<string, unknown> | null | undefined,
  options: { maxEncodedLength?: number } = {}
) => {
  if (!value) {
    return
  }
  const serialized = JSON.stringify(value)
  if (serialized === "{}") {
    return
  }
  const encodedLength = new URLSearchParams({ [key]: serialized }).toString().length
  if (
    options.maxEncodedLength !== undefined &&
    encodedLength > options.maxEncodedLength
  ) {
    return
  }
  params.set(key, serialized)
}

export const buildSourcesNewPath = (
  options: BuildSourcesNewPathOptions = {}
): string => {
  const params = new URLSearchParams()
  if (options.preset) {
    params.set("preset", options.preset)
  }
  const encoded = params.toString()
  return encoded ? `${SOURCES_NEW_PATH}?${encoded}` : SOURCES_NEW_PATH
}

export const buildResearchLaunchPath = (
  options: BuildResearchLaunchPathOptions = {}
): string => {
  const params = new URLSearchParams()
  setTrimmedSearchParam(params, "query", options.query)
  setTrimmedSearchParam(params, "source_policy", options.sourcePolicy)
  setTrimmedSearchParam(params, "autonomy_mode", options.autonomyMode)
  setTrimmedSearchParam(params, "from", options.from)
  setTrimmedSearchParam(params, "run", options.run)
  setTrimmedSearchParam(params, "chat_id", options.chatId)
  setTrimmedSearchParam(params, "launch_message_id", options.launchMessageId)
  setBoundedTrimmedSearchParam(
    params,
    "source_workspace_id",
    options.sourceWorkspaceId,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_id",
    options.sourceArtifactId,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_template",
    options.sourceArtifactTemplate,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_title",
    options.sourceArtifactTitle,
    MAX_RESEARCH_SOURCE_TITLE_SEARCH_PARAM_LENGTH
  )
  setJsonSearchParam(params, "follow_up", options.followUp, {
    maxEncodedLength: MAX_RESEARCH_FOLLOW_UP_SEARCH_PARAM_LENGTH
  })
  if (options.autorun) {
    params.set("autorun", "1")
  }
  const encoded = params.toString()
  return encoded ? `${RESEARCH_PATH}?${encoded}` : RESEARCH_PATH
}

export const buildResearchWorkspacePath = (workspaceId: string): string =>
  `${RESEARCH_WORKSPACE_PATH}?${new URLSearchParams({ workspace: workspaceId.trim() })}`

export const buildResearchWorkspaceReturnPath = (
  options: BuildResearchWorkspaceReturnPathOptions = {}
): string => {
  const params = new URLSearchParams()
  setBoundedTrimmedSearchParam(
    params,
    "source_workspace_id",
    options.sourceWorkspaceId,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_id",
    options.sourceArtifactId,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_template",
    options.sourceArtifactTemplate,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "source_artifact_title",
    options.sourceArtifactTitle,
    MAX_RESEARCH_SOURCE_TITLE_SEARCH_PARAM_LENGTH
  )
  setBoundedTrimmedSearchParam(
    params,
    "research_run_id",
    options.researchRunId,
    MAX_RESEARCH_SOURCE_ID_SEARCH_PARAM_LENGTH
  )
  const encoded = params.toString()
  return encoded ? `${RESEARCH_WORKSPACE_PATH}?${encoded}` : RESEARCH_WORKSPACE_PATH
}

export const buildChatThreadPath = (
  options: BuildChatThreadPathOptions = {}
): string => {
  const params = new URLSearchParams()
  setTrimmedSearchParam(
    params,
    SETTINGS_SERVER_CHAT_ID_PARAM,
    options.serverChatId
  )
  setTrimmedSearchParam(
    params,
    RESEARCH_RETURN_RUN_ID_PARAM,
    options.researchReturnRunId
  )
  const encoded = params.toString()
  return encoded ? `${CHAT_PATH}?${encoded}` : CHAT_PATH
}

export const buildCharacterChatPath = (
  options: BuildCharacterChatPathOptions = {}
): string => {
  const params = new URLSearchParams({ mode: "character" })
  const characterId =
    options.characterId == null ? "" : String(options.characterId).trim()
  if (characterId) {
    params.set("characterId", characterId)
  }
  return `${CHAT_PATH}?${params.toString()}`
}

export const buildMediaCollectionReviewPath = (
  collectionId: string | number
): string => `${MEDIA_COLLECTIONS_PATH}/${encodeURIComponent(String(collectionId))}`
