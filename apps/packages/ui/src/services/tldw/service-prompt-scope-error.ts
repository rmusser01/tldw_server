import { deriveSingleUserApiKeyCredentialScope } from "@/services/chat-surface-scope"
import { deriveScopedUserId } from "@/utils/media-navigation-scope"

export {
  createServicePromptScopeChangedError,
  isRequestConfigScopeChangedError
} from "./request-scope-change"

type ServicePromptTarget = Readonly<{
  serverUrl?: unknown
  authMode?: unknown
  authSource?: unknown
  orgId?: unknown
}>

export const servicePromptTargetsMatch = (
  current: ServicePromptTarget,
  checked: ServicePromptTarget
): boolean =>
  (current.authSource || "manual") === (checked.authSource || "manual") &&
  (["serverUrl", "authMode", "orgId"] as const).every(
    (key) => (current[key] ?? null) === (checked[key] ?? null)
  )

export const servicePromptPrincipalMatches = (
  current: Readonly<{
    authMode?: unknown
    accessToken?: unknown
  }>,
  expectedUserId: unknown
): boolean => {
  if (expectedUserId === null || expectedUserId === undefined) return true
  if (current.authMode !== "multi-user") return false
  const expected = String(expectedUserId).trim()
  if (!expected) return false
  return (
    deriveScopedUserId({
    userId: null,
    authMode: "multi-user",
    accessToken:
      typeof current.accessToken === "string" ? current.accessToken : null
  }) === deriveScopedUserId({
    userId: expected,
    authMode: "multi-user",
    accessToken: null
  })
  )
}

export const servicePromptRefreshLineageMatches = (
  current: Readonly<{ refreshToken?: unknown }>,
  expectedRefreshToken: unknown
): boolean => {
  if (expectedRefreshToken === undefined) return true
  if (typeof expectedRefreshToken !== "string") return false
  const expected = expectedRefreshToken.trim()
  return (
    Boolean(expected) &&
    String(current.refreshToken || "").trim() === expected
)
}

export const servicePromptSingleUserApiKeyScopeMatches = (
  current: Readonly<{
    authMode?: unknown
    apiKey?: unknown
  }>,
  expectedScope: unknown
): boolean => {
  if (current.authMode !== "single-user") {
    return expectedScope === undefined
  }
  if (typeof expectedScope !== "string") return false
  return (
    deriveSingleUserApiKeyCredentialScope(
    "single-user",
    typeof current.apiKey === "string" ? current.apiKey : null
  ) === expectedScope
)
}

const readCanonicalPathname = (path: unknown): string | null => {
  const pathname = String(path || "").split(/[?#]/, 1)[0]
  if (!pathname.startsWith("/") ||
    pathname.includes("\\") ||
    pathname.includes("//") ||
    /[\t\r\n]/.test(pathname) ||
    /%(?:2e|2f|5c)/i.test(pathname) ||
    pathname.split("/").some((segment) => segment === "." || segment === "..")
  ) {
    return null
  }
  try {
    decodeURIComponent(pathname)
  } catch {
    return null
  }
  return pathname
}

const ledgerUuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/

// Scoped requests can carry credentials. Admit only the six native owner operations.
function ledgerRequest(suffix: string, query: string, method: string): boolean {
  const [first, second] = suffix.slice(1).split("/")
  if (method === "POST") {
    return !query && (!suffix || suffix === "/rechecks" ||
      (ledgerUuid.test(first) && second === "decisions"))
  }
  if (method !== "GET" || !query.startsWith("?") || query.includes("#")) return false
  const params = new URLSearchParams(query)
  const only = (...keys: string[]) =>
    params.size === keys.length && keys.every(key => params.getAll(key).length === 1)
  const version = params.get("artifact_version_id")
  const saved = !!version && version.length <= 512 && !/[\r\n]/.test(version)
  if (!suffix) return saved && only("artifact_version_id")
  if (!ledgerUuid.test(params.get("ledger_id") ?? "")) return false
  if (suffix === "/worksheet") {
    const revision = params.get("expected_ledger_revision") ?? ""
    return saved && ledgerUuid.test(params.get("run_id") ?? "") &&
      /^(json|csv|md)$/.test(params.get("format") ?? "") &&
      /^(0|[1-9]\d*)$/.test(revision) && Number.isSafeInteger(Number(revision)) &&
      only("ledger_id", "run_id", "artifact_version_id", "expected_ledger_revision", "format")
  }
  if (first === "rechecks") return ledgerUuid.test(second) && only("ledger_id")
  const after = params.get("after") ?? "0"
  return ledgerUuid.test(first) && second === "history" && saved &&
    ledgerUuid.test(params.get("run_id") ?? "") && /^(0|[1-9]\d*)$/.test(after) &&
    Number.isSafeInteger(Number(after)) &&
    only("ledger_id", "run_id", "artifact_version_id", ...(params.has("after") ? ["after"] : []))
}

// Private comparisons, for their owner. Every other method, parameter or longer path is refused.
function comparisonRequest(suffix: string, query: string, method: string): boolean {
  if (query && (!query.startsWith("?") || query.includes("#"))) return false
  const params = new URLSearchParams(query)
  const only = (allowed: string[], required = false) =>
    [...params.keys()].every(key => allowed.includes(key) && params.getAll(key).length === 1) &&
    (!required || params.size === allowed.length)
  const whole = (key: string) => {
    const value = params.get(key) ?? "0"
    return /^(0|[1-9]\d*)$/.test(value) && Number.isSafeInteger(Number(value))
  }
  if (!suffix) return method === "POST" ? !query
    : method === "GET" && only(["offset", "limit"]) && whole("offset") && whole("limit")
  if (suffix === "/preflight") return method === "POST" && !query
  const [first, second, more] = suffix.slice(1).split("/")
  if (more !== undefined) return false
  if (first === "operations")
    return ledgerUuid.test(second ?? "") && !query && (method === "GET" || method === "DELETE")
  if (!ledgerUuid.test(first)) return false
  if (second === "edits") return method === "POST" && !query
  if (second === "history")
    return method === "GET" && only(["after", "limit"]) && whole("after") && whole("limit")
  if (second !== undefined) return false
  return method === "DELETE"
    ? only(["expected_revision", "operation_id"], true) && whole("expected_revision") &&
      ledgerUuid.test(params.get("operation_id") ?? "")
    : method === "GET" && !query
}

export const isServicePromptRequestPath = (
  path: unknown,
  method: unknown
): boolean => {
  const pathname = readCanonicalPathname(path)
  if (!pathname) return false
  const requestMethod = String(method || "GET").toUpperCase()
  if (pathname === "/api/v1/personal-collections") return requestMethod === "GET" || requestMethod === "POST"
  if (/^\/api\/v1\/personal-collections\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(pathname)) {
    return requestMethod === "GET" || requestMethod === "PUT"
  }
  if (pathname === "/api/v1/reading/items" || pathname === "/api/v1/reading/highlights" ||
    /^\/api\/v1\/reading\/items\/[1-9][0-9]*\/highlights$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/reading\/highlights\/[1-9][0-9]*$/.test(pathname)) return requestMethod === "DELETE"
  if (requestMethod === "GET" && /^\/api\/v1\/chats\/[^/]+\/messages\/[^/]+\/attachments\/(?:[0-9]|1[0-5])$/.test(pathname)) return true
  if (requestMethod === "GET" && /^\/api\/v1\/storage\/files\/[1-9][0-9]*\/download$/.test(pathname)) return true
  if (requestMethod === "GET" && (
    pathname === "/api/v1/agent-orchestration/projects" ||
    /^\/api\/v1\/agent-orchestration\/projects\/[1-9][0-9]*\/tasks$/.test(pathname) ||
    /^\/api\/v1\/agent-orchestration\/tasks\/[1-9][0-9]*$/.test(pathname) ||
    pathname === "/api/v1/acp/sessions"
  )) return true
  if (/^\/api\/v1\/chat\/completions\/media\/[1-9][0-9]*$/.test(pathname)) return requestMethod === "POST"
  if (requestMethod === "POST" && [
    "/api/v1/research-workspace/artifacts/generate", "/api/v1/quizzes/generate",
    "/api/v1/slides/generate/from-media", "/api/v1/audio/speech", "/api/v1/translate",
    "/api/v1/buddies/import-preview", "/api/v1/buddies/import",
  ].includes(pathname)) return true
  if (/^\/api\/v1\/workspaces\/[^/]+\/outputs$/.test(pathname)) return requestMethod === "POST"
  if (/^\/api\/v1\/workspaces\/[^/]+\/outputs\/[A-Za-z0-9_-]+$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/workspaces\/[^/]+$/.test(pathname)) return ["GET", "PUT"].includes(requestMethod)
  if (/^\/api\/v1\/workspaces\/[^/]+\/sources$/.test(pathname)) return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/notes\/research-workspace\/[^/]+$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/workspaces\/[^/]+\/notes\/[1-9][0-9]*\/versions\/[1-9][0-9]*$/.test(pathname)) return requestMethod === "DELETE"
  if (/^\/api\/v1\/workspaces\/[^/]+\/sources\/layout$/.test(pathname)) return requestMethod === "PATCH"
  if (/^\/api\/v1\/workspaces\/[^/]+\/sources\/selection$/.test(pathname)) return requestMethod === "PUT"
  if (pathname === "/api/v1/data-tables/generate") return requestMethod === "POST"
  if (/^\/api\/v1\/data-tables\/jobs\/[1-9][0-9]*$/.test(pathname)) return ["GET", "DELETE"].includes(requestMethod)
  const tablePath = /^\/api\/v1\/data-tables\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(\/regenerate)?$/i.exec(pathname)
  if (tablePath) return requestMethod === (tablePath[1] ? "POST" : "GET")
  if (/^\/api\/v1\/media\/[1-9][0-9]*\/progress$/.test(pathname)) return ["GET", "PUT", "DELETE"].includes(requestMethod)
  if (pathname === "/api/v1/media/progress/batch") return requestMethod === "POST"
  if (/^\/api\/v1\/media\/[1-9][0-9]*\/file-token$/.test(pathname)) return requestMethod === "POST"
  if (/^\/api\/v1\/media\/[1-9][0-9]*\/embeddings\/status$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/media\/[1-9][0-9]*\/embeddings$/.test(pathname)) return requestMethod === "POST"
  if (pathname === "/api/v1/media/embeddings/batch" || pathname === "/api/v1/media/embeddings/search") {
    return requestMethod === "POST"
  }
  if (/^\/api\/v1\/claims\/[1-9][0-9]*$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/claims\/[1-9][0-9]*\/rebuild$/.test(pathname)) return requestMethod === "POST"
  if (pathname === "/api/v1/claims/verify/fva") return requestMethod === "POST"
  if (pathname === "/api/v1/media/ingest/jobs/events/stream") return requestMethod === "GET"
  const documentChatsPath = /^\/api\/v1\/media\/[1-9][0-9]*\/chat-conversations(\/[^/]+)?$/.exec(pathname)
  if (documentChatsPath) return requestMethod === (documentChatsPath[1] ? "PUT" : "GET")
  if (pathname === "/api/v1/chats/import" && requestMethod === "POST") return true
  if (pathname === "/api/v1/reading/import") return requestMethod === "POST"
  if (/^\/api\/v1\/reading\/import\/jobs\/[1-9][0-9]*$/.test(pathname)) return requestMethod === "GET"
  if (pathname === "/api/v1/media/annotations") return requestMethod === "GET"
  if (/^\/api\/v1\/media\/[1-9][0-9]*\/file-token$/.test(pathname)) return requestMethod === "POST"
  const annotationsPath = /^\/api\/v1\/media\/[1-9][0-9]*\/annotations(?:\/(sync|[A-Za-z0-9_-]+))?$/.exec(pathname)
  if (annotationsPath) {
    if (!annotationsPath[1]) return ["GET", "POST"].includes(requestMethod)
    if (annotationsPath[1] === "sync") return requestMethod === "POST"
    return ["PUT", "DELETE"].includes(requestMethod)
  }
  if (pathname === "/openapi.json") return requestMethod === "GET"
  if (pathname === "/api/v1/config/docs-info") return requestMethod === "GET"
  if (pathname === "/api/v1/audio-studio/projects") return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/audio-studio\/projects\/[^/]+$/.test(pathname)) return ["GET", "PATCH", "DELETE"].includes(requestMethod)
  const sectionEditor = /^\/api\/v1\/audio-studio\/projects\/[^/]+\/sections\/[^/]+\/editor(?:\/(edit|mixes|ready|stages|stages\/[0-9a-f]{32}\/content))?$/.exec(pathname)
  if (sectionEditor) {
    const route = sectionEditor[1]
    if (!route) return requestMethod === "GET"
    if (route === "stages" || route === "mixes") return requestMethod === "POST"
    return requestMethod === "PUT"
  }
  if (requestMethod === "GET" && (
    ["/api/v1/audio-studio/providers", "/api/v1/audio-studio/workflows", "/api/v1/audio/providers", "/api/v1/audio/voices", "/api/v1/audio/voices/catalog"].includes(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/(?:jobs|artifacts)$/.test(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/ready-export\/jobs\/[^/]+$/.test(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/artifacts\/[^/]+\/media$/.test(pathname)
  )) return true
  if (requestMethod === "PUT" && /^\/api\/v1\/audio-studio\/projects\/[^/]+\/(?:sections|tracks|clips)\/[^/]+$/.test(pathname)) return true
  if (requestMethod === "POST" && (
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/(?:generations|renders|exports)$/.test(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/ready-export(?:\/review)?$/.test(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/jobs\/[^/]+\/cancel$/.test(pathname) ||
    /^\/api\/v1\/audio-studio\/projects\/[^/]+\/artifacts\/[^/]+\/tickets$/.test(pathname)
  )) return true
  if (pathname === "/api/v1/workflows") {
    return ["GET", "POST"].includes(requestMethod)
  }
  if (/^\/api\/v1\/workflows\/[1-9][0-9]*$/.test(pathname)) {
    return requestMethod === "GET"
  }
  if (requestMethod === "POST" && (
    pathname === "/api/v1/workflows/preflight" ||
    /^\/api\/v1\/workflows\/[1-9][0-9]*\/(?:versions|run)$/.test(pathname) ||
    /^\/api\/v1\/workflows\/runs\/[^/]+\/(?:pause|resume|cancel)$/.test(pathname) ||
    /^\/api\/v1\/workflows\/runs\/[^/]+\/steps\/[^/]+\/(?:approve|reject)$/.test(pathname)
  )) return true
  if (requestMethod === "GET" && (
    /^\/api\/v1\/workflows\/runs\/[^/]+(?:\/(?:steps|investigation))?$/.test(pathname) ||
    /^\/api\/v1\/workflows\/runs\/[^/]+\/steps\/[^/]+\/attempts$/.test(pathname)
  )) return true
  if (["PUT", "DELETE"].includes(requestMethod) && /^\/api\/v1\/media\/[0-9]+$/.test(pathname)) return true
  if (requestMethod === "PATCH" && /^\/api\/v1\/media\/[0-9]+\/keywords$/.test(pathname)) return true
  if (requestMethod === "POST" && pathname === "/api/v1/media/bulk/keyword-update") return true
  if (requestMethod === "PATCH" && /^\/api\/v1\/media\/[0-9]+\/metadata$/.test(pathname)) return true
  if (requestMethod === "POST" && /^\/api\/v1\/media\/[0-9]+\/reprocess$/.test(pathname)) return true
  if (/^\/api\/v1\/messages\/[^/]+$/.test(pathname)) {
    const rawPath = String(path)
    if (rawPath.includes("#")) return false
    const queryStart = rawPath.indexOf("?")
    const query = new URLSearchParams(queryStart < 0 ? "" : rawPath.slice(queryStart + 1))
    const versions = query.getAll("expected_version")
    const versioned =
      versions.length === 1 &&
      /^[1-9][0-9]*$/.test(versions[0]) &&
      Number.isSafeInteger(Number(versions[0])) &&
      Number(versions[0]) < Number.MAX_SAFE_INTEGER
    const scopes = query.getAll("scope_type")
    const workspaces = query.getAll("workspace_id")
    const scoped = scopes.length === 1 && (
      (scopes[0] === "global" && workspaces.length === 0) ||
      (scopes[0] === "workspace" && workspaces.length === 1 && Boolean(workspaces[0].trim()))
    )
    const recovery = query.getAll("include_history_recovery_v1")
    if (recovery.length) {
      return scoped && requestMethod === "GET" && recovery.length === 1 && recovery[0] === "true" &&
        /^\/api\/v1\/messages\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(pathname)
    }
    if (requestMethod === "GET") return scoped
    if (requestMethod === "PUT") return scoped && versioned
    const leaves = query.getAll("require_leaf")
    const revisions = query.getAll("expected_revision")
    return requestMethod === "DELETE" && versioned &&
      leaves.length === 1 &&
      leaves[0] === "true" &&
      revisions.length === 1 &&
      revisions[0].length > 0 &&
      revisions[0].length <= 128
  }
  if (pathname === "/api/v1/chat/dictionaries") return requestMethod === "GET"
  if (pathname === "/api/v1/files/reference-images") return requestMethod === "GET"
  if (pathname === "/api/v1/files/create") return requestMethod === "POST"
  if (requestMethod === "POST" && /^\/api\/v1\/media\/[0-9]+\/versions$/.test(pathname)) return true
  if (/^\/api\/v1\/workspaces\/[^/]+\/source-views$/.test(pathname))
    return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/workspaces\/[^/]+\/source-views\/[^/]+$/.test(pathname))
    return ["PATCH", "DELETE"].includes(requestMethod)
  if (/^\/api\/v1\/workspaces\/[^/]+\/artifacts$/.test(pathname)) return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/workspaces\/[^/]+\/artifacts\/[^/]+$/.test(pathname)) return requestMethod === "PUT"
  const ledger = /^\/api\/v1\/workspaces\/[^/]+\/artifacts\/[^/]+\/ledger((?:\/[^/]+){0,2})$/.exec(pathname)
  if (ledger) return ledgerRequest(ledger[1], String(path).slice(pathname.length), requestMethod)
  const comparison = /^\/api\/v1\/workspaces\/[^/]+\/comparisons((?:\/[^/]+)*)$/.exec(pathname)
  if (comparison) return comparisonRequest(comparison[1], String(path).slice(pathname.length), requestMethod)
  if (/^\/api\/v1\/workspaces\/[^/]+\/research-runs$/.test(pathname))
    return requestMethod === "POST" && path === pathname
  if (/^\/api\/v1\/workspaces\/[^/]+\/sources\/status$/.test(pathname))
    return requestMethod === "GET" && path === pathname
  const studioHistory =
    /^\/api\/v1\/workspaces\/[^/]+\/artifacts\/[^/]+\/studio-history(?:\/([1-9][0-9]*)\/restore)?$/.exec(pathname)
  if (studioHistory) {
    const number = studioHistory[1]
    const query = /^\?version=([1-9][0-9]*)$/.exec(String(path).slice(pathname.length))
    return requestMethod === (number ? "POST" : "GET") &&
      (!number || Number.isSafeInteger(Number(number))) &&
      !!query && Number.isSafeInteger(Number(query[1]))
  }
  if (/^\/api\/v1\/workspaces\/[^/]+\/artifacts\/[^/]+\/file$/.test(pathname)) {
    if (requestMethod === "GET") return true
    if (requestMethod !== "PUT" || String(path).includes("#")) return false
    const query = new URLSearchParams(String(path).slice(pathname.length))
    const version = query.get("version")
    const filename = query.get("filename")
    return query.size === 2 && version !== null &&
      /^(0|[1-9][0-9]*)$/.test(version) && Number.isSafeInteger(Number(version)) &&
      filename !== null && filename === filename.trim() && !filename.includes("..") &&
      !/^[.]|[<>:"/\\|?*\p{C}]/u.test(filename) && /\.json$/i.test(filename)
  }
  if (/^\/api\/v1\/research\/runs\/[^/]+\/bundle$/.test(pathname)) return requestMethod === "GET"
  if (pathname === "/api/v1/users/storage") return requestMethod === "GET"
  if (requestMethod === "GET" && (
    /^\/api\/v1\/workspaces\/[^/]+(?:\/(?:sources|artifacts|notes))?$/.test(pathname) ||
    /^\/api\/v1\/workspaces\/[^/]+\/sources\/[^/]+\/preview$/.test(pathname)
  )) return true
  if (pathname === "/api/v1/users/me/profile") return ["GET", "PATCH"].includes(requestMethod)
  if (pathname === "/api/v1/audio/transcriptions") return requestMethod === "POST"
  if (pathname === "/api/v1/feedback/explicit") return requestMethod === "POST"
  if (pathname === "/api/v1/notes/wikilinks/resolve") return requestMethod === "POST"
  if (/^\/api\/v1\/web-clipper\/save\/?$/.test(pathname))
    return requestMethod === "POST"
  if (pathname === "/api/v1/media/ingest-web-content")
    return requestMethod === "POST"
  if (requestMethod === "GET" && (
    /^\/api\/v1\/web-clipper\/[^/]+\/?$/.test(pathname) ||
    /^\/api\/v1\/media\/[0-9]+\/versions(?:\/[1-9][0-9]*)?$/.test(pathname) ||
    /^\/api\/v1\/workspaces\/[^/]+\/sources\/[^/]+\/preview$/.test(pathname)
  )) return true
  if (requestMethod === "GET" && (pathname === "/api/v1/notes/tasks/activity" || /^\/api\/v1\/notes\/[^/]+\/tasks$/.test(pathname))) return true
  if (requestMethod === "POST" && pathname === "/api/v1/notes/tasks/status") return true
  if (/^\/api\/v1\/notes\/tasks\/activity\/[^/]+$/.test(pathname)) return requestMethod === "PATCH"
  if (/^\/api\/v1\/chats\/[^/]+$/.test(pathname)) return ["GET", "PUT", "DELETE"].includes(requestMethod)
  if (/^\/api\/v1\/chat\/conversations\/[^/]+$/.test(pathname)) return ["GET", "PATCH"].includes(requestMethod)
  if (/^\/api\/v1\/chat\/conversations\/[^/]+\/share-links$/.test(pathname)) return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/chat\/conversations\/[^/]+\/share-links\/[^/]+$/.test(pathname)) return requestMethod === "DELETE"
  if (/^\/api\/v1\/persona\/profiles\/[^/]+$/.test(pathname) && requestMethod === "PATCH") return true
  if (/^\/api\/v1\/persona\/profiles\/[^/]+\/(?:voice-commands|connections)$/.test(pathname) && requestMethod === "GET") return true
  if (requestMethod === "GET" && (
    /^\/api\/v1\/workspaces\/?$/.test(pathname) ||
    /^\/api\/v1\/workspaces\/[^/]+\/(?:context|artifacts|notes)$/.test(pathname) ||
    /^\/api\/v1\/characters\/[^/]+\/?$/.test(pathname) ||
    /^\/api\/v1\/persona\/profiles\/[^/]+$/.test(pathname) ||
    /^\/api\/v1\/persona\/profiles\/[^/]+\/visual-packs(?:\/[^/]+(?:\/assets\/[^/]+\/content)?)?$/.test(pathname) ||
    /^\/api\/v1\/characters(?:\/search)?\/?$/.test(pathname) ||
    pathname === "/api/v1/persona/catalog" ||
    pathname === "/api/v1/chat/conversations" ||
    /^\/api\/v1\/chat\/conversations\/[^/]+\/messages-with-context$/.test(pathname) ||
    pathname === "/api/v1/notes/search/" ||
    pathname === "/api/v1/rag/source-health" ||
    /^\/api\/v1\/chatbooks\/download\/[^/]+$/.test(pathname)
  )) return true
  if (requestMethod === "POST" && (
    /^\/api\/v1\/chat\/messages\/[^/]+\/rag-context$/.test(pathname) ||
    pathname === "/api/v1/rag/search/stream" || pathname === "/api/v1/chatbooks/export"
  )) return true
  if (requestMethod === "POST" && pathname === "/api/v1/media/documents/render") return true
  if (requestMethod === "GET" && /^\/api\/v1\/media\/[1-9][0-9]*\/annotated-file$/.test(pathname)) return true
  if (requestMethod === "DELETE" && /^\/api\/v1\/media\/ingest\/jobs\/[1-9][0-9]*$/.test(pathname)) return true
  if (requestMethod === "GET" && (/^\/api\/v1\/media\/ingest\/jobs\/[0-9]+$/.test(pathname) || /^\/api\/v1\/media\/[0-9]+\/file$/.test(pathname) || pathname === "/api/v1/media"||
      pathname === "/api/v1/media/" ||
      pathname === "/api/v1/media/ingest/jobs")) return true
  if (requestMethod === "POST" && (/^\/api\/v1\/media\/(?:ingest\/jobs(?:\/cancel)?|process-(?:audios|videos|pdfs|ebooks|documents|web-scraping)|search|collections)$/.test(pathname) || /^\/api\/v1\/media\/collections\/[0-9]+\/items$/.test(pathname))) return true
  if (pathname.startsWith("/api/v1/media/collections/quick-ingest-plans/")) {
    const plan = /^\/api\/v1\/media\/collections\/quick-ingest-plans\/[A-Za-z0-9._:-]{1,200}(\/sources\/[A-Za-z0-9._:-]{1,200}(\/(?:claim|dispatch\/(?:jobs|web|add)))?)?$/.exec(decodeURIComponent(pathname))
    if (!plan) return false
    if (plan[2]) return requestMethod === "POST"
    return requestMethod === (plan[1] ? "GET" : "PUT")
  }
  if (pathname === "/api/v1/media/collections") return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/media\/collections\/[1-9][0-9]*$/.test(pathname)) return ["GET", "PATCH", "DELETE"].includes(requestMethod)
  if (/^\/api\/v1\/media\/collections\/[1-9][0-9]*\/items\/[1-9][0-9]*$/.test(pathname)) return ["PATCH", "DELETE"].includes(requestMethod)
  if (pathname === "/api/v1/notes/collections" || pathname === "/api/v1/notes/keywords") return ["GET", "POST"].includes(requestMethod)
  if (pathname === "/api/v1/notes/collections/keyword-links" || pathname === "/api/v1/notes/conversations/keyword-links") return requestMethod === "GET"
  if (/^\/api\/v1\/notes\/collections\/[0-9]+$/.test(pathname)) return ["PATCH", "DELETE"].includes(requestMethod)
  if (/^\/api\/v1\/notes\/keywords\/[0-9]+$/.test(pathname)) return requestMethod === "DELETE"
  if (/^\/api\/v1\/notes\/(?:collections\/[0-9]+|conversations\/[^/]+)\/keywords$/.test(pathname)) return requestMethod === "GET"
  if (/^\/api\/v1\/notes\/(?:collections\/[0-9]+|conversations\/[^/]+)\/keywords\/[0-9]+$/.test(pathname)) return ["POST", "DELETE"].includes(requestMethod)
  if (/^\/api\/v1\/notes\/[^/]+\/attachments$/.test(pathname)) return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/notes\/[^/]+\/attachments\/canonical$/.test(pathname)) return requestMethod === "GET"
  if (requestMethod === "POST" && (pathname === "/api/v1/notes/trash/empty" || /^\/api\/v1\/media\/[0-9]+\/restore$/.test(pathname) || /^\/api\/v1\/notes\/(?!tasks\/|collections\/|trash\/|purge\/|permanent\/|keywords\/|folders\/|moodboards\/|templates\/|import\/|export(?:\.csv)?\/|search\/)[^/]+\/(?:provenance\/)?restore$/.test(pathname))) return true
  if (requestMethod === "DELETE" && /^\/api\/v1\/notes\/(?!tasks\/|collections\/|trash\/|purge\/|permanent\/|keywords\/|folders\/|moodboards\/|templates\/|import\/|export(?:\.csv)?\/|search\/)[^/]+\/purge$/.test(pathname)) return true
  if (pathname === "/api/v1/notes/") return ["GET", "POST"].includes(requestMethod)
  if (/^\/api\/v1\/notes\/[^/]+$/.test(pathname)) {
    return (
      ["GET", "PUT"].includes(requestMethod) || (requestMethod === "DELETE" && !/^\/api\/v1\/notes\/(?:tasks|collections|trash|purge|permanent|keywords|folders|moodboards|templates|import|export(?:\.csv)?|search)$/.test(pathname)))
  }
  if (pathname === "/api/v1/service-prompts") {
    return requestMethod === "GET"
  }
  if (/^\/api\/v1\/service-prompts\/[^/]+$/.test(pathname)) {
    return ["GET", "PUT", "DELETE"].includes(requestMethod)
  }
  if (/^\/api\/v1\/chats\/[^/]+\/restore$/.test(pathname)) return requestMethod === "POST"
  if (/^\/api\/v1\/chats\/[^/]+\/settings$/.test(pathname)) return ["GET", "PUT"].includes(requestMethod)
  if (requestMethod === "GET" && /^\/api\/v1\/chats\/[^/]+$/.test(pathname)) return true
  if (/^\/api\/v1\/flashcards\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(pathname)) return ["GET", "DELETE"].includes(requestMethod)
  if (requestMethod === "PATCH" && /^\/api\/v1\/flashcards\/decks\/[1-9][0-9]*$/.test(pathname)) return true
  if (requestMethod === "GET") {
    if (pathname === "/openapi.json") return true
    return (
      ["/api/v1/flashcards/decks", "/api/v1/flashcards/review/next", "/api/v1/flashcards/templates"].includes(pathname) || /^\/api\/v1\/media\/[0-9]+$/.test(pathname) || pathname === "/api/v1/monitoring/alerts" ||
      pathname === "/api/v1/scheduled-tasks" ||
      pathname === "/api/v1/scheduled-tasks/results" ||
      pathname === "/api/v1/notifications" ||
      pathname === "/api/v1/chats/" || pathname === "/api/v1/chats/conversations" ||
      /^\/api\/v1\/chats\/[^/]+\/messages$/.test(pathname) ||
      /^\/api\/v1\/writing\/manuscripts\/(?:scenes\/[^/]+|projects\/[^/]+\/(?:characters(?:\/relationships)?|world-info))$/.test(pathname)
    )
  }
  if (requestMethod !== "POST") return false
  if (pathname === "/api/v1/flashcards/review" || pathname === "/api/v1/flashcards/review-sessions/end") return true
  if (["/api/v1/flashcards", "/api/v1/flashcards/decks", "/api/v1/flashcards/generate", "/api/v1/flashcards/assets", "/api/v1/flashcards/bulk"].includes(pathname)) return true
  if (/^\/api\/v1\/chats\/[^/]+\/(?:completions\/persist|complete-v2|roleplay\/messages)$/.test(pathname)) return true
  if (pathname === "/api/v1/chats/") return true
  if (/^\/api\/v1\/chat\/conversations\/[^/]+\/history\/(?:selection|legacy-projection)$/.test(pathname)) return true
  if (/^\/api\/v1\/chats\/[^/]+\/completions\/persist$/.test(pathname)) return true
  return (
    /^\/api\/v1\/(?:auth\/refresh|chat\/completions|media\/add|rag\/search|research\/websearch)$/.test(pathname) ||
    /^\/api\/v1\/chats\/[^/]+\/messages$/.test(pathname)
)
}
