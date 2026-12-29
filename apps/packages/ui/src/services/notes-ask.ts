import { tldwClient, type TldwConfig } from "@/services/tldw/TldwApiClient"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { connectionAuthoritiesMatch, deriveSingleUserApiKeyCredentialScope } from "@/services/chat-surface-scope"
import { buildRagSearchRequest, DEFAULT_RAG_SETTINGS } from "@/services/rag/unified-rag"
import { extractRagResponse, parseCitations } from "@/services/rag/rag-response"

export type NotesAskScope = { kind: "note"; noteId: string } | { kind: "all" }
export type NotesAskSource = { index: number; noteId: string | null; title: string; excerpt: string }
/** Codes on `askNotes` errors, for the panel to show translated copy. */
export type NotesAskErrorCode = "no_answer" | "owner_check_failed"

const text = (value: unknown): string => (typeof value === "string" ? value : "")

const askError = (code: NotesAskErrorCode, message: string) => Object.assign(new Error(message), { code })

type Owner = { config: TldwConfig; userId: string | number }

// The server and account a question is asked as. A failed lookup is an error
// the user can retry, never a silent drop.
const readOwner = async (): Promise<Owner> => {
  let owner: Owner | null = null
  try {
    const [user, config] = await Promise.all([tldwAuth.getCurrentUser(), tldwClient.getConfig()])
    if (user?.is_active === true && user.id != null && config) owner = { config, userId: user.id }
  } catch {
    // Reported below.
  }
  if (!owner) throw askError("owner_check_failed", "The signed-in account could not be confirmed")
  return owner
}

// Pins the search to the captured server and credentials, like the wikilink lookups.
const requestScopeFor = ({ config, userId }: Owner): ServicePromptRequestScope => ({
  config: {
    serverUrl: config.serverUrl,
    authMode: config.authMode,
    authSource: config.authSource,
    orgId: config.orgId,
    expectedSingleUserApiKeyScope: config.authMode === "single-user"
      ? deriveSingleUserApiKeyCredentialScope("single-user", config.apiKey) ?? undefined
      : undefined
  },
  userId
})

/** Ask the notes a question; the answer cites notes as [1], [2]. */
export const askNotes = async (
  question: string,
  scope: NotesAskScope,
  options?: { signal?: AbortSignal }
): Promise<{ answer: string; sources: NotesAskSource[] }> => {
  const request = buildRagSearchRequest({
    ...DEFAULT_RAG_SETTINGS,
    query: question,
    sources: ["notes"],
    include_note_ids: scope.kind === "note" ? [scope.noteId] : undefined,
    enable_generation: true,
    enable_citations: true
  } as typeof DEFAULT_RAG_SETTINGS)
  const owner = await readOwner()
  const response = await tldwClient.ragSearch(question, {
    ...request.options,
    // With generation on the backend gates "this/that/it" questions behind a canned
    // "Could you clarify…" reply. Ask is bound to the notes it searches, like Chat's
    // source-bound RAG mode, so the gate stays off.
    enable_pre_retrieval_clarification: false,
    timeoutMs: request.timeoutMs,
    signal: options?.signal,
    requestScope: requestScopeFor(owner)
  })
  if (options?.signal?.aborted) throw new DOMException("The request was aborted", "AbortError")
  // The account or server changed while the request was out: its answer is not for this one.
  const current = await readOwner()
  if (String(current.userId) !== String(owner.userId) || !connectionAuthoritiesMatch(current.config, owner.config)) {
    throw new DOMException("The account changed", "AbortError")
  }
  const { results, answer } = extractRagResponse(response)
  if (!answer) throw askError("no_answer", "No answer came back")
  // Only the sources the answer cites, in citation order; a citation with no result is dropped.
  const sources = parseCitations(answer, results).map(({ index }): NotesAskSource => {
    const result = results[index - 1]
    const metadata = (result.metadata ?? {}) as Record<string, unknown>
    const noteId = metadata.note_id
    return {
      index,
      noteId: noteId == null || noteId === "" ? null : String(noteId),
      title: text(metadata.title),
      excerpt: text(result.content ?? result.text)
    }
  })
  return { answer, sources }
}

/** Markdown to insert into a note: the question, the answer, and links to its sources. */
export const formatAskInsert = (
  question: string,
  answer: string,
  sources: NotesAskSource[],
  currentNoteId: string
): string => {
  const links = sources
    .filter((source) => source.noteId != null && source.noteId !== currentNoteId)
    .map((source) => `[${source.index}] [[id:${source.noteId}]]`)
  const body = `**Q:** ${question}\n\n${answer}`
  return links.length > 0 ? `${body}\n\nSources: ${links.join(", ")}` : body
}
