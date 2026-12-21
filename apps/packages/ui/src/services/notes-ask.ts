import { tldwClient } from "@/services/tldw/TldwApiClient"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import { buildRagSearchRequest, DEFAULT_RAG_SETTINGS } from "@/services/rag/unified-rag"
import { extractRagResponse, parseCitations } from "@/services/rag/rag-response"

export type NotesAskScope = { kind: "note"; noteId: string } | { kind: "all" }
export type NotesAskSource = { index: number; noteId: string | null; title: string; excerpt: string }

const text = (value: unknown): string => (typeof value === "string" ? value : "")

const currentUserKey = async (): Promise<string> => {
  try {
    const user = await tldwAuth.getCurrentUser()
    return user?.id == null ? "" : String(user.id)
  } catch {
    return ""
  }
}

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
  const owner = await currentUserKey()
  const response = await tldwClient.ragSearch(question, {
    ...request.options,
    timeoutMs: request.timeoutMs,
    signal: options?.signal
  })
  // The account changed while the request was out: its answer is not for this one.
  if (options?.signal?.aborted || (await currentUserKey()) !== owner) {
    throw new DOMException("The account changed", "AbortError")
  }
  const { results, answer } = extractRagResponse(response)
  if (!answer) throw new Error("No answer came back")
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
