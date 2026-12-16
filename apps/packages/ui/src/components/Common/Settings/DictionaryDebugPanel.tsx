import React from "react"
import { useQuery } from "@tanstack/react-query"
import { tldwClient } from "@/services/tldw/TldwApiClient"

export type DictionaryActivationMatch = {
  entry_id?: number
  dictionary_id?: number
  dictionary_name?: string
  key?: string
  pattern?: string
  replacement?: string
  match_type?: string
  applied?: boolean
}

export type DictionaryDebugResult = {
  processed_text: string
  original_text: string
  entries_applied: number
  iterations?: number
  token_budget_exceeded?: boolean
  processing_time_ms?: number
  matches: DictionaryActivationMatch[]
}

export interface DictionaryDebugPanelProps {
  sampleText: string
  dictionaryIds: number[]
  enabled?: boolean
}

type RawDictionaryEntry = {
  id?: unknown
  dictionary_id?: unknown
  dictionary_name?: unknown
  pattern?: unknown
  key?: unknown
  replacement?: unknown
  content?: unknown
  type?: unknown
}

const extractEntryRows = (payload: unknown): RawDictionaryEntry[] => {
  if (Array.isArray(payload)) {
    return payload.filter((row): row is RawDictionaryEntry =>
      Boolean(row && typeof row === "object")
    )
  }
  if (payload && typeof payload === "object") {
    const record = payload as Record<string, unknown>
    const list = record.entries ?? record.items ?? record.data
    if (Array.isArray(list)) {
      return list.filter((row): row is RawDictionaryEntry =>
        Boolean(row && typeof row === "object")
      )
    }
  }
  return []
}

export const DictionaryDebugPanel: React.FC<DictionaryDebugPanelProps> = ({
  sampleText,
  dictionaryIds,
  enabled = true
}) => {
  const trimmed = sampleText.trim()
  const activeIds = React.useMemo(
    () =>
      Array.from(
        new Set(
          dictionaryIds.filter(
            (id): id is number => Number.isInteger(id) && id > 0
          )
        )
      ),
    [dictionaryIds]
  )

  const query = useQuery({
    queryKey: ["chatDictionaryDebug", activeIds.join(","), trimmed],
    enabled: enabled && trimmed.length > 0 && activeIds.length > 0,
    staleTime: 15_000,
    retry: false,
    queryFn: async (): Promise<DictionaryDebugResult> => {
      const response = (await tldwClient.processDictionary({
        text: trimmed,
        dictionary_ids: activeIds
      })) as Record<string, unknown>
      const originalText =
        typeof response?.original_text === "string"
          ? response.original_text
          : trimmed
      const processedText =
        typeof response?.processed_text === "string"
          ? response.processed_text
          : typeof response?.text === "string"
            ? response.text
            : trimmed
      const rawEntriesUsed = Array.isArray(response?.entries_used)
        ? response.entries_used
        : []
      const numericEntryIds = Array.from(
        new Set(
          rawEntriesUsed.filter(
            (id): id is number =>
              typeof id === "number" && Number.isInteger(id) && id > 0
          )
        )
      )
      const rawObjectMatches = Array.isArray(response?.matches)
        ? response.matches
        : Array.isArray(response?.replacements)
          ? response.replacements
          : rawEntriesUsed
      const objectMatches: DictionaryActivationMatch[] = rawObjectMatches
        .filter((m): m is Record<string, unknown> =>
          Boolean(m && typeof m === "object")
        )
        .map((m) => ({
          entry_id: typeof m.id === "number" ? m.id : undefined,
          dictionary_id:
            typeof m.dictionary_id === "number" ? m.dictionary_id : undefined,
          dictionary_name:
            typeof m.dictionary_name === "string" ? m.dictionary_name : undefined,
          key: typeof m.key === "string" ? m.key : undefined,
          pattern: typeof m.pattern === "string" ? m.pattern : undefined,
          replacement:
            typeof m.replacement === "string"
              ? m.replacement
              : typeof m.content === "string"
                ? m.content
                : undefined,
          match_type:
            typeof m.match_type === "string"
              ? m.match_type
              : typeof m.type === "string"
                ? m.type
                : undefined,
          applied: typeof m.applied === "boolean" ? m.applied : true
        }))

      let matches: DictionaryActivationMatch[] = objectMatches
      if (matches.length === 0 && numericEntryIds.length > 0) {
        const entryById = new Map<number, RawDictionaryEntry>()
        if (typeof tldwClient.listDictionaryEntries === "function") {
          const settled = await Promise.allSettled(
            activeIds.map((dictId) => tldwClient.listDictionaryEntries(dictId))
          )
          for (const outcome of settled) {
            if (outcome.status !== "fulfilled") continue
            for (const entry of extractEntryRows(outcome.value)) {
              const id = Number(entry.id)
              if (Number.isInteger(id) && id > 0 && !entryById.has(id)) {
                entryById.set(id, entry)
              }
            }
          }
        }
        matches = numericEntryIds.map((entryId) => {
          const entry = entryById.get(entryId)
          const dictId =
            typeof entry?.dictionary_id === "number"
              ? entry.dictionary_id
              : undefined
          const pattern =
            typeof entry?.pattern === "string"
              ? entry.pattern
              : typeof entry?.key === "string"
                ? entry.key
                : undefined
          const replacement =
            typeof entry?.replacement === "string"
              ? entry.replacement
              : typeof entry?.content === "string"
                ? entry.content
                : undefined
          return {
            entry_id: entryId,
            dictionary_id: dictId,
            dictionary_name:
              typeof entry?.dictionary_name === "string"
                ? entry.dictionary_name
                : dictId !== undefined
                  ? `Dictionary #${dictId}`
                  : undefined,
            key: pattern || `Entry #${entryId}`,
            pattern,
            replacement,
            match_type:
              typeof entry?.type === "string" ? entry.type : undefined,
            applied: true
          }
        })
      }

      const rawApplied =
        typeof response?.replacements === "number" &&
        Number.isFinite(response.replacements)
          ? response.replacements
          : typeof response?.entries_applied === "number" &&
              Number.isFinite(response.entries_applied)
            ? response.entries_applied
            : numericEntryIds.length > 0
              ? numericEntryIds.length
              : matches.length

      return {
        original_text: originalText,
        processed_text: processedText,
        entries_applied: Number(rawApplied),
        iterations:
          typeof response?.iterations === "number"
            ? response.iterations
            : undefined,
        token_budget_exceeded:
          typeof response?.token_budget_exceeded === "boolean"
            ? response.token_budget_exceeded
            : undefined,
        processing_time_ms:
          typeof response?.processing_time_ms === "number"
            ? response.processing_time_ms
            : undefined,
        matches
      }
    }
  })

  return (
    <div
      data-testid="dictionary-debug-panel"
      className="mt-3 min-w-0 [overflow-wrap:anywhere] rounded-lg border border-border bg-surface p-2.5 text-xs text-text"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-semibold text-text">
          Dictionary Activations ({activeIds.length} linked)
        </span>
        {query.data && (
          <span className="rounded bg-surface2 px-1.5 py-0.5 text-caption text-text-muted">
            {query.data.entries_applied} applied
          </span>
        )}
      </div>

      {activeIds.length === 0 ? (
        <p className="mt-1 text-text-muted">
          No chat dictionaries attached to this conversation.
        </p>
      ) : !trimmed ? (
        <p className="mt-1 text-text-muted">
          Send a message to inspect dictionary replacements.
        </p>
      ) : query.isLoading ? (
        <p className="mt-1 text-text-muted">Evaluating dictionary rules…</p>
      ) : query.isError ? (
        <p className="mt-1 text-text-muted">
          Dictionary preview unavailable right now.
        </p>
      ) : query.data ? (
        <div className="mt-2 space-y-2">
          {query.data.token_budget_exceeded && (
            <p className="rounded border border-warn/40 bg-warn/10 px-2 py-1 text-caption text-text">
              Dictionary token budget was exceeded during processing.
            </p>
          )}
          {query.data.matches.length === 0 ? (
            <p className="text-text-muted">No dictionary rules triggered on the latest turn.</p>
          ) : (
            <ul className="space-y-1">
              {query.data.matches.map((match, idx) => (
                <li
                  key={`${match.entry_id ?? match.dictionary_id ?? idx}-${match.key ?? match.pattern ?? idx}`}
                  className="rounded border border-border bg-surface2 px-2 py-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-text">
                      {match.key || match.pattern || (match.entry_id ? `Entry #${match.entry_id}` : "Rule")}
                    </span>
                    {match.dictionary_name && (
                      <span className="text-caption text-text-muted">
                        {match.dictionary_name}
                      </span>
                    )}
                  </div>
                  {match.replacement && (
                    <div className="mt-0.5 text-caption text-text-muted">
                      → {match.replacement}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {query.data.processed_text !== query.data.original_text && (
            <div className="rounded border border-border bg-surface2 p-2">
              <div className="text-caption font-medium text-text-muted">
                Effective text after dictionary substitution
              </div>
              <p className="mt-1 whitespace-pre-wrap text-text">
                {query.data.processed_text}
              </p>
            </div>
          )}
        </div>
      ) : null}
    </div>
  )
}
