import React from "react"
import { useQuery } from "@tanstack/react-query"
import { tldwClient } from "@/services/tldw/TldwApiClient"

export type DictionaryActivationMatch = {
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
  matches: DictionaryActivationMatch[]
}

export interface DictionaryDebugPanelProps {
  sampleText: string
  dictionaryIds: number[]
  enabled?: boolean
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
      const processedText =
        typeof response?.processed_text === "string"
          ? response.processed_text
          : typeof response?.text === "string"
            ? response.text
            : trimmed
      const rawMatches = Array.isArray(response?.matches)
        ? response.matches
        : Array.isArray(response?.replacements)
          ? response.replacements
          : Array.isArray(response?.entries_used)
            ? response.entries_used
            : []
      const matches: DictionaryActivationMatch[] = rawMatches
        .filter((m): m is Record<string, unknown> => Boolean(m && typeof m === "object"))
        .map((m) => ({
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
            typeof m.match_type === "string" ? m.match_type : undefined,
          applied: typeof m.applied === "boolean" ? m.applied : true
        }))
      return {
        original_text: trimmed,
        processed_text: processedText,
        entries_applied: Number(response?.entries_applied ?? matches.length),
        matches
      }
    }
  })

  return (
    <div
      data-testid="dictionary-debug-panel"
      className="mt-3 rounded-lg border border-border bg-surface p-2.5 text-xs text-text"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-text">
          Dictionary Activations ({activeIds.length} linked)
        </span>
        {query.data && (
          <span className="rounded bg-surface2 px-1.5 py-0.5 text-[11px] text-text-muted">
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
          {query.data.matches.length === 0 ? (
            <p className="text-text-muted">No dictionary rules triggered on the latest turn.</p>
          ) : (
            <ul className="space-y-1">
              {query.data.matches.map((match, idx) => (
                <li
                  key={`${match.dictionary_id ?? idx}-${match.key ?? match.pattern ?? idx}`}
                  className="rounded border border-border bg-surface2 px-2 py-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-text">
                      {match.key || match.pattern || "Rule"}
                    </span>
                    {match.dictionary_name && (
                      <span className="text-[11px] text-text-muted">
                        {match.dictionary_name}
                      </span>
                    )}
                  </div>
                  {match.replacement && (
                    <div className="mt-0.5 text-[11px] text-text-muted">
                      → {match.replacement}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {query.data.processed_text !== query.data.original_text && (
            <div className="rounded border border-border bg-surface2 p-2">
              <div className="text-[11px] font-medium text-text-muted">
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
