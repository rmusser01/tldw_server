import { useRef, useState } from "react"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  chooseTtsBackendSelection, LEGACY_TTS_SELECTION, loadTtsBackendPreferences, rememberTtsBackendSelection,
  saveTtsBackendPreferences, ttsPlaygroundPreferencesKey,
  type TtsBackendPreferences, type TtsBackendSelection, type TtsPreferenceSnapshot
} from "@/services/settings/tts-backend-preferences"
import type { useTtsCatalogScope } from "./useTtsCatalogScope"

type PlaygroundPreferences = { playground: TtsPreferenceSnapshot; settings: TtsPreferenceSnapshot }
type ScopedDraft = {
  key: string
  selection: TtsBackendSelection
  record: TtsBackendPreferences | null
  transient?: boolean
}
type WriteQueue = {
  key: string
  draft: ScopedDraft
  snapshot: TtsPreferenceSnapshot
  tail: Promise<void>
}

export function useTtsPlaygroundPreferences(scope: ReturnType<typeof useTtsCatalogScope>) {
  const client = useQueryClient()
  const queryKey = ttsPlaygroundPreferencesKey(scope.key)
  const key = JSON.stringify(scope.key)
  const { data, isError } = useQuery<PlaygroundPreferences>({
    queryKey,
    queryFn: async () => {
      const [playground, settings] = await Promise.all([
        loadTtsBackendPreferences(scope.key, "playground"), loadTtsBackendPreferences(scope.key, "settings")
      ])
      return { playground, settings }
    },
    staleTime: Infinity,
    enabled: scope.ready,
    retry: false,
    placeholderData: undefined
  })
  const [draft, setDraft] = useState<ScopedDraft | null>(null)
  const queue = useRef<WriteQueue | null>(null)
  const saved = data?.playground?.record ?? null
  const currentDraft = draft?.key === key ? draft : null
  const seed = data?.settings?.record ?? null
  const selection = currentDraft?.selection ?? saved?.active ?? seed?.active ?? LEGACY_TTS_SELECTION
  const remembered = currentDraft?.record ?? saved
  const record = remembered ?? (seed ? rememberTtsBackendSelection(null, seed.active) : null)
  const legacy = chooseTtsBackendSelection(remembered ?? seed, "legacy")

  function update(next: TtsBackendSelection, options?: { transient?: boolean; switchBackend?: boolean; outgoing?: TtsBackendSelection }): Promise<void> {
    if (!scope.ready) return Promise.resolve()
    if (!data?.playground) return Promise.reject(new Error("Could not access saved speech preferences."))
    const working: WriteQueue = queue.current?.key === key ? queue.current : {
      key, draft: { key, record, selection }, snapshot: data.playground, tail: Promise.resolve()
    }
    queue.current = working
    const transient = options?.transient || (working.draft.transient && !options?.switchBackend)
    let latest = working.draft.record
    if (!transient && next.model.trim()) {
      if (!working.draft.transient && options?.outgoing?.model) latest = rememberTtsBackendSelection(latest, options.outgoing)
      latest = rememberTtsBackendSelection(latest, next)
    }
    working.draft = { key, selection: next, record: latest, transient }
    setDraft(working.draft)
    if (transient || !latest || !next.model.trim()) return Promise.resolve()
    const commit = latest
    // A rapid series of inputs must compare against this surface's own prior save,
    // not another tab's later snapshot or a newer account's record.
    const operation = working.tail.then(async () => {
      if (queue.current !== working) return
      working.snapshot = await saveTtsBackendPreferences(working.snapshot, commit)
      client.setQueryData<PlaygroundPreferences>(queryKey, (previous) =>
        previous ? { ...previous, playground: working.snapshot } : previous)
    })
    working.tail = operation.catch(() => undefined)
    return operation
  }
  return { selection, record, legacy, transient: currentDraft?.transient, ready: scope.ready && (Boolean(data) || isError), writable: scope.ready && Boolean(data), update }
}
