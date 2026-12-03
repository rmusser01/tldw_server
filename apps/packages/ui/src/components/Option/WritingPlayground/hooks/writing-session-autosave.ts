import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import type { QueryClient } from "@tanstack/react-query"
import {
  getChatModeFromPayload,
  getPromptFromPayload,
  getPromptRichFromPayload,
  getSettingsFromPayload,
  getTemplateNameFromPayload,
  getThemeNameFromPayload,
  isRecord,
  mergePayloadIntoSession,
  type WritingSessionPayload
} from "./utils"

export const WRITING_DRAFTS_KEY = ["writing-session-drafts"] as const

export type WritingSessionDraft = {
  payload: WritingSessionPayload
  basePayload: WritingSessionPayload
  expectedVersion: number
  schemaVersion: number
  error?: "conflict" | "request"
}

export type WritingSessionDrafts = Record<string, WritingSessionDraft>

export const readWritingDrafts = (client: QueryClient) =>
  client.getQueryData<WritingSessionDrafts>(WRITING_DRAFTS_KEY) ?? {}

type DraftLifetime = { signal: AbortSignal; release: () => void }
const lifetimes = new WeakMap<QueryClient, DraftLifetime>()

export const writingDraftSignal = (client: QueryClient) => lifetimes.get(client)?.signal

function holdDraftLifetime(client: QueryClient): DraftLifetime {
  const existing = lifetimes.get(client)
  if (existing) return existing
  const controller = new AbortController()
  const release = () => {
    stopWatchingAccount()
    stopWatchingCache()
    lifetimes.delete(client)
  }
  const stopWatchingAccount = watchChatAccountChanges((invalidated) => {
    if (!invalidated) return
    controller.abort()
    release()
    client.setQueryData(WRITING_DRAFTS_KEY, {})
  })
  const stopWatchingCache = client.getQueryCache().subscribe((event) => {
    if (event.type === "removed" && event.query.queryKey[0] === WRITING_DRAFTS_KEY[0]) {
      controller.abort()
      release()
    }
  })
  const lifetime = { signal: controller.signal, release }
  lifetimes.set(client, lifetime)
  return lifetime
}

export function changeWritingDraft(
  client: QueryClient,
  id: string,
  change: (draft: WritingSessionDraft | undefined) => WritingSessionDraft | undefined
) {
  client.setQueryData<WritingSessionDrafts>(WRITING_DRAFTS_KEY, (previous) => {
    const next = change(previous?.[id])
    if (next) return { ...previous, [id]: next }
    if (!previous?.[id]) return previous
    const drafts = { ...previous }
    delete drafts[id]
    return drafts
  })
  if (Object.keys(readWritingDrafts(client)).length) holdDraftLifetime(client)
  else if (!runs.has(client)) lifetimes.get(client)?.release()
}

type SaveRun = { sessionId?: string; signal: AbortSignal; result: Promise<boolean> }
const runs = new WeakMap<QueryClient, SaveRun>()

export function isWritingSessionSaving(client: QueryClient, id: string) {
  const run = runs.get(client)
  return !run?.signal.aborted && run?.sessionId === id
}

/** Share the outstanding write across a route remount and drain edits in revision order. */
export function flushWritingDrafts(
  client: QueryClient,
  save: (id: string, draft: WritingSessionDraft, signal: AbortSignal) => Promise<unknown>
): Promise<boolean> {
  const existing = runs.get(client)
  if (existing && !existing.signal.aborted) return existing.result
  const lifetime = lifetimes.get(client)
  if (!lifetime) return Promise.resolve(true)
  const { signal } = lifetime
  const run: SaveRun = {
    signal,
    result: Promise.resolve().then(async () => {
      try {
        let pending = Object.entries(readWritingDrafts(client)).find(([, draft]) => !draft.error)
        while (pending && !signal.aborted) {
          const [id, draft] = pending
          run.sessionId = id
          try {
            await save(id, draft, signal)
            if (readWritingDrafts(client)[id] === draft) return false
          } catch {
            // Continue with other sessions only after this failure has been retained.
            if (!readWritingDrafts(client)[id]?.error) return false
          }
          pending = Object.entries(readWritingDrafts(client)).find(([, draft]) => !draft.error)
        }
        return !signal.aborted && Object.keys(readWritingDrafts(client)).length === 0
      } finally {
        if (runs.get(client) === run) {
          runs.delete(client)
          if (!Object.keys(readWritingDrafts(client)).length) lifetimes.get(client)?.release()
        }
      }
    })
  }
  runs.set(client, run)
  return run.result
}

function applyChangedFields(
  base: Record<string, unknown>,
  edited: Record<string, unknown>,
  latest: Record<string, unknown>
): Record<string, unknown> {
  const result = new Map(Object.entries(latest))
  for (const key of new Set([...Object.keys(base), ...Object.keys(edited)])) {
    const oldValue = base[key]
    const newValue = edited[key]
    if (JSON.stringify(oldValue) === JSON.stringify(newValue)) continue
    if (!Object.hasOwn(edited, key)) {
      result.delete(key)
    } else if (isRecord(oldValue) && isRecord(newValue) && isRecord(latest[key])) {
      result.set(key, applyChangedFields(oldValue, newValue, latest[key]))
    } else {
      result.set(key, newValue)
    }
  }
  return Object.fromEntries(result)
}

/** Apply explicitly retried local edits to a fresh revision, preserving other server changes. */
export function rebaseWritingDraft(
  previous: WritingSessionPayload,
  edited: WritingSessionPayload,
  latest: WritingSessionPayload
): WritingSessionPayload {
  const base = mergePayloadIntoSession(
    previous,
    getPromptFromPayload(previous),
    getSettingsFromPayload(previous),
    getTemplateNameFromPayload(previous),
    getThemeNameFromPayload(previous),
    getChatModeFromPayload(previous),
    { promptRich: getPromptRichFromPayload(previous) }
  )
  return applyChangedFields(base, edited, latest)
}
