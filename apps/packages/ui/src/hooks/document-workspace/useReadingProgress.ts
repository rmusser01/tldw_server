import { useEffect, useLayoutEffect, useMemo, useRef, useCallback } from "react"
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query"
import { tldwClient } from "@/services/tldw"
import type { QuickIngestOperation } from "@/services/tldw/quick-ingest-authority"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { useConnectionStore } from "@/store/connection"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import type { ViewMode } from "@/components/DocumentWorkspace/types"
import {
  isNotFoundError,
  shouldRetryDocumentWorkspaceQuery
} from "./request-retry"
import { useDocumentOperation } from "./useDocumentOperation"
import {
  persistPendingPosition,
  readPendingPosition,
  savePosition,
  type ReadingPosition
} from "./pending-reading-progress"

export interface ReadingProgress {
  media_id: number
  current_page: number
  total_pages: number
  zoom_level: number
  view_mode: ViewMode
  percent_complete: number
  cfi?: string
  last_read_at: string
}
export interface ReadingProgressNotFound {
  media_id: number
  has_progress: false
}
const progressKey = (
  owner: QuickIngestOperation | null,
  mediaId: number | null
) =>
  [
    "reading-progress",
    owner?.authorityKey,
    owner?.authorityRevision,
    mediaId
  ] as const

const queuedResponse = (mediaId: number, progress: ReadingPosition) => ({
  ...progress,
  media_id: mediaId,
  has_progress: true,
  pendingSave: true,
  percent_complete: progress.percentage ?? (progress.current_page / progress.total_pages) * 100
})

/** A cold read belongs to its captured account and still-active document. */
export function useReadingProgress(mediaId: number | null) {
  const owner = useDocumentOperation()
  const available = useConnectionStore(
    (s) => s.state.isConnected && s.state.mode !== "demo"
  )
  const applied = useRef(new Set<string>())
  const queuedOnOpen = useMemo(
    () => owner && mediaId !== null ? readPendingPosition(owner, mediaId) : null,
    [owner, mediaId]
  )
  const query = useQuery({
    queryKey: progressKey(owner, mediaId),
    queryFn: async ({ signal }) => {
      if (!owner || mediaId === null) return null
      owner.assertCurrent()
      const options = {
        requestScope: owner.requestScope,
        signal: AbortSignal.any([owner.signal, signal])
      }
      const pending = readPendingPosition(owner, mediaId)
      if (pending) {
        try {
          // A reader can leave again while this write is pending. The verified
          // owner keeps it ordered with the next position during that transition.
          const saved = await savePosition(owner, mediaId, pending)
          options.signal.throwIfAborted()
          return { ...saved, pendingSave: false, has_progress: true }
        } catch (error) {
          owner.assertCurrent()
          if (options.signal.aborted) throw error
          return queuedResponse(mediaId, pending)
        }
      }
      const response = await tldwClient.getReadingProgress(mediaId, options)
      owner.assertCurrent()
      if (response.media_id !== mediaId)
        throw new Error("Reading position belongs to another document")
      return { ...response, pendingSave: false }
    },
    enabled: Boolean(owner) && mediaId !== null && available,
    staleTime: queuedOnOpen ? 0 : 60000,
    retry: (count, error) =>
      Boolean(owner?.isCurrent()) &&
      shouldRetryDocumentWorkspaceQuery(count, error, 1),
    refetchOnWindowFocus: false
  })
  const pendingJump = useDocumentWorkspaceStore((s) => s.pendingJump)
  useEffect(() => {
    const state = useDocumentWorkspaceStore.getState()
    if (
      !owner?.isCurrent() ||
      mediaId === null ||
      state.activeDocumentId !== mediaId
    )
      return
    // A link to a page or EPUB location wins over the saved position (RN-SRC-01).
    if (pendingJump?.documentId === mediaId) {
      if (pendingJump.page) state.setCurrentPage(pendingJump.page)
      if (pendingJump.cfi) {
        state.setCurrentCfi(pendingJump.cfi)
        window.dispatchEvent(new CustomEvent("epub-navigate-cfi", {
          detail: { cfi: pendingJump.cfi, documentId: mediaId }
        }))
      }
      applied.current.add(JSON.stringify(progressKey(owner, mediaId)))
      state.setPendingJump(null)
      return
    }
    if (query.isError) {
      state.setProgressHealth("error")
      return
    }
    // An in-app reopen can still have a cached server page from before the failed save.
    const response = (query.isFetching || !available) && queuedOnOpen
      ? queuedResponse(mediaId, queuedOnOpen)
      : query.data
    if (!response) return
    state.setProgressHealth(response.pendingSave ? "error" : "ok")
    const key = JSON.stringify(progressKey(owner, mediaId))
    if (response.has_progress === false || applied.current.has(key)) return
    const local = state.openDocuments.find(
      (doc) => doc.id === mediaId
    )?.viewerState
    if (
      local &&
      (local.totalPages > 0 ||
        local.currentPage !== state.currentPage ||
        local.zoomLevel !== state.zoomLevel ||
        local.viewMode !== state.viewMode ||
        local.currentCfi !== state.currentCfi)
    ) {
      applied.current.add(key)
      return
    }
    if (response.current_page && response.zoom_level && response.view_mode) {
      state.setCurrentPage(response.current_page)
      state.setZoomLevel(response.zoom_level)
      state.setViewMode(response.view_mode)
      if (response.cfi) {
        state.setCurrentCfi(response.cfi)
        state.setCurrentPercentage(response.percent_complete ?? 0)
      }
      applied.current.add(key)
    }
  }, [available, owner, mediaId, pendingJump, query.data, query.isError, query.isFetching, queuedOnOpen])
  return query
}

/** Bind writes before the first asynchronous boundary. */
export function useUpdateReadingProgress() {
  const owner = useDocumentOperation()
  const queryClient = useQueryClient()
  type Variables = { mediaId: number; progress: ReadingPosition }
  const mutation = useMutation({
    mutationFn: (variables: Variables & { owner: QuickIngestOperation }) =>
      savePosition(variables.owner, variables.mediaId, variables.progress),
    onSuccess: (saved, variables) => {
      if (variables.owner.isCurrent())
        queryClient.setQueryData(progressKey(variables.owner, variables.mediaId), {
          ...saved, pendingSave: false, has_progress: true
        })
    }
  })
  const send = mutation.mutateAsync
  const mutateAsync = useCallback(
    (variables: Variables) => {
      if (!owner) return Promise.reject(createServicePromptScopeChangedError())
      return send({ ...variables, owner })
    },
    [owner, send]
  )
  return {
    ...mutation,
    mutate: (variables: Variables, options?: Parameters<typeof mutation.mutate>[1]) => {
      if (!owner) throw createServicePromptScopeChangedError()
      owner.assertCurrent()
      mutation.mutate({ ...variables, owner }, options)
    },
    mutateAsync
  }
}

/** Debounce exact document snapshots; a completed old save cannot ACK a new one. */
export function useReadingProgressAutoSave(
  mediaId: number | null,
  debounceMs = 5000,
  readReady = true
) {
  const owner = useDocumentOperation()
  const available = useConnectionStore(
    (s) => s.state.isConnected && s.state.mode !== "demo"
  )
  const currentPage = useDocumentWorkspaceStore((s) => s.currentPage)
  const totalPages = useDocumentWorkspaceStore((s) => s.totalPages)
  const zoomLevel = useDocumentWorkspaceStore((s) => s.zoomLevel)
  const viewMode = useDocumentWorkspaceStore((s) => s.viewMode)
  const cfi = useDocumentWorkspaceStore((s) => s.currentCfi)
  const percentage = useDocumentWorkspaceStore((s) => s.currentPercentage)
  const { mutateAsync, isPending, error } = useUpdateReadingProgress()
  const initialViewer = useMemo(
    () => useDocumentWorkspaceStore.getState().openDocuments
      .find((doc) => doc.id === mediaId)?.viewerState,
    [mediaId]
  )
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const saved = useRef(new Map<string, string>())
  const missing = useRef(new Set<string>())
  const inflight = useRef<Promise<unknown> | null>(null)
  const forceSave = useCallback(async (onExit = false) => {
    if (timer.current) clearTimeout(timer.current)
    if (!owner?.isCurrent() || !mediaId || (!readReady && !onExit)) return
    const state = useDocumentWorkspaceStore.getState()
    const live = onExit && state.activeDocumentId === mediaId ? state : null
    const pages = live?.totalPages ?? totalPages
    if (!pages) return
    const currentCfi = live ? live.currentCfi : cfi
    const progress: ReadingPosition = {
      current_page: live?.currentPage ?? currentPage,
      total_pages: pages,
      zoom_level: live?.zoomLevel ?? zoomLevel,
      view_mode: live?.viewMode ?? viewMode,
      ...(currentCfi ? { cfi: currentCfi, percentage: live?.currentPercentage ?? percentage } : {})
    }
    // Page counts can arrive before the initial position. Only checkpoint an
    // explicitly changed viewer in that interval, leaving an untouched tab alone.
    if (!readReady && (
      !initialViewer ||
      (initialViewer.currentPage === progress.current_page &&
        initialViewer.zoomLevel === progress.zoom_level &&
        initialViewer.viewMode === progress.view_mode &&
        (initialViewer.currentCfi ?? null) === (currentCfi ?? null))
    )) return
    const key = JSON.stringify(progressKey(owner, mediaId))
    const snapshot = JSON.stringify(progress)
    if (missing.current.has(key) || (saved.current.get(key) === snapshot && !inflight.current)) return
    if ((onExit || readPendingPosition(owner, mediaId)) && !persistPendingPosition(owner, mediaId, progress))
      state.setProgressHealth("error")
    if (!available) return
    while (inflight.current) {
      try {
        await inflight.current
      } catch {
        /* Failed writes remain eligible for explicit recovery. */
      }
      if (!owner.isCurrent()) return
    }
    if (saved.current.get(key) === snapshot || missing.current.has(key)) return
    const task = mutateAsync({ mediaId, progress })
    inflight.current = task
    try {
      await task
      if (owner.isCurrent()) saved.current.set(key, snapshot)
    } catch (error) {
      if (!owner.isCurrent()) return
      if (isNotFoundError(error)) missing.current.add(key)
      else useDocumentWorkspaceStore.getState().setProgressHealth("error")
    } finally {
      if (inflight.current === task) inflight.current = null
    }
  }, [
    initialViewer,
    readReady,
    owner,
    available,
    mediaId,
    currentPage,
    totalPages,
    zoomLevel,
    viewMode,
    cfi,
    percentage,
    mutateAsync
  ])
  useEffect(() => {
    timer.current = setTimeout(() => {
      void forceSave()
    }, debounceMs)
    return () => {
      if (timer.current) clearTimeout(timer.current)
    }
  }, [forceSave, debounceMs])
  return { isSaving: isPending, forceSave, error }
}

/** Checkpoint before the page or its verified document operation is retired. */
export function useReadingProgressSaveOnClose(
  mediaId: number | null,
  forceSave: (onExit?: boolean) => void | Promise<void>
) {
  const current = useRef({ mediaId, forceSave })
  useLayoutEffect(() => {
    const previous = current.current
    current.current = { mediaId, forceSave }
    if (previous.mediaId !== mediaId)
      void Promise.resolve(previous.forceSave(true)).catch(() => {})
  }, [mediaId, forceSave])
  useLayoutEffect(() => {
    const finish = () => {
      void Promise.resolve(current.current.forceSave(true)).catch(() => {})
    }
    window.addEventListener("beforeunload", finish)
    window.addEventListener("pagehide", finish)
    return () => {
      window.removeEventListener("beforeunload", finish)
      window.removeEventListener("pagehide", finish)
      finish()
    }
  }, [])
}
