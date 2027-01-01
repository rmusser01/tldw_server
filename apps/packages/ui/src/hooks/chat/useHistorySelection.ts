import { recordServerChatHistoryEvidence } from "@/store/server-chat-save-status"
import { parseRoleplayResumeRecovery } from "@/services/tldw/roleplay-resume"
import { captureChatDraftSource } from "./chat-draft-transition"
import { useStoreMessageOption } from "@/store/option"
import { useChatDraftOwner } from "@/hooks/useChatDraftOwner"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import {
  findForkCandidate,
  loadForkOperations,
  allowNewForkOperation
} from "@/db/dexie/fork-operations"
import type { ForkOperation } from "@/db/dexie/types"
import { latestHistoryTipId, parseHistorySelectionHandoff, type HistorySelectionHandoff } from "@/utils/history-selection"
export { parseHistorySelectionHandoff, type HistorySelectionHandoff } from "@/utils/history-selection"
import type { ChatSettingsRecord } from "@/types/chat-session-settings"
import type { ChatScope } from "@/types/chat-scope"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  createElement,
  Fragment,
  type ReactNode,
  createContext,
  useContext,
  useCallback,
  useEffect,
  useRef,
  useState
} from "react"
import {
  ensureLocalProfileId,
  loadHistoryTurnRecoveries,
  dismissHistoryTurnRecovery,
  saveHistoryTurnRecovery,
  loadHistoryBookmark,
  saveHistoryBookmark
} from "@/db/dexie/history-selection"
import type {
  HistoryBookmarkScope,
  HistoryTurnRecovery
} from "@/db/dexie/types"
import {
  readNativeForkSettings,
  updateNativeForkSettings,
  captureHistorySnapshot,
  readNativeHistoryVersion,
  qualifyNativeMessageEditCapture,
  verifyNativeMessageEditReceipt,
  type NativeMessageEditReceipt,
  nativeMessageDeleteView,
  qualifyNativeMessageDeleteCapture,
  type NativeMessageDeleteReceipt,
  confirmLegacyHistoryProjection,
  type HistoryOwnerV1
} from "@/services/chat-history-selection"
import { inspectHistoryDurableRecovery } from "@/services/history-durable-turn"
import type {
  HistoryCaptureRequestV1,
  HistoryCaptureResultV1,
  HistoryCursorV1,
  HistoryViewSelectionV1,
  LegacyHistoryProjectionConfirmV1
} from "@/types/history-selection"

/** A bookmark address, never an owner credential or a shared live cursor. */
export type HistorySelectionReference = HistoryBookmarkScope & {
  owner_key: string
  conversation_id: string
  pending_confirmation_reference?: {
    client_session_id: string
    view_session_id: string
    projection_id: string
  }
}
type HistoryLoadTarget = {
  historyId?: string | null
  serverChatId?: string | null
  documentTarget?: import("@/services/tldw/domains/media").DocumentChatTarget
  documentRequestScope?: ServicePromptRequestScope
  temporary?: boolean
  scope?: ChatScope
  bindUnbound?: boolean
  isCurrent?: (openingOwner?: HistoryOwnerV1) => boolean
  resetOnCancel?: boolean
  onDeviceScope?: import("@/db/dexie/history-selection").OnDeviceHistoryScope
  qualifyCapture?: (capture: HistoryCaptureResultV1, owner: HistoryOwnerV1) => void
  resumeAfterBind?: () => Promise<boolean>
  /**
   * A new chat's first load from its first send (CM-14): the send renders its
   * own question, so the empty capture is installed without onCapture and the
   * load shows no loading panel.
   */
  quietLoad?: true
}
type PendingConfirmation = {
  scope: HistoryBookmarkScope
  view: HistoryViewSelectionV1
  intent: LegacyHistoryProjectionConfirmV1
}
type SelectionState = {
  settingsQualified: boolean
  forkCandidate: ForkOperation | null
  forkSettings: ChatSettingsRecord | null
  owner: HistoryOwnerV1 | null
  bookmarkScope: HistoryBookmarkScope | null
  view: HistoryViewSelectionV1 | null
  capture: HistoryCaptureResultV1 | null
  status:
    | "idle"
    | "loading"
    | "ready"
    | "pending"
    | "pending_unknown"
    | "error"
    | "legacy_review_required"
    | "stale_selection"
    | "invalid_history"
    | "unsupported_history_capability"
  error: string | null
  pending: PendingConfirmation | null
  /** Marks the loading state of a quiet load (HistoryLoadTarget.quietLoad). */
  quietLoad?: true
}
const initialState = (): SelectionState => ({
  settingsQualified: false,
  forkCandidate: null,
  forkSettings: null,
  owner: null,
  bookmarkScope: null,
  view: null,
  capture: null,
  status: "idle",
  error: null,
  pending: null
})
const ownerLeaseValid = (owner: HistoryOwnerV1 | null) =>
  !owner || owner.kind === "unavailable" || owner.validate_lease?.() !== false
const revokedState = (current: SelectionState): SelectionState => ({
  ...current,
  settingsQualified: false,
  forkCandidate: null,
  forkSettings: null,
  view: null,
  capture: null,
  pending: null,
  status: "unsupported_history_capability",
  error: "request_config_scope_changed"
})
const pendingReference = (pending: PendingConfirmation | null) =>
  pending
    ? {
        client_session_id: pending.scope.client_session_id,
        view_session_id: pending.view.view_session_id,
        projection_id: pending.intent.projection_id
      }
    : undefined
const sameView = (
  a: HistoryViewSelectionV1 | null,
  b: HistoryViewSelectionV1
) =>
  Boolean(
    a &&
    a.owner_key === b.owner_key &&
    a.conversation_id === b.conversation_id &&
    a.view_session_id === b.view_session_id &&
    a.selection_revision === b.selection_revision
  )
const errorCode = (error: unknown) =>
  String(
    (error as { code?: string })?.code ||
      (error instanceof Error ? error.message : "history_selection_failed")
  )

export type HistoryLoadReceipt = {
  owner: HistoryOwnerV1
  view: HistoryViewSelectionV1
}

const historyRecoveryAvailable = () => {
  const state = useStoreMessageOption.getState()
  return (
    !state.isLoading &&
    !state.streaming &&
    !state.isProcessing &&
    (typeof document === "undefined" ||
      !document.querySelector("form[data-chat-message-editor]"))
  )
}

/** One controller per mounted view. Reopen references initialize a fresh writer. */
export function useHistorySelection(
  options: {
    active?: boolean
    storageKey?: string
    onCapture?: (
      capture: import("@/types/history-selection").HistorySelectionCaptureV1
    ) => void
  } = {}
) {
  const active = options.active !== false
  const wasActiveRef = useRef(active)
  const activationEpochRef = useRef(active ? 1 : 0)
  const onCapture = useRef(options.onCapture)
  onCapture.current = options.onCapture
  const [state, setState] = useState<SelectionState>(initialState)
  const [forkOperations, setForkOperations] = useState<ForkOperation[]>([])
  const [forkOperationsError, setForkOperationsError] = useState<string | null>(
    null
  )
  const live = useRef(state)
  const identity = useRef<{ client: string; view: string; revision: number }>()
  if (!identity.current)
    identity.current = {
      client: crypto.randomUUID(),
      view: crypto.randomUUID(),
      revision: -1
    }
  const logicalViews = useRef(
    new Map<
      string,
      {
        identity: { client: string; view: string; revision: number }
        state: SelectionState
      }
    >()
  )
  const activeLogicalView = useRef("default")
  if (active !== wasActiveRef.current) {
    if (active) {
      activationEpochRef.current += 1
      identity.current = {
        client: crypto.randomUUID(),
        view: crypto.randomUUID(),
        revision: -1
      }
      logicalViews.current.clear()
      activeLogicalView.current = "default"
    }
    wasActiveRef.current = active
  }
  const activationEpoch = activationEpochRef.current
  const releaseOwnerLease = useRef<(() => void) | null>(null)
  const bindCandidate = useRef<{ target: HistoryLoadTarget; reference?: HistorySelectionReference | null; epoch: number } | null>(null)
  const epoch = useRef(0)
  const sendChoice = useRef<{
    kind: "conflict" | "branch"
    reason?: "send" | "freshness"
    owner: HistoryOwnerV1
    view: HistoryViewSelectionV1
    epoch: number
    isCurrent: () => boolean
  } | null>(null)
  const request = useRef<AbortController | null>(null)
  const freshnessRequest = useRef<AbortController | null>(null)
  const mounted = useRef(true)
  const saves = useRef(Promise.resolve())
  const storageKey = useRef(options.storageKey)
  const publish = useCallback((next: SelectionState) => {
    live.current = next
    if (mounted.current) setState(next)
  }, [])
  const invalidate = useCallback(() => {
    epoch.current += 1
    sendChoice.current = null
    freshnessRequest.current?.abort()
    freshnessRequest.current = null
    bindCandidate.current = null
    if (mounted.current) {
      // Keep already-empty lists: a fresh [] would re-render every consumer on
      // each load start, and callers that start a load from an effect would
      // then loop without end (e.g. a failed settings-return local load).
      setForkOperations((current) => (current.length ? [] : current))
      setForkOperationsError(null)
      setRecoveries((current) => (current.length ? [] : current))
      setRecoveryError(null)
    }
    request.current?.abort()
    request.current = new AbortController()
    return { epoch: epoch.current, signal: request.current.signal }
  }, [])
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      invalidate()
      releaseOwnerLease.current?.()
    }
  }, [invalidate])
  useEffect(() => {
    if (active) return
    invalidate()
    releaseOwnerLease.current?.()
    releaseOwnerLease.current = null
    publish(initialState())
  }, [active, invalidate, publish])
  const reset = useCallback(() => {
    invalidate()
    releaseOwnerLease.current?.()
    releaseOwnerLease.current = null
    publish(initialState())
    if (storageKey.current) sessionStorage.removeItem(storageKey.current)
  }, [invalidate, publish])
  const retireCancelledLoad = useCallback((token: number, owner: HistoryOwnerV1, view?: HistoryViewSelectionV1, resetOnCancel = false) => {
    if (token !== epoch.current || live.current.owner !== owner || (view && live.current.view !== view)) return
    invalidate()
    releaseOwnerLease.current?.()
    releaseOwnerLease.current = null
    if (storageKey.current) {
      const stored = sessionStorage.getItem(storageKey.current)
      const reference = stored
        ? parseHistorySelectionHandoff("historySelection=" + encodeURIComponent(stored))
        : null
      // Another mounted view may already own the shared reload handoff.
      if (reference?.client_session_id === identity.current!.client)
        sessionStorage.removeItem(storageKey.current)
    }
    // Retiring provisional ownership is not consent to replay the old load.
    publish(resetOnCancel ? initialState() : { ...initialState(), status: "stale_selection" })
  }, [invalidate, publish])
  const persist = useCallback(
    async (scope: HistoryBookmarkScope, view: HistoryViewSelectionV1, isCurrent: () => boolean) => {
      const operation = saves.current
        .catch(() => {})
        .then(async () => {
          if (isCurrent()) await saveHistoryBookmark(scope, view)
        })
      saves.current = operation
      await operation
    },
    []
  )
  const install = useCallback(
    async (
      result: HistoryCaptureResultV1,
      owner: HistoryOwnerV1,
      scope: HistoryBookmarkScope,
      token: number,
      pending: PendingConfirmation | null = null,
      isCurrentLoad: () => boolean = () => true,
      retainedView?: HistoryViewSelectionV1,
      quietLoad = false
    ) => {
      const current = () =>
        mounted.current &&
        token === epoch.current &&
        ownerLeaseValid(owner) &&
        isCurrentLoad()
      if (!current()) return false
      const forkCandidate =
        owner.kind === "native"
          ? await findForkCandidate({
              owner_key: result.view.owner_key,
              child_id: owner.conversation_id,
              kind: "native",
              scope: owner.scope ?? { type: "global" }
            })
          : null
      if (!current()) return false
      const forkSettings =
        forkCandidate && owner.kind === "native"
          ? await readNativeForkSettings(owner, request.current?.signal)
          : null
      if (!current()) return false
      await persist(scope, retainedView ?? result.view, current)
      if (!current()) return false
      publish({
        settingsQualified: true,
        forkCandidate,
        forkSettings,
        owner,
        bookmarkScope: scope,
        view: retainedView ?? result.view,
        capture: result,
        pending,
        status: retainedView
          ? "stale_selection"
          : pending
          ? "pending_unknown"
          : result.status === "captured"
            ? "ready"
            : result.status,
        error: retainedView ? "stale_projection" : result.status === "captured" ? null : result.code
      })
      if (storageKey.current && sameView(live.current.view, result.view)) {
        sessionStorage.setItem(storageKey.current, JSON.stringify({
          ...scope,
          owner_key: result.view.owner_key,
          conversation_id: result.view.conversation_id,
          owner_kind: owner.kind,
          pending_confirmation_reference: pendingReference(pending)
        }))
      }
      // A quiet load's turn renders its own display (CM-14).
      if (!retainedView && !quietLoad && result.status === "captured") onCapture.current?.(result)
      return current()
    },
    [persist, publish]
  )

  const open = useCallback(
    async (
      owner: HistoryOwnerV1,
      reference?: HistorySelectionReference | null,
      onOpened?: (receipt: HistoryLoadReceipt) => void,
      isCurrentLoad: () => boolean = () => true,
      qualification?: { profileId: string | null; installLease: () => void },
      qualifyCapture?: (capture: HistoryCaptureResultV1, owner: HistoryOwnerV1) => void,
      { quietLoad, resetOnCancel }: Pick<HistoryLoadTarget, "quietLoad" | "resetOnCancel"> = {}
    ) => {
      let qualifiedProfile: string | undefined
      if (qualification) {
        const preparedEpoch = epoch.current
        try {
          qualifiedProfile = await ensureLocalProfileId(qualification.profileId)
        } catch {
          return false
        }
        if (preparedEpoch !== epoch.current || !isCurrentLoad() || !ownerLeaseValid(owner)) return false
        qualification.installLease()
      }
      const operation = invalidate()
      if (owner.kind === "unavailable" || (owner.kind === "local" && !owner.validate_lease)) {
        releaseOwnerLease.current?.()
        releaseOwnerLease.current = null
      }
      publish({ ...initialState(), owner, status: "loading", ...(quietLoad ? { quietLoad: true as const } : {}) })
      try {
        if (!isCurrentLoad()) return false
        // Unsupported temporary owners must not create even a profile/bookmark.
        if (owner.kind === "unavailable") throw new Error(owner.code)
        const profile = qualifiedProfile ?? (await ensureLocalProfileId())
        if (operation.epoch !== epoch.current || !isCurrentLoad() || !ownerLeaseValid(owner)) return false
        const scope = {
          profile_id: profile,
          client_session_id: identity.current!.client
        }
        let source = reference
        if (source === undefined && storageKey.current) {
          const stored = sessionStorage.getItem(storageKey.current)
          source = stored
            ? parseHistorySelectionHandoff(
                "historySelection=" + encodeURIComponent(stored)
              )
            : null
        }
        if (
          reference === undefined &&
          source?.conversation_id !== owner.conversation_id
        )
          source = null
        if (
          source &&
          (source.profile_id !== profile ||
            source.conversation_id !== owner.conversation_id ||
            (owner.owner_key && source.owner_key !== owner.owner_key))
        ) {
          throw new Error("owner_conversation_mismatch")
        }
        const ownBookmark = owner.owner_key
          ? await loadHistoryBookmark(scope, {
              owner_key: owner.owner_key,
              conversation_id: owner.conversation_id
            })
          : null
        const bookmark =
          ownBookmark ||
          (source
            ? await loadHistoryBookmark(source, {
                owner_key: source.owner_key,
                conversation_id: source.conversation_id
              })
            : null)
        if (source && !bookmark) throw new Error("stale_bookmark")
        let pendingBookmark = bookmark
        const pointer = source?.pending_confirmation_reference
        if (pointer) {
          pendingBookmark = await loadHistoryBookmark(
            {
              profile_id: profile,
              client_session_id: pointer.client_session_id
            },
            {
              owner_key: source!.owner_key,
              conversation_id: source!.conversation_id
            }
          )
          if (!pendingBookmark)
            throw new Error("pending_confirmation_reference_missing")
          if (
            pendingBookmark?.pending_confirmation &&
            (pendingBookmark.pending_confirmation.projection_id !==
              pointer.projection_id ||
              pendingBookmark.pending_view_session_id !==
                pointer.view_session_id)
          )
            throw new Error("pending_confirmation_reference_mismatch")
        }
        const revision = ++identity.current!.revision
        let view: HistoryCaptureRequestV1["view"] = bookmark
          ? {
              ...bookmark.view,
              view_session_id: identity.current!.view,
              selection_revision: revision
            }
          : {
              view_session_id: identity.current!.view,
              owner_key: owner.owner_key,
              conversation_id: owner.conversation_id,
              interpretation: { kind: "parent_graph_v1" },
              cursor: { kind: "empty" },
              selection_revision: revision
            }
        let retainedStaleView = false
        let result: HistoryCaptureResultV1
        try {
          result = await captureHistorySnapshot(owner, view, "send", operation.signal)
        } catch (error) {
          const failure = error as {
            status?: number
            detail?: { code?: string }
            details?: { detail?: { code?: string } }
          }
          if (owner.kind !== "native" || !bookmark ||
              view.interpretation.kind !== "legacy_linear_v1" ||
              pendingBookmark?.pending_confirmation ||
              failure.status !== 409 ||
              (failure.details?.detail?.code !== "stale_projection" &&
                failure.detail?.code !== "stale_projection" &&
                errorCode(error) !== "stale_projection"))
            throw error
          result = await captureHistorySnapshot(owner, {
            ...view,
            interpretation: { kind: "parent_graph_v1" },
            cursor: { kind: "empty" }
          }, "send", operation.signal, "tldw_history_existing_input_v1")
          retainedStaleView = true
        }
        if (operation.epoch !== epoch.current || !isCurrentLoad() || !ownerLeaseValid(owner)) return false
        // A fresh graph uses its last owner-ordered tip. An explicit empty bookmark never does.
        if (
          !bookmark &&
          result.status === "captured" &&
          result.snapshot.nodes.length
        ) {
          const tip = latestHistoryTipId(result.snapshot.nodes)
          if (tip) {
            view = {
              ...result.view,
              cursor: { kind: "after_message", message_id: tip }
            }
            result = await captureHistorySnapshot(
              owner,
              view,
              "send",
              operation.signal
            )
          }
        }
        // A deliberate startup may require an actual owned row before any bookmark or display publication.
        qualifyCapture?.(result, owner)
        const pending = pendingBookmark?.pending_confirmation
          ? {
              scope: {
                profile_id: pendingBookmark.profile_id,
                client_session_id: pendingBookmark.client_session_id
              },
              view: {
                ...pendingBookmark.view,
                view_session_id:
                  pendingBookmark.pending_view_session_id ||
                  pendingBookmark.view.view_session_id,
                selection_revision:
                  pendingBookmark.pending_confirmation.selection_revision
              },
              intent: pendingBookmark.pending_confirmation
            }
          : null
        const installed = await install(
          result,
          owner,
          scope,
          operation.epoch,
          pending,
          isCurrentLoad,
          retainedStaleView && bookmark
            ? { ...view, owner_key: bookmark.view.owner_key }
            : undefined,
          quietLoad
        )
        if (
          installed &&
          operation.epoch === epoch.current &&
          live.current.view === result.view &&
          live.current.status === "ready"
        ) {
          onOpened?.({ owner, view: result.view })
        }
        return installed
      } catch (error) {
        if (operation.epoch !== epoch.current || !isCurrentLoad() || !ownerLeaseValid(owner)) return false
        publish({
          ...live.current,
          quietLoad: undefined,
          status:
            errorCode(error) === "stale_bookmark"
              ? "stale_selection"
              : "unsupported_history_capability",
          error: errorCode(error)
        })
        return true
      } finally {
        // Only this opening epoch may retire its provisional candidate.
        // A newer load of the same ID owns a different epoch and owner.
        if (!isCurrentLoad()) retireCancelledLoad(operation.epoch, owner, undefined, resetOnCancel)
      }
    },
    [install, invalidate, publish, retireCancelledLoad]
  )

  const choose = useCallback(
    async (cursor: HistoryCursorV1, isCurrentLoad: () => boolean = () => true) => {
      const current = live.current
      if (!current.owner || !current.view || !current.bookmarkScope || !ownerLeaseValid(current.owner) || !isCurrentLoad())
        return false
      const operation = invalidate()
      const view = {
        ...current.view,
        cursor,
        selection_revision: ++identity.current!.revision
      }
      publish({
        ...current,
        settingsQualified: false,
        view,
        status: "loading",
        error: null
      })
      try {
        const result = await captureHistorySnapshot(
          current.owner,
          view,
          "send",
          operation.signal
        )
        return await install(
          result,
          current.owner,
          current.bookmarkScope,
          operation.epoch,
          current.pending,
          isCurrentLoad
        )
      } catch (error) {
        if (operation.epoch === epoch.current && isCurrentLoad())
          publish({ ...live.current, status: "error", error: errorCode(error) })
        return false
      }
    },
    [install, invalidate, publish]
  )
  const refresh = useCallback(async (onSettled?: (isCurrent: () => boolean) => void) => {
    const current = live.current
    if (!current.owner || !current.view || !current.bookmarkScope || !ownerLeaseValid(current.owner)) return false
    const operation = invalidate()
    publish({
      ...current,
      settingsQualified: false,
      status: "loading",
      error: null
    })
    try {
      const result = await captureHistorySnapshot(
        current.owner,
        current.view,
        "send",
        operation.signal
      )
      return await install(
        result,
        current.owner,
        current.bookmarkScope,
        operation.epoch,
        current.pending
      )
    } catch (error) {
      if (operation.epoch === epoch.current)
        publish({ ...live.current, status: "error", error: errorCode(error) })
      return false
    } finally {
      onSettled?.(() => mounted.current && operation.epoch === epoch.current &&
        ownerLeaseValid(current.owner!) && live.current.owner === current.owner &&
        live.current.bookmarkScope === current.bookmarkScope && sameView(live.current.view, current.view))
    }
  }, [install, invalidate, publish])
  const refreshEditedMessage = useCallback(
    async (
      origin: import("@/types/history-selection").HistorySelectionCaptureV1,
      receipt: NativeMessageEditReceipt,
      isCurrent: () => boolean
    ) => {
      const current = live.current
      if (
        current.status !== "ready" ||
        current.owner?.kind !== "native" ||
        current.capture !== origin ||
        current.view !== origin.view ||
        !current.bookmarkScope ||
        !ownerLeaseValid(current.owner) ||
        !isCurrent()
      )
        return false
      const operation = invalidate()
      // Keep the editing row mounted and replace its retired render fence.
      publish({ ...current })
      try {
        const result = await captureHistorySnapshot(
          current.owner,
          origin.view,
          "send",
          operation.signal
        )
        if (result.status !== "captured") throw new Error(result.code)
        qualifyNativeMessageEditCapture(origin, result, receipt)
        const canInstall = () =>
          isCurrent() &&
          live.current.owner === current.owner &&
          sameView(live.current.view, origin.view) &&
          (live.current.capture === origin || live.current.capture === result)
        await verifyNativeMessageEditReceipt(current.owner, origin, receipt, {
          signal: operation.signal,
          validate_lease: canInstall
        })
        return await install(
          result,
          current.owner,
          current.bookmarkScope,
          operation.epoch,
          current.pending,
          canInstall
        )
      } catch (error) {
        if (
          operation.epoch === epoch.current &&
          live.current.capture === origin &&
          isCurrent()
        )
          publish({ ...live.current, error: errorCode(error) })
        return false
      }
    },
    [install, invalidate, publish]
  )
  const refreshDeletedMessage = useCallback(
    async (
      origin: import("@/types/history-selection").HistorySelectionCaptureV1,
      receipt: NativeMessageDeleteReceipt,
      isCurrent: () => boolean
    ) => {
      const current = live.current
      if (
        current.status !== "ready" ||
        current.owner?.kind !== "native" ||
        current.capture !== origin ||
        current.view !== origin.view ||
        !current.bookmarkScope ||
        !ownerLeaseValid(current.owner) ||
        !isCurrent()
      )
        return null
      const nextView = nativeMessageDeleteView(origin, receipt)
      identity.current!.revision = Math.max(
        identity.current!.revision,
        nextView.selection_revision
      )
      const operation = invalidate()
      let result: HistoryCaptureResultV1 | undefined
      const ownsTransition = () =>
        mounted.current &&
        operation.epoch === epoch.current &&
        ownerLeaseValid(current.owner!) &&
        isCurrent() &&
        live.current.owner === current.owner &&
        ((live.current.capture === origin && live.current.view === origin.view) ||
          (result !== undefined &&
            live.current.capture === result &&
            live.current.view === result.view) ||
          (live.current.capture === origin &&
            live.current.view === nextView &&
            live.current.status === "stale_selection"))
      publish({ ...current })
      try {
        result = await captureHistorySnapshot(
          current.owner,
          nextView,
          "send",
          operation.signal
        )
        if (result.status !== "captured") throw new Error(result.code)
        qualifyNativeMessageDeleteCapture(origin, result, receipt)
        const installed = await install(
          result,
          current.owner,
          current.bookmarkScope,
          operation.epoch,
          current.pending,
          ownsTransition
        )
        return { installed, isCurrent: ownsTransition }
      } catch (error) {
        if (
          !ownsTransition() ||
          live.current.capture !== origin ||
          live.current.view !== origin.view
        )
          return null
        publish({
          ...live.current,
          settingsQualified: false,
          view: nextView,
          status: "stale_selection",
          error: errorCode(error)
        })
        return { installed: false, isCurrent: ownsTransition }
      }
    },
    [install, invalidate, publish]
  )

  const confirm = useCallback(
    async (orderedPathIds: readonly string[], cursor: HistoryCursorV1) => {
      const current = live.current
      if (
        current.status === "pending" ||
        !current.owner ||
        !current.view ||
        !current.bookmarkScope ||
        !current.capture ||
        !ownerLeaseValid(current.owner)
      )
        return false
      const { snapshot } = current.capture
      const pending: PendingConfirmation = current.pending || {
        scope: current.bookmarkScope,
        view: current.view,
        intent: {
          version: 1,
          projection_id: crypto.randomUUID(),
          owner_key: snapshot.owner_key,
          conversation_id: snapshot.conversation_id,
          source_digest: snapshot.source_digest,
          fences: snapshot.fences,
          source_members: snapshot.nodes.map(({ id, revision }) => ({
            id,
            revision
          })),
          ordered_path_ids: [...orderedPathIds],
          cursor,
          selection_revision: current.view.selection_revision
        }
      }
      publish({ ...current, status: "pending", pending, error: null })
      try {
        // Confirmation is immutable once dispatched. A cursor change cannot cancel owner outcome.
        const projection = await confirmLegacyHistoryProjection(
          current.owner,
          pending.scope,
          pending.intent,
          pending.view
        )
        if (!sameView(live.current.view, current.view)) {
          if (
            live.current.pending?.intent.projection_id ===
            pending.intent.projection_id
          ) {
            publish({
              ...live.current,
              pending: null,
              status:
                live.current.capture?.status === "captured"
                  ? "ready"
                  : live.current.capture?.status || "idle"
            })
          }
          return false
        }
        if (current.pending && !sameView(current.view, pending.view)) {
          publish({
            ...live.current,
            pending: null,
            status: "stale_selection",
            error: "confirmation_completed_in_original_view"
          })
          return true
        }
        publish({
          ...live.current,
          pending: null,
          view: {
            ...current.view,
            selection_revision: ++identity.current!.revision,
            interpretation: {
              kind: "legacy_linear_v1",
              projection_id: projection.projection_id
            },
            cursor: projection.cursor
          }
        })
        return await refresh()
      } catch (error) {
        let stored
        try {
          stored = await loadHistoryBookmark(pending.scope, pending.view)
        } catch {
          if (sameView(live.current.view, current.view))
            publish({
              ...live.current,
              pending,
              status: "pending_unknown",
              error: errorCode(error)
            })
          return false
        }
        if (!sameView(live.current.view, current.view)) return false
        publish({
          ...live.current,
          pending: stored?.pending_confirmation ? pending : null,
          status: stored?.pending_confirmation
            ? "pending_unknown"
            : "stale_selection",
          error: errorCode(error)
        })
        return false
      }
    },
    [publish, refresh]
  )
  const followResult = useCallback(
    async (
      origin: HistoryViewSelectionV1,
      messageId: string,
      isCurrent?: () => boolean
    ) => {
      if (!sameView(live.current.view, origin) || isCurrent?.() === false)
        return false
      if (!isCurrent)
        return choose({ kind: "after_message", message_id: messageId })
      const current = live.current
      if (
        !current.owner ||
        !current.bookmarkScope ||
        !ownerLeaseValid(current.owner)
      )
        return false
      const operation = invalidate()
      const view = {
        ...structuredClone(origin),
        cursor: { kind: "after_message" as const, message_id: messageId },
        selection_revision: ++identity.current!.revision
      }
      // Keep the original editor mounted until the current result is ready to install.
      publish({ ...current })
      try {
        const result = await captureHistorySnapshot(
          current.owner,
          view,
          "send",
          operation.signal
        )
        if (result.status !== "captured") throw new Error(result.code)
        const canInstall = () =>
          live.current.view === result.view ||
          (sameView(live.current.view, origin) && isCurrent())
        return await install(
          result,
          current.owner,
          current.bookmarkScope,
          operation.epoch,
          current.pending,
          canInstall
        )
      } catch (error) {
        if (
          operation.epoch === epoch.current &&
          sameView(live.current.view, origin) &&
          isCurrent()
        )
          publish({ ...live.current, error: errorCode(error) })
        return false
      }
    },
    [choose, install, invalidate, publish]
  )
  const activate = useCallback(
    (key: string) => {
      if (activeLogicalView.current === key) return
      logicalViews.current.set(activeLogicalView.current, {
        identity: identity.current!,
        state: live.current
      })
      invalidate()
      releaseOwnerLease.current?.()
      releaseOwnerLease.current = null
      activeLogicalView.current = key
      const previous = logicalViews.current.get(key)
      identity.current = previous?.identity || {
        client: crypto.randomUUID(),
        view: crypto.randomUUID(),
        revision: -1
      }
      publish(previous
        ? ownerLeaseValid(previous.state.owner) ? previous.state : revokedState(previous.state)
        : initialState())
    },
    [invalidate, publish]
  )
  const canAutomaticallyLoad = useCallback(() => {
    const current = live.current
    return (
      current.error !== "request_config_scope_changed" &&
      current.status !== "stale_selection" &&
      ownerLeaseValid(current.owner)
    )
  }, [])
  const loadConversation = useCallback(
    async (
      target: HistoryLoadTarget,
      reference?: HistorySelectionReference | null,
      onLoaded?: (receipt: HistoryLoadReceipt) => void
    ) => {
      const isCurrent = (openingOwner?: HistoryOwnerV1) => target.isCurrent?.(openingOwner) !== false
      const openingIsCurrent = (owner: HistoryOwnerV1) => () => isCurrent(owner)
      if (!isCurrent()) return false
      let openedReceipt: HistoryLoadReceipt | undefined
      let openedEpoch: number | undefined
      const opened = (receipt: HistoryLoadReceipt) => {
        openedReceipt = receipt
        openedEpoch = epoch.current
      }
      const completed = (result: boolean) => {
        if (
          result &&
          isCurrent() &&
          openedReceipt &&
          openedEpoch === epoch.current &&
          live.current.owner === openedReceipt.owner &&
          live.current.view === openedReceipt.view &&
          live.current.status === "ready"
        ) {
          onLoaded?.(openedReceipt)
        }
        return result
      }
      const operation = invalidate()
      let releaseCandidateLease: (() => void) | null = null
      let releaseLoadLease: (() => void) | null = null
      const offerBinding = async (code: string) => {
        const owner = { kind: "unavailable" as const, code }
        const opening = open(owner)
        const openedEpoch = epoch.current
        const result = await opening
        if (mounted.current && openedEpoch === epoch.current && live.current.owner === owner && isCurrent()) {
          bindCandidate.current = { target: { ...target, scope: target.scope ? structuredClone(target.scope) : undefined }, reference: reference == null ? reference : structuredClone(reference), epoch: openedEpoch }
          releaseOwnerLease.current = watchChatAccountChanges(invalidated => {
            if (invalidated && openedEpoch === epoch.current) {
              invalidate()
              publish(revokedState(live.current))
            }
          })
          publish({ ...live.current })
        }
        return result
      }
      if (target.temporary || target.historyId === "temp")
        return open({
          kind: "unavailable",
          code: "temporary_history_unavailable"
        })
      if (!target.historyId && !target.serverChatId) {
        releaseOwnerLease.current?.()
        releaseOwnerLease.current = null
        publish(initialState())
        return false
      }
      try {
        const chatDatabase = await import("@/db/dexie/chat")
        const details = target.historyId
          ? await new chatDatabase.PageAssistDatabase().getHistoryInfo(target.historyId)
          : null
        if (operation.epoch !== epoch.current || !isCurrent()) return false
        // Recheck the actual row before any native/local owner can be published.
        // Rejecting a promoted/foreign row preserves the settled source's lease.
        if (target.onDeviceScope && (!details || !target.onDeviceScope.isCurrent() || !chatDatabase.isOnDeviceHistory(details, target.onDeviceScope))) return false
        if (!target.onDeviceScope) {
          releaseOwnerLease.current?.()
          releaseOwnerLease.current = null
        }
        if (target.historyId && target.serverChatId && details?.server_chat_id !== target.serverChatId)
          throw new Error("owner_conversation_mismatch")
        const chatId = target.serverChatId || details?.server_chat_id
        if (!chatId && !details?.server_scope_key) {
          if (!details || details.message_source === "server") throw new Error("owner_conversation_mismatch")
          // Only an existing profile-owned copy is account-independent. Do not
          // turn an unowned cache into proof of ownership by installing a key.
          if (!details?.local_owner_key && !target.bindUnbound)
            return offerBinding("unbound_local_history")
          const { getLocalHistoryOwner, bindUnboundLocalHistory } =
            await import("@/db/dexie/history-selection")
          let owner: HistoryOwnerV1
          if (!details?.local_owner_key) {
            let valid = true
            const stop = watchChatAccountChanges(invalidated => {
              if (invalidated) { valid = false; if (operation.epoch === epoch.current) invalidate() }
            })
            try {
              owner = await bindUnboundLocalHistory(target.historyId!, { signal: operation.signal, validate_lease: () => valid && operation.epoch === epoch.current && isCurrent() })
            } finally { stop() }
          } else {
            owner = await getLocalHistoryOwner(target.historyId!, target.onDeviceScope)
          }
          if (operation.epoch !== epoch.current || !isCurrent()) return false
          if (target.onDeviceScope && owner.profile_id !== target.onDeviceScope.profileId) return false
          // Profile qualification can await before open advances its operation epoch.
          const captureEpoch = epoch.current + 1
          const opening = open(owner, reference, opened, openingIsCurrent(owner),
            target.onDeviceScope ? { profileId: target.onDeviceScope.profileId, installLease: () => {
              releaseOwnerLease.current?.(); releaseOwnerLease.current = null
            } } : undefined, target.qualifyCapture, target)
          const result = await opening
          if (!result || captureEpoch !== epoch.current || live.current.owner !== owner || !isCurrent()) return false
          // Unsupported external assets are readable; resume the loader's metadata too.
          if (target.bindUnbound && target.resumeAfterBind) return target.resumeAfterBind()
          return completed(result)
        }
        if (
          details?.server_chat_id &&
          !details.server_scope_key &&
          !target.bindUnbound
        )
          return offerBinding("unbound_server_mirror")
        const {
          resolveServicePromptScope,
          subscribeToServicePromptConfigChanges
        } = await import("@/services/service-prompts")
        if (operation.epoch !== epoch.current || !isCurrent()) return false
        let valid = true
        let capturedOwner: HistoryOwnerV1 | null = null
        const revoke = () => {
          valid = false
          if (
            (operation.epoch !== epoch.current || !isCurrent()) &&
            live.current.owner !== capturedOwner
          )
            return
          invalidate()
          publish(revokedState(live.current))
        }
        const unsubscribe = subscribeToServicePromptConfigChanges(revoke)
        const stopAccountWatch = watchChatAccountChanges((invalidated) => {
          if (invalidated) revoke()
        })
        const releaseLease = () => {
          valid = false
          unsubscribe()
          stopAccountWatch()
        }
        releaseLoadLease = releaseLease
        // A qualified discovery click does not retire A while B is still being
        // verified. Failed preflight cleans B's subscriptions and leaves A usable.
        if (target.onDeviceScope) releaseCandidateLease = releaseLease
        else releaseOwnerLease.current = releaseLease
        const requestScope = target.documentRequestScope ?? await resolveServicePromptScope({
          signal: operation.signal
        })
        if (!valid || operation.epoch !== epoch.current || !isCurrent()) return false
        const { serverChatMirrorOwnerKey, linkServerChatMirror } =
          await import("@/db/dexie/server-chat-mirror")
        if (!valid || operation.epoch !== epoch.current || !isCurrent()) return false
        const mirrorKey = serverChatMirrorOwnerKey({ requestScope })
        if (
          details?.server_scope_key &&
          (details.server_scope_key !== mirrorKey ||
            (chatId && details.server_chat_id !== chatId))
        )
          throw new Error("owner_conversation_mismatch")
        if (!chatId) {
          const { getLocalHistoryOwner } =
            await import("@/db/dexie/history-selection")
          if (!valid || operation.epoch !== epoch.current || !isCurrent()) return false
          const owner = {
            ...(await getLocalHistoryOwner(target.historyId!, target.onDeviceScope)),
            validate_lease: () => valid && isCurrent()
          }
          if (!valid || operation.epoch !== epoch.current || !isCurrent()) return false
          if (target.onDeviceScope && owner.profile_id !== target.onDeviceScope.profileId) return false
          capturedOwner = owner
          return completed(await open(owner, reference, opened, openingIsCurrent(owner),
            target.onDeviceScope ? {
              profileId: target.onDeviceScope.profileId,
              installLease: () => {
                releaseOwnerLease.current?.()
                releaseOwnerLease.current = releaseCandidateLease
                releaseCandidateLease = null
              }
            } : undefined,
            undefined,
            target
          ))
        }
        const owner: HistoryOwnerV1 = {
          kind: "native",
          conversation_id: String(chatId),
          request_scope: requestScope,
          scope: target.scope,
          ...(target.documentTarget ? { documentTarget: target.documentTarget } : {}),
          validate_lease: () => valid && isCurrent()
        }
        capturedOwner = owner
        const result = await open(owner, reference, opened, openingIsCurrent(owner), undefined, target.qualifyCapture, target)
        // Only an explicit action plus an authorized owner capture can bind an old mirror.
        if (
          target.bindUnbound &&
          result &&
          isCurrent() &&
          live.current.capture &&
          details &&
          valid
        ) {
          const bindingEpoch = epoch.current
          try {
            await linkServerChatMirror({
              chatId: String(chatId),
              title: details.title,
              ownerKey: mirrorKey,
              scope: target.scope,
              currentHistoryId: details.id,
              legacyHistoryId: details.id,
              signal: request.current?.signal,
              validate_lease: () => bindingEpoch === epoch.current && owner.validate_lease()
            })
            if (!owner.validate_lease()) return false
          } catch (error) {
            if (bindingEpoch !== epoch.current || !isCurrent()) return false
            publish({
              ...live.current,
              status: "error",
              error: errorCode(error)
            })
            return true
          }
        }
        return completed(result)
      } catch (error) {
        if (operation.epoch !== epoch.current || !isCurrent() || target.onDeviceScope) return false
        const owner = { kind: "unavailable" as const, code: errorCode(error) }
        return await open(owner, null, undefined, openingIsCurrent(owner), undefined, undefined, target)
      } finally {
        if (!isCurrent()) {
          if (openedReceipt && openedEpoch != null) retireCancelledLoad(openedEpoch, openedReceipt.owner, openedReceipt.view, target.resetOnCancel)
          if (releaseLoadLease && releaseOwnerLease.current === releaseLoadLease) {
            releaseLoadLease()
            releaseOwnerLease.current = null
          }
        }
        releaseCandidateLease?.()
      }
    },
    [invalidate, open, publish, retireCancelledLoad]
  )
  const bindUnavailableConversation = useCallback(async () => {
    const candidate = bindCandidate.current
    if (!mounted.current || !candidate || candidate.epoch !== epoch.current || candidate.target.isCurrent?.() === false || live.current.owner?.kind !== "unavailable") return false
    if (live.current.error === "unbound_local_history" && !candidate.target.resumeAfterBind) return false
    bindCandidate.current = null
    return loadConversation({ ...candidate.target, bindUnbound: true }, candidate.reference)
  }, [loadConversation])

  const fence = useCallback(() => {
    const token = epoch.current
    return () => mounted.current && token === epoch.current
  }, [])
  const getStoredReference = useCallback((): HistorySelectionHandoff | null => {
    if (!storageKey.current) return null
    const stored = sessionStorage.getItem(storageKey.current)
    return stored
      ? parseHistorySelectionHandoff(
          "historySelection=" + encodeURIComponent(stored)
        )
      : null
  }, [])
  const getReference = useCallback((): HistorySelectionReference | null => {
    void activationEpoch
    const current = live.current
    return current.view && current.bookmarkScope
      ? {
          ...current.bookmarkScope,
          owner_key: current.view.owner_key,
          conversation_id: current.view.conversation_id,
          pending_confirmation_reference: pendingReference(current.pending)
        }
      : null
  }, [activationEpoch])
  const prepareExpansionPath = useCallback(async (): Promise<string | null> => {
    const current = live.current
    if (current.status === "pending") return null
    if (
      !current.view ||
      !current.bookmarkScope ||
      !current.owner ||
      current.owner.kind === "unavailable"
    )
      return "/chat"
    const view = structuredClone(current.view)
    const scope = {
      ...current.bookmarkScope,
      client_session_id: crypto.randomUUID()
    }
    const reference: HistorySelectionReference = {
      ...scope,
      owner_key: view.owner_key,
      conversation_id: view.conversation_id,
      pending_confirmation_reference: pendingReference(current.pending)
    }
    try {
      // A fresh address is write-once initialization data; source swipes cannot change it.
      await saveHistoryBookmark(scope, view)
      return historySelectionExpansionPath({ reference, owner: current.owner })
    } catch (error) {
      if (sameView(live.current.view, view))
        publish({ ...live.current, status: "error", error: errorCode(error) })
      return null
    }
  }, [publish])
  const settingsMode = useCallback(
    (
      chatId: string | null,
      scope?: ChatScope
    ): "ordinary" | "pending" | "fork" => {
      const current = live.current
      const owner = current.owner
      if (!chatId) return owner?.kind === "native" || (owner?.kind === "unavailable" && ["server_chat_scope_mismatch", "server_chat_not_found"].includes(owner.code)) ? "pending" : "ordinary"
      if (
        !current.settingsQualified ||
        owner?.kind !== "native" ||
        owner.conversation_id !== chatId ||
        current.view?.conversation_id !== chatId ||
        !owner.validate_lease()
      )
        return "pending"
      const actual = owner.scope ?? { type: "global" }
      const expected = scope ?? actual
      if (
        actual.type !== expected.type ||
        (actual.type === "workspace" &&
          expected.type === "workspace" &&
          actual.workspaceId !== expected.workspaceId)
      )
        return "pending"
      return current.forkCandidate ? "fork" : "ordinary"
    },
    []
  )
  const updateForkSettings = useCallback(
    async (patch: Partial<ChatSettingsRecord>) => {
      const current = live.current
      if (
        !current.forkCandidate ||
        current.owner?.kind !== "native" ||
        settingsMode(current.owner.conversation_id, current.owner.scope) !==
          "fork"
      )
        throw new Error("fork_settings_owner_unavailable")
      const owner = current.owner
      const token = epoch.current
      const next = await updateNativeForkSettings(
        owner,
        patch,
        request.current?.signal
      )
      if (token !== epoch.current || live.current.owner !== owner)
        throw new Error("request_config_scope_changed")
      publish({ ...live.current, forkSettings: next })
      return next
    },
    [publish, settingsMode]
  )
  const refreshForkOperations = useCallback(async () => {
    const current = live.current
    if (
      !current.view ||
      !current.owner ||
      current.owner.kind === "unavailable" ||
      (current.owner.kind === "native" &&
        (!current.settingsQualified || !current.owner.validate_lease()))
    ) {
      setForkOperations([])
      setForkOperationsError(null)
      return
    }
    const view = current.view
    const owner = current.owner
    const token = epoch.current
    const stillCurrent = () =>
      mounted.current &&
      token === epoch.current &&
      sameView(live.current.view, view) &&
      live.current.owner === owner &&
      (owner.kind !== "native" || owner.validate_lease())
    try {
      const entries = await loadForkOperations({
        owner_key: view.owner_key,
        conversation_id: view.conversation_id,
        kind: owner.kind,
        scope:
          owner.kind === "native"
            ? owner.scope ?? { type: "global" }
            : { type: "global" }
      })
      if (stillCurrent()) {
        setForkOperations(entries)
        setForkOperationsError(null)
      }
    } catch (error) {
      if (stillCurrent()) setForkOperationsError(errorCode(error))
    }
  }, [])
  // A same-view refresh can finish within one React batch; qualification alone may not change.
  const forkOperationsEpoch = epoch.current
  useEffect(() => {
    setForkOperations([])
    setForkOperationsError(null)
    void refreshForkOperations()
  }, [
    forkOperationsEpoch,
    state.owner,
    state.settingsQualified,
    state.view?.view_session_id,
    state.view?.selection_revision,
    refreshForkOperations
  ])
  const inspectForkOperation = useCallback(
    async (entry: ForkOperation) => {
      const current = live.current
      const owner = current.owner
      if (
        !entry.candidate_child_id ||
        !current.view ||
        !owner ||
        owner.kind === "unavailable" ||
        current.view.owner_key !== entry.owner_key ||
        current.view.conversation_id !== entry.conversation_id
      )
        return false
      if (owner.kind === "native") {
        const scope = owner.scope ?? { type: "global" }
        if (
          !owner.validate_lease() ||
          scope.type !== entry.context.scope.type ||
          (scope.type === "workspace" &&
            entry.context.scope.type === "workspace" &&
            scope.workspaceId !== entry.context.scope.workspaceId)
        )
          return false
      }
      const { useStoreMessageOption } = await import("@/store/option")
      const { captureChatDraftLoad } = await import("./chat-draft-transition")
      if (live.current.owner !== owner || live.current.view !== current.view)
        return false
      const acceptDraft = captureChatDraftLoad("switch")
      return loadConversation(
        owner.kind === "native"
          ? {
              serverChatId: entry.candidate_child_id,
              scope: entry.context.scope
            }
          : { historyId: entry.candidate_child_id },
        undefined,
        (receipt) => {
          if (
            live.current.owner !== receipt.owner ||
            live.current.view !== receipt.view ||
            receipt.view.owner_key !== entry.owner_key ||
            receipt.view.conversation_id !== entry.candidate_child_id
          )
            return
          if (!acceptDraft(receipt)) return
          const store = useStoreMessageOption.getState()
          store.setHistoryId(
            owner.kind === "native" ? null : entry.candidate_child_id!
          )
          store.setServerChatMetaLoaded(false)
          store.setServerChatId(
            owner.kind === "native" ? entry.candidate_child_id! : null
          )
        }
      )
    },
    [loadConversation]
  )
  const allowNewFork = useCallback(
    async (entry: ForkOperation) => {
      const current = live.current
      const owner = current.owner
      if (
        !current.view ||
        !owner ||
        owner.kind === "unavailable" ||
        owner.kind !== entry.context.kind ||
        current.view.owner_key !== entry.owner_key ||
        current.view.conversation_id !== entry.conversation_id
      )
        return
      if (owner.kind === "native") {
        const scope = owner.scope ?? { type: "global" }
        if (
          !owner.validate_lease() ||
          scope.type !== entry.context.scope.type ||
          (scope.type === "workspace" &&
            entry.context.scope.type === "workspace" &&
            scope.workspaceId !== entry.context.scope.workspaceId)
        )
          return
      }
      await allowNewForkOperation(entry)
      await refreshForkOperations()
    },
    [refreshForkOperations]
  )
  const [recoveryError, setRecoveryError] = useState<string | null>(null)
  const [recoveries, setRecoveries] = useState<
    Array<{ scope: HistoryBookmarkScope; turn: HistoryTurnRecovery }>
  >([])
  const recoveryReadRevision = useRef(0)
  const refreshRecovery = useCallback(async () => {
    const revision = ++recoveryReadRevision.current
    if (!mounted.current) return
    const current = live.current
    const owner = current.owner
    if (
      !current.view ||
      !current.bookmarkScope ||
      !owner ||
      owner.kind === "unavailable" ||
      (owner.kind === "native" &&
        (!current.settingsQualified || !owner.validate_lease()))
    ) {
      setRecoveries([])
      setRecoveryError(null)
      return
    }
    const view = current.view
    const scope = current.bookmarkScope
    const token = epoch.current
    const stillCurrent = () =>
      mounted.current &&
      token === epoch.current && revision === recoveryReadRevision.current &&
      sameView(live.current.view, view) &&
      live.current.owner === owner &&
      live.current.bookmarkScope === scope &&
      (owner.kind !== "native" ||
        (live.current.settingsQualified && owner.validate_lease()))
    try {
      if (owner.kind === "native") recordServerChatHistoryEvidence(owner.conversation_id, "unconfirmed", stillCurrent)
      const entries = await loadHistoryTurnRecoveries(scope, view)
      if (stillCurrent()) {
        const ownedEntries = entries.filter(entry =>
          entry.scope.profile_id === scope.profile_id && entry.turn.owner_key === view.owner_key &&
          entry.turn.conversation_id === view.conversation_id)
        setRecoveries(ownedEntries)
        if (owner.kind === "native") recordServerChatHistoryEvidence(owner.conversation_id,
          ownedEntries.some(entry => entry.turn.persistence === "server" && entry.turn.state !== "refused" &&
            entry.turn.outcome !== "complete" && !entry.turn.roleplay_resume?.completion?.saved)
            ? "unconfirmed" : "confirmed", stillCurrent)
        setRecoveryError(null)
      }
    } catch (error) {
      if (stillCurrent()) setRecoveryError(errorCode(error))
    }
  }, [])
  const recoveryEpoch = epoch.current
  useEffect(() => {
    setRecoveries([])
    setRecoveryError(null)
    void refreshRecovery()
  }, [
    recoveryEpoch,
    state.owner,
    state.settingsQualified,
    state.view?.owner_key,
    state.view?.conversation_id,
    state.view?.view_session_id,
    state.view?.selection_revision,
    refreshRecovery
  ])
  const dismissRecovery = useCallback(
    async (
      entry: { scope: HistoryBookmarkScope; turn: HistoryTurnRecovery },
      isCurrent: () => boolean = () => true
    ): Promise<boolean> => {
      const current = live.current
      const owner = current.owner
      if (
        !mounted.current ||
        !isCurrent() ||
        !current.view ||
        !current.bookmarkScope ||
        !owner ||
        owner.kind === "unavailable" ||
        !ownerLeaseValid(owner) ||
        (owner.kind === "native" && !current.settingsQualified) ||
        current.bookmarkScope.profile_id !== entry.scope.profile_id ||
        current.view.owner_key !== entry.turn.owner_key ||
        current.view.conversation_id !== entry.turn.conversation_id
      )
        return false
      const view = current.view
      const scope = current.bookmarkScope
      const token = epoch.current
      const stillCurrent = () =>
        mounted.current &&
        isCurrent() &&
        token === epoch.current &&
        sameView(live.current.view, view) &&
        live.current.owner === owner &&
        live.current.bookmarkScope === scope &&
        ownerLeaseValid(owner) &&
        (owner.kind !== "native" || live.current.settingsQualified)
      try {
        const committed = await dismissHistoryTurnRecovery(
          entry.scope,
          view,
          entry.turn.operation_id,
          "dismissed",
          { signal: request.current?.signal, validate_lease: stillCurrent }
        )
        if (!stillCurrent()) return false
        if (!committed) {
          setRecoveryError("recovery_dismissal_not_committed")
          return false
        }
        await refreshRecovery()
        return stillCurrent()
      } catch (error) {
        if (stillCurrent()) setRecoveryError(errorCode(error))
        return false
      }
    },
    [refreshRecovery]
  )
  const inspectRecovery = useCallback(async (entry: { scope: HistoryBookmarkScope; turn: HistoryTurnRecovery }) => {
    const { owner, view, bookmarkScope, settingsQualified } = live.current
    const { scope, turn } = entry
    const origin = turn.origin_view
    if (!mounted.current || !view || !bookmarkScope || owner?.kind !== "native" ||
        !settingsQualified || !ownerLeaseValid(owner) || turn.persistence !== "server" ||
        !turn.logical_user_message_id || !turn.finalized_selection ||
        bookmarkScope.profile_id !== scope.profile_id ||
        view.owner_key !== turn.owner_key || view.conversation_id !== turn.conversation_id ||
        origin?.owner_key !== turn.owner_key || origin.conversation_id !== turn.conversation_id)
      return
    const token = epoch.current
    const signal = request.current?.signal
    const stillCurrent = () => mounted.current && token === epoch.current && live.current.owner === owner &&
      live.current.bookmarkScope === bookmarkScope && sameView(live.current.view, view) &&
      live.current.settingsQualified && ownerLeaseValid(owner)
    try {
      const inspected = await inspectHistoryDurableRecovery(
        { ...owner, owner_key: view.owner_key }, turn, signal
      )
      if (!stillCurrent()) return
      await saveHistoryTurnRecovery(scope, origin, inspected)
      if (!stillCurrent()) return
      if (inspected.persistence === "server" && inspected.observed_result) {
        const committed = await dismissHistoryTurnRecovery(scope, origin, turn.operation_id, "completed", {
          signal, validate_lease: stillCurrent
        })
        if (!stillCurrent()) return
        if (!committed) {
          setRecoveryError("recovery_dismissal_not_committed")
          return
        }
      }
      await refreshRecovery()
    } catch (error) {
      if (stillCurrent()) setRecoveryError(errorCode(error))
    }
  }, [refreshRecovery])

  const openRecoveryResult = useCallback(
    async (
      entry: { scope: HistoryBookmarkScope; turn: HistoryTurnRecovery },
      isCurrent: () => boolean
    ): Promise<boolean> => {
      const current = live.current
      const owner = current.owner
      if (
        !mounted.current ||
        current.status !== "ready" ||
        !current.settingsQualified ||
        !current.view ||
        !current.bookmarkScope ||
        owner?.kind !== "native" ||
        !ownerLeaseValid(owner) ||
        !isCurrent() ||
        current.bookmarkScope.profile_id !== entry.scope.profile_id ||
        current.view.owner_key !== entry.turn.owner_key ||
        current.view.conversation_id !== entry.turn.conversation_id
      )
        return false
      const origin = current.view
      const source = fence()
      try {
        const saved = (
          await loadHistoryTurnRecoveries(current.bookmarkScope, origin)
        ).find(
          (candidate) =>
            candidate.scope.profile_id === entry.scope.profile_id &&
            candidate.scope.client_session_id ===
              entry.scope.client_session_id &&
            candidate.turn.operation_id === entry.turn.operation_id &&
            candidate.turn.owner_key === origin.owner_key &&
            candidate.turn.conversation_id === origin.conversation_id
        )
        if (
          !source() ||
          !isCurrent() ||
          live.current.view !== origin ||
          live.current.owner !== owner ||
          !saved ||
          (saved.turn.action !== 'edit_resend' &&
            saved.turn.action !== 'regenerate' &&
            saved.turn.action !== 'continue' &&
            !saved.turn.roleplay_resume &&
            !(
              saved.turn.action === undefined &&
              saved.turn.admission &&
              saved.turn.assistant_id === saved.turn.settled_message_id
            )) ||
          saved.turn.action !== entry.turn.action ||
          saved.turn.persistence !== 'server' ||
          (saved.turn.outcome !== 'complete' &&
            !(
              !saved.turn.roleplay_resume &&
              saved.turn.action === undefined &&
              saved.turn.admission &&
              saved.turn.assistant_id === saved.turn.settled_message_id &&
              (saved.turn.outcome === 'interrupted' || saved.turn.outcome === 'stopped')
            )) ||
          !saved.turn.settled_message_id?.trim() ||
          saved.turn.settled_message_id !== entry.turn.settled_message_id
        )
          return false
        if (saved.turn.roleplay_resume) {
          const receipt = parseRoleplayResumeRecovery(
            saved.turn.roleplay_resume
          ).completion
          if (
            !receipt?.saved ||
            receipt.chat_id !== origin.conversation_id ||
            receipt.assistant_message_id !== saved.turn.settled_message_id ||
            receipt.assistant_content !== saved.turn.result_text
          )
            return false
        }
        const opened = await followResult(
          origin,
          saved.turn.settled_message_id,
          isCurrent
        )
        const installed = live.current
        if (
          !opened ||
          installed.owner !== owner ||
          !ownerLeaseValid(owner) ||
          installed.status !== "ready" ||
          installed.view?.owner_key !== origin.owner_key ||
          installed.view.conversation_id !== origin.conversation_id ||
          installed.view.cursor.kind !== "after_message" ||
          installed.view.cursor.message_id !== saved.turn.settled_message_id
        )
          return false
        try {
          if (saved.turn.retained_result_texts?.length) {
            await refreshRecovery()
            return true
          }
          await dismissHistoryTurnRecovery(
            saved.scope,
            origin,
            saved.turn.operation_id,
            "completed"
          )
          await refreshRecovery()
        } catch (error) {
          if (mounted.current && live.current.owner === owner)
            setRecoveryError(errorCode(error))
        }
        return true
      } catch (error) {
        if (source() && isCurrent()) setRecoveryError(errorCode(error))
        return false
      }
    },
    [fence, followResult, refreshRecovery]
  )
  const sendChoiceIsCurrent = useCallback(() => {
    const choice = sendChoice.current
    return (
      !!choice &&
      mounted.current &&
      choice.epoch === epoch.current &&
      live.current.owner === choice.owner &&
      live.current.view === choice.view &&
      ownerLeaseValid(choice.owner) &&
      choice.isCurrent()
    )
  }, [])
  const holdStaleSend = useCallback(
    (
      origin: HistoryViewSelectionV1,
      isCurrent: () => boolean,
      reason: "send" | "freshness" = "send"
    ) => {
      const current = live.current
      if (
        !mounted.current ||
        current.status !== "ready" ||
        current.owner?.kind !== "native" ||
        current.view !== origin ||
        current.capture?.status !== "captured" ||
        !ownerLeaseValid(current.owner) ||
        !isCurrent()
      )
        return false
      const draft = captureChatDraftSource()
      sendChoice.current = {
        kind: "conflict",
        reason,
        owner: current.owner,
        view: origin,
        epoch: epoch.current,
        isCurrent: () => draft.isCurrent() && isCurrent()
      }
      publish({
        ...current,
        status: "stale_selection",
        error: "history_branch_changed"
      })
      return sendChoiceIsCurrent()
    },
    [publish, sendChoiceIsCurrent]
  )
  const branchHere = useCallback(
    (
      origin: HistoryViewSelectionV1,
      isCurrent: () => boolean,
      onAccepted?: (isCurrent: () => boolean) => void
    ) => {
      if (
        sendChoice.current?.kind !== "conflict" ||
        !sendChoiceIsCurrent() ||
        live.current.view !== origin ||
        !historyRecoveryAvailable() ||
        !isCurrent()
      )
        return false
      const current = live.current
      const draft = captureChatDraftSource()
      const operation = invalidate()
      sendChoice.current = {
        kind: "branch",
        owner: current.owner!,
        view: origin,
        epoch: operation.epoch,
        isCurrent: () => draft.isCurrent() && isCurrent()
      }
      publish({ ...current, status: "ready", error: null })
      const accepted = () =>
        operation.epoch === epoch.current &&
        sendChoice.current?.kind === "branch" &&
        sendChoiceIsCurrent() &&
        live.current.owner === current.owner &&
        live.current.view === origin &&
        live.current.capture === current.capture &&
        live.current.status === "ready" &&
        historyRecoveryAvailable()
      if (!accepted()) return false
      try {
        onAccepted?.(accepted)
      } catch {
        /* Focus failure must not undo an accepted choice. */
      }
      return true
    },
    [invalidate, publish, sendChoiceIsCurrent]
  )

  const takeBranchIntent = useCallback(
    (origin: HistoryViewSelectionV1) => {
      const allowed =
        sendChoice.current?.kind === "branch" &&
        sendChoiceIsCurrent() &&
        live.current.status === "ready" &&
        live.current.view === origin
      sendChoice.current = null
      if (allowed) publish({ ...live.current })
      return allowed
    },
    [publish, sendChoiceIsCurrent]
  )
  const loadLatest = useCallback(
    async (
      origin: HistoryViewSelectionV1,
      isCurrent: () => boolean,
      onAccepted?: (isCurrent: () => boolean) => void
    ) => {
      if (
        sendChoice.current?.kind !== "conflict" ||
        !sendChoiceIsCurrent() ||
        live.current.view !== origin ||
        !historyRecoveryAvailable() ||
        !isCurrent()
      )
        return false
      const current = live.current
      const reason = sendChoice.current?.reason
      if (current.owner?.kind !== "native" || !current.bookmarkScope) return false
      const draft = captureChatDraftSource()
      const operation = invalidate()
      const sourceOwned = () =>
        mounted.current &&
        operation.epoch === epoch.current &&
        live.current.owner === current.owner &&
        ownerLeaseValid(current.owner) &&
        draft.isCurrent() &&
        isCurrent()
      const owned = () => sourceOwned() && historyRecoveryAvailable()
      let accepted: (() => boolean) | undefined
      publish({ ...current, status: "loading", error: null })
      try {
        const manifest = await captureHistorySnapshot(
          current.owner,
          { ...origin, cursor: { kind: "empty" } },
          "send",
          operation.signal
        )
        if (!owned()) return false
        if (manifest.status !== "captured") throw new Error(manifest.code)
        const latest = latestHistoryTipId(manifest.snapshot.nodes)
        const view = {
          ...origin,
          selection_revision: ++identity.current!.revision,
          cursor: latest
            ? { kind: "after_message" as const, message_id: latest }
            : { kind: "empty" as const }
        }
        const result = await captureHistorySnapshot(
          current.owner,
          view,
          "send",
          operation.signal
        )
        if (!owned()) return false
        if (result.status !== "captured") throw new Error(result.code)
        if (
          await install(
            result,
            current.owner,
            current.bookmarkScope,
            operation.epoch,
            current.pending,
            owned
          )
        )
          accepted = () =>
            owned() &&
            live.current.view === result.view &&
            live.current.capture === result &&
            live.current.status === "ready"
      } catch (error) {
        if (owned()) {
          sendChoice.current = {
            kind: "conflict",
            reason,
            owner: current.owner,
            view: origin,
            epoch: operation.epoch,
            isCurrent: () => draft.isCurrent() && isCurrent()
          }
          publish({
            ...current,
            status: "stale_selection",
            error: errorCode(error)
          })
        }
        return false
      } finally {
        if (!owned() && live.current.status === "loading") {
          if (sourceOwned()) {
            sendChoice.current = {
              kind: "conflict",
              reason,
              owner: current.owner,
              view: origin,
              epoch: operation.epoch,
              isCurrent: () => draft.isCurrent() && isCurrent()
            }
            publish({
              ...current,
              status: "stale_selection",
              error: current.error
            })
          } else retireCancelledLoad(operation.epoch, current.owner, origin)
        }
      }
      if (!accepted?.()) return false
      try {
        onAccepted?.(accepted)
      } catch {
        /* Focus failure must not undo an accepted choice. */
      }
      return true
    },
    [install, invalidate, publish, retireCancelledLoad, sendChoiceIsCurrent]
  )

  const checkFreshness = useCallback(
    async (isCurrent: () => boolean = () => true) => {
      const current = live.current
      const address = useStoreMessageOption.getState().chatDraftAddress
      if (
        freshnessRequest.current ||
        !mounted.current ||
        current.status !== "ready" ||
        current.owner?.kind !== "native" ||
        !current.view ||
        current.capture?.status !== "captured" ||
        sendChoice.current?.kind === "branch" ||
        !ownerLeaseValid(current.owner) ||
        !isCurrent() ||
        !historyRecoveryAvailable() ||
        (address &&
          (address.kind !== "native" ||
            address.id !== current.owner.conversation_id ||
            address.ownerKey !== current.view.owner_key))
      )
        return false
      const { owner, view, capture } = current
      const token = epoch.current
      const draft = captureChatDraftSource()
      const probe = new AbortController()
      freshnessRequest.current = probe
      const sourceCurrent = () =>
        mounted.current &&
        token === epoch.current &&
        live.current.owner === owner &&
        live.current.view === view &&
        ownerLeaseValid(owner) &&
        draft.isCurrent() &&
        isCurrent()
      const probing = () =>
        freshnessRequest.current === probe &&
        !probe.signal.aborted &&
        sourceCurrent() &&
        live.current.status === "ready" &&
        historyRecoveryAvailable() &&
        sendChoice.current?.kind !== "branch"
      try {
        const version = await readNativeHistoryVersion(owner, {
          signal: probe.signal,
          validate_lease: probing
        })
        if (!probing() || String(version) === capture.snapshot.fences.history)
          return false
        const manifest = await captureHistorySnapshot(
          owner,
          { ...view, cursor: { kind: "empty" } },
          "send",
          probe.signal
        )
        if (
          !probing() ||
          manifest.status !== "captured" ||
          manifest.snapshot.fences.history === capture.snapshot.fences.history
        )
          return false
        return holdStaleSend(view, sourceCurrent, "freshness")
      } catch {
        // A failed background read supplies no freshness or non-admission evidence.
        if (probing()) console.warn("Could not check conversation updates.")
        return false
      } finally {
        if (freshnessRequest.current === probe) freshnessRequest.current = null
      }
    },
    [holdStaleSend]
  )

  const getCurrent = useCallback(() => live.current, [])
  const reference: HistorySelectionReference | null =
    state.view && state.bookmarkScope
      ? {
          ...state.bookmarkScope,
          owner_key: state.view.owner_key,
          conversation_id: state.view.conversation_id,
          pending_confirmation_reference: pendingReference(state.pending)
        }
      : null
  return {
    ...state,
    forkOperations,
    forkOperationsError,
    refreshForkOperations,
    inspectForkOperation,
    allowNewFork,
    settingsMode,
    updateForkSettings,
    recoveries,
    recoveryError,
    refreshRecovery,
    dismissRecovery,
    inspectRecovery,
    openRecoveryResult,
    reference,
    getReference,
    getStoredReference,
    prepareExpansionPath,
    open,
    loadConversation,
    bindUnavailableConversation,
    canBindUnavailable: bindCandidate.current?.target.isCurrent?.() !== false && bindCandidate.current?.epoch === epoch.current && (state.error === "unbound_server_mirror" || (state.error === "unbound_local_history" && Boolean(bindCandidate.current?.target.resumeAfterBind))),
    activate,
    choose,
    refresh,
    refreshEditedMessage,
    refreshDeletedMessage,
    confirm,
    followResult,
    reset,
    fence,
    beginLoad: invalidate,
    canAutomaticallyLoad,
    getSignal: () => request.current?.signal,
    getCurrent,
    holdStaleSend,
    checkFreshness,
    branchHere,
    takeBranchIntent,
    loadLatest,
    sendConflict: sendChoice.current?.kind === "conflict" && sendChoiceIsCurrent(),
    freshnessConflict: sendChoice.current?.kind === "conflict" && sendChoice.current.reason === "freshness" && sendChoiceIsCurrent(),
    branchPending: sendChoice.current?.kind === "branch" && sendChoiceIsCurrent()
  }
}
export type HistorySelectionController = ReturnType<typeof useHistorySelection> & {
  draftAccount?: { requestScope: ServicePromptRequestScope | null; isCurrent: () => boolean; retryVerification: () => void }
}

export const HistorySelectionContext =
  createContext<HistorySelectionController | null>(null)
export const useHistorySelectionContext = () =>
  useContext(HistorySelectionContext)

export const historySelectionExpansionPath = (
  selection: Pick<HistorySelectionController, "reference" | "owner">
): string => {
  if (
    !selection.reference ||
    !selection.owner ||
    selection.owner.kind === "unavailable"
  )
    return "/chat"
  return `/chat?historySelection=${encodeURIComponent(JSON.stringify({ ...selection.reference, owner_kind: selection.owner.kind }))}`
}

/** Reuses an ancestor controller; a standalone surface allocates exactly one. */
export function HistorySelectionProvider({
  children,
  active = true,
  ...options
}: Parameters<typeof useHistorySelection>[0] & {
  children: ReactNode
  active?: boolean
}) {
  const existing = useHistorySelectionContext()
  return existing
    ? createElement(Fragment, null, children)
    : createElement(HistorySelectionOwner, { ...options, active }, children)
}
function HistorySelectionOwner({
  children,
  active = true,
  ...options
}: Parameters<typeof useHistorySelection>[0] & {
  children?: ReactNode
  active?: boolean
}) {
  const selection = useHistorySelection({ ...options, active })
  const draftAccount = useChatDraftOwner(() => {})
  return createElement(
    HistorySelectionContext.Provider,
    { value: active ? { ...selection, draftAccount } : null },
    children
  )
}
