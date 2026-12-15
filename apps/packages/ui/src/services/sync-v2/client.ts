/**
 * Browser Sync v2 H4 Client Engine (F04, F06, F07 / ADR-138).
 *
 * Enforces monotonic durable ``consent_revision`` detach fencing so held in-flight
 * responses after disable/detach can never re-enable sync or flush detached backlog,
 * strict per-account ``scopeKey`` isolation across all Dexie tables,
 * idempotent ``client_envelope_id`` replay, CAS conflict recording/resolution,
 * local Dexie materialization on pull before cursor persistence, and atomic
 * receiver-gated chat attachment & structured-state manifest staging.
 */

import { db } from "@/db/dexie/schema"
import type {
  SyncAttachmentManifestRow,
  SyncConflictRow,
  SyncConsentStateRow,
  SyncOutboxRow
} from "@/db/dexie/types"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { stripProviderContinuationForFork } from "@/utils/retained-thinking"

export type SyncH4ConflictAction = "overwrite" | "duplicate_rename" | "skip"

export interface SyncH4PulledEnvelope {
  server_cursor: number
  client_envelope_id: string
  domain: "chat.conversation" | "chat.message"
  object_id: string
  operation: "upsert" | "append" | "edit" | "tombstone" | "restore"
  object_revision: number
  content_hash: string
  payload: Record<string, unknown>
  manifest_id?: string | null
  created_at?: string
}

const DEFAULT_SCOPE_KEY = "default"
export const SYNC_CONFLICTS_UPDATED_EVENT = "tldw:sync-conflicts-updated"

const sanitizePayload = (
  payload: Record<string, unknown>
): Record<string, unknown> => {
  const copy = { ...payload }
  if (copy.extra_metadata && typeof copy.extra_metadata === "object") {
    copy.extra_metadata = stripProviderContinuationForFork(
      copy.extra_metadata as Record<string, unknown>
    )
  }
  return copy
}

const emitSyncConflictsUpdated = (): void => {
  if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
    window.dispatchEvent(new CustomEvent(SYNC_CONFLICTS_UPDATED_EVENT))
  }
}

export class ChatSyncV2Client {
  private readonly scopeKey: string
  private readonly deviceId: string
  private readonly activeAbortControllers = new Set<AbortController>()

  constructor(options?: { scopeKey?: string; deviceId?: string }) {
    this.scopeKey = options?.scopeKey ?? DEFAULT_SCOPE_KEY
    this.deviceId =
      options?.deviceId ??
      `web-${typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : Date.now()}`
  }

  private abortAllActiveRequests(): void {
    for (const controller of this.activeAbortControllers) {
      controller.abort()
    }
    this.activeAbortControllers.clear()
  }

  private async runCancellableRequest<T>(
    execute: (abortSignal: AbortSignal) => Promise<T>
  ): Promise<T> {
    const controller = new AbortController()
    this.activeAbortControllers.add(controller)
    try {
      return await execute(controller.signal)
    } finally {
      this.activeAbortControllers.delete(controller)
    }
  }

  private isDatasetFenced(
    consent: SyncConsentStateRow,
    datasetId: string,
    expectedRevision?: number
  ): boolean {
    if (!consent.syncEnabled) return true
    if (datasetId in consent.detachedEpochs) return true
    if (
      expectedRevision !== undefined &&
      consent.consentRevision !== expectedRevision
    ) {
      return true
    }
    return false
  }

  async registerDevice(datasetIds?: string[]): Promise<{
    device_id: string
    status: string
  }> {
    return this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{ device_id: string; status: string }>({
        path: "/api/v1/sync/v2/chat/devices/register",
        method: "POST",
        abortSignal,
        body: {
          device_id: this.deviceId,
          ...(datasetIds ? { dataset_ids: datasetIds } : {})
        }
      })
    )
  }

  async getLocalConsent(): Promise<SyncConsentStateRow> {
    const existing = await db.syncConsentState.get(this.scopeKey)
    if (existing) return existing
    const initial: SyncConsentStateRow = {
      scopeKey: this.scopeKey,
      consentRevision: 1,
      syncEnabled: false,
      detachedEpochs: {},
      lastCursorByDataset: {},
      updatedAt: Date.now()
    }
    await db.syncConsentState.put(initial)
    return initial
  }

  async refreshConsentFromServer(): Promise<SyncConsentStateRow> {
    const localBefore = await this.getLocalConsent()
    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        consent_revision: number
        sync_enabled: boolean
        detached_epochs: Record<string, number>
      }>({
        path: "/api/v1/sync/v2/chat/consent",
        method: "GET",
        abortSignal
      })
    )
    // Never allow a stale server response with a lower revision to regress local detach state!
    const localNow = await this.getLocalConsent()
    if (
      res.consent_revision < localNow.consentRevision ||
      localNow.consentRevision > localBefore.consentRevision
    ) {
      return localNow
    }
    const merged: SyncConsentStateRow = {
      ...localNow,
      consentRevision: res.consent_revision,
      syncEnabled: res.sync_enabled,
      detachedEpochs: res.detached_epochs ?? {},
      updatedAt: Date.now()
    }
    await db.syncConsentState.put(merged)
    return merged
  }

  /**
   * Disable sync or detach a dataset atomically (F04):
   * - Aborts all in-flight transport calls immediately.
   * - Bumps local ``consentRevision`` monotonically BEFORE calling server so any
   *   already-dispatched promise resolving later is discarded.
   * - Marks pending outbox items strictly within ``this.scopeKey`` from the
   *   detached dataset/prior epoch as ``discarded_detached``.
   */
  async updateConsent(options: {
    syncEnabled: boolean
    detachDatasetId?: string
    reattachDatasetId?: string
  }): Promise<SyncConsentStateRow> {
    this.abortAllActiveRequests()

    const current = await this.getLocalConsent()
    const optimisticRev = current.consentRevision + 1
    const nextDetached = { ...current.detachedEpochs }
    if (options.detachDatasetId) {
      nextDetached[options.detachDatasetId] = optimisticRev
    }
    if (
      options.reattachDatasetId &&
      options.reattachDatasetId !== options.detachDatasetId
    ) {
      delete nextDetached[options.reattachDatasetId]
    }
    const fencedLocal: SyncConsentStateRow = {
      ...current,
      consentRevision: optimisticRev,
      syncEnabled: options.syncEnabled,
      detachedEpochs: nextDetached,
      updatedAt: Date.now()
    }
    await db.syncConsentState.put(fencedLocal)

    // Discard detached/stale pending outbox items strictly for this account scope
    // so they can never flush after re-enable and never touch other accounts' outboxes.
    const scopedOutbox = await db.syncOutbox
      .where("scopeKey")
      .equals(this.scopeKey)
      .toArray()
    for (const row of scopedOutbox) {
      if (row.status !== "pending" || row.scopeKey !== this.scopeKey) {
        continue
      }
      if (
        !options.syncEnabled ||
        (options.detachDatasetId && row.datasetId === options.detachDatasetId)
      ) {
        await db.syncOutbox.put({ ...row, status: "discarded_detached" })
      }
    }

    const res = await tldwClient.request<{
      consent_revision: number
      sync_enabled: boolean
      detached_epochs: Record<string, number>
    }>({
      path: "/api/v1/sync/v2/chat/consent",
      method: "POST",
      body: {
        sync_enabled: options.syncEnabled,
        ...(options.detachDatasetId
          ? { detach_dataset_id: options.detachDatasetId }
          : {}),
        ...(options.reattachDatasetId
          ? { reattach_dataset_id: options.reattachDatasetId }
          : {})
      }
    })

    const latest = await this.getLocalConsent()
    const finalRev = Math.max(latest.consentRevision, res.consent_revision)
    const synced: SyncConsentStateRow = {
      ...latest,
      consentRevision: finalRev,
      syncEnabled:
        latest.consentRevision > res.consent_revision
          ? latest.syncEnabled
          : res.sync_enabled,
      detachedEpochs: {
        ...res.detached_epochs,
        ...latest.detachedEpochs
      },
      updatedAt: Date.now()
    }
    await db.syncConsentState.put(synced)
    return synced
  }

  async enqueueMutation(input: {
    datasetId: string
    domain: "chat.conversation" | "chat.message"
    objectId: string
    operation: "upsert" | "append" | "edit" | "tombstone" | "restore"
    payload: Record<string, unknown>
    baseRevision?: number | null
    baseContentHash?: string | null
    manifestId?: string | null
    clientEnvelopeId?: string
  }): Promise<SyncOutboxRow | null> {
    const consent = await this.getLocalConsent()
    if (this.isDatasetFenced(consent, input.datasetId)) {
      return null
    }
    const row: SyncOutboxRow = {
      clientEnvelopeId:
        input.clientEnvelopeId ??
        `${this.deviceId}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
      scopeKey: this.scopeKey,
      datasetId: input.datasetId,
      consentRevision: consent.consentRevision,
      domain: input.domain,
      objectId: input.objectId,
      operation: input.operation,
      baseRevision: input.baseRevision ?? null,
      baseContentHash: input.baseContentHash ?? null,
      manifestId: input.manifestId ?? null,
      payload: sanitizePayload(input.payload),
      status: "pending",
      createdAt: Date.now()
    }
    await db.syncOutbox.put(row)
    return row
  }

  async flushOutbox(datasetId: string): Promise<{
    acceptedCount: number
    conflictCount: number
    fencedOut: boolean
  }> {
    const consentAtStart = await this.getLocalConsent()
    if (this.isDatasetFenced(consentAtStart, datasetId)) {
      return { acceptedCount: 0, conflictCount: 0, fencedOut: true }
    }

    const pending = (
      await db.syncOutbox.where("scopeKey").equals(this.scopeKey).toArray()
    ).filter(
      (row) =>
        row.scopeKey === this.scopeKey &&
        row.datasetId === datasetId &&
        row.status === "pending" &&
        row.consentRevision === consentAtStart.consentRevision
    )
    if (pending.length === 0) {
      return { acceptedCount: 0, conflictCount: 0, fencedOut: false }
    }

    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        consent_revision: number
        accepted: Array<{
          client_envelope_id: string
          object_id: string
          server_cursor: number
          object_revision: number
        }>
        conflicts: Array<{
          conflict_id: string
          client_envelope_id: string
          domain: "chat.conversation" | "chat.message"
          object_id: string
          server_revision: number
          local_payload: Record<string, unknown>
          remote_payload: Record<string, unknown>
        }>
        next_cursor: number
      }>({
        path: "/api/v1/sync/v2/chat/push",
        method: "POST",
        abortSignal,
        body: {
          dataset_id: datasetId,
          device_id: this.deviceId,
          expected_consent_revision: consentAtStart.consentRevision,
          envelopes: pending.map((item) => ({
            client_envelope_id: item.clientEnvelopeId,
            domain: item.domain,
            object_id: item.objectId,
            operation: item.operation,
            base_revision: item.baseRevision,
            base_content_hash: item.baseContentHash,
            manifest_id: item.manifestId,
            payload: item.payload
          }))
        }
      })
    )

    // Post-flight consent_revision fence: ignore late response if user disabled/detached mid-flight!
    const consentAfter = await this.getLocalConsent()
    if (
      this.isDatasetFenced(
        consentAfter,
        datasetId,
        consentAtStart.consentRevision
      )
    ) {
      return { acceptedCount: 0, conflictCount: 0, fencedOut: true }
    }

    const ackedIds = new Set(res.accepted.map((a) => a.client_envelope_id))
    const conflictIds = new Set(res.conflicts.map((c) => c.client_envelope_id))
    for (const item of pending) {
      if (ackedIds.has(item.clientEnvelopeId)) {
        await db.syncOutbox.put({ ...item, status: "acked" })
      } else if (conflictIds.has(item.clientEnvelopeId)) {
        await db.syncOutbox.put({ ...item, status: "conflict" })
      }
    }

    for (const conflict of res.conflicts) {
      const row: SyncConflictRow = {
        conflictId: conflict.conflict_id,
        scopeKey: this.scopeKey,
        datasetId,
        domain: conflict.domain,
        objectId: conflict.object_id,
        clientEnvelopeId: conflict.client_envelope_id,
        serverRevision: conflict.server_revision,
        localPayload: conflict.local_payload,
        remotePayload: conflict.remote_payload,
        status: "unresolved",
        createdAt: Date.now()
      }
      await db.syncConflicts.put(row)
    }
    if (res.conflicts.length > 0) {
      emitSyncConflictsUpdated()
    }

    return {
      acceptedCount: res.accepted.length,
      conflictCount: res.conflicts.length,
      fencedOut: false
    }
  }

  /**
   * Idempotently materialize one pulled envelope into local Dexie tables before
   * advancing the durable dataset cursor.
   */
  private async applyPulledEnvelopeToDexie(
    env: SyncH4PulledEnvelope
  ): Promise<void> {
    const payload = sanitizePayload(env.payload ?? {})
    const now = Date.now()
    if (env.domain === "chat.conversation") {
      if (env.operation === "tombstone") {
        const deleteConversationAndChildren = async () => {
          if (typeof db.chatHistories?.delete === "function") {
            await db.chatHistories.delete(env.object_id)
          }
          if (typeof db.messages?.where === "function") {
            const query = db.messages.where("history_id").equals(env.object_id)
            if (typeof query.delete === "function") {
              await query.delete()
            } else if (
              typeof query.toArray === "function" &&
              typeof db.messages.delete === "function"
            ) {
              const childMessages = await query.toArray()
              for (const child of childMessages) {
                await db.messages.delete(child.id)
              }
            }
          }
          if (typeof db.searchTokens?.filter === "function") {
            await db.searchTokens
              .filter((row) => row.history_id === env.object_id)
              .delete()
          }
        }
        const txTables = [
          db.chatHistories,
          db.messages,
          db.searchTokens
        ].filter(Boolean)
        if (typeof db.transaction === "function" && txTables.length > 0) {
          await db.transaction("rw", txTables, deleteConversationAndChildren)
        } else {
          await deleteConversationAndChildren()
        }
        return
      }
      if (typeof db.chatHistories?.put === "function") {
        const existing =
          typeof db.chatHistories?.get === "function"
            ? await db.chatHistories.get(env.object_id)
            : undefined
        await db.chatHistories.put({
          ...(existing ?? {}),
          id: env.object_id,
          title:
            typeof payload.title === "string" && payload.title
              ? payload.title
              : existing?.title ?? "Synced Conversation",
          is_rag: existing?.is_rag ?? false,
          is_wip: false,
          local_owner_key: existing?.local_owner_key ?? this.scopeKey,
          server_scope_key: existing?.server_scope_key ?? this.scopeKey,
          createdAt: existing?.createdAt ?? now,
          ...(typeof payload.root_id === "string"
            ? { root_id: payload.root_id }
            : {}),
          ...(typeof payload.parent_conversation_id === "string"
            ? { parent_conversation_id: payload.parent_conversation_id }
            : {}),
          ...(typeof payload.forked_from_message_id === "string"
            ? { forked_from_message_id: payload.forked_from_message_id }
            : {})
        } as never)
      }
      return
    }

    if (env.domain === "chat.message") {
      if (env.operation === "tombstone") {
        if (typeof db.messages?.delete === "function") {
          await db.messages.delete(env.object_id)
        }
        return
      }
      if (typeof db.messages?.put === "function") {
        const existing =
          typeof db.messages?.get === "function"
            ? await db.messages.get(env.object_id)
            : undefined
        const historyId =
          typeof payload.conversation_id === "string" && payload.conversation_id
            ? payload.conversation_id
            : existing?.history_id ?? ""
        await db.messages.put({
          ...(existing ?? {}),
          id: env.object_id,
          history_id: historyId,
          name:
            typeof payload.name === "string"
              ? payload.name
              : existing?.name ?? String(payload.sender ?? payload.role ?? "user"),
          role: String(payload.role ?? payload.sender ?? existing?.role ?? "user"),
          content:
            typeof payload.content === "string"
              ? payload.content
              : existing?.content ?? "",
          parent_message_id:
            payload.parent_message_id !== undefined
              ? (payload.parent_message_id as string | null)
              : existing?.parent_message_id ?? null,
          ...(payload.extra_metadata &&
          typeof payload.extra_metadata === "object"
            ? {
                metadataExtra: payload.extra_metadata as Record<string, unknown>
              }
            : {}),
          createdAt: existing?.createdAt ?? now
        } as never)
      }
    }
  }

  async pullDataset(
    datasetId: string,
    options?: {
      onApplyEnvelope?: (envelope: SyncH4PulledEnvelope) => Promise<void> | void
    }
  ): Promise<{
    envelopes: SyncH4PulledEnvelope[]
    heldManifestIds: string[]
    appliedCount: number
    fencedOut: boolean
  }> {
    const consentAtStart = await this.getLocalConsent()
    if (this.isDatasetFenced(consentAtStart, datasetId)) {
      return {
        envelopes: [],
        heldManifestIds: [],
        appliedCount: 0,
        fencedOut: true
      }
    }
    const afterCursor = consentAtStart.lastCursorByDataset[datasetId] ?? 0
    const params = new URLSearchParams({
      dataset_id: datasetId,
      expected_consent_revision: String(consentAtStart.consentRevision),
      after_cursor: String(afterCursor),
      device_id: this.deviceId
    })
    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        envelopes: SyncH4PulledEnvelope[]
        held_manifest_ids: string[]
        next_cursor: number
      }>({
        path: `/api/v1/sync/v2/chat/pull?${params.toString()}`,
        method: "GET",
        abortSignal
      })
    )

    const consentAfterFetch = await this.getLocalConsent()
    if (
      this.isDatasetFenced(
        consentAfterFetch,
        datasetId,
        consentAtStart.consentRevision
      )
    ) {
      return {
        envelopes: [],
        heldManifestIds: [],
        appliedCount: 0,
        fencedOut: true
      }
    }

    // Materialize every envelope locally BEFORE advancing the durable cursor.
    let appliedCount = 0
    let appliedCursor = afterCursor
    for (const env of res.envelopes) {
      const consentCheck = await this.getLocalConsent()
      if (
        this.isDatasetFenced(
          consentCheck,
          datasetId,
          consentAtStart.consentRevision
        )
      ) {
        return {
          envelopes: res.envelopes.slice(0, appliedCount),
          heldManifestIds: res.held_manifest_ids,
          appliedCount,
          fencedOut: true
        }
      }
      if (options?.onApplyEnvelope) {
        await options.onApplyEnvelope(env)
      } else {
        await this.applyPulledEnvelopeToDexie(env)
      }
      appliedCount += 1
      if (typeof env.server_cursor === "number") {
        appliedCursor = Math.max(appliedCursor, env.server_cursor)
      }
    }

    const finalConsent = await this.getLocalConsent()
    if (
      this.isDatasetFenced(
        finalConsent,
        datasetId,
        consentAtStart.consentRevision
      )
    ) {
      return {
        envelopes: res.envelopes,
        heldManifestIds: res.held_manifest_ids,
        appliedCount,
        fencedOut: true
      }
    }

    const nextCursor =
      res.envelopes.length > 0
        ? Math.min(res.next_cursor, appliedCursor)
        : Math.max(afterCursor, res.next_cursor)

    await db.syncConsentState.put({
      ...finalConsent,
      lastCursorByDataset: {
        ...finalConsent.lastCursorByDataset,
        [datasetId]: nextCursor
      },
      updatedAt: Date.now()
    })

    return {
      envelopes: res.envelopes,
      heldManifestIds: res.held_manifest_ids,
      appliedCount,
      fencedOut: false
    }
  }

  async stageAttachmentManifest(input: {
    datasetId: string
    manifestId: string
    conversationId: string
    requiredBlobs: SyncAttachmentManifestRow["requiredBlobs"]
    forkLineage?: Record<string, unknown>
    settings?: Record<string, unknown>
    tombstones?: Array<Record<string, unknown>>
  }): Promise<SyncAttachmentManifestRow> {
    const consentAtStart = await this.getLocalConsent()
    if (this.isDatasetFenced(consentAtStart, input.datasetId)) {
      throw new Error("sync_consent_fenced")
    }
    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        manifest_id: string
        state: "staging" | "ready"
      }>({
        path: "/api/v1/sync/v2/chat/manifests",
        method: "POST",
        abortSignal,
        body: {
          dataset_id: input.datasetId,
          device_id: this.deviceId,
          expected_consent_revision: consentAtStart.consentRevision,
          manifest_id: input.manifestId,
          conversation_id: input.conversationId,
          required_blobs: input.requiredBlobs,
          fork_lineage: input.forkLineage ?? null,
          settings: input.settings ?? null,
          tombstones: input.tombstones ?? []
        }
      })
    )
    const consentAfter = await this.getLocalConsent()
    if (
      this.isDatasetFenced(
        consentAfter,
        input.datasetId,
        consentAtStart.consentRevision
      )
    ) {
      throw new Error("sync_consent_fenced")
    }
    const row: SyncAttachmentManifestRow = {
      manifestId: res.manifest_id,
      scopeKey: this.scopeKey,
      datasetId: input.datasetId,
      conversationId: input.conversationId,
      state: res.state,
      requiredBlobs: input.requiredBlobs,
      stagedBlobs: [],
      tombstones: input.tombstones ?? [],
      updatedAt: Date.now()
    }
    await db.syncAttachmentManifests.put(row)
    return row
  }

  async markManifestBlobStaged(
    datasetId: string,
    manifestId: string,
    blobHash: string,
    contentBase64?: string
  ): Promise<SyncAttachmentManifestRow | null> {
    const consentAtStart = await this.getLocalConsent()
    if (this.isDatasetFenced(consentAtStart, datasetId)) {
      return null
    }
    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        manifest_id: string
        state: "staging" | "ready"
        staged_blobs: string[]
      }>({
        path: `/api/v1/sync/v2/chat/manifests/${encodeURIComponent(manifestId)}/stage-blob`,
        method: "POST",
        abortSignal,
        body: {
          dataset_id: datasetId,
          device_id: this.deviceId,
          expected_consent_revision: consentAtStart.consentRevision,
          blob_hash: blobHash,
          ...(contentBase64 !== undefined ? { content_base64: contentBase64 } : {})
        }
      })
    )
    const consentAfter = await this.getLocalConsent()
    if (
      this.isDatasetFenced(
        consentAfter,
        datasetId,
        consentAtStart.consentRevision
      )
    ) {
      return null
    }
    const existing = await db.syncAttachmentManifests.get(manifestId)
    if (!existing || existing.scopeKey !== this.scopeKey) return null
    const updated: SyncAttachmentManifestRow = {
      ...existing,
      state: res.state,
      stagedBlobs: res.staged_blobs,
      updatedAt: Date.now()
    }
    await db.syncAttachmentManifests.put(updated)
    return updated
  }

  async listUnresolvedConflicts(): Promise<SyncConflictRow[]> {
    if (typeof db.syncConflicts?.where === "function") {
      const rows = await db.syncConflicts
        .where("scopeKey")
        .equals(this.scopeKey)
        .toArray()
      return rows.filter(
        (r) => r.scopeKey === this.scopeKey && r.status === "unresolved"
      )
    }
    if (typeof db.syncConflicts?.toArray === "function") {
      const rows = await db.syncConflicts.toArray()
      return rows.filter(
        (r) => r.scopeKey === this.scopeKey && r.status === "unresolved"
      )
    }
    return []
  }

  async resolveConflict(
    conflictId: string,
    action: SyncH4ConflictAction
  ): Promise<{ conflictId: string; status: "resolved"; createdDuplicateId: string | null }> {
    const existing = await db.syncConflicts.get(conflictId)
    if (!existing || existing.scopeKey !== this.scopeKey) {
      throw new Error(`Sync conflict not found: ${conflictId}`)
    }
    const consent = await this.getLocalConsent()
    const res = await this.runCancellableRequest((abortSignal) =>
      tldwClient.request<{
        conflict_id: string
        status: "resolved"
        created_duplicate_id: string | null
      }>({
        path: `/api/v1/sync/v2/chat/conflicts/${encodeURIComponent(conflictId)}/resolve`,
        method: "POST",
        abortSignal,
        body: {
          dataset_id: existing.datasetId,
          device_id: this.deviceId,
          expected_consent_revision: consent.consentRevision,
          action
        }
      })
    )
    await db.syncConflicts.put({
      ...existing,
      scopeKey: this.scopeKey,
      status: "resolved",
      resolutionAction: action
    })
    emitSyncConflictsUpdated()
    return {
      conflictId: res.conflict_id,
      status: "resolved",
      createdDuplicateId: res.created_duplicate_id ?? null
    }
  }
}
