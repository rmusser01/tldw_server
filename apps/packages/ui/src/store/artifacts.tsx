import { createWithEqualityFn } from "zustand/traditional"
import { db } from "@/db/dexie/schema"

export type ArtifactKind =
  | "code"
  | "table"
  | "diagram"
  | "markdown"
  | "html"
  | "openui"

export type ArtifactTableData = {
  headers: string[]
  rows: string[][]
}

export type ArtifactItem = {
  id: string
  title: string
  content: string
  language?: string
  kind: ArtifactKind
  lineCount?: number
  table?: ArtifactTableData
  documentId?: string
  revisionId?: string
  versionNumber?: number
}

export type ArtifactRevision = {
  id: string
  documentId: string
  versionNumber: number
  parentRevisionId: string | null
  content: string
  language?: string
  table?: ArtifactTableData
  sourceStatus: "saved"
  previewStatus: "ok" | "failed"
  previewError?: string | null
  origin: "assistant" | "user_edit" | "branch"
  createdAt: number
}

export type ArtifactDocument = {
  id: string
  title: string
  kind: ArtifactKind
  language?: string
  conversationKey: string
  pinMode: "follow_latest" | "pinned_revision"
  pinnedRevisionId: string | null
  activeRevisionId: string
  latestRevisionId: string
  revisions: ArtifactRevision[]
  createdAt: number
  updatedAt: number
}

export type CreateRevisionResult =
  | { ok: true; revision: ArtifactRevision }
  | { ok: false; reason: "not_found" | "stale_parent"; latestRevisionId?: string }

type ArtifactState = {
  active: ArtifactItem | null
  isOpen: boolean
  isPinned: boolean
  history: ArtifactItem[]
  unreadCount: number
  documents: Record<string, ArtifactDocument>
  activeDocumentId: string | null
  openArtifact: (artifact: ArtifactItem, options?: { auto?: boolean; conversationKey?: string }) => void
  setOpen: (value: boolean) => void
  closeArtifact: () => void
  setPinned: (value: boolean) => void
  markRead: () => void
  createRevision: (
    documentId: string,
    input: {
      content: string
      expectedParentRevisionId?: string | null
      origin?: "assistant" | "user_edit" | "branch"
      language?: string
      table?: ArtifactTableData
      allowBranchFromNonLatest?: boolean
    }
  ) => CreateRevisionResult
  selectRevision: (documentId: string, revisionId: string) => void
  setPinMode: (documentId: string, mode: "follow_latest" | "pinned_revision") => void
  renameDocument: (documentId: string, title: string) => void
  setRevisionPreviewStatus: (
    documentId: string,
    revisionId: string,
    status: "ok" | "failed",
    error?: string | null
  ) => void
  hydrateConversationFromDexie: (conversationKey: string) => Promise<void>
}

const makeRevisionId = (documentId: string, versionNumber: number): string =>
  `${documentId}:v${versionNumber}:${Date.now().toString(36)}`

const toArtifactItem = (
  doc: ArtifactDocument,
  rev: ArtifactRevision
): ArtifactItem => ({
  id: doc.id,
  documentId: doc.id,
  revisionId: rev.id,
  versionNumber: rev.versionNumber,
  title: doc.title,
  content: rev.content,
  language: rev.language ?? doc.language,
  kind: doc.kind,
  lineCount: rev.content ? rev.content.split(/\r?\n/).length : 0,
  table: rev.table
})

const persistCanvasToDexie = (
  doc: ArtifactDocument,
  revision?: ArtifactRevision
) => {
  try {
    if (!db?.chatCanvasDocuments || !db?.chatCanvasRevisions) return
    void db.chatCanvasDocuments
      .put({
        id: doc.id,
        conversationKey: doc.conversationKey,
        title: doc.title,
        kind: doc.kind,
        language: doc.language,
        pinMode: doc.pinMode,
        pinnedRevisionId: doc.pinnedRevisionId,
        activeRevisionId: doc.activeRevisionId,
        latestRevisionId: doc.latestRevisionId,
        createdAt: doc.createdAt,
        updatedAt: doc.updatedAt
      })
      .catch(() => undefined)
    if (revision) {
      void db.chatCanvasRevisions
        .put({
          id: revision.id,
          documentId: revision.documentId,
          versionNumber: revision.versionNumber,
          parentRevisionId: revision.parentRevisionId,
          content: revision.content,
          language: revision.language,
          table: revision.table,
          sourceStatus: revision.sourceStatus,
          previewStatus: revision.previewStatus,
          previewError: revision.previewError ?? null,
          origin: revision.origin,
          createdAt: revision.createdAt
        })
        .catch(() => undefined)
    }
  } catch {
    // IndexedDB may be unavailable in restricted or headless test environments.
  }
}

export const useArtifactsStore = createWithEqualityFn<ArtifactState>((set, get) => ({
  active: null,
  isOpen: false,
  isPinned: false,
  history: [],
  unreadCount: 0,
  documents: {},
  activeDocumentId: null,
  openArtifact: (artifact, options) =>
    set((state) => {
      if (options?.auto && state.isPinned) {
        return state
      }
      const compactViewport =
        options?.auto &&
        typeof window !== "undefined" &&
        typeof window.matchMedia === "function" &&
        window.matchMedia("(max-width: 1023px)").matches
      const shouldOpenPanel = !options?.auto || !compactViewport

      const docId = artifact.documentId || artifact.id
      const existingDoc = state.documents[docId]
      const now = Date.now()
      let nextDoc: ArtifactDocument
      let newestRev: ArtifactRevision | undefined

      if (existingDoc) {
        const latestRev = existingDoc.revisions.find(
          (r) => r.id === existingDoc.latestRevisionId
        )
        const contentChanged =
          !latestRev || latestRev.content !== artifact.content
        if (contentChanged) {
          const nextVersion = existingDoc.revisions.length + 1
          newestRev = {
            id: makeRevisionId(docId, nextVersion),
            documentId: docId,
            versionNumber: nextVersion,
            parentRevisionId: existingDoc.latestRevisionId,
            content: artifact.content,
            language: artifact.language ?? existingDoc.language,
            table: artifact.table,
            sourceStatus: "saved",
            previewStatus: "ok",
            previewError: null,
            origin: "assistant",
            createdAt: now
          }
          const followLatest = existingDoc.pinMode === "follow_latest"
          nextDoc = {
            ...existingDoc,
            title: artifact.title || existingDoc.title,
            language: artifact.language ?? existingDoc.language,
            revisions: [...existingDoc.revisions, newestRev],
            latestRevisionId: newestRev.id,
            activeRevisionId: followLatest
              ? newestRev.id
              : existingDoc.activeRevisionId,
            updatedAt: now
          }
        } else {
          nextDoc = {
            ...existingDoc,
            title: artifact.title || existingDoc.title,
            updatedAt: now
          }
        }
      } else {
        newestRev = {
          id: makeRevisionId(docId, 1),
          documentId: docId,
          versionNumber: 1,
          parentRevisionId: null,
          content: artifact.content,
          language: artifact.language,
          table: artifact.table,
          sourceStatus: "saved",
          previewStatus: "ok",
          previewError: null,
          origin: "assistant",
          createdAt: now
        }
        nextDoc = {
          id: docId,
          title: artifact.title,
          kind: artifact.kind,
          language: artifact.language,
          conversationKey: options?.conversationKey ?? "active",
          pinMode: "follow_latest",
          pinnedRevisionId: null,
          activeRevisionId: newestRev.id,
          latestRevisionId: newestRev.id,
          revisions: [newestRev],
          createdAt: now,
          updatedAt: now
        }
      }

      persistCanvasToDexie(nextDoc, newestRev)
      const activeRev =
        nextDoc.revisions.find((r) => r.id === nextDoc.activeRevisionId) ||
        nextDoc.revisions[nextDoc.revisions.length - 1]
      const projectedActive = toArtifactItem(nextDoc, activeRev)

      const history = [
        projectedActive,
        ...state.history.filter((item) => item.id !== projectedActive.id)
      ].slice(0, 20)

      return {
        active: projectedActive,
        activeDocumentId: docId,
        documents: {
          ...state.documents,
          [docId]: nextDoc
        },
        isOpen: shouldOpenPanel ? true : state.isOpen,
        history,
        unreadCount:
          shouldOpenPanel || state.isOpen
            ? 0
            : Math.min(state.unreadCount + 1, 99)
      }
    }),
  setOpen: (value) =>
    set((state) => {
      if (value) {
        if (!state.active) {
          return { isOpen: false, unreadCount: 0 }
        }
        return {
          isOpen: true,
          unreadCount: 0
        }
      }
      return {
        isOpen: false
      }
    }),
  closeArtifact: () =>
    set(() => ({
      isOpen: false,
      isPinned: false
    })),
  setPinned: (value) =>
    set((state) => {
      const activeDocId = state.activeDocumentId
      const existingDoc = activeDocId ? state.documents[activeDocId] : undefined
      let nextDocuments = state.documents
      if (existingDoc) {
        const updatedDoc: ArtifactDocument = {
          ...existingDoc,
          pinMode: value ? "pinned_revision" : "follow_latest",
          pinnedRevisionId: value ? existingDoc.activeRevisionId : null,
          updatedAt: Date.now()
        }
        persistCanvasToDexie(updatedDoc)
        nextDocuments = { ...state.documents, [existingDoc.id]: updatedDoc }
      }
      return {
        isPinned: value,
        isOpen: value ? state.isOpen || Boolean(state.active) : state.isOpen,
        documents: nextDocuments
      }
    }),
  markRead: () =>
    set(() => ({
      unreadCount: 0
    })),
  createRevision: (documentId, input) => {
    const state = get()
    const doc = state.documents[documentId]
    if (!doc) {
      return { ok: false, reason: "not_found" }
    }
    const parentId =
      input.expectedParentRevisionId !== undefined
        ? input.expectedParentRevisionId
        : doc.latestRevisionId
    const isBranch = Boolean(input.allowBranchFromNonLatest || input.origin === "branch")
    if (
      !isBranch &&
      input.expectedParentRevisionId &&
      input.expectedParentRevisionId !== doc.latestRevisionId
    ) {
      return {
        ok: false,
        reason: "stale_parent",
        latestRevisionId: doc.latestRevisionId
      }
    }

    const now = Date.now()
    const nextVersion = doc.revisions.length + 1
    const newRev: ArtifactRevision = {
      id: makeRevisionId(documentId, nextVersion),
      documentId,
      versionNumber: nextVersion,
      parentRevisionId: parentId ?? null,
      content: input.content,
      language: input.language ?? doc.language,
      table: input.table,
      sourceStatus: "saved",
      previewStatus: "ok",
      previewError: null,
      origin: input.origin ?? "user_edit",
      createdAt: now
    }

    const shouldAdvanceActive =
      doc.pinMode === "follow_latest" ||
      input.origin === "user_edit" ||
      input.origin === "branch"
    const nextDoc: ArtifactDocument = {
      ...doc,
      revisions: [...doc.revisions, newRev],
      latestRevisionId: newRev.id,
      activeRevisionId: shouldAdvanceActive ? newRev.id : doc.activeRevisionId,
      updatedAt: now
    }
    persistCanvasToDexie(nextDoc, newRev)

    const displayedRev =
      nextDoc.revisions.find((r) => r.id === nextDoc.activeRevisionId) || newRev
    const projected = toArtifactItem(nextDoc, displayedRev)
    const isCurrentDoc = state.activeDocumentId === documentId

    set((prev) => ({
      documents: {
        ...prev.documents,
        [documentId]: nextDoc
      },
      active: isCurrentDoc ? projected : prev.active,
      history: prev.history.map((item) =>
        item.id === documentId ? projected : item
      ),
      unreadCount:
        !shouldAdvanceActive && isCurrentDoc
          ? Math.min(prev.unreadCount + 1, 99)
          : prev.unreadCount
    }))

    return { ok: true, revision: newRev }
  },
  selectRevision: (documentId, revisionId) =>
    set((state) => {
      const doc = state.documents[documentId]
      if (!doc) return state
      const targetRev = doc.revisions.find((r) => r.id === revisionId)
      if (!targetRev) return state
      const nextDoc: ArtifactDocument = {
        ...doc,
        activeRevisionId: targetRev.id,
        pinnedRevisionId:
          doc.pinMode === "pinned_revision" ? targetRev.id : null,
        updatedAt: Date.now()
      }
      persistCanvasToDexie(nextDoc)
      const projected = toArtifactItem(nextDoc, targetRev)
      return {
        documents: { ...state.documents, [documentId]: nextDoc },
        active:
          state.activeDocumentId === documentId ? projected : state.active,
        history: state.history.map((item) =>
          item.id === documentId ? projected : item
        )
      }
    }),
  setPinMode: (documentId, mode) =>
    set((state) => {
      const doc = state.documents[documentId]
      if (!doc) return state
      const nextActiveRevisionId =
        mode === "follow_latest" ? doc.latestRevisionId : doc.activeRevisionId
      const nextDoc: ArtifactDocument = {
        ...doc,
        pinMode: mode,
        pinnedRevisionId:
          mode === "pinned_revision" ? nextActiveRevisionId : null,
        activeRevisionId: nextActiveRevisionId,
        updatedAt: Date.now()
      }
      persistCanvasToDexie(nextDoc)
      const activeRev =
        nextDoc.revisions.find((r) => r.id === nextDoc.activeRevisionId) ||
        nextDoc.revisions[nextDoc.revisions.length - 1]
      const projected = toArtifactItem(nextDoc, activeRev)
      return {
        isPinned:
          state.activeDocumentId === documentId
            ? mode === "pinned_revision"
            : state.isPinned,
        documents: { ...state.documents, [documentId]: nextDoc },
        active:
          state.activeDocumentId === documentId ? projected : state.active,
        history: state.history.map((item) =>
          item.id === documentId ? projected : item
        )
      }
    }),
  renameDocument: (documentId, title) =>
    set((state) => {
      const trimmed = title.trim()
      const doc = state.documents[documentId]
      if (!doc || !trimmed) return state
      const nextDoc: ArtifactDocument = {
        ...doc,
        title: trimmed,
        updatedAt: Date.now()
      }
      persistCanvasToDexie(nextDoc)
      const activeRev =
        nextDoc.revisions.find((r) => r.id === nextDoc.activeRevisionId) ||
        nextDoc.revisions[nextDoc.revisions.length - 1]
      const projected = toArtifactItem(nextDoc, activeRev)
      return {
        documents: { ...state.documents, [documentId]: nextDoc },
        active:
          state.activeDocumentId === documentId ? projected : state.active,
        history: state.history.map((item) =>
          item.id === documentId ? projected : item
        )
      }
    }),
  setRevisionPreviewStatus: (documentId, revisionId, status, error = null) =>
    set((state) => {
      const doc = state.documents[documentId]
      if (!doc) return state
      let changed = false
      const revisions = doc.revisions.map((rev) => {
        if (rev.id !== revisionId) return rev
        if (rev.previewStatus === status && rev.previewError === error) {
          return rev
        }
        changed = true
        return {
          ...rev,
          sourceStatus: "saved" as const,
          previewStatus: status,
          previewError: error
        }
      })
      if (!changed) return state
      const nextDoc: ArtifactDocument = {
        ...doc,
        revisions,
        updatedAt: Date.now()
      }
      const updatedRev = revisions.find((r) => r.id === revisionId)
      persistCanvasToDexie(nextDoc, updatedRev)
      return {
        documents: { ...state.documents, [documentId]: nextDoc }
      }
    }),
  hydrateConversationFromDexie: async (conversationKey: string) => {
    const key = String(conversationKey || "").trim()
    if (!key) return
    try {
      if (!db?.chatCanvasDocuments || !db?.chatCanvasRevisions) return
      const persistedDocs = await db.chatCanvasDocuments
        .where("conversationKey")
        .equals(key)
        .toArray()
      if (!persistedDocs.length) return
      const loadedDocs: Record<string, ArtifactDocument> = {}
      for (const row of persistedDocs) {
        const revisions = (
          await db.chatCanvasRevisions
            .where("documentId")
            .equals(row.id)
            .toArray()
        ).sort((a, b) => a.versionNumber - b.versionNumber)
        if (!revisions.length) continue
        loadedDocs[row.id] = {
          id: row.id,
          conversationKey: row.conversationKey,
          title: row.title,
          kind: row.kind,
          language: row.language,
          pinMode: row.pinMode,
          pinnedRevisionId: row.pinnedRevisionId,
          activeRevisionId: row.activeRevisionId,
          latestRevisionId: row.latestRevisionId,
          revisions: revisions.map((rev) => ({
            id: rev.id,
            documentId: rev.documentId,
            versionNumber: rev.versionNumber,
            parentRevisionId: rev.parentRevisionId,
            content: rev.content,
            language: rev.language,
            table: rev.table,
            sourceStatus: rev.sourceStatus,
            previewStatus: rev.previewStatus,
            previewError: rev.previewError ?? null,
            origin: rev.origin,
            createdAt: rev.createdAt
          })),
          createdAt: row.createdAt,
          updatedAt: row.updatedAt
        }
      }
      if (!Object.keys(loadedDocs).length) return
      set((state) => {
        const mergedDocs: Record<string, ArtifactDocument> = { ...state.documents }
        let addedAny = false
        for (const [docId, doc] of Object.entries(loadedDocs)) {
          const existing = mergedDocs[docId]
          if (!existing || existing.updatedAt < doc.updatedAt) {
            mergedDocs[docId] = doc
            addedAny = true
          }
        }
        if (!addedAny) return state
        const nextActiveId =
          state.activeDocumentId || Object.keys(loadedDocs)[0] || null
        const nextActiveDoc = nextActiveId ? mergedDocs[nextActiveId] : null
        const nextActiveRev = nextActiveDoc
          ? nextActiveDoc.revisions.find(
              (r) => r.id === nextActiveDoc.activeRevisionId
            ) || nextActiveDoc.revisions[nextActiveDoc.revisions.length - 1]
          : null
        const nextHistory = Object.values(mergedDocs)
          .sort((a, b) => b.updatedAt - a.updatedAt)
          .map((d) => {
            const r =
              d.revisions.find((rev) => rev.id === d.activeRevisionId) ||
              d.revisions[d.revisions.length - 1]
            return r ? toArtifactItem(d, r) : null
          })
          .filter((item): item is ArtifactItem => item !== null)
        return {
          documents: mergedDocs,
          activeDocumentId: nextActiveId,
          active:
            state.active ||
            (nextActiveDoc && nextActiveRev
              ? toArtifactItem(nextActiveDoc, nextActiveRev)
              : null),
          history: state.history.length > 0 ? state.history : nextHistory
        }
      })
    } catch {
      // IndexedDB may be unavailable in restricted or headless test environments.
    }
  }
}))

if (typeof window !== "undefined") {
  ;(window as any).__tldw_useArtifactsStore = useArtifactsStore
}
