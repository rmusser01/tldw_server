import { WorkspaceFilterChips } from "@/components/Common/WorkspaceFilterChips"
import { useWorkspaceListDensity } from "@/components/Common/WorkspaceListDensity"
import React from "react"
import { useTranslation } from "react-i18next"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Empty, Skeleton, Input, Modal, Select, message as staticMessage } from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { useStorage } from "@plasmohq/storage/hook"
import { FolderPlus, RotateCcw, Tag, Trash2 } from "lucide-react"
import { browser } from "wxt/browser"

import { useAnnounce } from "@/components/a11y/LiveAnnouncer"
import { useConfirmDanger } from "@/components/Common/confirm-danger"
import { useChatDraftOwner } from "@/hooks/useChatDraftOwner"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { useConnectionStore } from "@/store/connection"
import type { VisibleServerChats } from "@/db/dexie/chat"
import { useConnectionState } from "@/hooks/useConnectionState"
import {
  SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE,
  useServerChatHistory,
  type ServerChatHistoryItem
} from "@/hooks/useServerChatHistory"
import { useSetting } from "@/hooks/useSetting"
import { useClearChat } from "@/hooks/chat/useClearChat"
import { useSelectServerChat } from "@/hooks/chat/useSelectServerChat"
import { runBulkDelete, useBulkChatOperations } from "@/hooks/useBulkChatOperations"
import { useStoreMessageOption } from "@/store/option"
import { useFolderStore } from "@/store/folder"
import {
  shouldEnableOptionalResource,
  useChatSurfaceCoordinatorStore
} from "@/store/chat-surface-coordinator"
import { shallow } from "zustand/shallow"
import {
  tldwClient,
  type ConversationState,
  type ServerChatSummary
} from "@/services/tldw/TldwApiClient"
import { updatePageTitle } from "@/utils/update-page-title"
import { cn } from "@/libs/utils"
import { normalizeConversationState } from "@/utils/conversation-state"
import { useDataTablesStore } from "@/store/data-tables"
import { queueDataTablesPrefill } from "@/utils/data-tables-prefill"
import { startCreateTableFromChat } from "@/utils/data-tables-create-flow"
import {
  SIDEBAR_SERVER_CHAT_FILTER_SETTING,
  type SidebarServerChatFilterValue
} from "@/services/settings/ui-settings"
import { ServerChatRow } from "./ServerChatRow"
import { exportServerChat } from "@/services/chat-transcript-export"
import { runChatExport } from "@/components/Common/chat-export-action"
import type { TranscriptFormat } from "@/utils/chat-transcript"
import { CHAT_RECENCY_GROUP_LABELS, groupChatsByRecency } from "./chat-history-groups"
import { InlineUndoBanner, useInlineUndo, type UndoOutcome } from "@/components/Common/InlineUndo"
import { removeLocalCopyOfServerChat } from "@/components/Sidepanel/Chat/tab-conversation-actions"
import { describeChatDeleteRequestErrors, describeChatMetadataRequestError, describeChatRestoreRequestErrors, UndoOutcomeError } from "@/utils/server-error-message"
import { useChatAttentionStore } from "@/store/chat-attention"

const FolderPickerModal = React.lazy(
  () => import("@/components/Sidepanel/Chat/FolderPickerModal")
)
const BulkFolderPickerModal = React.lazy(
  () => import("@/components/Sidepanel/Chat/BulkFolderPickerModal")
)
const BulkTagPickerModal = React.lazy(
  () => import("@/components/Sidepanel/Chat/BulkTagPickerModal")
)

const CHAT_HISTORY_PAGE_SIZE = 25

type BulkDeleteTarget = {
  action: ServerHistoryAction
  chats: ServerChatHistoryItem[]
}

/** What one inline Undo offer puts back (XP-17). */
type TrashUndoTarget = {
  chats: ServerChatHistoryItem[]
  action: ServerHistoryAction
  pinnedIds: ReadonlySet<string>
  /** The chat that was open when it went to Trash; Undo reopens it. */
  reopenChatId?: string | null
  initiator?: Element | null
  /** Confirmed progress when only part of the offer remains. */
  partial?: { restored: number; total: number; recovery?: string }
}

const EMPTY_STRING_ARRAY: string[] = []
const EMPTY_UNREAD_MAP: Record<string, unknown> = {}
type BulkConfirmAction = "trash" | "hard_delete"

interface ServerChatListProps {
  searchQuery: string
  className?: string
  selectionMode?: boolean
  /** Temporary mode: saved chats open read-only, without pin or management actions. */
  readOnly?: boolean
  onConversationSelected?: () => void
  onVisibleChatsChange?: (receipt: VisibleServerChats | null) => void
  /** Clears the sidebar search; offered when a search finds nothing (CS-10). */
  onClearSearch?: () => void
}

type ServerHistoryAction = {
  serverScopeKey: string
  requestScope: ServicePromptRequestScope
  isCurrent: () => boolean
  isViewCurrent: () => boolean
}

type UpdateChatRequestPayload = {
  action: ServerHistoryAction
  chatId: string
  data:
    | { title: string }
    | { topic_label: string | null }
    | { state: ConversationState }
  expectedVersion?: number | null
}

export function ServerChatList({
  searchQuery,
  className,
  selectionMode: selectionModeProp,
  readOnly = false,
  onConversationSelected,
  onVisibleChatsChange,
  onClearSearch
}: ServerChatListProps) {
  const { t } = useTranslation([
    "common",
    "sidepanel",
    "option",
    "playground",
    "dataTables"
  ])
  const filterId = React.useId()
  const density = useWorkspaceListDensity()
  const announce = useAnnounce()
  const message = useAnnouncingMessage(staticMessage)
  const { isConnected } = useConnectionState((s) => ({ isConnected: s.isConnected }))
  const queryClient = useQueryClient()
  const confirmDanger = useConfirmDanger()
  // Move to Trash offers one inline Undo (XP-17, G07; #3101 decision 8).
  const trashUndo = useInlineUndo()
  const dismissTrashUndo = trashUndo.dismiss
  const [pinnedChatIds, setPinnedChatIds] = useStorage<string[]>(
    "tldw:server-chat-pins",
    []
  )
  const [chatTypeFilter, setChatTypeFilter] = useSetting(
    SIDEBAR_SERVER_CHAT_FILTER_SETTING
  )
  const isTrashView = chatTypeFilter === "trash"
  const isArchivedView = chatTypeFilter === "archived"

  const serverChatId = useStoreMessageOption((state) => state.serverChatId)
  const selectServerChat = useSelectServerChat()
  const clearChat = useClearChat()
  const { resetWizard, addSource, setWizardStep } = useDataTablesStore(
    (state) => ({
      resetWizard: state.resetWizard,
      addSource: state.addSource,
      setWizardStep: state.setWizardStep
    }),
    shallow
  )
  const [openMenuFor, setOpenMenuFor] = React.useState<string | null>(null)
  const [renamingChat, setRenamingChat] = React.useState<{ id: string } | null>(null)
  const [renameValue, setRenameValue] = React.useState("")
  const [renameError, setRenameError] = React.useState<string | null>(null)
  const [editingTopicChat, setEditingTopicChat] = React.useState<{ id: string } | null>(null)
  const [topicValue, setTopicValue] = React.useState("")
  const renamingChatRef = React.useRef(renamingChat)
  const editingTopicChatRef = React.useRef(editingTopicChat)
  renamingChatRef.current = renamingChat
  editingTopicChatRef.current = editingTopicChat
  const restoreRevision = usePlaygroundSessionStore(
    (state) => state.restoreRevision
  )
  const sourceSelectionRevision = usePlaygroundSessionStore(
    (state) => state.sourceSelectionRevision
  )
  const chatDraftRevision = useStoreMessageOption(
    (state) => state.chatDraftRevision
  )
  const selectionMode = selectionModeProp ?? false
  const [selectedChatIds, setSelectedChatIds] = React.useState<string[]>([])
  const [currentPage, setCurrentPage] = React.useState(1)
  const [pageJumpValue, setPageJumpValue] = React.useState("1")
  const selectedChatIdSet = React.useMemo(
    () => new Set(selectedChatIds),
    [selectedChatIds]
  )
  const [bulkFolderPickerOpen, setBulkFolderPickerOpen] = React.useState(false)
  // A row's "Add to folder…" edits that one chat's folders (CS-09).
  const [folderChatId, setFolderChatId] = React.useState<string | null>(null)
  const [bulkTagPickerOpen, setBulkTagPickerOpen] = React.useState(false)
  const [bulkDeleteConfirmation, setBulkDeleteConfirmation] =
    React.useState<BulkDeleteTarget | null>(null)
  const [isBulkDeleting, setIsBulkDeleting] = React.useState(false)
  const openSettingsTimeoutRef = React.useRef<number | null>(null)
  const markPanelEngaged = useChatSurfaceCoordinatorStore(
    (state) => state.markPanelEngaged
  )
  const serverHistoryOverviewEnabled = useChatSurfaceCoordinatorStore((state) =>
    shouldEnableOptionalResource(state, "server-history")
  )
  const hasSearchQuery = searchQuery.trim().length > 0
  const {
    ownerKey: historyOwnerKey,
    serverScopeKey: historyServerScopeKey,
    requestScope: historyRequestScope,
    isCurrent: historyOwnerCurrent,
    verificationState: historyVerificationState,
    retryVerification: retryHistoryVerification
  } = useChatDraftOwner(() => {
    setOpenMenuFor(null)
    setRenamingChat(null)
    setEditingTopicChat(null)
    setSelectedChatIds([])
    setBulkFolderPickerOpen(false)
    setFolderChatId(null)
    setBulkTagPickerOpen(false)
    setBulkDeleteConfirmation(null)
  })
  const ownerReady =
    historyVerificationState === "ready" &&
    !!historyOwnerKey &&
    !!historyRequestScope &&
    historyOwnerCurrent()
  const attentionOwnerKey = historyOwnerKey || "default"
  const archivedChatIds = useChatAttentionStore(
    (state) => state.archivedByOwner[attentionOwnerKey] || EMPTY_STRING_ARRAY
  )
  const manualUnreadMap = useChatAttentionStore(
    (state) => state.manualUnreadByOwner[attentionOwnerKey] || EMPTY_UNREAD_MAP
  )
  const archiveChatAction = useChatAttentionStore((state) => state.archiveChat)
  const unarchiveChatAction = useChatAttentionStore(
    (state) => state.unarchiveChat
  )
  const toggleManualUnreadAction = useChatAttentionStore(
    (state) => state.toggleManualUnread
  )
  const clearManualUnreadOnDeliberateVisit = useChatAttentionStore(
    (state) => state.clearManualUnreadOnDeliberateVisit
  )
  const clearUnseenResult = useChatAttentionStore(
    (state) => state.clearUnseenResult
  )
  const archivedChatSet = React.useMemo(
    () => new Set(archivedChatIds),
    [archivedChatIds]
  )
  const historyOwner = React.useMemo(
    () =>
      ownerReady
        ? {
            key: historyOwnerKey!,
            requestScope: historyRequestScope!,
            isCurrent: historyOwnerCurrent
          }
        : undefined,
    [ownerReady, historyOwnerKey, historyRequestScope, historyOwnerCurrent]
  )

  const openExtensionUrl = React.useCallback(
    (path: `/options.html${string}` | `/sidepanel.html${string}`) => {
      try {
        if (browser?.runtime?.getURL) {
          const url = browser.runtime.getURL(path)
          if (browser.tabs?.create) {
            browser.tabs.create({ url })
          } else {
            window.open(url, "_blank")
          }
          return
        }
      } catch (err) {
        console.debug(
          "[ServerChatList] openExtensionUrl browser API unavailable:",
          err
        )
      }

      try {
        if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
          const url = chrome.runtime.getURL(path)
          window.open(url, "_blank")
          return
        }
        if (
          typeof chrome !== "undefined" &&
          chrome.runtime?.openOptionsPage &&
          path.includes("/options.html")
        ) {
          chrome.runtime.openOptionsPage()
          return
        }
      } catch (err) {
        console.debug(
          "[ServerChatList] openExtensionUrl chrome API unavailable:",
          err
        )
      }

      let fallbackUrl: string = path
      try {
        fallbackUrl = new URL(path, window.location.origin).toString()
      } catch (err) {
        console.warn(
          "[ServerChatList] openExtensionUrl failed to build fallback URL:",
          err
        )
      }
      console.warn(
        "[ServerChatList] openExtensionUrl runtime API unavailable; falling back to",
        fallbackUrl
      )
      window.open(fallbackUrl, "_blank")
    },
    []
  )

  const { folderApiAvailable } = useFolderStore(
    (state) => ({
      folderApiAvailable: state.serverDataScope?.requestScope === historyRequestScope &&
        state.serverDataScope.isCurrent() ? state.folderApiAvailable : null
    }),
    shallow
  )

  const updateChatRequest = React.useCallback(
    async (payload: UpdateChatRequestPayload): Promise<ServerChatSummary> => {
      if (!payload.action.isCurrent())
        throw new Error("server_history_action_expired")
      return tldwClient.updateChat(payload.chatId, payload.data, {
        expectedVersion: payload.expectedVersion ?? undefined,
        requestScope: payload.action.requestScope,
        scope: { type: "global" }
      })
    },
    []
  )

  const invalidateServerChatHistory = React.useCallback(() => {
    queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
  }, [queryClient])

  const { mutateAsync: updateChatMetadata } = useMutation<
    ServerChatSummary,
    Error,
    UpdateChatRequestPayload
  >({
    mutationKey: ["updateChatMetadata"],
    mutationFn: updateChatRequest
  })
  const { mutateAsync: renameChat, isPending: renameLoading } = useMutation<
    ServerChatSummary,
    Error,
    UpdateChatRequestPayload
  >({
    mutationKey: ["renameChat"],
    mutationFn: updateChatRequest
  })
  const { mutateAsync: updateChatTopic, isPending: topicLoading } = useMutation<
    ServerChatSummary,
    Error,
    UpdateChatRequestPayload
  >({
    mutationKey: ["updateChatTopic"],
    mutationFn: updateChatRequest
  })

  const {
    data: serverChatData,
    total: serverChatTotal = 0,
    sidebarRefreshState,
    hasUsableData,
    isShowingStaleData,
    isLoading,
    isServerPagedResult = false,
    status,
    isFetching,
    refetch
  } = useServerChatHistory(searchQuery, {
    deletedOnly: isTrashView,
    enabled: ownerReady && (hasSearchQuery || serverHistoryOverviewEnabled),
    owner: historyOwner,
    scope: { type: "global" },
    mode: hasSearchQuery ? "search" : "overview",
    page: currentPage,
    limit: SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE,
    filterMode: chatTypeFilter
  })
  const serverChats = React.useMemo(
    () =>
      ownerReady
        ? (serverChatData || []).filter(
            (chat) =>
              (!chat.scope_type || chat.scope_type === "global") &&
              !chat.workspace_id
          )
        : [],
    [ownerReady, serverChatData]
  )
  const hasForeignScope =
    ownerReady && serverChats.length !== (serverChatData || []).length
  const freshResults =
    ownerReady &&
    isConnected &&
    status === "success" &&
    sidebarRefreshState === "ready" &&
    !isFetching &&
    !isShowingStaleData

  React.useEffect(() => {
    if (hasSearchQuery) {
      markPanelEngaged("server-history")
    }
  }, [hasSearchQuery, markPanelEngaged])
  const filteredChatsByType = React.useMemo(() => {
    if (chatTypeFilter === "trash") return serverChats
    const isArchivedChat = (chat: ServerChatHistoryItem) =>
      archivedChatSet.has(chat.id) ||
      String(chat.state || "").toLowerCase() === "archived"
    if (chatTypeFilter === "archived") {
      return serverChats.filter((chat) => isArchivedChat(chat))
    }
    const activeChats = serverChats.filter((chat) => !isArchivedChat(chat))
    if (chatTypeFilter === "all") return activeChats
    const isCharacterChat = (chat: ServerChatHistoryItem) => {
      const characterId = chat.character_id
      if (characterId == null) return false
      if (typeof characterId === "string") return characterId.trim().length > 0
      return true
    }
    if (chatTypeFilter === "character") {
      return activeChats.filter((chat) => isCharacterChat(chat))
    }
    return activeChats.filter((chat) => !isCharacterChat(chat))
  }, [archivedChatSet, chatTypeFilter, serverChats])
  const pinnedChatSet = React.useMemo(
    () => (isTrashView ? new Set<string>() : new Set(pinnedChatIds || [])),
    [isTrashView, pinnedChatIds]
  )
  const pinnedChats = React.useMemo(
    () =>
      isTrashView
        ? []
        : filteredChatsByType.filter((chat) => pinnedChatSet.has(chat.id)),
    [filteredChatsByType, isTrashView, pinnedChatSet]
  )
  const unpinnedChats = React.useMemo(
    () =>
      isTrashView
        ? filteredChatsByType
        : filteredChatsByType.filter((chat) => !pinnedChatSet.has(chat.id)),
    [filteredChatsByType, isTrashView, pinnedChatSet]
  )
  const orderedChats = React.useMemo(
    () => [...pinnedChats, ...unpinnedChats],
    [pinnedChats, unpinnedChats]
  )
  const totalChatCount = isServerPagedResult
    ? serverChatTotal
    : orderedChats.length
  const totalPages = Math.max(
    1,
    Math.ceil(totalChatCount / CHAT_HISTORY_PAGE_SIZE)
  )
  const currentPageSafe = currentPage
  const pageStartIndex = (currentPageSafe - 1) * CHAT_HISTORY_PAGE_SIZE
  const pagedChats = React.useMemo(
    () =>
      isServerPagedResult
        ? orderedChats
        : orderedChats.slice(
            pageStartIndex,
            pageStartIndex + CHAT_HISTORY_PAGE_SIZE
          ),
    [isServerPagedResult, orderedChats, pageStartIndex]
  )
  const pagedPinnedChats = React.useMemo(
    () => pagedChats.filter((chat) => pinnedChatSet.has(chat.id)),
    [pagedChats, pinnedChatSet]
  )
  const pagedUnpinnedChats = React.useMemo(
    () => pagedChats.filter((chat) => !pinnedChatSet.has(chat.id)),
    [pagedChats, pinnedChatSet]
  )
  const pageStartNumber = pagedChats.length === 0 ? 0 : pageStartIndex + 1
  const pageEndNumber = pageStartIndex + pagedChats.length
  const canLoadNextPage =
    currentPageSafe < totalPages ||
    (isServerPagedResult &&
      freshResults &&
      (serverChatData || []).length === CHAT_HISTORY_PAGE_SIZE)
  const hasMultiplePages =
    currentPageSafe > 1 || totalPages > 1 || canLoadNextPage
  const visibleChatIds = React.useMemo(
    () => Array.from(new Set(pagedChats.map((chat) => chat.id))),
    [pagedChats]
  )
  const currentPageAndFilter = React.useRef({
    page: currentPageSafe,
    filter: chatTypeFilter
  })
  currentPageAndFilter.current = {
    page: currentPageSafe,
    filter: chatTypeFilter
  }
  const visibleReceiptRef = React.useRef<VisibleServerChats | null>(null)
  const visibleReceipt = React.useMemo<VisibleServerChats | null>(() => {
    if (!freshResults || !historyServerScopeKey) return null
    const receipt: VisibleServerChats = {
      serverScopeKey: historyServerScopeKey,
      query: searchQuery.trim().toLowerCase(),
      ids: new Set(visibleChatIds),
      isCurrent: () =>
        visibleReceiptRef.current === receipt &&
        currentPageAndFilter.current.page === currentPageSafe &&
        currentPageAndFilter.current.filter === chatTypeFilter &&
        historyOwnerCurrent() &&
        useConnectionStore.getState().state.isConnected
    }
    return receipt
  }, [
    freshResults,
    historyServerScopeKey,
    historyOwnerCurrent,
    searchQuery,
    visibleChatIds,
    currentPageSafe,
    chatTypeFilter
  ])
  visibleReceiptRef.current = visibleReceipt
  React.useLayoutEffect(() => {
    visibleReceiptRef.current = visibleReceipt
    onVisibleChatsChange?.(visibleReceipt)
    return () => {
      visibleReceiptRef.current = null
    }
  }, [onVisibleChatsChange, visibleReceipt])
  const readOnlyNow = React.useRef(readOnly)
  readOnlyNow.current = readOnly
  // History refreshes retire the dispatch receipt and keep editors in this view.
  const historyView = React.useMemo(
    () => ({
      searchQuery, chatTypeFilter, currentPageSafe,
      historyOwnerKey, historyServerScopeKey, historyRequestScope,
      readOnly, restoreRevision, sourceSelectionRevision, chatDraftRevision
    }),
    [
      searchQuery, chatTypeFilter, currentPageSafe,
      historyOwnerKey, historyServerScopeKey, historyRequestScope,
      readOnly, restoreRevision, sourceSelectionRevision, chatDraftRevision
    ]
  )
  const historyViewRef = React.useRef<typeof historyView | null>(null)
  const managementAction = React.useRef<ServerHistoryAction | null>(null)
  const captureAction = React.useCallback(
    (ids: string[]): ServerHistoryAction | null => {
      const receipt = visibleReceiptRef.current
      if (
        readOnlyNow.current ||
        !historyRequestScope ||
        !receipt?.isCurrent() ||
        ids.length === 0 ||
        ids.some((id) => !receipt.ids.has(id))
      )
        return null
      const session = usePlaygroundSessionStore.getState()
      const draftRevision = useStoreMessageOption.getState().chatDraftRevision
      const isViewCurrent = () => {
        const current = usePlaygroundSessionStore.getState()
        return (
          historyViewRef.current === historyView &&
          !readOnlyNow.current &&
          historyOwnerCurrent() &&
          session.restoreRevision === current.restoreRevision &&
          session.sourceSelectionRevision === current.sourceSelectionRevision &&
          draftRevision === useStoreMessageOption.getState().chatDraftRevision
        )
      }
      return {
        serverScopeKey: receipt.serverScopeKey,
        requestScope: historyRequestScope,
        isCurrent: () => isViewCurrent() && receipt.isCurrent(),
        isViewCurrent
      }
    },
    [historyOwnerCurrent, historyRequestScope, historyView]
  )
  React.useLayoutEffect(() => {
    managementAction.current = null
    setOpenMenuFor(null)
    setBulkFolderPickerOpen(false)
    setFolderChatId(null)
    setBulkTagPickerOpen(false)
    setBulkDeleteConfirmation(null)
    setIsBulkDeleting(false)
  }, [
    visibleReceipt,
    readOnly,
    restoreRevision,
    sourceSelectionRevision,
    chatDraftRevision
  ])
  React.useLayoutEffect(() => {
    historyViewRef.current = historyView
    setRenamingChat(null)
    setEditingTopicChat(null)
    setSelectedChatIds([])
    return () => { historyViewRef.current = null }
  }, [historyView])
  // The Undo offer survives refetches and chat switches: it belongs to the
  // account that trashed the chats, and ends only when that account, the
  // server or read-only mode changes.
  React.useLayoutEffect(() => {
    dismissTrashUndo()
  }, [dismissTrashUndo, historyOwnerKey, historyServerScopeKey, readOnly])
  const visibleChatIdSet = React.useMemo(
    () => new Set(visibleChatIds),
    [visibleChatIds]
  )
  const chatById = React.useMemo(
    () => new Map(filteredChatsByType.map((chat) => [chat.id, chat])),
    [filteredChatsByType]
  )
  const selectedChats = React.useMemo(
    () =>
      selectedChatIds
        .map((id) => chatById.get(id))
        .filter(Boolean) as ServerChatHistoryItem[],
    [selectedChatIds, chatById]
  )
  const selectedConversationIds = React.useMemo(
    () => selectedChats.map((chat) => chat.id),
    [selectedChats]
  )
  const deleteServerChat = React.useCallback(
    async (
      chat: ServerChatHistoryItem,
      action: ServerHistoryAction,
      hardDelete = false
    ) => {
      if (!action.isCurrent()) throw new Error("server_history_action_expired")
      await tldwClient.deleteChat(chat.id, {
        requestScope: action.requestScope,
        scope: { type: "global" },
        expectedVersion: chat.version ?? undefined,
        ...(hardDelete ? { hardDelete: true } : {})
      })
      if (!action.isCurrent()) return
      const removed = await removeLocalCopyOfServerChat(
        chat.id,
        action.serverScopeKey,
        {
          scope: { type: "global" },
          validate_lease: action.isCurrent
        }
      )
      if (!removed && action.isCurrent())
        message.warning({
          key: "chat-device-copy-removal",
          content: t(
            "common:chatSidebar.deletedDeviceCopyRetained",
            "Removed from server history. A cached copy remains on this device because it could not be removed."
          )
        })
    },
    [message, t]
  )

  const { openBulkFolderPicker, openBulkTagPicker } =
    useBulkChatOperations({
      selectedConversationIds,
      folderApiAvailable,
      t,
      setBulkFolderPickerOpen,
      setBulkTagPickerOpen
    })

  React.useEffect(() => {
    setCurrentPage(1)
  }, [searchQuery, chatTypeFilter])

  React.useEffect(() => {
    setPageJumpValue(String(currentPageSafe))
  }, [currentPageSafe])

  const togglePinned = React.useCallback(
    (chatId: string) => {
      if (!captureAction([chatId])) return
      setPinnedChatIds((prev) => {
        const current = prev || []
        if (current.includes(chatId)) {
          return current.filter((id) => id !== chatId)
        }
        return [...current, chatId]
      })
    },
    [captureAction, setPinnedChatIds]
  )

  React.useEffect(() => {
    if (!selectionMode) {
      setSelectedChatIds((prev) => (prev.length === 0 ? prev : []))
      return
    }
    setSelectedChatIds((prev) => {
      const next = prev.filter((id) => visibleChatIdSet.has(id))
      if (
        next.length === prev.length &&
        next.every((id, idx) => id === prev[idx])
      ) {
        return prev
      }
      return next
    })
  }, [selectionMode, visibleChatIdSet])

  const handleCreateTable = React.useCallback(
    async (chat: ServerChatHistoryItem) => {
      const action = captureAction([chat.id])
      if (!action) return
      const isOptionsPage =
        typeof window !== "undefined" &&
        window.location.pathname.endsWith("options.html")
      const navigateFn = (
        window as Window & { __tldwNavigate?: (path: string) => void }
      ).__tldwNavigate

      try {
        await startCreateTableFromChat(
          {
            id: chat.id,
            title: chat.title,
            topic_label: chat.topic_label
          },
          {
            isOptionsPage,
            navigate: navigateFn,
            resetWizard,
            addSource,
            setWizardStep,
            queuePrefill: queueDataTablesPrefill,
            openOptionsPage: () =>
              openExtensionUrl("/options.html#/data-tables")
          }
        )
      } catch (error) {
        if (!action.isCurrent()) return
        console.error("[ServerChatList] Failed to start table creation", {
          error,
          chatId: chat.id
        })
        resetWizard()
        message.error(
          t("dataTables:createFromChatError", {
            defaultValue: "Failed to start table creation."
          })
        )
      }
    },
    [message, addSource, captureAction, openExtensionUrl, resetWizard, setWizardStep, t]
  )

  React.useEffect(() => {
    if (selectionMode) {
      setOpenMenuFor(null)
      return
    }
    setBulkFolderPickerOpen(false)
    setBulkTagPickerOpen(false)
    setBulkDeleteConfirmation(null)
  }, [selectionMode])

  const toggleChatSelected = React.useCallback(
    (chatId: string) => {
      if (!captureAction([chatId])) return
      setSelectedChatIds((prev) => {
        const next = new Set(prev)
        if (next.has(chatId)) {
          next.delete(chatId)
        } else {
          next.add(chatId)
        }
        return Array.from(next)
      })
    },
    [captureAction]
  )

  const handleSelectAllVisible = React.useCallback(() => {
    if (!captureAction(visibleChatIds)) return
    setSelectedChatIds(visibleChatIds)
  }, [captureAction, visibleChatIds])

  const clearSelection = React.useCallback(() => {
    setSelectedChatIds([])
  }, [])

  const handlePreviousPage = React.useCallback(() => {
    setCurrentPage((prev) => Math.max(1, prev - 1))
  }, [])

  const handleNextPage = React.useCallback(() => {
    if (canLoadNextPage) setCurrentPage((page) => page + 1)
  }, [canLoadNextPage])

  const handleJumpToPage = React.useCallback(() => {
    const nextPage = Number.parseInt(pageJumpValue, 10)
    if (!Number.isFinite(nextPage)) {
      setPageJumpValue(String(currentPageSafe))
      return
    }
    const clamped = Math.min(totalPages, Math.max(1, nextPage))
    setCurrentPage(clamped)
  }, [currentPageSafe, pageJumpValue, totalPages])

  const submitChatMetadata = React.useCallback(async (
    payload: UpdateChatRequestPayload,
    save: (payload: UpdateChatRequestPayload) => Promise<ServerChatSummary>,
    isEditorCurrent?: () => boolean
  ) => {
    const { action, chatId, data } = payload
    try {
      const updated = await save(payload)
      if (!action.isViewCurrent()) return false
      const state = useStoreMessageOption.getState()
      if (state.serverChatId === chatId &&
          (state.serverChatVersion == null || (updated.version ?? 0) >= state.serverChatVersion)) {
        if ("title" in data) {
          const title = updated.title || data.title
          state.setServerChatTitle(title)
          updatePageTitle(title)
        } else if ("topic_label" in data) {
          state.setServerChatTopic(updated.topic_label ?? data.topic_label)
        } else {
          state.setServerChatState(normalizeConversationState(updated.state ?? data.state))
        }
        state.setServerChatVersion(updated.version ?? null)
      }
      return true
    } catch (error) {
      if (action.isViewCurrent() && isEditorCurrent?.() !== false) {
        const field = "title" in data ? "title" : "topic_label" in data ? "topic" : "status"
        message.error(describeChatMetadataRequestError(error, t, field))
      }
      return false
    } finally {
      if (action.isViewCurrent()) invalidateServerChatHistory()
    }
  }, [message, invalidateServerChatHistory, t])

  const handleRenameSubmit = async () => {
    if (renameLoading) return
    if (!renamingChat) return
    const chat = chatById.get(renamingChat.id)
    const action = captureAction([renamingChat.id])
    if (!chat || !action) return

    const newTitle = renameValue.trim()
    if (!newTitle) {
      setRenameError(
        t("common:renameChatEmptyError", {
          defaultValue: "Title cannot be empty."
        })
      )
      return
    }

    setRenameError(null)
    const saved = await submitChatMetadata(
      {
        action,
        chatId: chat.id,
        data: { title: newTitle },
        expectedVersion: chat.version ?? null
      },
      renameChat,
      () => renamingChatRef.current === renamingChat
    )
    if (saved) setRenamingChat((editor) => editor === renamingChat ? null : editor)
  }

  const handleTopicSubmit = async () => {
    if (topicLoading) return
    if (!editingTopicChat) return
    const chat = chatById.get(editingTopicChat.id)
    const action = captureAction([editingTopicChat.id])
    if (!chat || !action) return

    const saved = await submitChatMetadata(
      {
        action,
        chatId: chat.id,
        data: { topic_label: topicValue.trim() || null },
        expectedVersion: chat.version ?? null
      },
      updateChatTopic,
      () => editingTopicChatRef.current === editingTopicChat
    )
    if (saved) setEditingTopicChat((editor) => editor === editingTopicChat ? null : editor)
  }

  const handleUpdateState = React.useCallback(
    (chat: ServerChatHistoryItem, nextState: ConversationState) => {
      const action = captureAction([chat.id])
      if (!action) return
      void submitChatMetadata(
        {
          action,
          chatId: chat.id,
          data: { state: nextState },
          expectedVersion: chat.version ?? null
        },
        updateChatMetadata
      )
    },
    [captureAction, submitChatMetadata, updateChatMetadata]
  )

  // An Undo that returns after the account changed must not re-pin, reopen or
  // report anything: those belong to the account that trashed the chats.
  const historyScopeKeyRef = React.useRef(historyServerScopeKey)
  historyScopeKeyRef.current = historyServerScopeKey
  const historyOwnerCurrentRef = React.useRef(historyOwnerCurrent)
  historyOwnerCurrentRef.current = historyOwnerCurrent
  const accountStillCurrent = React.useCallback(
    (action: ServerHistoryAction) =>
      historyScopeKeyRef.current === action.serverScopeKey &&
      historyOwnerCurrentRef.current(),
    []
  )
  const showTrashUndo = trashUndo.show
  const currentTrashUndo = trashUndo.current
  const offerTrashUndoRef = React.useRef<(target: TrashUndoTarget) => void>(() => undefined)
  const trashUndoTargetRef = React.useRef<TrashUndoTarget | null>(null)

  const getRestoreProgress = React.useCallback(
    (restored: number, total: number) =>
      t("common:chatSidebar.undoPartialRestored", {
        defaultValue: "Restored {{restored}} of {{total}} chats.",
        restored,
        total
      })
        .replace("{{restored}}", String(restored))
        .replace("{{total}}", String(total)),
    [t]
  )

  const reconcileTrashUndo = React.useCallback((
    action: ServerHistoryAction | undefined,
    settled: readonly ServerChatHistoryItem[],
    permanent = false
  ) => {
    const target = trashUndoTargetRef.current
    // A narrowed offer still belongs to the original Move to Trash action.
    if (!target || target.action !== action || !currentTrashUndo()) return
    const settledIds = new Set(settled.map((chat) => chat.id))
    const remaining = target.chats.filter((chat) => !settledIds.has(chat.id))
    const removedCount = target.chats.length - remaining.length
    if (removedCount === 0) return
    if (remaining.length === 0) {
      dismissTrashUndo()
      return
    }
    const restored = target.partial?.restored ?? 0
    const total = target.partial?.total ?? target.chats.length
    const partial = permanent
      ? (target.partial ? { restored, total: total - removedCount } : undefined)
      : { restored: restored + removedCount, total }
    offerTrashUndoRef.current({ ...target, chats: remaining, partial })
  }, [currentTrashUndo, dismissTrashUndo])

  // Undo right after Move to Trash restores the chats with the account that
  // trashed them, even though their rows have already left the visible list.
  // When only some come back, the offer is replaced by one for the rest.
  const undoMoveToTrash = React.useCallback(
    async (target: TrashUndoTarget): Promise<UndoOutcome> => {
      const { chats, action, pinnedIds, reopenChatId } = target
      const offer = currentTrashUndo()
      if (!offer) return false
      if (!accountStillCurrent(action)) {
        dismissTrashUndo()
        return false
      }
      const results = await Promise.allSettled(
        chats.map((chat) =>
          tldwClient.restoreChat(chat.id, {
            requestScope: action.requestScope,
            scope: { type: "global" }
          })
        )
      )
      if (!accountStillCurrent(action)) {
        if (currentTrashUndo() === offer) dismissTrashUndo()
        return false
      }
      const restored = chats.filter((_chat, index) => results[index]?.status === "fulfilled")
      const remaining = chats.filter((_chat, index) => results[index]?.status !== "fulfilled")
      if (restored.length > 0)
        void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
      if (currentTrashUndo() !== offer) {
        reconcileTrashUndo(action, restored)
        return false
      }
      const repinned = restored.map((chat) => chat.id).filter((id) => pinnedIds.has(id))
      if (repinned.length > 0)
        setPinnedChatIds((prev) => [
          ...(prev || []),
          ...repinned.filter((id) => !(prev || []).includes(id))
        ])
      // Reopen the chat that was open when it went to Trash, unless another
      // saved chat has been opened since.
      const reopen = restored.find((chat) => chat.id === reopenChatId)
      const openNow = useStoreMessageOption.getState().serverChatId
      if (reopen && (openNow == null || openNow === reopen.id)) selectServerChat(reopen)
      const total = target.partial?.total ?? chats.length
      if (remaining.length === 0) {
        const restoredText =
          total === 1
            ? t("common:chatRestored", { defaultValue: "Chat restored." })
            : t("sidepanel:multiSelect.restoreSuccess", { defaultValue: "Chats restored." })
        // The inline Undo status already announces this result.
        staticMessage.success(restoredText)
        return restoredText
      }
      const errors = results.flatMap((result) => result.status === "rejected" ? [result.reason] : [])
      const remainingTitle = remaining.length === 1 && total > 1 ? remaining[0].title : undefined
      const recovery = describeChatRestoreRequestErrors(errors, t, { title: remainingTitle, undo: true })
      if (restored.length === 0) throw new UndoOutcomeError(recovery)
      offerTrashUndoRef.current({
        ...target,
        chats: remaining,
        partial: { restored: (target.partial?.restored ?? 0) + restored.length, total, recovery }
      })
      return undefined
    },
    [accountStillCurrent, currentTrashUndo, dismissTrashUndo, queryClient, reconcileTrashUndo, selectServerChat, setPinnedChatIds, t]
  )

  const offerTrashUndo = React.useCallback(
    (target: TrashUndoTarget) => {
      const { chats, partial } = target
      const count = chats.length
      const title = chats[0]?.title?.trim()
      let offerMessage: string
      if (partial) {
        offerMessage = getRestoreProgress(partial.restored, partial.total)
      } else {
        offerMessage =
          count === 1 && title
            ? t("common:chatSidebar.movedChatToTrash", {
                defaultValue: 'Moved "{{title}}" to Trash.',
                title
              })
            : t("common:chatSidebar.movedChatsToTrash", {
                defaultValue: count === 1 ? "Moved {{count}} chat to Trash." : "Moved {{count}} chats to Trash.",
                count
              }).replace("{{count}}", String(count))
      }
      trashUndoTargetRef.current = target
      showTrashUndo({
        key: chats.map((chat) => chat.id).join(","),
        message: offerMessage,
        recoveryMessage: partial?.recovery,
        initiator: target.initiator,
        onUndo: () => undoMoveToTrash(target),
        secondaryAction: {
          label: t("common:chatSidebar.viewTrash", { defaultValue: "View Trash" }),
          onClick: () => {
            void setChatTypeFilter("trash")
          }
        }
      })
    },
    [getRestoreProgress, setChatTypeFilter, showTrashUndo, t, undoMoveToTrash]
  )
  offerTrashUndoRef.current = offerTrashUndo

  const handleMoveChatToTrash = React.useCallback(
    async (chat: ServerChatHistoryItem) => {
      // A soft delete happens at once and offers Undo (XP-17; #3101 decision 8).
      const initiator = typeof document === "undefined" ? null : document.activeElement
      const action = captureAction([chat.id])
      if (!action) return

      try {
        await deleteServerChat(chat, action)
      } catch (error) {
        if (action.isCurrent()) message.error(describeChatDeleteRequestErrors([error], t, { title: chat.title }))
        return
      }
      if (!action.isCurrent()) return
      const pinnedIds = new Set((pinnedChatIds || []).filter((id) => id === chat.id))
      setPinnedChatIds((prev) => (prev || []).filter((id) => id !== chat.id))
      void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
      setOpenMenuFor(null)
      const wasOpen = serverChatId === chat.id
      if (wasOpen) clearChat()
      offerTrashUndo({
        chats: [chat],
        action,
        pinnedIds,
        reopenChatId: wasOpen ? chat.id : null,
        initiator
      })
    },
    [
      captureAction,
      clearChat,
      deleteServerChat,
      message,
      offerTrashUndo,
      pinnedChatIds,
      queryClient,
      serverChatId,
      setPinnedChatIds,
      t
    ]
  )

  const handleRestoreChat = React.useCallback(
    async (chat: ServerChatHistoryItem) => {
      const action = captureAction([chat.id])
      if (!action) return
      const undoAction = trashUndoTargetRef.current?.action
      try {
        await tldwClient.restoreChat(chat.id, {
          requestScope: action.requestScope,
          scope: { type: "global" },
          expectedVersion: chat.version ?? undefined
        })
      } catch (error) {
        if (action.isCurrent()) {
          message.error(describeChatRestoreRequestErrors([error], t, { title: chat.title }))
        }
        return
      }
      if (!accountStillCurrent(action)) return
      if (action.isCurrent()) {
        message.success(
          t("common:chatRestored", {
            defaultValue: "Chat restored."
          })
        )
      }
      reconcileTrashUndo(undoAction, [chat])
      void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
    },
    [message, accountStillCurrent, captureAction, queryClient, reconcileTrashUndo, t]
  )

  const handleHardDeleteChat = React.useCallback(
    async (chat: ServerChatHistoryItem) => {
      const action = captureAction([chat.id])
      if (!action) return
      const ok = await confirmDanger({
        title: t("common:confirmTitle", { defaultValue: "Please confirm" }),
        content: t("common:deleteHistoryPermanentlyConfirmation", {
          defaultValue: "Delete this chat permanently? This cannot be undone."
        }),
        okText: t("common:deletePermanently", {
          defaultValue: "Delete permanently"
        }),
        cancelText: t("common:cancel", { defaultValue: "Cancel" })
      })
      if (!ok || !action.isCurrent()) return
      const undoAction = trashUndoTargetRef.current?.action

      try {
        await deleteServerChat(chat, action, true)
      } catch (error) {
        if (action.isCurrent()) {
          message.error(describeChatDeleteRequestErrors([error], t, { title: chat.title, permanent: true }))
        }
        return
      }
      if (!action.isCurrent()) return
      setPinnedChatIds((prev) => (prev || []).filter((id) => id !== chat.id))
      reconcileTrashUndo(undoAction, [chat], true)
      void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
      setOpenMenuFor(null)
      if (serverChatId === chat.id) clearChat()
      message.success(t("common:chatSidebar.permanentlyDeleted", { defaultValue: "Chat permanently deleted." }))
    },
    [
      captureAction,
      clearChat,
      deleteServerChat,
      message,
      confirmDanger,
      queryClient,
      reconcileTrashUndo,
      serverChatId,
      setPinnedChatIds
    ]
  )

  const handleOpenSettings = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      const receipt = visibleReceiptRef.current
      if (serverChatId !== chat.id) {
        if (selectServerChat(chat) === false) return
      }
      if (typeof window === "undefined") return
      if (openSettingsTimeoutRef.current !== null) {
        window.clearTimeout(openSettingsTimeoutRef.current)
      }
      openSettingsTimeoutRef.current = window.setTimeout(() => {
        if (
          !receipt?.isCurrent() ||
          useStoreMessageOption.getState().serverChatId !== chat.id
        )
          return
        window.dispatchEvent(new CustomEvent("tldw:open-model-settings"))
        openSettingsTimeoutRef.current = null
      }, 0)
    },
    [captureAction, selectServerChat, serverChatId]
  )

  React.useEffect(() => {
    return () => {
      if (openSettingsTimeoutRef.current !== null) {
        window.clearTimeout(openSettingsTimeoutRef.current)
        openSettingsTimeoutRef.current = null
      }
    }
  }, [])

  const handleRenameChat = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      setRenamingChat({ id: chat.id })
      setRenameValue(chat.title || "")
      setRenameError(null)
    },
    [captureAction]
  )

  const handleEditTopic = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      setEditingTopicChat({ id: chat.id })
      setTopicValue(chat.topic_label || "")
    },
    [captureAction]
  )

  const handleToggleManualUnread = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      toggleManualUnreadAction(attentionOwnerKey, {
        chatId: chat.id,
        source: "server",
        title:
          String(chat.title || "").trim() ||
          t("option:header.untitledChat", "Untitled"),
        capturedRevision:
          typeof chat.version === "number" && Number.isFinite(chat.version)
            ? chat.version
            : 1
      })
    },
    [attentionOwnerKey, captureAction, t, toggleManualUnreadAction]
  )

  const handleArchiveChat = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      archiveChatAction(attentionOwnerKey, chat.id)
      setOpenMenuFor(null)
      const noticeKey = `chat-archive-${chat.id}`
      const archived = t("common:chatSidebar.archivedNotice", { defaultValue: "Chat archived." })
      const undo = t("common:undo.action", { defaultValue: "Undo" })
      message.open({
        key: noticeKey,
        announcement: `${archived} ${undo}`,
        type: "info",
        duration: 6,
        content: (
          <span className="inline-flex items-center gap-2">
            <span>{archived}</span>
            <button
              type="button"
              onClick={() => {
                unarchiveChatAction(attentionOwnerKey, chat.id)
                message.destroy(noticeKey)
              }}
              className="rounded-lg px-1.5 py-0.5 text-xs font-semibold text-primaryStrong underline hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {undo}
            </button>
          </span>
        )
      })
    },
    [message, archiveChatAction, attentionOwnerKey, captureAction, t, unarchiveChatAction]
  )

  const handleUnarchiveChat = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (!captureAction([chat.id])) return
      unarchiveChatAction(attentionOwnerKey, chat.id)
      setOpenMenuFor(null)
      message.success(
        t("common:chatSidebar.unarchivedNotice", {
          defaultValue: "Chat restored from archive."
        })
      )
    },
    [message, attentionOwnerKey, captureAction, t, unarchiveChatAction]
  )

  const handleRowClick = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (
        !freshResults ||
        !historyOwnerCurrent() ||
        !useConnectionStore.getState().state.isConnected ||
        !visibleChatIdSet.has(chat.id)
      )
        return
      if (selectionMode) {
        toggleChatSelected(chat.id)
        return
      }
      if (isTrashView) return
      if (selectServerChat(chat) === false) return
      clearManualUnreadOnDeliberateVisit(
        attentionOwnerKey,
        chat.id,
        typeof chat.version === "number" && Number.isFinite(chat.version)
          ? chat.version
          : undefined
      )
      clearUnseenResult(attentionOwnerKey, chat.id)
      onConversationSelected?.()
    },
    [
      attentionOwnerKey,
      clearManualUnreadOnDeliberateVisit,
      clearUnseenResult,
      freshResults,
      historyOwnerCurrent,
      visibleChatIdSet,
      isTrashView,
      onConversationSelected,
      selectionMode,
      selectServerChat,
      toggleChatSelected
    ]
  )

  const selectionPropsForChat = React.useCallback(
    (chatId: string) =>
      selectionMode
        ? {
            selectionMode: true as const,
            isSelected: selectedChatIdSet.has(chatId),
            onToggleSelected: toggleChatSelected
          }
        : { selectionMode: false as const },
    [selectionMode, selectedChatIdSet, toggleChatSelected]
  )

  const openBulkHardDeleteConfirm = React.useCallback(() => {
    const action = captureAction(selectedConversationIds)
    if (!action) return
    setBulkDeleteConfirmation({ action, chats: selectedChats })
  }, [captureAction, selectedChats, selectedConversationIds])

  const handleBulkFolderPickerClose = React.useCallback(() => {
    setBulkFolderPickerOpen(false)
  }, [])

  // CS-09: export reads the saved chat from the server, so it works for chats
  // that have no copy on this device.
  const handleExportChat = React.useCallback(
    async (chat: ServerChatHistoryItem, format: TranscriptFormat) => {
      const action = captureAction([chat.id])
      if (!action) return
      await runChatExport({
        chatId: chat.id,
        t,
        requestScope: action.requestScope,
        isCurrent: action.isViewCurrent,
        announce,
        run: () => exportServerChat(chat.id, format, {
          title: chat.title,
          requestScope: action.requestScope,
          isCurrent: action.isViewCurrent
        })
      })
    },
    [announce, captureAction, t]
  )

  const handleEditFolders = React.useCallback(
    (chat: ServerChatHistoryItem) => {
      if (folderApiAvailable === false) {
        message.error(
          t(
            "sidepanel:folderPicker.notAvailable",
            "Folder organization is not available on this server"
          )
        )
        return
      }
      const action = captureAction([chat.id])
      if (!action) return
      managementAction.current = action
      setFolderChatId(chat.id)
    },
    [message, captureAction, folderApiAvailable, t]
  )

  const handleBulkTagPickerClose = React.useCallback(() => {
    setBulkTagPickerOpen(false)
  }, [])

  const handleBulkDeleteConfirmClose = React.useCallback(() => {
    setBulkDeleteConfirmation(null)
  }, [])

  const handleBulkRestore = React.useCallback(async () => {
    const action = captureAction(selectedConversationIds)
    if (!action) return
    const undoAction = trashUndoTargetRef.current?.action

    setIsBulkDeleting(true)
    try {
      const results = await Promise.allSettled(
        selectedChats.map((chat) =>
          tldwClient.restoreChat(chat.id, {
            requestScope: action.requestScope,
            scope: { type: "global" },
            expectedVersion: chat.version ?? undefined
          })
        )
      )
      if (!accountStillCurrent(action)) return
      const restored = selectedChats.filter((_chat, index) => results[index].status === "fulfilled")
      if (action.isCurrent()) {
        if (restored.length > 0) {
          const restoredIds = new Set(restored.map(({ id }) => id))
          setSelectedChatIds((current) => current.filter((id) => !restoredIds.has(id)))
        }
        const errors = results.flatMap((result) => result.status === "rejected" ? [result.reason] : [])
        if (errors.length === 0) {
          message.success(t("sidepanel:multiSelect.restoreSuccess", { defaultValue: "Chats restored." }))
        } else {
          const failedChat = errors.length === 1
            ? selectedChats.find((_chat, index) => results[index].status === "rejected")
            : undefined
          const recovery = describeChatRestoreRequestErrors(errors, t, { title: failedChat?.title })
          if (restored.length > 0) {
            message.warning(`${getRestoreProgress(restored.length, selectedChats.length)} ${recovery}`)
          } else {
            message.error(recovery)
          }
        }
      }
      if (restored.length > 0) {
        reconcileTrashUndo(undoAction, restored)
        void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
      }
    } finally {
      if (action.isCurrent()) setIsBulkDeleting(false)
    }
  }, [message, accountStillCurrent, captureAction, getRestoreProgress, queryClient, reconcileTrashUndo, selectedChats, selectedConversationIds, t])

  const handleBulkDelete = React.useCallback(async (
    target: BulkDeleteTarget,
    permanent: boolean,
    initiator?: Element | null
  ) => {
    const { action, chats } = target
    if (isBulkDeleting || chats.length === 0 || !action.isCurrent()) return
    const undoAction = trashUndoTargetRef.current?.action
    const targets = new Map(chats.map((chat) => [chat.id, chat]))

    setIsBulkDeleting(true)
    try {
      const result = await runBulkDelete({
        message,
        selectedConversationIds: Array.from(targets.keys()),
        deleteConversation: async (id) => {
          const chat = targets.get(id)
          if (!chat) throw new Error("server_history_action_expired")
          await deleteServerChat(chat, action, permanent)
        },
        t,
        isCurrent: action.isCurrent,
        permanent,
        quietSuccess: !permanent
      })
      if (!result || !action.isCurrent()) return
      const { deletedConversationIds } = result
      if (deletedConversationIds.size > 0) {
        const deleted = chats.filter((chat) => deletedConversationIds.has(chat.id))
        const pinnedIds = new Set((pinnedChatIds || []).filter((id) => deletedConversationIds.has(id)))
        setPinnedChatIds((prev) => (prev || []).filter((id) => !deletedConversationIds.has(id)))
        setSelectedChatIds((current) => current.filter((id) => !deletedConversationIds.has(id)))
        const openDeleted = serverChatId && deletedConversationIds.has(serverChatId) ? serverChatId : null
        if (openDeleted) clearChat()
        if (permanent) {
          reconcileTrashUndo(undoAction, deleted, true)
        } else {
          offerTrashUndo({ chats: deleted, action, pinnedIds, reopenChatId: openDeleted, initiator })
        }
      }
      setBulkDeleteConfirmation((current) => current === target ? null : current)
      void queryClient.invalidateQueries({ queryKey: ["serverChatHistory"] })
    } finally {
      if (action.isCurrent()) setIsBulkDeleting(false)
    }
  }, [message, clearChat, deleteServerChat, isBulkDeleting, offerTrashUndo, pinnedChatIds, queryClient, reconcileTrashUndo, serverChatId, setPinnedChatIds, t])

  // Moving chats to Trash happens at once and offers Undo (XP-17); only the
  // permanent delete in Trash still asks first.
  const moveSelectedToTrash = React.useCallback(() => {
    const initiator = typeof document === "undefined" ? null : document.activeElement
    const action = captureAction(selectedConversationIds)
    if (!action) return
    void handleBulkDelete({ action, chats: selectedChats }, false, initiator)
  }, [captureAction, handleBulkDelete, selectedChats, selectedConversationIds])

  const confirmedBulkDelete = selectionMode && isTrashView && bulkDeleteConfirmation &&
    bulkDeleteConfirmation.chats === selectedChats && bulkDeleteConfirmation.action.isCurrent()
    ? bulkDeleteConfirmation
    : null

  const listRootRef = React.useRef<HTMLDivElement>(null)
  // In the list's reading order, so keyboard users reach Undo where the chat was.
  const trashUndoBanner = (
    <InlineUndoBanner
      undo={trashUndo}
      testId="server-chat-undo"
      className="mx-2"
      onReturnFocus={() =>
        listRootRef.current
          ?.querySelector<HTMLElement>("button:not([disabled]), [href], input:not([disabled])")
          ?.focus()
      }
    />
  )

  const filterOptions = [
    {
      value: "all",
      label: t("common:chatSidebar.filter.allChats", {
        defaultValue: "All Chats"
      })
    },
    {
      value: "character",
      label: t("common:chatSidebar.filter.characterChats", {
        defaultValue: "Character Chats"
      })
    },
    {
      value: "non_character",
      label: t("common:chatSidebar.filter.nonCharacterChats", {
        defaultValue: "Non-Character Chats"
      })
    },
    {
      value: "archived",
      label: t("common:chatSidebar.filter.archived", {
        defaultValue: "Archived"
      })
    },
    {
      value: "trash",
      label: t("common:chatSidebar.filter.trash", {
        defaultValue: "Trash"
      })
    }
  ] satisfies { value: SidebarServerChatFilterValue; label: string }[]
  const activeFilter = filterOptions.find(option => option.value === chatTypeFilter && option.value !== "all")
  // Keep the focused selector mounted when a cleared filter brings back results.
  const filterControl = (
    <div key="chat-type-filter" className="px-2 pt-1">
      <label id={`${filterId}-label`} className="sr-only">
        {t("common:chatSidebar.filter.label", {
          defaultValue: "Chat type filter"
        })}
      </label>
      <Select<SidebarServerChatFilterValue>
        id={filterId}
        value={chatTypeFilter}
        onChange={(value) => {
          void setChatTypeFilter(value)
        }}
        size="small"
        className="w-full"
        aria-labelledby={`${filterId}-label`}
        options={filterOptions}
      />
      {activeFilter && (
        <WorkspaceFilterChips
          labels={[activeFilter.label]}
          onRemove={() => void setChatTypeFilter("all")}
          focusFilter={() => document.getElementById(filterId)?.focus()}
        />
      )}
      {density.toggle}
    </div>
  )
  const recoveryActions = (
    retry = () => {
      void refetch()
    }
  ) => (
    <div className="mt-2 flex flex-wrap gap-2">
      <button
        type="button"
        onClick={retry}
        className="rounded-lg border border-border px-3 py-2 text-sm focus-visible:ring-2 focus-visible:ring-focus">
        {t("common:retry", { defaultValue: "Retry" })}
      </button>
      {freshResults && canLoadNextPage && (
        <button
          type="button"
          onClick={handleNextPage}
          className="rounded-lg border border-border px-3 py-2 text-sm focus-visible:ring-2 focus-visible:ring-focus">
          {t("common:next", { defaultValue: "Next" })}
        </button>
      )}
      {currentPageSafe > 1 && (
        <button
          type="button"
          onClick={handlePreviousPage}
          className="rounded-lg border border-border px-3 py-2 text-sm focus-visible:ring-2 focus-visible:ring-focus">
          {t("common:previous", { defaultValue: "Previous" })}
        </button>
      )}
    </div>
  )
  // Today / This week / Older, newest first (CS-08).
  const pagedUnpinnedRecencyGroups = groupChatsByRecency(pagedUnpinnedChats)
  const renderServerChatRow = (chat: ServerChatHistoryItem) => (
    <ServerChatRow
      key={chat.id}
      chat={chat}
      compact={density.compact}
      showReference={pagedChats.some(
        (other) => other.id !== chat.id && other.title === chat.title
      )}
      isTrashView={isTrashView}
      isArchivedView={isArchivedView}
      isPinned={pinnedChatSet.has(chat.id)}
      isManualUnread={Boolean(manualUnreadMap[chat.id])}
      isActive={serverChatId === chat.id}
      readOnly={readOnly || !freshResults}
      disabled={!freshResults}
      openMenuFor={openMenuFor}
      setOpenMenuFor={setOpenMenuFor}
      onSelectChat={handleRowClick}
      onTogglePinned={togglePinned}
      onToggleManualUnread={handleToggleManualUnread}
      onArchiveChat={handleArchiveChat}
      onUnarchiveChat={handleUnarchiveChat}
      onOpenSettings={handleOpenSettings}
      onRenameChat={handleRenameChat}
      onCreateTable={handleCreateTable}
      onEditTopic={handleEditTopic}
      onExportChat={handleExportChat}
      onEditFolders={handleEditFolders}
      onDeleteChat={isTrashView ? handleHardDeleteChat : handleMoveChatToTrash}
      onRestoreChat={handleRestoreChat}
      onUpdateState={handleUpdateState}
      {...selectionPropsForChat(chat.id)}
      t={t}
    />
  )
  if (!ownerReady)
    return (
      <div
        className={cn("p-3 text-sm", className)}
        role={historyVerificationState === "error" ? "alert" : "status"}>
        {filterControl}
        {historyVerificationState === "error"
          ? t("common:chatSidebar.discovery.verifyError", {
              defaultValue: "Could not verify the account for Server history."
            })
          : t("common:chatSidebar.discovery.verifying", {
              defaultValue: "Verifying the account for Server history…"
            })}
        {historyVerificationState === "error" &&
          recoveryActions(retryHistoryVerification)}
      </div>
    )
  if (!isConnected)
    return (
      <div
        role="status"
        className={cn("p-3 text-sm text-text-muted", className)}>
        {filterControl}
        {t("common:chatSidebar.discovery.offline", {
          defaultValue:
            "Server history is offline. Owned cached copies remain available in On this device."
        })}
      </div>
    )
  if (!hasSearchQuery && !serverHistoryOverviewEnabled)
    return (
      <div className={cn("p-3 text-sm", className)}>
        {filterControl}
        {t("common:chatSidebar.loadServerChatsHint", {
          defaultValue:
            "Load server conversations on demand to keep the chat page lighter."
        })}
        <button
          type="button"
          data-testid="server-history-engage-button"
          onClick={() => markPanelEngaged("server-history")}
          className="rounded-lg border border-border px-3 py-2 text-sm">
          {t("common:chatSidebar.loadServerChats", {
            defaultValue: "Load conversations"
          })}
        </button>
      </div>
    )
  if (isLoading && !hasUsableData)
    return (
      <div
        role="status"
        aria-label={t("common:loading.title", "Loading…")}
        className={className}>
        {filterControl}
        <Skeleton active paragraph={{ rows: 4 }} />
      </div>
    )
  if (
    (sidebarRefreshState === "hard-error" ||
      sidebarRefreshState === "recoverable-error") &&
    serverChats.length === 0
  )
    return (
      <div role="alert" className={cn("p-3 text-sm", className)}>
        {filterControl}
        {t("common:chatSidebar.discovery.refreshError", {
          defaultValue:
            "Could not refresh Server history. Try again; cached copies remain in On this device."
        })}
        {recoveryActions()}
      </div>
    )
  if (orderedChats.length === 0)
    return (
      <div ref={listRootRef} className={cn("p-3 text-sm", className)}>
        {filterControl}
        {trashUndoBanner}
        <p role="status">
          {hasSearchQuery
            ? t("common:chatSidebar.noSearchMatches", {
                defaultValue: "No chats match “{{query}}”",
                query: searchQuery.trim()
              })
            : isTrashView
              ? t("common:chatSidebar.trashEmpty", {
                  defaultValue: "Trash is empty."
                })
              : isArchivedView
                ? t("common:chatSidebar.archiveEmpty", {
                    defaultValue: "No archived chats."
                  })
                : t("common:chatSidebar.noServerChats", {
                    defaultValue: "No server chats yet"
                  })}
        </p>
        {hasForeignScope && (
          <p role="alert">
            {t("common:chatSidebar.discovery.foreignScope", {
              defaultValue:
                "Some Server results were excluded because they belong to a different chat scope."
            })}
          </p>
        )}
        {hasSearchQuery && onClearSearch && (
          <button
            type="button"
            onClick={onClearSearch}
            className="mt-2 rounded-lg border border-border px-3 py-2 text-sm focus-visible:ring-2 focus-visible:ring-focus">
            {t("common:chatSidebar.clearSearch", { defaultValue: "Clear search" })}
          </button>
        )}
        {(currentPageSafe > 1 || canLoadNextPage) && recoveryActions()}
      </div>
    )

  return (
    <div
      ref={listRootRef}
      className={cn("flex flex-col gap-2", className)}
      aria-busy={isFetching}>
      {!freshResults && !isFetching && (
        <div role="alert" className="p-3 text-sm">
          {t("common:chatSidebar.discovery.refreshError", {
            defaultValue:
              "Could not refresh Server history. Try again; cached copies remain in On this device."
          })}
          {recoveryActions()}
        </div>
      )}
      {hasForeignScope && (
        <p role="alert" className="p-3 text-sm">
          {t("common:chatSidebar.discovery.foreignScope", {
            defaultValue:
              "Some Server results were excluded because they belong to a different chat scope."
          })}
        </p>
      )}
      {renamingChat && (
        <Modal
          title={t("common:renameChat", { defaultValue: "Rename chat" })}
          open
          destroyOnHidden
          onCancel={() => {
            setRenamingChat(null)
            setRenameValue("")
            setRenameError(null)
          }}
          onOk={handleRenameSubmit}
          confirmLoading={renameLoading}
          okButtonProps={{
            disabled: renameLoading || !freshResults || !visibleChatIdSet.has(renamingChat.id) || !renameValue.trim()
          }}>
          <Input
            autoFocus
            value={renameValue}
            onChange={(e) => {
              setRenameValue(e.target.value)
              if (renameError) {
                setRenameError(null)
              }
            }}
            onPressEnter={handleRenameSubmit}
            status={renameError ? "error" : undefined}
            disabled={renameLoading}
          />
          {renameError && (
            <div className="mt-1 text-xs text-danger">{renameError}</div>
          )}
        </Modal>
      )}
      {editingTopicChat && (
        <Modal
          title={t("playground:composer.topicPlaceholder", {
            defaultValue: "Topic label (optional)"
          })}
          open
          destroyOnHidden
          onCancel={() => {
            setEditingTopicChat(null)
            setTopicValue("")
          }}
          onOk={handleTopicSubmit}
          confirmLoading={topicLoading}
          okButtonProps={{ disabled: topicLoading || !freshResults || !visibleChatIdSet.has(editingTopicChat.id) }}>
          <Input
            autoFocus
            value={topicValue}
            onChange={(e) => setTopicValue(e.target.value)}
            onPressEnter={handleTopicSubmit}
            placeholder={t("playground:composer.topicPlaceholder", {
              defaultValue: "Topic label (optional)"
            })}
            disabled={topicLoading}
          />
        </Modal>
      )}
      {filterControl}
      {trashUndoBanner}
      {sidebarRefreshState === "recoverable-error" && isShowingStaleData && (
        <div className="mx-2 rounded-md border border-warn/30 bg-warn/10 px-3 py-2 text-xs text-text-subtle">
          {t("common:serverChatsShowingStaleData", {
            defaultValue:
              "Showing saved chats from the last successful refresh. Some recent changes may be missing."
          })}
        </div>
      )}
      {selectionMode && (
        <div className="sticky top-0 z-10 border-b border-border bg-surface2 px-2 py-2">
          <div className="flex items-center justify-between text-xs text-text-subtle">
            <span>
              {t("sidepanel:multiSelect.count", {
                defaultValue: "{{count}} selected",
                count: selectedChatIds.length
              })}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleSelectAllVisible}
                className="text-text-subtle hover:text-text"
                disabled={
                  readOnly || !freshResults || visibleChatIds.length === 0
                }>
                {t("sidepanel:multiSelect.selectAll", "Select all")}
              </button>
              <button
                type="button"
                onClick={clearSelection}
                className="text-text-subtle hover:text-text"
                disabled={
                  readOnly || !freshResults || selectedChatIds.length === 0
                }>
                {t("sidepanel:multiSelect.clear", "Clear")}
              </button>
            </div>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            {!isTrashView && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    const action = captureAction(selectedConversationIds)
                    if (action) {
                      managementAction.current = action
                      openBulkFolderPicker()
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2"
                  disabled={
                    readOnly || !freshResults || selectedChatIds.length === 0
                  }>
                  <FolderPlus className="size-3.5" />
                  {t("sidepanel:multiSelect.addToFolder", "Add to folders")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const action = captureAction(selectedConversationIds)
                    if (action) {
                      managementAction.current = action
                      openBulkTagPicker()
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2"
                  disabled={
                    readOnly || !freshResults || selectedChatIds.length === 0
                  }>
                  <Tag className="size-3.5" />
                  {t("sidepanel:multiSelect.addTags", "Add tags")}
                </button>
                <button
                  type="button"
                  onClick={moveSelectedToTrash}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs text-danger hover:bg-surface2"
                  disabled={
                    readOnly ||
                    !freshResults ||
                    selectedChatIds.length === 0 ||
                    isBulkDeleting
                  }>
                  <Trash2 className="size-3.5" />
                  {t("common:moveToTrash", "Move to trash")}
                </button>
              </>
            )}
            {isTrashView && (
              <>
                <button
                  type="button"
                  onClick={handleBulkRestore}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2"
                  disabled={
                    readOnly ||
                    !freshResults ||
                    selectedChatIds.length === 0 ||
                    isBulkDeleting
                  }>
                  <RotateCcw className="size-3.5" />
                  {t("common:restore", "Restore")}
                </button>
                <button
                  type="button"
                  onClick={openBulkHardDeleteConfirm}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-xs text-danger hover:bg-surface2"
                  disabled={
                    readOnly || !freshResults || selectedChatIds.length === 0 || isBulkDeleting
                  }>
                  <Trash2 className="size-3.5" />
                  {t("common:deletePermanently", "Delete permanently")}
                </button>
              </>
            )}
          </div>
        </div>
      )}
      {orderedChats.length === 0 ? (
        <div className="px-2 py-8">
          <Empty
            description={t("common:chatSidebar.noChatsForFilter", {
              defaultValue:
                chatTypeFilter === "character"
                  ? "No character chats found."
                  : chatTypeFilter === "non_character"
                    ? "No non-character chats found."
                    : chatTypeFilter === "trash"
                      ? "Trash is empty."
                      : "No chats found."
            })}
          />
        </div>
      ) : (
        <>
          {pagedPinnedChats.length > 0 && (
            <div className="mx-2 flex flex-col gap-0.5">
              <div className="px-2 py-1 text-xs font-semibold text-text-muted">
                {t("common:pinned", { defaultValue: "Pinned" })}
              </div>
              {pagedPinnedChats.map(renderServerChatRow)}
            </div>
          )}
          {pagedUnpinnedRecencyGroups.map(({ group, chats }, index) => (
            <div
              key={group}
              className={cn(
                "mx-2 flex flex-col gap-0.5",
                (pagedPinnedChats.length > 0 || index > 0) && "mt-3"
              )}>
              <div
                data-testid="server-chat-recency-group"
                className="px-2 py-1 text-xs font-semibold text-text-muted">
                {t(
                  CHAT_RECENCY_GROUP_LABELS[group].key,
                  CHAT_RECENCY_GROUP_LABELS[group].defaultLabel
                )}
              </div>
              {chats.map(renderServerChatRow)}
            </div>
          ))}
          {hasMultiplePages && (
            <div className="mt-3 border-t border-border px-2 pt-3">
              <div className="mb-2 text-xs text-text-subtle">
                {t("common:chatSidebar.paginationRange", {
                  defaultValue: "Showing {{start}}-{{end}} of {{total}} chats",
                  start: pageStartNumber,
                  end: pageEndNumber,
                  total: totalChatCount
                })}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handlePreviousPage}
                  disabled={currentPageSafe <= 1}
                  className="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50">
                  {t("common:previous", { defaultValue: "Previous" })}
                </button>
                <button
                  type="button"
                  onClick={handleNextPage}
                  disabled={!canLoadNextPage || isFetching}
                  className="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50">
                  {t("common:next", { defaultValue: "Next" })}
                </button>
                <span className="text-xs text-text-subtle">
                  {t("common:chatSidebar.discovery.page", {
                    defaultValue: "Page {{page}}",
                    page: currentPageSafe
                  })}
                </span>
                <Input
                  value={pageJumpValue}
                  onChange={(event) => setPageJumpValue(event.target.value)}
                  onPressEnter={handleJumpToPage}
                  size="small"
                  className="w-16"
                  inputMode="numeric"
                  aria-label={t("common:chatSidebar.pageNumber", {
                    defaultValue: "Page number"
                  })}
                />
                <button
                  type="button"
                  onClick={handleJumpToPage}
                  className="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-surface2">
                  {t("common:go", { defaultValue: "Go" })}
                </button>
              </div>
            </div>
          )}
        </>
      )}
      <React.Suspense fallback={null}>
        {bulkFolderPickerOpen && managementAction.current?.isCurrent() && (
          <BulkFolderPickerModal
            open={bulkFolderPickerOpen}
            operation={managementAction.current}
            conversationIds={selectedConversationIds}
            onClose={handleBulkFolderPickerClose}
            onSuccess={clearSelection}
          />
        )}
        {folderChatId && managementAction.current?.isCurrent() && (
          <FolderPickerModal
            open
            conversationId={folderChatId}
            operation={managementAction.current}
            onClose={() => setFolderChatId(null)}
          />
        )}
        {bulkTagPickerOpen && managementAction.current?.isCurrent() && (
          <BulkTagPickerModal
            open={bulkTagPickerOpen}
            operation={managementAction.current}
            conversationIds={selectedConversationIds}
            onClose={handleBulkTagPickerClose}
            onSuccess={clearSelection}
          />
        )}
      </React.Suspense>
      <Modal
        open={confirmedBulkDelete !== null}
        onCancel={handleBulkDeleteConfirmClose}
        onOk={() => {
          if (confirmedBulkDelete) void handleBulkDelete(confirmedBulkDelete, true)
        }}
        okText={t("common:deletePermanently", "Delete permanently")}
        cancelText={t("common:cancel", "Cancel")}
        okButtonProps={{ danger: true, loading: isBulkDeleting }}
        title={t(
          "sidepanel:multiSelect.deletePermanentConfirmTitle",
          "Delete selected chats permanently?"
        )}
        destroyOnHidden>
        {/* Only a permanent delete asks first; Move to trash offers Undo (XP-17). */}
        <p>
          {t(
            "sidepanel:multiSelect.deletePermanentConfirmBody",
            "This will permanently delete the selected chats and cannot be undone."
          )}
        </p>
      </Modal>
    </div>
  )
}

export default ServerChatList
