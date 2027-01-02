import React, { useState, useMemo } from "react"
import { useWorkspaceSearchInput } from "@/hooks/useWorkspaceSearchInput"
import { useNavigate, useLocation } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { Input, Tooltip, Radio, type InputRef } from "antd"
import {
  Plus,
  Search,
  Settings,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CheckSquare
} from "lucide-react"
import {
  SIDEBAR_ACTIVE_TAB_SETTING,
  SIDEBAR_RECENT_COLLAPSED_SETTING,
  SIDEBAR_SHORTCUTS_COLLAPSED_SETTING,
  SIDEBAR_SHORTCUT_SELECTION_SETTING
} from "@/services/settings/ui-settings"
import { WorkspaceNewMenu } from "./WorkspaceNewMenu"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"
import { buildNewNotePath } from "@/routes/hooks/useNotesRouteAddress"
import { normalizeRoutePath } from "@/routes/route-path-normalization"
import { useSetting } from "@/hooks/useSetting"

import { useDebounce } from "@/hooks/useDebounce"
import {
  SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE,
  useServerChatHistory
} from "@/hooks/useServerChatHistory"
import { useChatDraftOwner } from "@/hooks/useChatDraftOwner"
import type { VisibleServerChats } from "@/db/dexie/chat"
import { useClearChat } from "@/hooks/chat/useClearChat"
import { useShallow } from "zustand/react/shallow"
import { useFolderStore } from "@/store/folder"
import { useStoreMessageOption } from "@/store/option"
import { useRouteTransitionStore } from "@/store/route-transition"
import {
  shouldEnableOptionalResource,
  useChatSurfaceCoordinatorStore
} from "@/store/chat-surface-coordinator"
import { cn } from "@/libs/utils"
import { isMainChatRoute } from "@/components/Layouts/header-action-policy"
import { focusRing } from "@/styles/tokens/focus"
import { requestQuickIngestOpen } from "@/utils/quick-ingest-open"
import { useWorkspaceListDensity } from "./WorkspaceListDensity"
import { ServerChatList } from "./ChatSidebar/ServerChatList"
import { LocalChatList } from "./ChatSidebar/LocalChatList"
import { FolderChatList } from "./ChatSidebar/FolderChatList"
import { NeedsAttentionSection } from "./ChatSidebar/NeedsAttentionSection"
import {
  projectAttentionQueue,
  resolveAttentionRoute,
  useChatAttentionStore,
  type ChatAttentionItem
} from "@/store/chat-attention"
import { useACPSessionsStore } from "@/store/acp-sessions"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import {
  serverChatSaveStatusStore,
  toServerChatSaveStatus
} from "@/store/server-chat-save-status"
import {
  normalizeSidebarShortcutSelection,
  type SidebarShortcutAction
} from "./ChatSidebar/shortcut-actions"
import { isSidebarShortcutRouteActive } from "./ChatSidebar/shortcut-active"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { QuickChatHelperButton } from "@/components/Common/QuickChatHelper"
import { NotesDockButton } from "@/components/Common/NotesDock"

interface ChatSidebarProps {
  /** Whether sidebar is collapsed */
  collapsed?: boolean
  /** Toggle collapsed state */
  onToggleCollapse?: () => void
  /** Additional class names */
  className?: string
  /** Monotonic signal from parent layouts when the sidebar should reset open state */
  openResetKey?: number
  /** Close the drawer after a conversation selection or workspace creation request. */
  onConversationSelected?: () => void
  runAfterDrawerClose?: (start: () => void) => void
}

type SidebarTab = "all" | "server" | "local" | "folders"

export function ChatSidebar({
  collapsed = false,
  onToggleCollapse,
  className,
  openResetKey,
  runAfterDrawerClose,
  onConversationSelected
}: ChatSidebarProps) {
  const { t } = useTranslation(["common", "sidepanel", "option", "settings"])
  // Lets the collapse toggles point at the sidebar they control (AX-15).
  const sidebarId = React.useId()
  const navigate = useNavigate()
  const location = useLocation()
  const [searchQuery, setSearchQuery] = useState("")
  const hasSearchQuery = searchQuery.trim().length > 0
  const debouncedSearchQuery = useDebounce(searchQuery, 300)
  const [selectionMode, setSelectionMode] = useState(false)
  const [recentCollapsed, setRecentCollapsed, recentPreference] = useSetting(
    SIDEBAR_RECENT_COLLAPSED_SETTING
  )
  // Read the saved source before starting any source-specific list.
  const [savedTab, setCurrentTab, tabPreference] = useSetting(SIDEBAR_ACTIVE_TAB_SETTING)
  const tabReady = tabPreference?.isLoading !== true
  const currentTab: SidebarTab = savedTab === "folders" && hasSearchQuery ? "all" : savedTab
  const [visibleServerChats, setVisibleServerChats] = useState<VisibleServerChats | null>(null)
  const readOwner = useChatDraftOwner(() => setVisibleServerChats(null))
  const ownerReady = readOwner.verificationState === "ready" && !!readOwner.ownerKey && !!readOwner.requestScope && readOwner.isCurrent()
  const historyOwner = React.useMemo(() => ownerReady ? {
    key: readOwner.ownerKey!, requestScope: readOwner.requestScope!, isCurrent: readOwner.isCurrent
  } : undefined, [ownerReady, readOwner.ownerKey, readOwner.requestScope, readOwner.isCurrent])

  const collapseToggle = React.useRef<HTMLButtonElement | null>(null)
  const restoreToggleFocus = React.useRef(false)
  const setCollapseToggle = React.useCallback((button: HTMLButtonElement | null) => {
    // The rail and panel render different buttons for the same control.
    if (button === null) {
      restoreToggleFocus.current = collapseToggle.current !== null &&
        document.activeElement === collapseToggle.current
    } else if (restoreToggleFocus.current) {
      restoreToggleFocus.current = false
      if (document.activeElement === document.body) button.focus()
    }
    collapseToggle.current = button
  }, [])

  const searchInput = React.useRef<InputRef>(null)
  const focusSearchOnOpen = React.useRef<{
    location: typeof location
    initiator: HTMLButtonElement
  } | null>(null)
  React.useLayoutEffect(() => {
    const requested = focusSearchOnOpen.current
    if (!requested) return
    if (collapsed || requested.location !== location) {
      focusSearchOnOpen.current = null
      return
    }
    if (!tabReady) return
    focusSearchOnOpen.current = null
    const active = document.activeElement
    // A newer connected control owns focus; consume the old request quietly.
    if (active !== document.body && active?.isConnected &&
        active !== requested.initiator && active !== searchInput.current?.input) return
    searchInput.current?.focus()
  }, [collapsed, location, tabReady])
  const recentHistoryVisible = tabReady && (hasSearchQuery ||
    (recentPreference?.isLoading !== true && !recentCollapsed))

  const [shortcutsCollapsed, setShortcutsCollapsed] = useSetting(
    SIDEBAR_SHORTCUTS_COLLAPSED_SETTING
  )
  const showShortcuts = shortcutsCollapsed !== true
  const [shortcutSelection] = useSetting(SIDEBAR_SHORTCUT_SELECTION_SETTING)
  const setPanelVisible = useChatSurfaceCoordinatorStore(
    (state) => state.setPanelVisible
  )
  const markPanelEngaged = useChatSurfaceCoordinatorStore(
    (state) => state.markPanelEngaged
  )
  const serverHistoryOverviewEnabled = useChatSurfaceCoordinatorStore(
    (state) => shouldEnableOptionalResource(state, "server-history")
  )
  // Global chat history stays out of workspace chat and other surfaces.
  const showChatList = isMainChatRoute(location.pathname, location.search)
  const serverHistoryPanelVisible = showChatList &&
    !collapsed && recentHistoryVisible && (currentTab === "server" || currentTab === "all")

  const clearChat = useClearChat()
  const temporaryChat = useStoreMessageOption((state) => state.temporaryChat)
  const activeStreaming = useStoreMessageOption((state) => state.streaming)
  const activeServerChatId = useStoreMessageOption((state) => state.serverChatId)
  const activeHistoryId = useStoreMessageOption((state) => state.historyId)
  const activeServerChatTitle = useStoreMessageOption(
    (state) => state.serverChatTitle
  )
  const startRouteTransition = useRouteTransitionStore((state) => state.start)

  const attentionOwnerKey = readOwner.ownerKey || "default"
  const manualUnreadById = useChatAttentionStore(
    (state) => state.manualUnreadByOwner[attentionOwnerKey]
  )
  const unseenResultById = useChatAttentionStore(
    (state) => state.unseenResultByOwner[attentionOwnerKey]
  )
  const clearManualUnreadOnDeliberateVisit = useChatAttentionStore(
    (state) => state.clearManualUnreadOnDeliberateVisit
  )
  const clearUnseenResult = useChatAttentionStore(
    (state) => state.clearUnseenResult
  )
  const acpSessionsMap = useACPSessionsStore((state) => state.sessions)
  const workbenchRunsBySessionId = useAgentWorkbenchStore((state) => state.runsBySessionId)
  const fleetByParentSessionId = useAgentWorkbenchStore((state) => state.fleetByParentSessionId)
  const [saveStatusEntries, setSaveStatusEntries] = React.useState(
    () => serverChatSaveStatusStore.getState().entries
  )
  React.useEffect(() => {
    return serverChatSaveStatusStore.subscribe((state) => {
      setSaveStatusEntries(state.entries)
    })
  }, [])

  const attentionItems = useMemo(() => {
    const failedServerChatIds = Object.entries(saveStatusEntries)
      .filter(([, entry]) => toServerChatSaveStatus(entry) === "failed")
      .map(([chatId]) => ({
        chatId,
        title:
          chatId === activeServerChatId && activeServerChatTitle
            ? activeServerChatTitle
            : undefined
      }))

    const acpSessions = Object.values(acpSessionsMap || {}).map((session) => ({
      sessionId: session.id,
      title: session.name || session.agentType || undefined,
      state: session.state,
      updatedAt: session.updatedAt
    }))

    const agentRuns = [
      ...Object.values(workbenchRunsBySessionId || {}).map((run) => ({
        sessionId: run.sessionId,
        conversationId: run.conversationId ?? null,
        title: run.title,
        state: run.state,
        pendingPermissionsCount: run.pendingPermissions.length,
        pendingAskUserCount: run.pendingAskUsers.length,
        updatedAt: run.updatedAt,
        isFleetChild: run.isFleetChild,
        parentSessionId: run.parentSessionId ?? null,
      })),
      ...Object.entries(fleetByParentSessionId || {}).flatMap(([parentId, children]) =>
        children
          .filter((child) => child.status === "running" || child.status === "failed")
          .map((child) => ({
            sessionId: child.child_session_id,
            conversationId: workbenchRunsBySessionId[parentId]?.conversationId ?? null,
            title: child.label || child.child_id,
            state: child.status,
            updatedAt: child.created_at,
            isFleetChild: true,
            parentSessionId: parentId,
          }))
      ),
    ]

    const runningChats =
      activeStreaming && !location.pathname.startsWith("/chat")
        ? [
            {
              chatId: activeServerChatId || activeHistoryId || "active-chat",
              source: (activeServerChatId ? "server" : "local") as
                | "server"
                | "local",
              title: activeServerChatTitle || undefined
            }
          ]
        : []

    return projectAttentionQueue({
      ownerKey: attentionOwnerKey,
      acpSessions,
      agentRuns,
      failedServerChatIds,
      runningChats,
      unseenResults: Object.values(unseenResultById || {}),
      manualUnread: Object.values(manualUnreadById || {})
    })
  }, [
    acpSessionsMap,
    activeHistoryId,
    activeServerChatId,
    activeServerChatTitle,
    activeStreaming,
    attentionOwnerKey,
    fleetByParentSessionId,
    location.pathname,
    manualUnreadById,
    saveStatusEntries,
    unseenResultById,
    workbenchRunsBySessionId,
  ])

  const handleSelectAttentionItem = React.useCallback(
    (item: ChatAttentionItem) => {
      if (item.targetKind === "acp") {
        const targetRoute = resolveAttentionRoute(item) || `/chat?session=${encodeURIComponent(item.id)}`
        navigate(targetRoute)
        onConversationSelected?.()
        return
      }
      if (item.targetKind === "server") {
        if (!location.pathname.startsWith("/chat")) {
          navigate(`/chat?chat=${encodeURIComponent(item.id)}`)
        } else if (typeof window !== "undefined") {
          window.dispatchEvent(
            new CustomEvent("tldw:open-server-chat", {
              detail: { chatId: item.id }
            })
          )
        }
      } else if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("tldw:open-history", {
            detail: { historyId: item.id }
          })
        )
      }
      clearManualUnreadOnDeliberateVisit(
        attentionOwnerKey,
        item.id,
        item.capturedRevision
      )
      clearUnseenResult(attentionOwnerKey, item.id)
      onConversationSelected?.()
    },
    [
      attentionOwnerKey,
      clearManualUnreadOnDeliberateVisit,
      clearUnseenResult,
      location.pathname,
      navigate,
      onConversationSelected
    ]
  )

  const handleDismissAttentionItem = React.useCallback(
    (item: ChatAttentionItem) => {
      if (item.kind === "manual_unread") {
        clearManualUnreadOnDeliberateVisit(
          attentionOwnerKey,
          item.id,
          item.capturedRevision
        )
      } else if (item.kind === "unseen_result") {
        clearUnseenResult(attentionOwnerKey, item.id)
      }
    },
    [attentionOwnerKey, clearManualUnreadOnDeliberateVisit, clearUnseenResult]
  )

  // Count only the verified view's successful server folder snapshot.
  const folderData = useFolderStore(useShallow(state => ({
    folders: state.folders, keywords: state.keywords, folderKeywordLinks: state.folderKeywordLinks,
    conversationKeywordLinks: state.conversationKeywordLinks, serverDataScope: state.serverDataScope,
    isLoading: state.isLoading, error: state.error, folderApiAvailable: state.folderApiAvailable,
    getConversationsForFolder: state.getConversationsForFolder
  })))
  const folderConversationCount = useMemo(() => {
    if (!ownerReady || folderData.serverDataScope?.requestScope !== historyOwner?.requestScope ||
      !folderData.serverDataScope?.isCurrent() || folderData.isLoading || folderData.error ||
      folderData.folderApiAvailable !== true) return 0
    return new Set(folderData.folders.filter(folder => !folder.deleted)
      .flatMap(folder => folderData.getConversationsForFolder(folder.id))).size
  }, [folderData, ownerReady, historyOwner])

  // Server chat count for tab badge
  const { total: serverChatCount = 0 } = useServerChatHistory("", {
    enabled: ownerReady && serverHistoryPanelVisible && serverHistoryOverviewEnabled,
    owner: historyOwner,
    scope: {type:"global"},
    mode: "overview",
    page: 1,
    limit: SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE,
    filterMode: "all"
  })

  const sidebarShortcuts = useMemo(
    () => normalizeSidebarShortcutSelection(shortcutSelection),
    [shortcutSelection]
  )

  const handleShortcutAction = (item: SidebarShortcutAction) => {
    if (item.kind === "event") {
      if (item.eventName === "tldw:open-quick-ingest") {
        handleIngest()
        return
      }
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent(item.eventName))
      }
      return
    }
    navigateWithLoading(item.path)
  }

  const isShortcutRouteActive = React.useCallback(
    (item: SidebarShortcutAction) =>
      item.kind === "route" &&
      isSidebarShortcutRouteActive(item.path, location.pathname),
    [location.pathname]
  )

  const renderShortcutIcon = (item: SidebarShortcutAction) => {
    const isActive = isShortcutRouteActive(item)
    return (
      <Tooltip key={item.id} title={t(item.labelKey, item.labelDefault)} placement="right">
        <button
          aria-label={t(item.labelKey, item.labelDefault)}
          aria-current={isActive ? "page" : undefined}
          onClick={() => handleShortcutAction(item)}
          data-testid={`chat-sidebar-shortcut-${item.id}`}
          className={cn(
            "p-2 rounded-lg",
            focusRing.inset,
            isActive
              ? "border border-border bg-surface text-text"
              : "text-text-muted hover:bg-surface hover:text-text"
          )}
        >
          <item.icon className="size-4" />
        </button>
      </Tooltip>
    )
  }

  const renderSidebarShortcut = (item: SidebarShortcutAction) => {
    const isActive = isShortcutRouteActive(item)
    return (
      <button
        key={item.id}
        onClick={() => handleShortcutAction(item)}
        aria-current={isActive ? "page" : undefined}
        data-testid={`chat-sidebar-shortcut-${item.id}`}
        className={cn(
          "flex items-center gap-2 w-full px-2 py-2 rounded-lg text-sm",
          focusRingClasses,
          isActive
            ? "border border-border bg-surface text-text"
            : "text-text-muted hover:bg-surface hover:text-text"
        )}
      >
        <item.icon className="size-4" />
        <span>{t(item.labelKey, item.labelDefault)}</span>
      </button>
    )
  }

  const searchField = useWorkspaceSearchInput(searchQuery, nextValue => {
    if (currentTab !== "local" && nextValue.trim().length > 0) {
      markPanelEngaged("server-history")
    }
    setSearchQuery(nextValue)
  })

  const handleNewChat = () => {
    clearChat()
  }

  const handleIngest = () => {
    requestQuickIngestOpen()
  }

  const navigateWithLoading = React.useCallback(
    (path: string) => {
      if (path === location.pathname) {
        return
      }
      startRouteTransition(path)
      navigate(path)
    },
    [location.pathname, navigate, startRouteTransition]
  )

  // Reopening resets transient management, not explicit expansion preferences.
  React.useEffect(() => {
    setSelectionMode(false)
  }, [collapsed, openResetKey])

  React.useEffect(() => {
    if ((currentTab !== "server" && currentTab !== "all" || temporaryChat || !showChatList) && selectionMode) {
      setSelectionMode(false)
    }
  }, [currentTab, selectionMode, showChatList, temporaryChat])

  React.useEffect(() => {
    setPanelVisible("server-history", serverHistoryPanelVisible)

    return () => {
      setPanelVisible("server-history", false)
    }
  }, [serverHistoryPanelVisible, setPanelVisible])

  React.useEffect(() => {
    if (serverHistoryPanelVisible) {
      markPanelEngaged("server-history")
    }
  }, [markPanelEngaged, serverHistoryPanelVisible])

  // Build tab options with counts
  const tabOptions: Array<{ value: SidebarTab; label: string }> = [
    { value: "all", label: t("common:chatSidebar.tabs.all", "All") },
    {
      value: 'server',
      label:
        ownerReady && serverChatCount > 0
          ? t('common:chatSidebar.tabs.serverTotal', 'Server ({{count}} total)', {
              count: serverChatCount,
            })
          : t('common:chatSidebar.tabs.server', 'Server'),
    },
    {
      value: "local",
      label: t("common:chatSidebar.tabs.local", "On this device")
    },
    {
      value: 'folders',
      label:
        folderConversationCount > 0
          ? t(
              'common:chatSidebar.tabs.foldersChats',
              'Folders ({count, plural, one {# chat} other {# chats}})',
              { count: folderConversationCount }
            )
          : t('common:chatSidebar.tabs.folders', 'Folders'),
    },
  ];
  const hostedMode = isHostedTldwDeployment();
  const settingsDestination = hostedMode ? "/account" : "/settings";
  const settingsShortcutActive = isSidebarShortcutRouteActive(settingsDestination, location.pathname);
  const focusRingClasses =
    "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
  const recentConversationsExpanded = recentHistoryVisible
  const toggleRecentConversations = React.useCallback(() => {
    if (recentConversationsExpanded) {
      setSearchQuery("")
      setSelectionMode(false)
      void setRecentCollapsed(true)
    } else {
      void setRecentCollapsed(false)
      if (currentTab === "server") markPanelEngaged("server-history")
    }
  }, [currentTab, markPanelEngaged, recentConversationsExpanded, setRecentCollapsed])

  // Off /chat the sidebar is only the app menu: its landmark, heading and
  // section toggle share one name (XP-11).
  const menuLabel = t("common:chatSidebar.menuTitle", "Menu")
  // A landmark, so screen-reader users can jump to chat history (AX-14).
  const historyLandmarkLabel = showChatList
    ? t("common:chatSidebar.historyLandmark", "Chat history")
    : menuLabel
  const navigationSectionLabel = showChatList
    ? t("common:chatSidebar.navigation", "Navigation")
    : menuLabel

  const density = useWorkspaceListDensity()
  const [newMenuEnabled] = useFeatureFlag(FEATURE_FLAGS.WORKSPACE_NEW_MENU)
  const notesFirst = normalizeRoutePath(location.pathname) === "/notes"
  const newMenu = newMenuEnabled && (notesFirst || showChatList) ? (
    <WorkspaceNewMenu
      key={location.pathname}
      collapsed={collapsed}
      notesFirst={notesFirst}
      onDismissDrawer={runAfterDrawerClose ? onToggleCollapse : undefined}
      onNewNote={() => {
        const start = () => navigate(buildNewNotePath())
        if (runAfterDrawerClose) return runAfterDrawerClose(start)
        start()
        onConversationSelected?.()
      }}
      onNewChat={() => {
        if (notesFirst && runAfterDrawerClose) return runAfterDrawerClose(() => clearChat())
        if (clearChat()) onConversationSelected?.()
      }}
    />
  ) : null

  // Collapsed view - just icons
  if (collapsed) {
    const pinnedShortcuts = sidebarShortcuts.filter(({ id }) =>
      id === "media" || id === "research-workspace"
    )

    return (
      <nav
        aria-label={historyLandmarkLabel}
        id={sidebarId}
        data-testid="chat-sidebar"
        data-chat-sidebar
        className={cn(
          "flex flex-col h-dvh items-center py-4 gap-2 w-12 overflow-x-hidden overflow-y-auto no-scrollbar border-r border-border bg-surface2",
          className
        )}
      >
        <Tooltip
          title={t("common:chatSidebar.expand", "Expand sidebar")}
          placement="right"
        >
          <button
            aria-label={t("common:chatSidebar.expand", "Expand sidebar")}
            aria-expanded={false}
            aria-controls={sidebarId}
            ref={setCollapseToggle}
            data-testid="chat-sidebar-toggle"
            onClick={onToggleCollapse}
            className={cn(
              "p-2 rounded-lg text-text-muted hover:bg-surface hover:text-text",
              focusRingClasses
            )}
          >
            <ChevronRight className="size-4" />
          </button>
        </Tooltip>

        <div className="h-px w-6 bg-border my-2" />

        {newMenu}
        {showChatList && (
          <>
            {!newMenuEnabled && (
              <Tooltip
                title={t("common:chatSidebar.newChat", "New Chat")}
                placement="right"
              >
                <button
                  aria-label={t("common:chatSidebar.newChat", "New Chat")}
                  data-testid="chat-sidebar-new-chat"
                  onClick={handleNewChat}
                  className={cn(
                    "p-2 rounded-lg text-text-muted hover:bg-surface hover:text-primary",
                    focusRingClasses
                  )}
                >
                  <Plus className="size-4" />
                </button>
              </Tooltip>
            )}

            <div className="h-px w-6 bg-border my-2" />

            <Tooltip title={t("common:chatSidebar.findConversations", "Find chats")} placement="right">
              <button
                type="button"
                aria-label={t("common:chatSidebar.findConversations", "Find chats")}
                onClick={(event) => {
                  focusSearchOnOpen.current = { location, initiator: event.currentTarget }
                  event.currentTarget.focus()
                  onToggleCollapse?.()
                }}
                className={cn("p-2 rounded-lg text-text-muted hover:bg-surface hover:text-text", focusRingClasses)}
              >
                <Search aria-hidden="true" className="size-4" />
              </button>
            </Tooltip>
          </>
        )}

        {pinnedShortcuts.map(renderShortcutIcon)}

        <div className={cn(
          "flex flex-1 w-full flex-col items-center gap-2 overflow-y-auto overflow-x-hidden px-1 [scrollbar-width:thin]",
          sidebarShortcuts.length > pinnedShortcuts.length ? "min-h-10" : "min-h-0"
        )}>
          {sidebarShortcuts
            .filter((item) => !pinnedShortcuts.includes(item))
            .map(renderShortcutIcon)}
        </div>

        <div className="flex shrink-0 flex-col items-center gap-2">
          <NotesDockButton
            appearance="ghost"
            tooltipPlacement="right"
            ariaLabel={t("option:notesDock.tooltipSidebar", "Quick note")}
          />

          <QuickChatHelperButton
            variant="inline"
            showToggle={false}
            appearance="ghost"
            tooltipPlacement="right"
            ariaLabel={t(
              "option:quickChatHelper.tooltipSidebar",
              "Open Quick Chat Helper (sidebar)"
            )}
          />

          <Tooltip
            title={t("common:chatSidebar.settings", "Settings")}
            placement="right"
          >
            <button
              aria-label={t("common:chatSidebar.settings", "Settings")}
              aria-current={settingsShortcutActive ? "page" : undefined}
              data-testid="chat-sidebar-settings"
              onClick={() => navigate(settingsDestination)}
              className={cn(
                "p-2 rounded-lg",
                focusRingClasses,
                settingsShortcutActive
                  ? "border border-border bg-surface text-text"
                  : "text-text-muted hover:bg-surface hover:text-text"
              )}
            >
              <Settings className="size-4" />
            </button>
          </Tooltip>
        </div>
      </nav>
    )
  }

  // Expanded view
  return (
    <nav
      aria-label={historyLandmarkLabel}
      id={sidebarId}
      data-testid="chat-sidebar"
      data-chat-sidebar
      className={cn(
        "flex h-dvh min-h-0 flex-col overflow-hidden border-r border-border bg-surface2",
        className
      )}
      style={{ width: "var(--sidebar-width)" }}
    >
      {/* Header */}
      <div className="flex shrink-0 items-center justify-between px-3 py-3 border-b border-border">
        <h2 className="font-semibold text-text">
          {showChatList ? t("common:chatSidebar.title", "Chats") : menuLabel}
        </h2>
        <div className="flex items-center gap-1">
          {showChatList && recentHistoryVisible && (currentTab === "server" || currentTab === "all") && !temporaryChat && (
            <Tooltip
              title={
                selectionMode
                  ? t("sidepanel:multiSelect.exit", "Exit selection")
                  : t("sidepanel:multiSelect.enter", "Select chats")
              }
            >
              <button
                type="button"
                onClick={() => setSelectionMode((prev) => !prev)}
                className={cn(
                  "rounded-lg p-2",
                  focusRingClasses,
                  selectionMode
                    ? "bg-surface text-text"
                    : "text-text-muted hover:bg-surface hover:text-text"
                )}
                aria-pressed={selectionMode}
                aria-label={
                  selectionMode
                    ? t("sidepanel:multiSelect.exit", "Exit selection")
                    : t("sidepanel:multiSelect.enter", "Select chats")
                }
              >
                <CheckSquare className="size-4" />
              </button>
            </Tooltip>
          )}
          <Tooltip
            title={t("common:chatSidebar.collapse", "Collapse sidebar")}
          >
            <button
              aria-label={t("common:chatSidebar.collapse", "Collapse sidebar")}
              aria-expanded={true}
              aria-controls={sidebarId}
              ref={setCollapseToggle}
              data-testid="chat-sidebar-toggle"
              onClick={onToggleCollapse}
              className={cn(
                "p-2 rounded-lg text-text-muted hover:bg-surface hover:text-text",
                focusRingClasses
              )}
            >
              <ChevronLeft className="size-4" />
            </button>
          </Tooltip>
        </div>
      </div>

      {newMenu && <div className="shrink-0 px-3 pt-2">{newMenu}</div>}

      {/* Search stays reachable even when recent history is collapsed. */}
      {showChatList && (
        <div className="shrink-0 border-b border-border px-3 pb-3 pt-2">
          {!newMenuEnabled && (
            <Tooltip title={t("common:chatSidebar.newChat", "New Chat")}>
              <button
                aria-label={t("common:chatSidebar.newChat", "New Chat")}
                data-testid="chat-sidebar-new-chat"
                onClick={handleNewChat}
                className={cn(
                  "mb-2 flex w-full items-center justify-center gap-2 rounded-lg bg-surface px-3 py-2 text-sm font-medium text-text hover:bg-elevated",
                  focusRingClasses
                )}
              >
                <Plus aria-hidden="true" className="size-4" />
                <span>{t("common:chatSidebar.newChat", "New Chat")}</span>
              </button>
            </Tooltip>
          )}
          <label htmlFor="chat-sidebar-search-input" className="sr-only">
            {t("common:chatSidebar.findConversations", "Find chats")}
          </label>
          <Input
            ref={searchInput}
            disabled={!tabReady}
            id="chat-sidebar-search-input"
            data-testid="chat-sidebar-search"
            prefix={<Search aria-hidden="true" className="size-3.5 text-text-subtle" />}
            placeholder={currentTab === "local" ? t("common:chatSidebar.local.search", "Search on-device chats…") : t("common:chatSidebar.search", "Search chats...")}
            aria-label={t("common:chatSidebar.findConversations", "Find chats")}
            aria-describedby="chat-sidebar-search-scope"
            {...searchField}
            size="middle"
            className="bg-surface"
            allowClear
          />
          <p id="chat-sidebar-search-scope" className="mt-1 text-xs text-text-muted">
            {!tabReady
              ? t("common:loading.title", "Loading…")
              : currentTab === "folders"
              ? t("common:chatSidebar.searchFromFolders", "Typing searches Server and On this device history.")
              : currentTab === "all"
              ? t("common:chatSidebar.discovery.allScope", "Search Server and On this device history.")
              : t("common:chatSidebar.searchScope", "Search {{source}} history.", {
                  source: currentTab === "local"
                    ? t("common:chatSidebar.tabs.local", "On this device")
                    : t("common:chatSidebar.tabs.server", "Server")
                })}
          </p>
          <div className="mt-2">
            <label id="chat-sidebar-tab-label" className="sr-only">
              {t("common:chatSidebar.tabsLabel", "Chat view")}
            </label>
            <Radio.Group
              value={currentTab}
              disabled={!tabReady || recentPreference?.isLoading === true}
              onChange={(event) => {
                void setCurrentTab(event.target.value)
                void setRecentCollapsed(false)
              }}
              optionType="button"
              size="small"
              className="!grid w-full grid-cols-2 gap-1 rounded-lg border border-border p-1"
              aria-labelledby="chat-sidebar-tab-label"
            >
              {tabOptions.map((option) => (
                <Radio.Button
                  key={option.value}
                  value={option.value}
                  className={cn(
                    "!m-0 !flex !h-auto !min-h-11 !min-w-0 !items-center !justify-center !whitespace-normal !rounded-lg !border-0 !px-2 !py-1 !text-center !text-xs !leading-5 before:!hidden sm:!min-h-8 [&_.ant-radio-button-label]:!whitespace-normal",
                    currentTab === option.value ? "!bg-surface !text-text" : "!bg-transparent !text-text-muted"
                  )}
                  onClick={() => {
                    if (currentTab === option.value && tabReady && recentPreference?.isLoading !== true) {
                      void setRecentCollapsed(false)
                    }
                  }}
                >
                  {option.label}
                </Radio.Button>
              ))}
            </Radio.Group>
          </div>
        </div>
      )}

      <div className="min-h-0 flex-1 overflow-y-auto" data-chat-sidebar-scroll>
        <NeedsAttentionSection
          items={attentionItems}
          onSelectItem={handleSelectAttentionItem}
          onDismissItem={handleDismissAttentionItem}
        />
        {showChatList && (
          <>
            {/* Recent Conversations */}
            <button
              type="button"
              aria-expanded={recentConversationsExpanded}
              disabled={!tabReady || recentPreference?.isLoading === true}
              aria-busy={!tabReady || recentPreference?.isLoading === true}
              aria-controls="chat-sidebar-recent-conversations"
              onClick={toggleRecentConversations}
              className={cn(
                "group flex w-full items-center justify-between px-3 py-2 text-left hover:bg-surface",
                focusRingClasses
              )}
              title={t(
                "common:chatSidebar.recentConversations",
                "Recent chats"
              )}
            >
              <span className="text-xs font-semibold text-text-muted">
                {t("common:chatSidebar.recentConversations", "Recent chats")}
              </span>
              <ChevronDown
                className={cn(
                  "size-4 text-text-muted transition-transform group-hover:text-text",
                  recentConversationsExpanded ? "rotate-0" : "-rotate-90"
                )}
              />
            </button>

            {recentHistoryVisible && (
              <div id="chat-sidebar-recent-conversations">
                {currentTab !== "folders" && density.toggle && (
                  <div className="px-3">{density.toggle}</div>
                )}
                {/* Tab Content. Temporary mode opens saved chats read-only (H1): rows stay
                    selectable without management actions, and folder management stays off. */}
                <div>
                  {(currentTab === "server" || currentTab === "all") && (
                    <section aria-label={t("common:chatSidebar.tabs.server", "Server")}>
                    {currentTab === "all" && <h3 className="px-3 pt-3 text-sm font-semibold">{t("common:chatSidebar.discovery.serverGroup", "Server results")}</h3>}
                    <ServerChatList
                      compact={density.compact}
                      searchQuery={debouncedSearchQuery}
                      selectionMode={selectionMode}
                      readOnly={temporaryChat}
                      onConversationSelected={onConversationSelected}
                      onVisibleChatsChange={setVisibleServerChats}
                      onClearSearch={() => {
                        setSearchQuery("")
                        searchInput.current?.focus()
                      }}
                    />
                    </section>
                  )}

                  {(currentTab === "local" || currentTab === "all") && (
                    <section aria-label={t("common:chatSidebar.tabs.local", "On this device")}>
                    {currentTab === "all" && <h3 className="px-3 pt-3 text-sm font-semibold">{t("common:chatSidebar.discovery.deviceGroup", "On this device results")}</h3>}
                    <LocalChatList compact={density.compact} searchQuery={debouncedSearchQuery} readOnly={temporaryChat}
                      includeCachedServerChats
                      visibleServerChats={currentTab === "all" ? visibleServerChats : null}
                      onSelectChat={() => onConversationSelected?.()} />
                    </section>
                  )}

                  {currentTab === "folders" && (
                    <FolderChatList owner={historyOwner} verificationState={readOwner.verificationState}
                      onRetryVerification={readOwner.retryVerification} readOnly={temporaryChat}
                      onConversationSelected={onConversationSelected} />
                  )}
                </div>
              </div>
            )}

            {!recentHistoryVisible && (
              <div
                id="chat-sidebar-recent-conversations"
                className="flex-1"
                hidden
              />
            )}
            <div className="h-px bg-border mx-3" />
          </>
        )}

        {/* Platform shortcuts */}
        <button
          type="button"
          aria-expanded={showShortcuts}
          aria-controls="chat-sidebar-shortcuts"
          onClick={() => {
            void setShortcutsCollapsed(showShortcuts)
          }}
          className={cn(
            "group flex w-full items-center justify-between px-3 py-2 text-left hover:bg-surface",
            focusRingClasses
          )}
          title={navigationSectionLabel}
        >
          <span className="text-xs font-semibold text-text-muted">
            {navigationSectionLabel}
          </span>
          <ChevronDown
            className={cn(
              "size-4 text-text-muted transition-transform group-hover:text-text",
              showShortcuts ? "rotate-0" : "-rotate-90"
            )}
          />
        </button>
        {showShortcuts && (
          <div id="chat-sidebar-shortcuts" className="px-3 pb-2 space-y-1">
            {sidebarShortcuts.length > 0 ? (
              sidebarShortcuts.map((item) => renderSidebarShortcut(item))
            ) : (
              <div className="px-2 py-2 text-xs text-text-subtle">
                {t(
                  "settings:uiCustomization.shortcuts.empty",
                  "No shortcuts selected"
                )}
              </div>
            )}
          </div>
        )}

      </div>

      {/* Footer */}
      <div className="shrink-0 border-t border-border px-3 py-2">
        <button
          onClick={() => navigate(settingsDestination)}
          aria-current={settingsShortcutActive ? "page" : undefined}
          data-testid="chat-sidebar-settings"
          className={cn(
            "flex items-center gap-2 w-full px-2 py-2 rounded-lg text-sm",
            focusRingClasses,
            settingsShortcutActive
              ? "border border-border bg-surface text-text"
              : "text-text-muted hover:bg-surface hover:text-text"
          )}
        >
          <Settings className="size-4" />
          <span>{t("common:chatSidebar.settings", "Settings")}</span>
        </button>
        <div className="mt-2 border-t border-border pt-2">
          <div className="flex flex-wrap items-center justify-end gap-1">
            <NotesDockButton
              appearance="ghost"
              className="shrink-0"
              tooltipPlacement="top"
              ariaLabel={t("option:notesDock.tooltipSidebar", "Quick note")}
            />
            <QuickChatHelperButton
              variant="inline"
              showToggle={false}
              appearance="ghost"
              className="shrink-0"
              ariaLabel={t(
                "option:quickChatHelper.tooltipSidebar",
                "Open Quick Chat Helper (sidebar)"
              )}
            />
          </div>
        </div>
      </div>
    </nav>
  )
}

export default ChatSidebar
