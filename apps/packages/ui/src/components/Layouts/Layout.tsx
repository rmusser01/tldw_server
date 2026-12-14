import { useModelSettingsOverlayState } from "@/hooks/useModelSettingsOverlayState"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import { HistorySelectionProvider, useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { WorkspaceChatRouteSearchContext } from "@/hooks/chat/useWorkspaceChatCheckpoint"
import { formatSelectedHistory } from "@/db/dexie/helpers"
import React, { lazy, Suspense, useContext, useState } from "react"

import { Drawer, Tooltip, message } from "antd"
import { EraserIcon, XIcon } from "lucide-react"
import { IconButton } from "../Common/IconButton"
import { useLocation, useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useQueryClient } from "@tanstack/react-query"

import { classNames } from "@/libs/class-name"
import { PageAssistDatabase } from "@/db/dexie/chat"
import { useMessageOption } from "@/hooks/useMessageOption"
import {
  useChatShortcuts,
  useSidebarShortcuts,
  useQuickChatShortcuts,
  useModeNavigationShortcuts,
  useWebSearchShortcuts
} from "@/hooks/keyboard/useKeyboardShortcuts"
import { useQuickChatStore } from "@/store/quick-chat"
import { useLayoutUiStore } from "@/store/layout-ui"
import { useRouteTransitionStore } from "@/store/route-transition"
import { QuickChatHelperButton } from "@/components/Common/QuickChatHelper"
import { NotesDockHost } from "@/components/Common/NotesDock"
import { Sidebar } from "../Option/Sidebar"
import { Header } from "./Header"
import { CHAT_PATH } from "@/routes/route-paths"
import { openInstructionsFromChatSettings } from "@/utils/instructions-events"
import { QuickIngestModalHost } from "@/components/Layouts/QuickIngestButton"
import { useMigration } from "../../hooks/useMigration"
import { useStorageMigrations } from "@/hooks/useStorageMigrations"
import { useLayoutEffectsOwner } from "@/hooks/useLayoutEffectsOwner"
import { useChatSidebar } from "@/hooks/useFeatureFlags"
import { useServerOnline } from "@/hooks/useServerOnline"
import { ChatSidebar } from "@/components/Common/ChatSidebar"
import { getChatWorkspaceRouteKey, isMainChatRoute } from "./header-action-policy"
import { PageAssistLoader } from "@/components/Common/PageAssistLoader"
import { useMobile } from "@/hooks/useMediaQuery"
import { setSettingsReturnTo } from "@/utils/settings-return"
import { requestQuickIngestOpen } from "@/utils/quick-ingest-open"
import { CHAT_WORKSPACE_PATH, VIEWPORT_CONSTRAINED_PATHS } from "@/routes/route-paths"
import { useSetting } from "@/hooks/useSetting"
import { CHAT_BACKGROUND_IMAGE_SETTING } from "@/services/settings/ui-settings"
import { useStoreMessageOption } from "@/store/option"
import { usePromptPaletteCommands } from "@/components/Option/Prompt/usePromptPaletteCommands"
import { CommandPaletteHost } from "@/components/Common/CommandPaletteHost"
import { openModelSelector } from "@/utils/model-selector-events"
import { PageHelpModalHost } from "@/components/Common/PageHelpModalHost"

// Lazy-load Timeline to reduce initial bundle size (~1.2MB cytoscape)
const TimelineModal = lazy(() =>
  import("@/components/Timeline").then((m) => ({ default: m.TimelineModal }))
)

const TutorialRunner = lazy(() =>
  import("@/components/Common/TutorialRunner").then((m) => ({
    default: m.TutorialRunner
  }))
)

const TutorialPrompt = lazy(() =>
  import("@/components/Common/TutorialPrompt").then((m) => ({
    default: m.TutorialPrompt
  }))
)

const CurrentChatModelSettings = lazy(() =>
  import("../Common/Settings/CurrentChatModelSettings").then((m) => ({
    default: m.CurrentChatModelSettings
  }))
)

import { useConfirmDanger } from "@/components/Common/confirm-danger"
import { useTutorialStore } from "@/store/tutorials"
import { DemoModeProvider, useDemoMode } from "@/context/demo-mode"

type OptionLayoutProps = {
  children: React.ReactNode
  hideHeader?: boolean
  hideSidebar?: boolean
  notificationCount?: number
  onOpenNotifications?: () => void
}

const SHORTCUT_LOADING_MIN_MS = 0
const SHORTCUT_LOADING_MAX_MS = 2500

const OptionLayoutEffects = () => {
  const isLayoutEffectsOwner = useLayoutEffectsOwner()
  useStorageMigrations(isLayoutEffectsOwner)
  const location = useLocation()
  const { historyId, serverChatId } = useStoreMessageOption((state) => ({
    historyId: state.historyId,
    serverChatId: state.serverChatId
  }))

  React.useEffect(() => {
    if (!isLayoutEffectsOwner) return
    const path = `${location.pathname}${location.search}${location.hash}`
    setSettingsReturnTo(path, { historyId, serverChatId })
  }, [
    historyId,
    isLayoutEffectsOwner,
    location.hash,
    location.pathname,
    location.search,
    serverChatId
  ])

  return null
}

const OptionLayoutInner: React.FC<OptionLayoutProps> = ({
  children,
  hideHeader = false,
  hideSidebar = false,
  notificationCount,
  onOpenNotifications
}) => {
  const confirmDanger = useConfirmDanger()
  const shellSidebarEnabled = !hideHeader && !hideSidebar
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const activeTutorialId = useTutorialStore((state) => state.activeTutorialId)
  React.useEffect(() => {
    if (activeTutorialId) setSidebarOpen(false)
  }, [activeTutorialId])
  const [chatSidebarOpenResetKey, setChatSidebarOpenResetKey] = useState(0)
  const signalChatSidebarOpen = React.useCallback(() => {
    setChatSidebarOpenResetKey((value) => value + 1)
  }, [])
  const chatSidebarCollapsed = useLayoutUiStore(
    (state) => state.chatSidebarCollapsed
  )
  const setChatSidebarCollapsed = useLayoutUiStore(
    (state) => state.setChatSidebarCollapsed
  )
  const { t } = useTranslation(["option", "common", "settings"])
  const navigate = useNavigate()
  const modelSettingsDialog = useModelSettingsOverlayState()
  const { open: openModelSettings, setOpen: setOpenModelSettings, retire: retireModelSettings } = modelSettingsDialog
  const { isLoading: migrationLoading } = useMigration()
  const { demoEnabled } = useDemoMode()
  const [showChatSidebar] = useChatSidebar()
  const isMobile = useMobile()
  useServerOnline()
  const location = useLocation()
  const mobileSidebarPathRef = React.useRef(location.pathname)
  const sidebarRouteKey = JSON.stringify([
    location.key,
    location.pathname,
    location.search,
    location.hash
  ])
  React.useEffect(() => {
    retireModelSettings()
  }, [sidebarRouteKey, hideHeader, retireModelSettings])
  const pendingSidebarOpenRef = React.useRef<string | null>(null)
  const [chatBackgroundImage] = useSetting(CHAT_BACKGROUND_IMAGE_SETTING)
  const isChatScreen = location.pathname === "/chat" && isMainChatRoute(location.pathname, location.search)
  const shouldRenderChatSidebar =
    showChatSidebar &&
    shellSidebarEnabled &&
    !isMobile
  const headerSidebarCollapsed = showChatSidebar
    ? isMobile
      ? !sidebarOpen
      : chatSidebarCollapsed
    : !sidebarOpen
  const isViewportConstrainedRoute = (
    VIEWPORT_CONSTRAINED_PATHS as readonly string[]
  ).includes(location.pathname)
  // The drawer is named after what ChatSidebar shows on this route (XP-11).
  const mobileSidebarTitle = location.pathname.startsWith("/knowledge")
    ? t("common:knowledgeSidebar.title", "Knowledge history")
    : isMainChatRoute(location.pathname, location.search)
      ? t("common:chatSidebar.title", "Chats")
      : t("common:chatSidebar.menuTitle", "Menu")
  const chatScreenBackgroundStyle =
    isChatScreen && chatBackgroundImage
      ? {
          backgroundImage: `url(${chatBackgroundImage})`,
          backgroundSize: "cover",
          backgroundPosition: "center",
          backgroundRepeat: "no-repeat"
        }
      : undefined
  const captureSelectionFence = useHistorySelectionContext()?.fence
  const { clearChat, useOCR, chatMode, setChatMode, webSearch, setWebSearch } =
    useMessageOption()
  const queryClient = useQueryClient()
  const {
    active: shortcutLoading,
    pendingPath: shortcutPendingPath,
    startedAt: shortcutStartedAt,
    stop: stopShortcutLoading
  } = useRouteTransitionStore((state) => ({
    active: state.active,
    pendingPath: state.pendingPath,
    startedAt: state.startedAt,
    stop: state.stop
  }))

  // Create toggle function for sidebar
  const toggleSidebar = () => {
    if (!shellSidebarEnabled) return
    if (showChatSidebar && !hideHeader) {
      if (isMobile) {
        if (!sidebarOpen) signalChatSidebarOpen()
        setSidebarOpen((prev) => !prev)
        return
      }
      if (chatSidebarCollapsed) signalChatSidebarOpen()
      setChatSidebarCollapsed((prev) => !prev)
      return
    }
    setSidebarOpen((prev) => !prev)
  }

  React.useEffect(() => {
    if (!showChatSidebar) return
    if (!isMobile && sidebarOpen) {
      setSidebarOpen(false)
    }
  }, [isMobile, showChatSidebar, sidebarOpen])

  React.useEffect(() => {
    if (!isMobile || !showChatSidebar) {
      mobileSidebarPathRef.current = location.pathname
      return
    }
    if (location.pathname !== mobileSidebarPathRef.current && sidebarOpen) {
      setSidebarOpen(false)
    }
    mobileSidebarPathRef.current = location.pathname
  }, [isMobile, showChatSidebar, sidebarOpen, location.pathname])

  React.useEffect(() => {
    if (typeof window === "undefined") return
    if (pendingSidebarOpenRef.current !== sidebarRouteKey)
      pendingSidebarOpenRef.current = null
    const open = () => {
      if (showChatSidebar) {
        signalChatSidebarOpen()
        if (isMobile) {
          setSidebarOpen(true)
          return
        }
        setChatSidebarCollapsed(false)
        return
      }
      setSidebarOpen(true)
    }
    if (
      shellSidebarEnabled &&
      pendingSidebarOpenRef.current === sidebarRouteKey
    ) {
      pendingSidebarOpenRef.current = null
      open()
    }
    const handler = () => {
      if (!shellSidebarEnabled) {
        pendingSidebarOpenRef.current = sidebarRouteKey
        return
      }
      pendingSidebarOpenRef.current = null
      open()
    }
    window.addEventListener("tldw:open-chat-sidebar", handler)
    return () => {
      window.removeEventListener("tldw:open-chat-sidebar", handler)
    }
  }, [
    shellSidebarEnabled,
    sidebarRouteKey,
    isMobile,
    setChatSidebarCollapsed,
    showChatSidebar,
    signalChatSidebarOpen
  ])

  const handleIngestPage = () => {
    requestQuickIngestOpen()
  }

  const promptPaletteCommands = usePromptPaletteCommands()

  const commandPaletteProps = {
    onNewChat: clearChat,
    onToggleRag: () => setChatMode(chatMode === "rag" ? "normal" : "rag"),
    onToggleWebSearch: () => setWebSearch(!webSearch),
    onIngestPage: handleIngestPage,
    // The composer's model picker when /chat is open, else chat settings (AX-01).
    onSwitchModel: hideHeader ? undefined : () => openModelSelector() || setOpenModelSettings(true),
    onToggleSidebar: shellSidebarEnabled ? toggleSidebar : undefined,
    additionalCommands: promptPaletteCommands
  }

  // Quick Chat Helper toggle
  const { isOpen: quickChatOpen, setIsOpen: setQuickChatOpen } =
    useQuickChatStore()
  const toggleQuickChat = () => {
    setQuickChatOpen(!quickChatOpen)
  }

  // Initialize shortcuts
  useChatShortcuts(clearChat, true)
  // The command palette shows this shortcut, so the shell binds it.
  useWebSearchShortcuts(commandPaletteProps.onToggleWebSearch, true)
  useSidebarShortcuts(toggleSidebar, shellSidebarEnabled)
  useQuickChatShortcuts(toggleQuickChat, shellSidebarEnabled)
  useModeNavigationShortcuts(navigate, !hideHeader)

  React.useEffect(() => {
    if (!shortcutLoading) return
    if (shortcutPendingPath && shortcutPendingPath !== location.pathname) {
      return
    }
    const elapsed = shortcutStartedAt ? Date.now() - shortcutStartedAt : 0
    const delay = Math.max(SHORTCUT_LOADING_MIN_MS - elapsed, 0)
    if (delay <= 0) {
      stopShortcutLoading()
      return
    }
    const timeoutId = window.setTimeout(() => {
      stopShortcutLoading()
    }, delay)
    return () => window.clearTimeout(timeoutId)
  }, [
    shortcutLoading,
    shortcutPendingPath,
    location.pathname,
    shortcutStartedAt,
    stopShortcutLoading
  ])

  React.useEffect(() => {
    if (!shortcutLoading) return
    const timeoutId = window.setTimeout(() => {
      stopShortcutLoading()
    }, SHORTCUT_LOADING_MAX_MS)
    return () => window.clearTimeout(timeoutId)
  }, [shortcutLoading, stopShortcutLoading])

  if (migrationLoading) {
    return (
      <div className="flex h-screen w-full items-center justify-center bg-bg ">
        <div className="text-center space-y-2">
          <div className="text-base font-medium text-text ">
            Migrating your chat history…
          </div>
          <div className="text-xs text-text-muted ">
            This runs once after an update and will reload the extension when
            finished.
          </div>
        </div>
      </div>
    )
  }

  const renderShortcutOverlay = () => (
    <div className="pointer-events-none absolute inset-0 z-30 flex justify-center px-4 sm:px-6 lg:px-8">
      <div className="pointer-events-auto relative w-full max-w-6xl">
        <div className="absolute inset-0 rounded-2xl bg-bg/70 backdrop-blur-[1px]">
          <PageAssistLoader
            label="Loading..."
            fullScreen={false}
            autoFocus={false}
          />
        </div>
      </div>
    </div>
  )

  return (
    <>
      <OptionLayoutEffects />
      <div
        className={classNames(
          "relative flex w-full",
          isViewportConstrainedRoute ? "h-screen min-h-0" : "min-h-screen"
        )}
        style={chatScreenBackgroundStyle}
      >
        {/* A bypass link is only useful as the FIRST focusable element -
            before the sidebar and header it exists to skip (#2889). */}
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded-md focus:bg-surface focus:px-3 focus:py-2 focus:text-sm focus:text-text focus:shadow"
        >
          Skip to main content
        </a>
        {/* Persistent ChatSidebar when feature flag enabled */}
        {shouldRenderChatSidebar && (
          <ChatSidebar
            collapsed={chatSidebarCollapsed}
            openResetKey={chatSidebarOpenResetKey}
            onToggleCollapse={() => {
              if (chatSidebarCollapsed) signalChatSidebarOpen()
              setChatSidebarCollapsed((prev) => !prev)
            }}
            className="sticky top-0 shrink-0 border-r border-border"
          />
        )}
        <main
          id="main-content"
          tabIndex={-1}
          className={classNames(
            "relative flex min-h-0 min-w-0 flex-1 flex-col outline-none",
            hideHeader ? "bg-bg " : ""
          )}
          data-demo-mode={demoEnabled ? "on" : "off"}
        >
          <div
            className={
              hideHeader
                ? "contents"
                : isViewportConstrainedRoute
                  ? "relative flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto"
                  : "relative flex min-w-0 flex-col min-h-[135vh]"
            }
          >
            {!hideHeader && (
              <div
                key="shell-header"
                className={classNames(
                  "relative z-30 w-full min-w-0",
                  isViewportConstrainedRoute ? "shrink-0" : ""
                )}
              >
                <Header
                  onToggleSidebar={shellSidebarEnabled && !shouldRenderChatSidebar ? toggleSidebar : undefined}
                  sidebarCollapsed={headerSidebarCollapsed}
                  notificationCount={notificationCount}
                  onOpenNotifications={onOpenNotifications}
                />
              </div>
            )}
            <div
              key="route-content"
              className={
                hideHeader
                  ? "relative flex min-h-screen flex-1 flex-col items-center justify-center px-4 py-10 sm:px-8 overflow-auto"
                  : "relative flex min-h-0 min-w-0 flex-1 flex-col"
              }
            >
              {children}
              {shortcutLoading && renderShortcutOverlay()}
            </div>
          </div>
          {/* Mobile Drawer for ChatSidebar when the persistent sidebar is enabled */}
          {shellSidebarEnabled && showChatSidebar && isMobile && (
            <Drawer
              title={mobileSidebarTitle}
              styles={{ header: { display: "none" }, body: { padding: 0, overflow: "hidden" } }}
              placement="left"
              closeIcon={null}
              onClose={() => setSidebarOpen(false)}
              open={sidebarOpen}
              forceRender={quickChatOpen}
            >
              <ChatSidebar
                className="!h-full !w-full"
                collapsed={false}
                openResetKey={chatSidebarOpenResetKey}
                onToggleCollapse={() => setSidebarOpen(false)}
                onConversationSelected={() => setSidebarOpen(false)}
              />
            </Drawer>
          )}

          {/* Legacy Drawer sidebar - only shown when new ChatSidebar feature is disabled */}
          {shellSidebarEnabled && !showChatSidebar && (
            <Drawer
              title={
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <IconButton
                      onClick={() => setSidebarOpen(false)}
                      ariaLabel={
                        t("common:close", { defaultValue: "Close" }) as string
                      }
                      title={
                        t("common:close", { defaultValue: "Close" }) as string
                      }
                      className="-ml-1 h-11 w-11 sm:h-7 sm:w-7 sm:min-w-0 sm:min-h-0"
                    >
                      <XIcon className="h-5 w-5 text-text-muted " />
                    </IconButton>
                    <span>{t("sidebarTitle")}</span>
                  </div>

                  <div className="flex items-center space-x-3">
                    <Tooltip
                      title={t(
                        "settings:generalSettings.systemData.deleteChatHistory.label",
                        {
                          defaultValue: t(
                            "settings:generalSettings.system.deleteChatHistory.label"
                          ) as string
                        }
                      )}
                      placement="left"
                    >
                      <IconButton
                        ariaLabel={
                          t(
                            "settings:generalSettings.systemData.deleteChatHistory.label",
                            {
                              defaultValue: t(
                                "settings:generalSettings.system.deleteChatHistory.label"
                              ) as string
                            }
                          ) as string
                        }
                        onClick={async () => {
                          const source = captureChatDraftSource(captureSelectionFence?.())
                          const ok = await confirmDanger({
                            title: t("common:confirmTitle", {
                              defaultValue: "Please confirm"
                            }),
                            content: t(
                              "settings:generalSettings.systemData.deleteChatHistory.confirm",
                              {
                                defaultValue: t(
                                  "settings:generalSettings.system.deleteChatHistory.confirm"
                                ) as string
                              }
                            ),
                            okText: t("common:delete", {
                              defaultValue: "Delete"
                            }),
                            cancelText: t("common:cancel", {
                              defaultValue: "Cancel"
                            })
                          })

                          if (!ok || !source.isCurrent()) return
                          if (clearChat({ discardTemporaryConfirmed: true }) === false) return

                          const db = new PageAssistDatabase()
                          try {
                            await db.deleteAllChatHistory()
                          } catch {
                            message.error(t("common:deleteHistoriesError"))
                            return
                          }
                          await queryClient.invalidateQueries({
                            queryKey: ["fetchChatHistory"]
                          })
                        }}
                        className="text-text-muted hover:text-text h-11 w-11 sm:h-7 sm:w-7 sm:min-w-0 sm:min-h-0"
                      >
                        <EraserIcon className="size-5" />
                      </IconButton>
                    </Tooltip>
                  </div>
                </div>
              }
              placement="left"
              closeIcon={null}
              onClose={() => setSidebarOpen(false)}
              open={sidebarOpen}
            >
              <Sidebar
                isOpen={sidebarOpen}
                onClose={() => setSidebarOpen(false)}
              />
            </Drawer>
          )}

          {!hideHeader && modelSettingsDialog.present && (
            <Suspense fallback={null}>
              <CurrentChatModelSettings
                open={openModelSettings}
                setOpen={setOpenModelSettings}
                afterClose={modelSettingsDialog.afterClose}
                onOpenInstructions={location.pathname === CHAT_PATH ? openInstructionsFromChatSettings : undefined}
                useDrawer
                isOCREnabled={useOCR}
              />
            </Suspense>
          )}

          {/* Quick Chat Helper floating button (legacy layout only) */}
          {shellSidebarEnabled && !showChatSidebar && (
            <QuickChatHelperButton
              ariaLabel={t(
                "option:quickChatHelper.tooltipFloating",
                "Open Quick Chat Helper"
              )}
            />
          )}

          {/* Timeline Modal - lazy-loaded */}
          {!hideHeader && (
            <Suspense fallback={null}>
              <TimelineModal />
            </Suspense>
          )}

          {/* Command Palette - global keyboard shortcut ⌘K */}
          <CommandPaletteHost commandPaletteProps={commandPaletteProps} />

          {/* Page Help Modal (Tutorials + Shortcuts) - triggered by ? */}
          <PageHelpModalHost
            modeNavigationEnabled={!hideHeader}
            sidebarToggleEnabled={shellSidebarEnabled}
            quickChatEnabled={shellSidebarEnabled}
          />


          {/* Tutorial Runner - executes active tutorials */}
          <Suspense fallback={null}>
            <TutorialRunner />
          </Suspense>

          {/* Tutorial Prompt - shows first-visit notification (excluded on Research Workspace which owns its banner slot) */}
          {!hideHeader && location.pathname !== "/research-workspace" && (
            <Suspense fallback={null}>
              <TutorialPrompt />
            </Suspense>
          )}

          {/* Quick Ingest Modal Host - listens for global open events */}
          <QuickIngestModalHost />

          {/* Notes Dock Host - floating notes panel */}
          <NotesDockHost />
        </main>
      </div>
    </>
  )
}

type LayoutShellOverrides = {
  hideHeader?: boolean
  hideSidebar?: boolean
  sourcePath?: string
}

type LayoutShellContextValue = {
  inShell: boolean
  setOverrides?: (overrides: LayoutShellOverrides | null) => void
}

type LayoutShellGlobal = {
  mounted: boolean
  ownerId?: string
  setOverrides?: (overrides: LayoutShellOverrides | null) => void
}

export type OptionLayoutShellOverrideRequest = Pick<
  LayoutShellOverrides,
  "hideHeader" | "hideSidebar"
>

const LayoutShellContext = React.createContext<LayoutShellContextValue>({
  inShell: false
})

const getGlobalShell = (): LayoutShellGlobal | null => {
  if (typeof globalThis === "undefined") return null
  const scope = globalThis as typeof globalThis & {
    __tldwOptionShell?: LayoutShellGlobal
  }
  if (!scope.__tldwOptionShell) {
    scope.__tldwOptionShell = { mounted: false }
  }
  return scope.__tldwOptionShell
}

export function useOptionLayoutShellOverrides(
  request: OptionLayoutShellOverrideRequest | null
) {
  const shell = useContext(LayoutShellContext)
  const globalShell = getGlobalShell()
  const location = useLocation()
  const { hideHeader, hideSidebar } = request ?? {}
  const requestedOverrides = React.useMemo(() => {
    const overrides: LayoutShellOverrides = {}
    if (hideHeader) overrides.hideHeader = true
    if (hideSidebar) overrides.hideSidebar = true
    if (Object.keys(overrides).length === 0) return null

    overrides.sourcePath = location.pathname
    return overrides
  }, [hideHeader, hideSidebar, location.pathname])

  React.useEffect(() => {
    if (!requestedOverrides) return

    let timeoutId: ReturnType<typeof setTimeout> | null = null
    let appliedSetOverrides:
      | ((overrides: LayoutShellOverrides | null) => void)
      | null = null
    const applyOverrides = () => {
      const setOverrides = shell.setOverrides || globalShell?.setOverrides
      if (!setOverrides) return false
      setOverrides(requestedOverrides)
      appliedSetOverrides = setOverrides
      return true
    }

    if (!applyOverrides()) {
      timeoutId = setTimeout(() => {
        applyOverrides()
      }, 0)
    }

    return () => {
      if (timeoutId) clearTimeout(timeoutId)
      appliedSetOverrides?.(null)
    }
  }, [globalShell?.setOverrides, requestedOverrides, shell.setOverrides])
}

function NestedLayoutContent({ props }: { props: OptionLayoutProps }) {
  const requestedOverrides = React.useMemo(() => {
    const overrides: OptionLayoutShellOverrideRequest = {}
    if (props.hideHeader) overrides.hideHeader = true
    if (props.hideSidebar) overrides.hideSidebar = true
    if (Object.keys(overrides).length === 0) return null
    return overrides
  }, [props.hideHeader, props.hideSidebar])

  useOptionLayoutShellOverrides(requestedOverrides)

  return (
    <DemoModeProvider>
      <OptionLayoutEffects />
      {props.children}
    </DemoModeProvider>
  )
}

function RootLayoutShell({
  props,
  globalShell,
  ownerId
}: {
  props: OptionLayoutProps
  globalShell: LayoutShellGlobal | null
  ownerId: string
}) {
  const [overrides, setOverrides] = React.useState<LayoutShellOverrides | null>(
    null
  )
  const location = useLocation()
  const overridesMatch =
    !overrides?.sourcePath || overrides.sourcePath === location.pathname
  const effectiveHideHeader =
    (overridesMatch && overrides?.hideHeader) || props.hideHeader || false
  const effectiveHideSidebar =
    (overridesMatch && overrides?.hideSidebar) || props.hideSidebar || false

  React.useEffect(() => {
    if (!globalShell) return
    globalShell.mounted = true
    globalShell.ownerId = ownerId
    globalShell.setOverrides = setOverrides
    return () => {
      if (
        globalShell.setOverrides === setOverrides &&
        globalShell.ownerId === ownerId
      ) {
        globalShell.setOverrides = undefined
        globalShell.mounted = false
        globalShell.ownerId = undefined
      }
    }
  }, [globalShell, ownerId, setOverrides])

  React.useEffect(() => {
    if (!overrides?.sourcePath) return
    if (overrides.sourcePath !== location.pathname) {
      setOverrides(null)
    }
  }, [location.pathname, overrides?.sourcePath])

  // Memoized context value: an inline object literal here gave every shell
  // consumer a fresh value on each shell render (C-S5).
  const shellContextValue = React.useMemo<LayoutShellContextValue>(
    () => ({ inShell: true, setOverrides }),
    [setOverrides]
  )

  const content = (
    <DemoModeProvider>
      <LayoutShellContext.Provider value={shellContextValue}>
        <OptionLayoutInner
          {...props}
          hideHeader={effectiveHideHeader}
          hideSidebar={effectiveHideSidebar}
        />
      </LayoutShellContext.Provider>
    </DemoModeProvider>
  )
  const workspaceRouteKey = getChatWorkspaceRouteKey(location.pathname, location.search) ??
    ([CHAT_WORKSPACE_PATH, "/research-workspace"].includes(location.pathname) ? location.pathname : null)
  const isPlaygroundRoute = ["/chat", "/model-playground"].includes(location.pathname)
  return (
    <HistorySelectionProvider
      key={workspaceRouteKey ?? (isPlaygroundRoute ? "chat" : "sidebar")}
      storageKey={workspaceRouteKey ? undefined : "tldw-h1-playground-reference"}
      onCapture={(capture) => {
        const display = formatSelectedHistory(capture)
        useStoreMessageOption.setState({ history: display.history, messages: display.messages })
      }}
    >
      <WorkspaceChatRouteSearchContext.Provider value={location.search}>
        {content}
      </WorkspaceChatRouteSearchContext.Provider>
    </HistorySelectionProvider>
  )
}

export default function OptionLayout(props: OptionLayoutProps) {
  const shell = useContext(LayoutShellContext)
  const globalShell = getGlobalShell()
  const isNextApp = typeof window !== "undefined" && "__NEXT_DATA__" in window
  const ownerId = React.useId()
  const externalShell =
    Boolean(globalShell?.mounted) &&
    (globalShell?.ownerId == null || globalShell.ownerId !== ownerId)

  if (shell.inShell || externalShell || isNextApp) {
    return <NestedLayoutContent props={props} />
  }

  return (
    <RootLayoutShell
      props={props}
      globalShell={globalShell}
      ownerId={ownerId}
    />
  )
}
