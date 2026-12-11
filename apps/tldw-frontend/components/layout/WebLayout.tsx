import { captureChatDraftSource } from '@/hooks/chat/chat-draft-transition';
import { HistorySelectionProvider, useHistorySelectionContext } from '@/hooks/chat/useHistorySelection';
import { WorkspaceChatRouteSearchContext } from '@/hooks/chat/useWorkspaceChatCheckpoint';
import { formatSelectedHistory } from '@/db/dexie/helpers';
import React, { lazy, Suspense, useState, useContext, useCallback } from 'react';

import { Drawer, Tooltip, message } from 'antd';
import { EraserIcon, XIcon } from 'lucide-react';
import { IconButton } from '@/components/Common/IconButton';
import { useLocation, useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { useQueryClient } from '@tanstack/react-query';
import { useShallow } from 'zustand/react/shallow';
import { useStorage } from '@plasmohq/storage/hook';

import { classNames } from '@/libs/class-name';
import { PageAssistDatabase } from '@/db/dexie/chat';
import { useMessageOption } from '@/hooks/useMessageOption';
import {
  useChatShortcuts,
  useSidebarShortcuts,
  useQuickChatShortcuts,
  useModeNavigationShortcuts,
} from '@/hooks/keyboard/useKeyboardShortcuts';
import { useQuickChatStore } from '@/store/quick-chat';
import { useTutorialStore } from '@/store/tutorials';
import { useStoreMessageOption } from '@/store/option';
import { useLayoutUiStore } from '@/store/layout-ui';
import { useRouteTransitionStore } from '@/store/route-transition';
import { useModelSettingsOverlayState } from '@/hooks/useModelSettingsOverlayState';
import { QuickChatHelperButton } from '@/components/Common/QuickChatHelper';
import { NotesDockHost } from '@/components/Common/NotesDock';
import { BuddyShellHost, BuddyShellRenderContextProvider } from '@/components/Common/PersonaBuddy';
import { openModelSettings as openPlaygroundModelSettings } from '@/components/Option/Playground/playground-cockpit-actions';
import { usePromptPaletteCommands } from '@/components/Option/Prompt/usePromptPaletteCommands';
import { Sidebar } from '@/components/Option/Sidebar';
import { Header } from '@/components/Layouts/Header';
import { getChatWorkspaceRouteKey, isChatWorkspaceRoute, isMainChatRoute } from '@/components/Layouts/header-action-policy';
import { QuickIngestModalHost } from '@/components/Layouts/QuickIngestButton';
import { useMigration } from '@/hooks/useMigration';
import { useStorageMigrations } from '@/hooks/useStorageMigrations';
import { useLayoutEffectsOwner } from '@/hooks/useLayoutEffectsOwner';
import { useChatSidebar } from '@/hooks/useFeatureFlags';
import { useMobile } from '@/hooks/useMediaQuery';
import { useSetting } from '@/hooks/useSetting';
import { useServerOnline } from '@/hooks/useServerOnline';
import { ChatSidebar } from '@/components/Common/ChatSidebar';
import { PageHelpModalHost } from '@/components/Common/PageHelpModalHost';
import { PageAssistLoader } from '@/components/Common/PageAssistLoader';
import { setSettingsReturnTo } from '@/utils/settings-return';
import { WorkflowIntegrationHost } from '@/components/Common/Workflow';
import { VIEWPORT_CONSTRAINED_PATHS } from '@/routes/route-paths';
import {
  CHAT_BACKGROUND_IMAGE_SETTING,
  HEADER_SHORTCUTS_EXPANDED_SETTING,
} from '@/services/settings/ui-settings';
import { setSetting } from '@/services/settings/registry';
import {
  BACKEND_UNREACHABLE_EVENT,
  type BackendUnreachableDetail,
} from '@/services/request-events';
import { useBackendRecoveryUi } from '@/components/Common/BackendRecoveryUiContext';
import { BackendUnavailableModalGate } from '@web/components/layout/BackendUnavailableModalGate';
import {
  NotificationLifecycleProvider,
  useNotificationLifecycle,
} from '@web/components/notifications/NotificationLifecycleProvider';
import { NewSignInBanner } from '@web/components/notifications/NewSignInBanner';
import { NotificationToastBridge } from '@web/components/notifications/NotificationToastBridge';
import { CommandPaletteHost } from '@/components/Common/CommandPaletteHost';
import { useCommandPaletteContentProviders } from '@/components/Common/command-palette-content-providers';
import { openModelSelector } from '@/utils/model-selector-events';
import {
  useConnectionActions,
  useConnectionState,
} from '@/hooks/useConnectionState';
import { ConnectionPhase } from '@/types/connection';

// Lazy-load Timeline to reduce initial bundle size (~1.2MB cytoscape)
const TimelineModal = lazy(() =>
  import('@/components/Timeline').then((m) => ({ default: m.TimelineModal }))
);

const TutorialRunner = lazy(() =>
  import('@/components/Common/TutorialRunner').then((m) => ({
    default: m.TutorialRunner,
  }))
);
const TutorialPrompt = lazy(() =>
  import('@/components/Common/TutorialPrompt').then((m) => ({
    default: m.TutorialPrompt,
  }))
);
const PAGE_OWNED_TUTORIAL_ROUTES = ['/research-workspace'];

const CurrentChatModelSettings = lazy(() =>
  import('@/components/Common/Settings/CurrentChatModelSettings').then((m) => ({
    default: m.CurrentChatModelSettings,
  }))
);
import { useConfirmDanger } from '@/components/Common/confirm-danger';
import { DemoModeProvider, useDemoMode } from '@/context/demo-mode';

type OptionLayoutProps = {
  children: React.ReactNode;
  hideHeader?: boolean;
  hideSidebar?: boolean;
  allowNestedHideHeader?: boolean;
  allowNestedHideSidebar?: boolean;
};

type BackendUnavailableCandidate = {
  detail: BackendUnreachableDetail;
  sequence: number;
  baselineLastCheckedAt: number | null;
  baselineChecksSinceConfigChange: number;
  baselineConsecutiveFailures: number;
};

const SHORTCUT_LOADING_MIN_MS = 0;
const SHORTCUT_LOADING_MAX_MS = 2500;

const OptionLayoutInner: React.FC<OptionLayoutProps> = ({
  children,
  hideHeader = false,
  hideSidebar = false,
}) => {
  const confirmDanger = useConfirmDanger();
  const isLayoutEffectsOwner = useLayoutEffectsOwner({ prefer: true });
  useStorageMigrations(isLayoutEffectsOwner);
  const shellSidebarEnabled = !hideHeader && !hideSidebar;
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const activeTutorialId = useTutorialStore((state) => state.activeTutorialId);
  React.useEffect(() => {
    if (activeTutorialId) setSidebarOpen(false);
  }, [activeTutorialId]);
  const [chatSidebarOpenResetKey, setChatSidebarOpenResetKey] = useState(0);
  const signalChatSidebarOpen = useCallback(() => {
    setChatSidebarOpenResetKey((value) => value + 1);
  }, []);
  const chatSidebarCollapsed = useLayoutUiStore((state) => state.chatSidebarCollapsed);
  const setChatSidebarCollapsed = useLayoutUiStore((state) => state.setChatSidebarCollapsed);
  const { t } = useTranslation(['option', 'common', 'settings']);
  const navigate = useNavigate();
  const modelSettingsDialog = useModelSettingsOverlayState();
  const {
    open: openModelSettings,
    setOpen: setOpenModelSettings,
    retire: retireModelSettings,
  } = modelSettingsDialog;
  const { isLoading: migrationLoading } = useMigration();
  const { demoEnabled } = useDemoMode();
  const [showChatSidebar] = useChatSidebar();
  const isMobileViewport = useMobile();
  useServerOnline();

  const {
    state: notificationState,
    unreadCount: notificationCount,
    tryAgain: retryNotifications,
  } = useNotificationLifecycle();
  const handleOpenNotifications = useCallback(() => navigate('/notifications'), [navigate]);
  const location = useLocation();
  const shellCommandsEnabled = location.pathname !== '/__debug__/sidepanel-chat';
  const historyId = useStoreMessageOption((state) => state.historyId);
  const serverChatId = useStoreMessageOption((state) => state.serverChatId);
  const mobileSidebarPathRef = React.useRef(location.pathname);
  const sidebarRouteKey = JSON.stringify([
    location.key,
    location.pathname,
    location.search,
    location.hash,
  ]);
  React.useEffect(() => {
    retireModelSettings();
  }, [sidebarRouteKey, hideHeader, retireModelSettings]);
  const pendingSidebarOpenRef = React.useRef<string | null>(null);
  const {
    phase,
    isConnected,
    isChecking,
    lastCheckedAt,
    checksSinceConfigChange,
    consecutiveFailures,
  } = useConnectionState();
  const { checkOnce } = useConnectionActions();
  const { fatalBackendRecoveryActive } = useBackendRecoveryUi();
  const backendUnavailableSequenceRef = React.useRef(0);
  const [backendUnavailableCandidate, setBackendUnavailableCandidate] =
    useState<BackendUnavailableCandidate | null>(null);
  const [settledBackendUnavailableSequence, setSettledBackendUnavailableSequence] =
    useState<number | null>(null);
  const [backendUnavailableDetail, setBackendUnavailableDetail] =
    useState<BackendUnreachableDetail | null>(null);
  const suppressBackendUnavailableModal = React.useMemo(() => {
    if (typeof window === 'undefined') return false;
    try {
      return window.localStorage.getItem('__tldw_test_bypass') === 'true';
    } catch {
      return false;
    }
  }, []);
  const [chatBackgroundImage] = useSetting(CHAT_BACKGROUND_IMAGE_SETTING);
  const [stickyChatInput] = useStorage('stickyChatInput', false);
  const isWorkspaceChat = isChatWorkspaceRoute(location.pathname, location.search);
  const isChatScreen = location.pathname === '/chat' && !isWorkspaceChat;
  const shouldRenderChatSidebar =
    showChatSidebar &&
    shellSidebarEnabled &&
    !isMobileViewport;
  const headerSidebarCollapsed = showChatSidebar
    ? isMobileViewport
      ? !sidebarOpen
      : chatSidebarCollapsed
    : !sidebarOpen;
  const stickyChatLayoutActive = isChatScreen && stickyChatInput;
  const useInlineBackendUnavailableAlert =
    isWorkspaceChat || /^\/(settings|chat-workspace)(\/|$)/.test(location.pathname);
  const isViewportConstrainedRoute =
    stickyChatLayoutActive ||
    (VIEWPORT_CONSTRAINED_PATHS as readonly string[]).includes(location.pathname);
  const hideHeaderViewportShell = hideHeader && isViewportConstrainedRoute;
  const chatScreenBackgroundStyle =
    isChatScreen && chatBackgroundImage
      ? {
          backgroundImage: `url(${chatBackgroundImage})`,
          backgroundSize: 'cover',
          backgroundPosition: 'center',
          backgroundRepeat: 'no-repeat',
        }
      : undefined;
  const captureSelectionFence = useHistorySelectionContext()?.fence;
  const { clearChat, useOCR, chatMode, setChatMode, webSearch, setWebSearch } = useMessageOption();
  const queryClient = useQueryClient();
  const {
    active: shortcutLoading,
    pendingPath: shortcutPendingPath,
    startedAt: shortcutStartedAt,
    stop: stopShortcutLoading,
  } = useRouteTransitionStore(
    useShallow((state) => ({
      active: state.active,
      pendingPath: state.pendingPath,
      startedAt: state.startedAt,
      stop: state.stop,
    }))
  );

  React.useEffect(() => {
    if (!isLayoutEffectsOwner) return;
    const path = `${location.pathname}${location.search}${location.hash}`;
    setSettingsReturnTo(path, { historyId, serverChatId });
  }, [
    historyId,
    isLayoutEffectsOwner,
    location.hash,
    location.pathname,
    location.search,
    serverChatId,
  ]);

  React.useEffect(() => {
    void setSetting(HEADER_SHORTCUTS_EXPANDED_SETTING, false).catch(() => {
      // ignore storage write failures
    });
  }, [location.pathname]);

  const corroborateBackendUnavailable = React.useCallback(
    (detail: BackendUnreachableDetail) => {
      const sequence = backendUnavailableSequenceRef.current + 1;
      backendUnavailableSequenceRef.current = sequence;
      setBackendUnavailableCandidate({
        detail,
        sequence,
        baselineLastCheckedAt: lastCheckedAt,
        baselineChecksSinceConfigChange: checksSinceConfigChange,
        baselineConsecutiveFailures: consecutiveFailures,
      });
      setSettledBackendUnavailableSequence(null);
      setBackendUnavailableDetail(null);
      void checkOnce({ force: true })
        .catch(() => undefined)
        .finally(() => {
          if (backendUnavailableSequenceRef.current === sequence) {
            setSettledBackendUnavailableSequence(sequence);
          }
        });
    },
    [checkOnce, checksSinceConfigChange, consecutiveFailures, lastCheckedAt]
  );

  React.useEffect(() => {
    if (typeof window === 'undefined') return;
    const onBackendUnreachable = (event: Event) => {
      if (suppressBackendUnavailableModal) return;
      const detail = (event as CustomEvent<BackendUnreachableDetail | undefined>)?.detail;
      if (!detail || typeof detail !== 'object') return;
      corroborateBackendUnavailable(detail);
    };

    window.addEventListener(BACKEND_UNREACHABLE_EVENT, onBackendUnreachable as EventListener);
    return () => {
      window.removeEventListener(BACKEND_UNREACHABLE_EVENT, onBackendUnreachable as EventListener);
    };
  }, [corroborateBackendUnavailable, suppressBackendUnavailableModal]);

  React.useEffect(() => {
    if (
      !backendUnavailableCandidate ||
      isChecking ||
      settledBackendUnavailableSequence !== backendUnavailableCandidate.sequence ||
      (lastCheckedAt === backendUnavailableCandidate.baselineLastCheckedAt &&
        checksSinceConfigChange ===
          backendUnavailableCandidate.baselineChecksSinceConfigChange)
    ) {
      return;
    }

    const forcedCheckFailed =
      consecutiveFailures > backendUnavailableCandidate.baselineConsecutiveFailures;

    if (!forcedCheckFailed && isConnected && phase === ConnectionPhase.CONNECTED) {
      setBackendUnavailableCandidate(null);
      setBackendUnavailableDetail(null);
      return;
    }

    if (forcedCheckFailed || (!isConnected && phase === ConnectionPhase.ERROR)) {
      setBackendUnavailableDetail(backendUnavailableCandidate.detail);
    }
    setBackendUnavailableCandidate(null);
  }, [
    backendUnavailableCandidate,
    checksSinceConfigChange,
    consecutiveFailures,
    isChecking,
    isConnected,
    lastCheckedAt,
    phase,
    settledBackendUnavailableSequence,
  ]);

  const closeBackendUnavailableModal = React.useCallback(() => {
    backendUnavailableSequenceRef.current += 1;
    setBackendUnavailableCandidate(null);
    setSettledBackendUnavailableSequence(null);
    setBackendUnavailableDetail(null);
  }, []);

  const openHealthDiagnostics = React.useCallback(() => {
    closeBackendUnavailableModal();
    navigate('/settings/health');
  }, [closeBackendUnavailableModal, navigate]);

  const retryConnectionCheck = React.useCallback(() => {
    if (backendUnavailableDetail) {
      corroborateBackendUnavailable(backendUnavailableDetail);
    }
  }, [backendUnavailableDetail, corroborateBackendUnavailable]);

  // Create toggle function for sidebar
  const toggleSidebar = () => {
    if (!shellSidebarEnabled) return;
    if (showChatSidebar && !hideHeader) {
      if (isMobileViewport) {
        if (!sidebarOpen) signalChatSidebarOpen();
        setSidebarOpen((prev) => !prev);
        return;
      }
      if (chatSidebarCollapsed) signalChatSidebarOpen();
      setChatSidebarCollapsed((prev) => !prev);
      return;
    }
    setSidebarOpen((prev) => !prev);
  };

  React.useEffect(() => {
    if (!showChatSidebar) return;
    if (!isMobileViewport && sidebarOpen) {
      setSidebarOpen(false);
    }
  }, [isMobileViewport, showChatSidebar, sidebarOpen]);

  React.useEffect(() => {
    if (!isMobileViewport || !showChatSidebar) {
      mobileSidebarPathRef.current = location.pathname;
      return;
    }
    if (location.pathname !== mobileSidebarPathRef.current && sidebarOpen) {
      setSidebarOpen(false);
    }
    mobileSidebarPathRef.current = location.pathname;
  }, [isMobileViewport, showChatSidebar, sidebarOpen, location.pathname]);

  React.useEffect(() => {
    if (typeof window === 'undefined') return;
    if (pendingSidebarOpenRef.current !== sidebarRouteKey) pendingSidebarOpenRef.current = null;
    const open = () => {
      if (showChatSidebar) {
        signalChatSidebarOpen();
        if (isMobileViewport) {
          setSidebarOpen(true);
          return;
        }
        setChatSidebarCollapsed(false);
        return;
      }
      setSidebarOpen(true);
    };
    if (shellSidebarEnabled && pendingSidebarOpenRef.current === sidebarRouteKey) {
      pendingSidebarOpenRef.current = null;
      open();
    }
    const handler = () => {
      if (!shellSidebarEnabled) {
        pendingSidebarOpenRef.current = sidebarRouteKey;
        return;
      }
      pendingSidebarOpenRef.current = null;
      open();
    };
    window.addEventListener('tldw:open-chat-sidebar', handler);
    return () => {
      window.removeEventListener('tldw:open-chat-sidebar', handler);
    };
  }, [
    shellSidebarEnabled,
    sidebarRouteKey,
    isMobileViewport,
    setChatSidebarCollapsed,
    showChatSidebar,
    signalChatSidebarOpen,
  ]);

  const handleIngestPage = () => {
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('tldw:open-quick-ingest'));
    }
  };

  // ⌘K finds saved chats and notes (XP-06).
  const commandPaletteContentProviders = useCommandPaletteContentProviders();
  const promptPaletteCommands = usePromptPaletteCommands();
  const commandPaletteProps = {
    contentProviders: commandPaletteContentProviders,
    onNewChat: clearChat,
    onToggleRag: () => setChatMode(chatMode === 'rag' ? 'normal' : 'rag'),
    onToggleWebSearch: () => setWebSearch(!webSearch),
    onIngestPage: handleIngestPage,
    // The composer's model picker when /chat is open, else chat settings (AX-01).
    onSwitchModel: hideHeader
      ? undefined
      : () => {
          if (openModelSelector()) {
            return;
          }
          if (isChatScreen && openPlaygroundModelSettings()) {
            return;
          }
          setOpenModelSettings(true);
        },
    onToggleSidebar: shellSidebarEnabled ? toggleSidebar : undefined,
    additionalCommands: promptPaletteCommands,
  };

  // Quick Chat Helper toggle
  const { isOpen: quickChatOpen, setIsOpen: setQuickChatOpen } = useQuickChatStore();
  const toggleQuickChat = () => {
    setQuickChatOpen(!quickChatOpen);
  };

  // Initialize shortcuts
  useChatShortcuts(clearChat, shellCommandsEnabled);
  useSidebarShortcuts(toggleSidebar, shellSidebarEnabled);
  useQuickChatShortcuts(toggleQuickChat, shellSidebarEnabled);
  useModeNavigationShortcuts(navigate, !hideHeader);

  React.useEffect(() => {
    if (!shortcutLoading) return;
    if (shortcutPendingPath && shortcutPendingPath !== location.pathname) {
      return;
    }
    const elapsed = shortcutStartedAt ? Date.now() - shortcutStartedAt : 0;
    const delay = Math.max(SHORTCUT_LOADING_MIN_MS - elapsed, 0);
    if (delay <= 0) {
      stopShortcutLoading();
      return;
    }
    const timeoutId = window.setTimeout(() => {
      stopShortcutLoading();
    }, delay);
    return () => window.clearTimeout(timeoutId);
  }, [
    shortcutLoading,
    shortcutPendingPath,
    location.pathname,
    shortcutStartedAt,
    stopShortcutLoading,
  ]);

  React.useEffect(() => {
    if (!shortcutLoading) return;
    const timeoutId = window.setTimeout(() => {
      stopShortcutLoading();
    }, SHORTCUT_LOADING_MAX_MS);
    return () => window.clearTimeout(timeoutId);
  }, [shortcutLoading, stopShortcutLoading]);

  if (migrationLoading) {
    return (
      <div className="flex h-screen w-full items-center justify-center bg-bg ">
        <div className="text-center space-y-2">
          <div className="text-base font-medium text-text ">Migrating your chat history…</div>
          <div className="text-xs text-text-muted ">
            This runs once after an update and will reload the page when finished.
          </div>
        </div>
      </div>
    );
  }

  const renderShortcutOverlay = () => (
    <div className="pointer-events-none absolute inset-0 z-30 flex justify-center px-4 sm:px-6 lg:px-8">
      <div className="pointer-events-auto relative w-full max-w-6xl">
        <div className="absolute inset-0 rounded-2xl bg-bg/70 backdrop-blur-[1px]">
          <PageAssistLoader label="Loading..." fullScreen={false} autoFocus={false} />
        </div>
      </div>
    </div>
  );

  return (
    <BuddyShellRenderContextProvider>
      <div
        className={classNames(
          'relative flex w-full min-w-0',
          isViewportConstrainedRoute ? 'h-dvh min-h-0' : 'min-h-screen'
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
              if (chatSidebarCollapsed) signalChatSidebarOpen();
              setChatSidebarCollapsed((prev) => !prev);
            }}
            className="sticky top-0 shrink-0 border-r border-border"
          />
        )}
        <main
          id="main-content"
          tabIndex={-1}
          className={classNames(
            'relative flex-1 min-w-0 flex flex-col outline-none',
            hideHeader ? 'bg-bg ' : ''
          )}
          data-demo-mode={demoEnabled ? 'on' : 'off'}
        >
          <div
            data-chat-scroll-owner={
              !hideHeader && isViewportConstrainedRoute && stickyChatLayoutActive
                ? 'transcript'
                : undefined
            }
            className={classNames(
              hideHeader
                ? 'contents'
                : isViewportConstrainedRoute
                  ? 'relative flex min-h-0 min-w-0 flex-1 flex-col'
                  : 'relative flex w-full min-w-0 max-w-full flex-col min-h-screen',
              !hideHeader && isViewportConstrainedRoute
                ? stickyChatLayoutActive
                  ? 'overflow-hidden'
                  : 'overflow-y-auto'
                : undefined
            )}
          >
            {!hideHeader && (
              <div
                key="shell-header"
                className={classNames(
                  'relative z-30 w-full min-w-0',
                  isViewportConstrainedRoute ? 'shrink-0' : undefined
                )}
              >
                <Header
                  onToggleSidebar={shellSidebarEnabled && !shouldRenderChatSidebar ? toggleSidebar : undefined}
                  sidebarCollapsed={headerSidebarCollapsed}
                  notificationCount={notificationCount}
                  notificationState={notificationState}
                  onRetryNotifications={retryNotifications}
                  onOpenNotifications={handleOpenNotifications}
                />
              </div>
            )}
            <div
              key="route-content"
              data-chat-scroll-owner={
                hideHeaderViewportShell && stickyChatLayoutActive
                  ? 'transcript'
                  : undefined
              }
              className={classNames(
                hideHeader
                  ? hideHeaderViewportShell
                    ? 'relative flex min-h-0 flex-1 flex-col'
                    : 'relative flex min-h-screen flex-1 flex-col'
                  : 'relative flex min-h-0 min-w-0 w-full max-w-full flex-1 flex-col',
                hideHeader
                  ? hideHeaderViewportShell
                    ? 'min-w-0 items-stretch justify-start overflow-hidden px-0 py-0'
                    : 'items-center justify-center overflow-auto px-4 py-10 sm:px-8'
                  : undefined
              )}
            >
              {children}
              {shortcutLoading && renderShortcutOverlay()}
            </div>
          </div>
          {/* Mobile Drawer for ChatSidebar when the persistent sidebar is enabled */}
          {shellSidebarEnabled && showChatSidebar && isMobileViewport && (
            <Drawer
              title={
                // Named after what ChatSidebar shows on this route (XP-11).
                isMainChatRoute(location.pathname, location.search)
                  ? t('common:chatSidebar.title', 'Chats')
                  : t('common:chatSidebar.menuTitle', 'Menu')
              }
              styles={{ header: { display: 'none' }, body: { padding: 0, overflow: 'hidden' } }}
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
                      ariaLabel={t('common:close', { defaultValue: 'Close' }) as string}
                      title={t('common:close', { defaultValue: 'Close' }) as string}
                      className="-ml-1 h-11 w-11 sm:h-7 sm:w-7 sm:min-w-0 sm:min-h-0"
                    >
                      <XIcon className="h-5 w-5 text-text-muted " />
                    </IconButton>
                    <span>{t('sidebarTitle')}</span>
                  </div>

                  <div className="flex items-center space-x-3">
                    <Tooltip
                      title={t('settings:generalSettings.systemData.deleteChatHistory.label', {
                        defaultValue: t(
                          'settings:generalSettings.system.deleteChatHistory.label'
                        ) as string,
                      })}
                      placement="left"
                    >
                      <IconButton
                        ariaLabel={
                          t('settings:generalSettings.systemData.deleteChatHistory.label', {
                            defaultValue: t(
                              'settings:generalSettings.system.deleteChatHistory.label'
                            ) as string,
                          }) as string
                        }
                        onClick={async () => {
                          const source = captureChatDraftSource(captureSelectionFence?.());
                          const ok = await confirmDanger({
                            title: t('common:confirmTitle', {
                              defaultValue: 'Please confirm',
                            }),
                            content: t(
                              'settings:generalSettings.systemData.deleteChatHistory.confirm',
                              {
                                defaultValue: t(
                                  'settings:generalSettings.system.deleteChatHistory.confirm'
                                ) as string,
                              }
                            ),
                            okText: t('common:delete', { defaultValue: 'Delete' }),
                            cancelText: t('common:cancel', { defaultValue: 'Cancel' }),
                          });

                          if (!ok || !source.isCurrent()) return;
                          if (clearChat({ discardTemporaryConfirmed: true }) === false) return;

                          const db = new PageAssistDatabase();
                          try {
                            await db.deleteAllChatHistory();
                          } catch {
                            message.error(t('common:deleteHistoriesError'));
                            return;
                          }
                          await queryClient.invalidateQueries({
                            queryKey: ['fetchChatHistory'],
                          });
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
              <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />
            </Drawer>
          )}

          {!hideHeader && modelSettingsDialog.present && (
            <Suspense fallback={null}>
              <CurrentChatModelSettings
                open={openModelSettings}
                setOpen={setOpenModelSettings}
                afterClose={modelSettingsDialog.afterClose}
                useDrawer
                isOCREnabled={useOCR}
              />
            </Suspense>
          )}

          {/* Quick Chat Helper floating button (legacy layout only) */}
          {shellSidebarEnabled && !showChatSidebar && <QuickChatHelperButton />}

          {/* Timeline Modal - lazy-loaded */}
          {!hideHeader && (
            <Suspense fallback={null}>
              <TimelineModal />
            </Suspense>
          )}

          {/* Command Palette - global keyboard shortcut ⌘K */}
          {shellCommandsEnabled && (
            <CommandPaletteHost commandPaletteProps={commandPaletteProps} />
          )}

          {/* Shared walkthrough runner for route-level tour controls */}
          <Suspense fallback={null}>
            <TutorialRunner />
          </Suspense>

          <Suspense fallback={null}>
            <TutorialPrompt excludedRoutes={PAGE_OWNED_TUTORIAL_ROUTES} />
          </Suspense>

          {/* Quick Ingest Modal Host - listens for global open events */}
          <QuickIngestModalHost />

          {/* Notes Dock Host - floating notes panel */}
          <NotesDockHost />

          <BuddyShellHost root="web" />

          {/* Keep page help available in every shell with its existing demand loading. */}
          <PageHelpModalHost
            modeNavigationEnabled={!hideHeader}
            sidebarToggleEnabled={shellSidebarEnabled}
            quickChatEnabled={shellSidebarEnabled}
          />


          {/* Workflow landing modal + active workflow overlay */}
          <WorkflowIntegrationHost autoShowPaths={['/']} />

          <BackendUnavailableModalGate
            backendUnavailableDetail={backendUnavailableDetail}
            fatalBackendRecoveryActive={fatalBackendRecoveryActive}
            isChecking={isChecking}
            onClose={closeBackendUnavailableModal}
            onConsumeHiddenDetail={closeBackendUnavailableModal}
            onOpenHealth={openHealthDiagnostics}
            onRetry={retryConnectionCheck}
            presentation={useInlineBackendUnavailableAlert ? 'inline' : 'modal'}
            t={t}
          />
        </main>
      </div>
    </BuddyShellRenderContextProvider>
  );
};

type LayoutShellOverrides = {
  hideHeader?: boolean;
  hideSidebar?: boolean;
  sourcePath?: string;
};

type LayoutShellContextValue = {
  inShell: boolean;
  setOverrides?: (overrides: LayoutShellOverrides | null) => void;
};

type LayoutShellGlobal = {
  mounted: boolean;
  ownerId?: string;
  setOverrides?: (overrides: LayoutShellOverrides | null) => void;
};

const LayoutShellContext = React.createContext<LayoutShellContextValue>({
  inShell: false,
});

const getGlobalShell = (): LayoutShellGlobal | null => {
  if (typeof globalThis === 'undefined') return null;
  const scope = globalThis as typeof globalThis & {
    __tldwOptionShell?: LayoutShellGlobal;
  };
  if (!scope.__tldwOptionShell) {
    scope.__tldwOptionShell = { mounted: false };
  }
  return scope.__tldwOptionShell;
};

/**
 * Component for when OptionLayout is nested inside an existing shell.
 * Extracted to satisfy React's Rules of Hooks (hooks must not be conditional).
 */
function NestedLayoutContent({
  props,
  shell,
  globalShell,
}: {
  props: OptionLayoutProps;
  shell: LayoutShellContextValue;
  globalShell: LayoutShellGlobal | null;
}) {
  const location = useLocation();
  const requestedOverrides = React.useMemo(() => {
    const overrides: LayoutShellOverrides = {};
    if (props.hideHeader) overrides.hideHeader = true;
    if (props.hideSidebar) overrides.hideSidebar = true;
    if (Object.keys(overrides).length === 0) return null;
    overrides.sourcePath = location.pathname;
    return overrides;
  }, [location.pathname, props.hideHeader, props.hideSidebar]);

  React.useEffect(() => {
    const setOverrides = shell.setOverrides || globalShell?.setOverrides;
    if (!setOverrides || !requestedOverrides) return;
    setOverrides(requestedOverrides);
    return () => setOverrides?.(null);
  }, [globalShell?.setOverrides, requestedOverrides, shell.setOverrides]);

  return <>{props.children}</>;
}

/**
 * Component for when OptionLayout is the root shell.
 * Extracted to satisfy React's Rules of Hooks (hooks must not be conditional).
 */
function RootLayoutShell({
  props,
  globalShell,
  ownerId,
}: {
  props: OptionLayoutProps;
  globalShell: LayoutShellGlobal | null;
  ownerId: string;
}) {
  const [overrides, setOverrides] = React.useState<LayoutShellOverrides | null>(null);
  const location = useLocation();
  const allowNestedHideHeader = props.allowNestedHideHeader !== false;
  const allowNestedHideSidebar = props.allowNestedHideSidebar !== false;
  const overridesMatch = !overrides?.sourcePath || overrides.sourcePath === location.pathname;
  const effectiveHideHeader =
    (allowNestedHideHeader && overridesMatch && overrides?.hideHeader) || props.hideHeader || false;
  const effectiveHideSidebar =
    (allowNestedHideSidebar && overridesMatch && overrides?.hideSidebar) ||
    props.hideSidebar ||
    false;

  React.useEffect(() => {
    if (!globalShell) return;
    globalShell.mounted = true;
    globalShell.ownerId = ownerId;
    globalShell.setOverrides = setOverrides;
    return () => {
      if (globalShell.setOverrides === setOverrides && globalShell.ownerId === ownerId) {
        globalShell.setOverrides = undefined;
        globalShell.mounted = false;
        globalShell.ownerId = undefined;
      }
    };
  }, [globalShell, ownerId, setOverrides]);

  React.useEffect(() => {
    if (!overrides?.sourcePath) return;
    if (overrides.sourcePath !== location.pathname) {
      setOverrides(null);
    }
  }, [location.pathname, overrides?.sourcePath]);

  const notificationsEnabled = !effectiveHideHeader;
  const shellContextValue = React.useMemo<LayoutShellContextValue>(
    () => ({ inShell: true, setOverrides }),
    [setOverrides]
  );
  const workspaceRouteKey = getChatWorkspaceRouteKey(location.pathname, location.search) ??
    (location.pathname === '/research-workspace' ? location.pathname : null);
  const isPlaygroundRoute = ['/chat', '/model-playground'].includes(
    location.pathname
  );

  const content = (
    <DemoModeProvider>
      <NotificationRuntimeOwner enabled={notificationsEnabled}>
        <LayoutShellContext.Provider value={shellContextValue}>
          <OptionLayoutInner
            {...props}
            hideHeader={effectiveHideHeader}
            hideSidebar={effectiveHideSidebar}
          />
        </LayoutShellContext.Provider>
      </NotificationRuntimeOwner>
    </DemoModeProvider>
  );
  return (
    <HistorySelectionProvider
      key={workspaceRouteKey ?? 'chat'}
      active={Boolean(workspaceRouteKey) || isPlaygroundRoute}
      storageKey={workspaceRouteKey ? undefined : 'tldw-h1-playground-reference'}
      onCapture={(capture) => {
        const display = formatSelectedHistory(capture);
        useStoreMessageOption.setState({ history: display.history, messages: display.messages });
      }}
    >
      <WorkspaceChatRouteSearchContext.Provider value={location.search}>
        {content}
      </WorkspaceChatRouteSearchContext.Provider>
    </HistorySelectionProvider>
  );
}

function NotificationRuntimeOwner({
  children,
  enabled,
}: {
  children: React.ReactNode;
  enabled: boolean;
}) {
  const { demoEnabled } = useDemoMode();
  return (
    <NotificationLifecycleProvider enabled={enabled && !demoEnabled}>
      <NotificationToastBridge />
      <NewSignInBanner />
      {children}
    </NotificationLifecycleProvider>
  );
}

export default function OptionLayout(props: OptionLayoutProps) {
  const shell = useContext(LayoutShellContext);
  const globalShell = getGlobalShell();
  const ownerId = React.useId();
  // A retiring route's global registration does not establish React ancestry.
  if (shell.inShell) {
    return <NestedLayoutContent props={props} shell={shell} globalShell={globalShell} />;
  }

  // We're the root shell
  return <RootLayoutShell props={props} globalShell={globalShell} ownerId={ownerId} />;
}
