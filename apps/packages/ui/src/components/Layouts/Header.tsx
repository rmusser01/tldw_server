import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import React from "react"
import { useTranslation } from "react-i18next"
import { useLocation, useNavigate } from "react-router-dom"
import { Button, Input, InputNumber, Modal, Tooltip } from "antd"
import { LiveRegion, useAnnounce, useLiveAnnouncement } from "@/components/a11y/LiveAnnouncer"
import { isMac } from "@/hooks/keyboard/useKeyboardShortcuts"
import { useActiveChatTitle } from "@/hooks/useActiveChatTitle"
import { useVerifiedChatOwner } from "@/hooks/useChatDraftOwner"
import { useMessageOption } from "~/hooks/useMessageOption"
import { useSetting } from "@/hooks/useSetting"
import { HEADER_SHORTCUTS_EXPANDED_SETTING } from "@/services/settings/ui-settings"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { ChatHeader } from "./ChatHeader"
import { AccountMenu } from "./AccountMenu"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { TtsClipsDrawer } from "@/components/Sidepanel/Chat/TtsClipsDrawer"
import { useDarkMode } from "@/hooks/useDarkmode"
import { useSelectedCharacter } from "@/hooks/useSelectedCharacter"
import { startSavedChat as startNewSavedChat } from "@/hooks/chat/start-saved-chat"
import type { Character } from "@/types/character"
import { dispatchOpenAssistantSelect } from "@/utils/assistant-select-events"
import { dispatchCharacterChatModeIntent } from "@/utils/character-chat-mode-intent"
import { buildCharacterChatPath } from "@/routes/route-paths"
import { useRouteTransitionStore } from "@/store/route-transition"
import {
  tldwClient,
  type ConversationShareLinkSummary,
  type ScopedRequestOptions,
} from "@/services/tldw/TldwApiClient"
import {
  buildConversationShareUrl,
  getActiveShareLinkCount,
  getShareLinkNames,
  isShareLinkActive,
  isShareLinkRevoked,
  sortShareLinksByCreatedDesc,
} from "./chat-share-links"
import { getHeaderActionPolicy } from "./header-action-policy"
import type { NotificationLifecycleState } from "@/services/notification-lifecycle"
import { useServerChatSaveStatus } from "@/hooks/chat/useServerChatSaveStatus"
import { useForkParentChat } from "@/hooks/chat/useForkParentChat"
import { buildServerChatPath } from "@/hooks/chat/server-chat-route"
import { exportServerChat } from "@/services/chat-transcript-export"
import { describeUnverifiedChatExport, runChatExport } from "@/components/Common/chat-export-action"
import { loadServicePromptSnapshot, resolveServicePromptScope } from "@/services/service-prompts"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import type { FolderOperation } from "@/store/folder"
import type { TranscriptFormat } from "@/utils/chat-transcript"
import { resolveChatPersistenceKind } from "@/utils/chat-persistence-status"
import { describeChatOrganizationLoadError, describeChatShareLinkRequestError, describeChatTitleDeviceCopyFailure, describeChatTitleRequestError } from "@/utils/server-error-message"

const FolderPickerModal = React.lazy(
  () => import("@/components/Sidepanel/Chat/FolderPickerModal")
)

const shareControlClass = "!rounded-lg [@media(pointer:coarse)]:min-h-11"
const shareFieldClass = `${shareControlClass} min-h-8 [&_.ant-input-number-input]:[@media(pointer:coarse)]:min-h-11`
const shareButtonClass = `${shareControlClass} max-w-full !h-auto !whitespace-normal !text-control [overflow-wrap:anywhere]`
const shareActionClass = `${shareButtonClass} min-h-8`
const compactShareActionClass = `${shareButtonClass} min-h-7`

type Props = {
  onToggleSidebar?: () => void
  sidebarCollapsed?: boolean
  /** Unread notification count (passed through to ChatHeader bell) */
  notificationCount?: number
  /** Callback when notification bell is clicked */
  onOpenNotifications?: () => void
  notificationState?: NotificationLifecycleState
  onRetryNotifications?: () => void | Promise<void>
}

export const Header: React.FC<Props> = ({
  onToggleSidebar,
  sidebarCollapsed = false,
  notificationCount,
  onOpenNotifications,
  notificationState,
  onRetryNotifications
}) => {
  const message = useAnnouncingMessage()
  const { t } = useTranslation([
    "option",
    "common",
    "settings",
    "playground"
  ])
  const announce = useAnnounce()
  const cmdKey = isMac ? "⌘" : "Ctrl+"
  const [headerShortcutsExpanded, setHeaderShortcutsExpanded] = useSetting(
    HEADER_SHORTCUTS_EXPANDED_SETTING
  )
  const hostedMode = isHostedTldwDeployment()
  const { config, authorityLoading } = useCanonicalConnectionConfig()
  const hasPersonalAccount =
    !authorityLoading && config?.authMode === "multi-user" &&
    Boolean(config.accessToken?.trim())
  const { mode: themeMode, toggleDarkMode } = useDarkMode()
  const { clearChat, historyId, temporaryChat, setTemporaryChat, serverChatId, serverChatLoadState, messages, effectiveAssistantState } =
    useMessageOption()
  // The session badge reports acknowledged persistence, not connectivity (CS-03).
  const serverChatSaveStatus = useServerChatSaveStatus(serverChatId)
  const persistenceKind = resolveChatPersistenceKind({
    temporaryChat,
    serverChatId,
    serverSaveStatus: serverChatSaveStatus,
    // A chat that failed to open must not read "Saved" (CS-06).
    serverChatNotLoaded: serverChatLoadState === "failed" && !messages?.length
  })
  const [selectedCharacter, setSelectedCharacter] = useSelectedCharacter<Character | null>(
    null
  )
  const navigate = useNavigate()
  const location = useLocation()
  const { title: activeTitle, renameTitle, owner: titleOwner, ready: titleReady, isCurrent: titleIsCurrent } = useActiveChatTitle()
  type TitleEdit = {
    owner: typeof titleOwner
    value: string
  }
  const [titleEdit, setTitleEdit] = React.useState<TitleEdit | null>(null)
  const [titleFailure, setTitleFailure] = React.useState<(TitleEdit & { feedback: string }) | null>(null)
  const [ttsClipsOpen, setTtsClipsOpen] = React.useState(false)
  const [shareAnnouncements, announceShare, clearShareAnnouncements] = useLiveAnnouncement()
  const [shareModalOpen, setShareModalOpen] = React.useState(false)
  const [shareLinks, setShareLinks] = React.useState<ConversationShareLinkSummary[]>([])
  const [shareLinksLoading, setShareLinksLoading] = React.useState(false)
  const [shareCreateLoading, setShareCreateLoading] = React.useState(false)
  const [shareRevokeLoadingId, setShareRevokeLoadingId] = React.useState<string | null>(null)
  const [shareTtlHours, setShareTtlHours] = React.useState(24)
  const [shareLabel, setShareLabel] = React.useState("")
  const [shareError, setShareError] = React.useState<string | null>(null)
  const [shareListError, setShareListError] = React.useState<string | null>(null)
  const [manualShareLink, setManualShareLink] = React.useState<{ id: string; url: string } | null>(null)
  const [copiedShareId, setCopiedShareId] = React.useState<string | null>(null)
  const headerActionPolicy = React.useMemo(
    () => getHeaderActionPolicy(location.pathname, location.search),
    [location.pathname, location.search]
  )
  const isChatRoute = headerActionPolicy.showChatSessionActions
  const titleVisible = React.useRef(headerActionPolicy.showChatTitle)
  React.useLayoutEffect(() => {
    titleVisible.current = headerActionPolicy.showChatTitle
  }, [headerActionPolicy.showChatTitle])
  // CM-12: a branch leads back to the chat it came from. Opening it through
  // the chat's address adds a history entry, so Back returns to the branch.
  const forkParent = useForkParentChat(isChatRoute && !temporaryChat ? serverChatId : null)
  // CS-09: the open saved chat can be exported (read from the server) and filed.
  const savedChatId = isChatRoute && !temporaryChat ? serverChatId : null
  const shareChatId = historyId === "temp" ? null : savedChatId
  const { requestScope: savedChatRequestScope, isCurrent: savedChatOwnerIsCurrent, retryVerification } = useVerifiedChatOwner({
    enabled: Boolean(shareChatId),
    verifyBrowserPrincipal: true
  })
  const shareContext = React.useMemo(() => ({ chatId: shareChatId, requestScope: savedChatRequestScope }), [shareChatId, savedChatRequestScope])
  const shareContextRef = React.useRef(shareContext)
  shareContextRef.current = shareContext
  const shareController = React.useRef<AbortController | null>(null)
  const shareReadRevision = React.useRef(0)
  const shareModalRevision = React.useRef(0)
  const shareCopyRevision = React.useRef(0)
  const shareContextIsCurrent = React.useCallback(() =>
    shareContextRef.current === shareContext &&
    shareController.current?.signal.aborted === false &&
    Boolean(shareContext.chatId && shareContext.requestScope && savedChatOwnerIsCurrent()),
    [shareContext, savedChatOwnerIsCurrent]
  )

  const closeShareModal = React.useCallback(() => {
    shareModalRevision.current++
    clearShareAnnouncements()
    setShareModalOpen(false)
    setShareError(null)
    setManualShareLink(null)
    setCopiedShareId(null)
  }, [clearShareAnnouncements])

  React.useLayoutEffect(() => {
    const controller = new AbortController()
    shareController.current = controller
    closeShareModal()
    setShareLinks([])
    setShareListError(null)
    setShareLinksLoading(false)
    setShareCreateLoading(false)
    setShareRevokeLoadingId(null)
    setShareLabel("")
    return () => {
      controller.abort()
      shareController.current = null
    }
  }, [closeShareModal, shareContext])

  const runShareRequest = React.useCallback(async <T,>(
    send: (chatId: string, options: ScopedRequestOptions) => Promise<T>
  ): Promise<T | null> => {
    const { chatId, requestScope } = shareContext
    const signal = shareController.current?.signal
    if (!chatId || !requestScope || !signal || !shareContextIsCurrent()) return null
    const source = captureChatDraftSource(shareContextIsCurrent)
    const snapshot = await loadServicePromptSnapshot([], { requestScope, signal })
    const isCurrent = () => source.isCurrent() && !snapshot.scopeSignal.aborted
    try {
      if (!isCurrent()) return null
      const result = await send(chatId, { requestScope: snapshot.requestScope, signal: snapshot.scopeSignal })
      return isCurrent() ? result : null
    } finally {
      snapshot.release()
    }
  }, [shareContext, shareContextIsCurrent])

  const [folderPicker, setFolderPicker] = React.useState<{ chatId: string; operation: FolderOperation } | null>(null)
  // The picker reads and edits folders for the account and chat it opened on.
  const openFolderPicker = React.useCallback(async () => {
    if (!savedChatId) return
    const source = captureChatDraftSource()
    try {
      const requestScope = await resolveServicePromptScope()
      if (source.isCurrent())
        setFolderPicker({ chatId: savedChatId, operation: { requestScope, isCurrent: source.isCurrent } })
    } catch (error) {
      if (source.isCurrent()) message.error(describeChatOrganizationLoadError(error, t, "folders"))
    }
  }, [message, savedChatId, t])
  const exportOpenChat = React.useCallback(
    async (format: TranscriptFormat) => {
      const { chatId, requestScope } = shareContext
      if (!chatId) return
      if (!requestScope || !shareContextIsCurrent()) {
        retryVerification()
        message.error(describeUnverifiedChatExport(t))
        return
      }
      const { isCurrent } = captureChatDraftSource(shareContextIsCurrent)
      const signal = shareController.current?.signal
      await runChatExport({
        chatId,
        t,
        requestScope,
        isCurrent,
        announce,
        run: () => exportServerChat(chatId, format, { title: activeTitle, requestScope, signal, isCurrent })
      })
    },
    [activeTitle, announce, message, retryVerification, shareContext, shareContextIsCurrent, t]
  )

  const isEditingTitle = titleReady && titleEdit?.owner === titleOwner
  const chatTitle = isEditingTitle ? titleEdit.value : activeTitle

  const openCommandPalette = React.useCallback(() => {
    if (typeof window === "undefined") return
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
  }, [])

  const openShortcutsModal = React.useCallback(() => {
    if (typeof window === "undefined") return
    window.dispatchEvent(new CustomEvent("tldw:open-shortcuts-modal"))
  }, [])

  const openCompanionHome = React.useCallback(() => {
    navigate("/")
  }, [navigate])

  const toggleHeaderShortcuts = React.useCallback((next?: boolean) => {
    void setHeaderShortcutsExpanded((prev) =>
      typeof next === "boolean" ? next : !prev
    ).catch(() => {
      // ignore storage write failures
    })
  }, [setHeaderShortcutsExpanded])

  const handleTitleEditStart = React.useCallback(() => {
    setTitleFailure(null)
    setTitleEdit({ owner: titleOwner, value: activeTitle })
  }, [activeTitle, titleOwner])

  const handleTitleCommit = React.useCallback(
    async (value: string) => {
      // Keep a newer edit visible while the previous rename is still pending.
      if (titleOwner.saving) return
      setTitleEdit(null)
      setTitleFailure(null)
      try {
        const result = await renameTitle(value)
        if (!result || !titleIsCurrent()) return
        if (result.deviceCopyFailed) message.warning(describeChatTitleDeviceCopyFailure(t))
        else if (titleVisible.current && result.title !== activeTitle) {
          announce(t("common:chatTitleUpdated", "Chat title updated."))
        }
      } catch (error) {
        if (titleIsCurrent()) {
          setTitleFailure({ owner: titleOwner, value, feedback: describeChatTitleRequestError(error, t, Boolean(titleOwner.serverChatId)) })
        }
      }
    },
    [activeTitle, announce, message, renameTitle, t, titleIsCurrent, titleOwner]
  )

  const startSavedChat = React.useCallback(() => {
    startNewSavedChat({ clearChat, setTemporaryChat, setSelectedCharacter })
  }, [clearChat, setSelectedCharacter, setTemporaryChat])

  const startTemporaryChat = React.useCallback(() => {
    if (clearChat() === false) return
    setTemporaryChat(true)
    void setSelectedCharacter(null)
  }, [clearChat, setSelectedCharacter, setTemporaryChat])

  const startCharacterChat = React.useCallback(() => {
    const characterId = selectedCharacter?.id ?? null
    if (!isChatRoute) {
      navigate(buildCharacterChatPath({ characterId }))
      return
    }
    dispatchCharacterChatModeIntent({
      source: "chat-header",
      characterId
    })
    if (!selectedCharacter?.id) {
      dispatchOpenAssistantSelect({
        tab: "character",
        applyAs: "tracked",
        source: "chat-header"
      })
      return
    }
    if (typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent("tldw:focus-composer"))
    }
  }, [isChatRoute, navigate, selectedCharacter])

  const refreshShareLinks = React.useCallback(async () => {
    if (!shareContextIsCurrent()) return
    const revision = ++shareReadRevision.current
    const isCurrent = () => shareContextIsCurrent() && shareReadRevision.current === revision
    setShareLinksLoading(true)
    setShareListError(null)
    try {
      const response = await runShareRequest((chatId, options) => tldwClient.listConversationShareLinks(chatId, options))
      if (!isCurrent() || response === null) return
      if (!Array.isArray(response?.links) || (response.conversation_id && response.conversation_id !== shareContext.chatId)) {
        throw new Error("The share link list could not be verified")
      }
      setShareLinks(sortShareLinksByCreatedDesc(response.links))
    } catch (error) {
      if (isCurrent()) setShareListError(describeChatShareLinkRequestError(error, t, "list"))
    } finally {
      if (isCurrent()) setShareLinksLoading(false)
    }
  }, [runShareRequest, shareContext.chatId, shareContextIsCurrent, t])

  React.useEffect(() => {
    if (!shareModalOpen) return
    void refreshShareLinks()
  }, [refreshShareLinks, shareModalOpen])

  React.useEffect(() => {
    void refreshShareLinks()
  }, [refreshShareLinks])

  const shareLinkNames = React.useMemo(() => getShareLinkNames(shareLinks), [shareLinks])
  const activeShareCount = React.useMemo(
    () => getActiveShareLinkCount(shareLinks),
    [shareLinks]
  )
  const shareStatusLabel = React.useMemo(() => {
    if (activeShareCount > 0) {
      return t("playground:header.shareStatusActive", "{{count}} active link(s)", {
        count: activeShareCount
      }) as string
    }
    if (shareLinks.length > 0) {
      return t(
        "playground:header.shareStatusInactive",
        "Shared links inactive"
      ) as string
    }
    return null
  }, [activeShareCount, shareLinks.length, t])

  const openShareModal = React.useCallback(() => {
    if (!shareContextIsCurrent()) return
    setShareError(null)
    setShareModalOpen(true)
  }, [shareContextIsCurrent])

  const openWorkflowAutomation = React.useCallback(() => {
    const query = serverChatId
      ? `?source=chat-share&conversationId=${encodeURIComponent(serverChatId)}`
      : "?source=chat-share"
    closeShareModal()
    navigate(`/workflow-editor${query}`)
  }, [closeShareModal, navigate, serverChatId])

  const handleCopyShareLink = React.useCallback(
    async (link: ConversationShareLinkSummary, created = false) => {
      if (!shareContextIsCurrent() || !isShareLinkActive(link)) return
      const modal = shareModalRevision.current
      const copy = ++shareCopyRevision.current
      const isCurrent = () => shareContextIsCurrent() && shareModalRevision.current === modal && shareCopyRevision.current === copy
      const shareUrl = buildConversationShareUrl(window.location.origin, link)
      setCopiedShareId(null)
      setManualShareLink(null)
      setShareError(null)
      if (!shareUrl) {
        setShareError(
          created
            ? t("common:requestError.chatShareCreatedAddressUnavailable", "Share link created. Refresh the share links to find it.")
            : t("common:requestError.chatShareCopyAddressUnavailable", "Could not find the link to copy. Refresh the share links and try again.")
        )
        return
      }
      try {
        await navigator.clipboard.writeText(shareUrl)
      } catch {
        if (!isCurrent()) return
        setManualShareLink({ id: link.id, url: shareUrl })
        setShareError(created
          ? t("common:requestError.chatShareCreatedCopyFailed", "Share link created. Select the link below to copy it manually.")
          : t("common:requestError.chatShareCopyFailed", "Select the link below to copy it manually."))
        return
      }
      if (!isCurrent()) return
      setCopiedShareId(link.id)
      announceShare(created
        ? t("common:share.notification.createdAndCopied", "Share link created and copied to clipboard.")
        : t("common:share.notification.copied", "Share link copied to clipboard."))
      window.setTimeout(() => {
        if (isCurrent()) setCopiedShareId(null)
      }, 1800)
    },
    [announceShare, shareContextIsCurrent, t]
  )

  const handleCreateShareLink = React.useCallback(async () => {
    if (!shareContextIsCurrent() || shareCreateLoading) return
    const modal = shareModalRevision.current
    const modalIsCurrent = () => shareContextIsCurrent() && shareModalRevision.current === modal
    const label = shareLabel.trim() || undefined
    const ttlSeconds = Math.max(300, Math.round((shareTtlHours || 1) * 3600))
    setShareCreateLoading(true)
    setShareError(null)
    setManualShareLink(null)
    try {
      const created = await runShareRequest((chatId, options) => tldwClient.createConversationShareLink(chatId, {
        permission: "view",
        ttl_seconds: ttlSeconds,
        label
      }, options))
      if (created === null || !shareContextIsCurrent()) return
      if (!created?.share_id?.trim()) throw new Error("The share creation was not acknowledged")
      const { share_id: id, ...fields } = created
      const link = { id, label, ...fields }
      setShareLinks((current) => sortShareLinksByCreatedDesc([link, ...current.filter((item) => item.id !== id)]))
      void refreshShareLinks()
      if (modalIsCurrent()) void handleCopyShareLink(link, true)
    } catch (error) {
      if (modalIsCurrent()) setShareError(describeChatShareLinkRequestError(error, t, "create"))
    } finally {
      if (shareContextIsCurrent()) setShareCreateLoading(false)
    }
  }, [handleCopyShareLink, refreshShareLinks, runShareRequest, shareContextIsCurrent, shareCreateLoading, shareLabel, shareTtlHours, t])

  const handleRevokeShareLink = React.useCallback(
    async (shareId: string) => {
      if (!shareContextIsCurrent() || !shareId || shareRevokeLoadingId) return
      const modal = shareModalRevision.current
      const modalIsCurrent = () => shareContextIsCurrent() && shareModalRevision.current === modal
      shareCopyRevision.current++
      setCopiedShareId(null)
      setShareRevokeLoadingId(shareId)
      setShareError(null)
      setManualShareLink(null)
      try {
        const revoked = await runShareRequest((chatId, options) => tldwClient.revokeConversationShareLink(chatId, shareId, options))
        if (revoked === null || !shareContextIsCurrent()) return
        if (!revoked?.success || revoked.share_id !== shareId) throw new Error("The share revocation was not acknowledged")
        if (modalIsCurrent()) announceShare(t("common:share.notification.revoked", "Share link revoked."))
        const revokedAt = new Date().toISOString()
        setShareLinks((current) => current.map((link) => link.id === shareId
          ? { ...link, revoked_at: revokedAt, token: null, share_path: null }
          : link))
        void refreshShareLinks()
      } catch (error) {
        if (modalIsCurrent()) setShareError(describeChatShareLinkRequestError(error, t, "revoke"))
      } finally {
        if (shareContextIsCurrent()) setShareRevokeLoadingId(null)
      }
    },
    [announceShare, refreshShareLinks, runShareRequest, shareContextIsCurrent, shareRevokeLoadingId, t]
  )

  const shareButtonDisabled = !shareContextIsCurrent()

  return (
    <>
      <ChatHeader
        t={t}
        temporaryChat={temporaryChat}
        historyId={historyId}
        chatTitle={chatTitle}
        isEditingTitle={isEditingTitle}
        onTitleChange={(value) => setTitleEdit({ owner: titleOwner, value })}
        onTitleEditStart={handleTitleEditStart}
        onTitleCancel={() => setTitleEdit(null)}
        onTitleCommit={handleTitleCommit}
        onToggleSidebar={onToggleSidebar}
        sidebarCollapsed={sidebarCollapsed}
        onOpenCompanionHome={openCompanionHome}
        onOpenCommandPalette={openCommandPalette}
        onOpenShortcutsModal={openShortcutsModal}
        onOpenShareModal={
          headerActionPolicy.showShareConversation ? openShareModal : undefined
        }
        shareStatusLabel={
          headerActionPolicy.showShareConversation ? shareStatusLabel : null
        }
        shareButtonDisabled={shareButtonDisabled}
        onOpenSettings={() => {
          const target = hostedMode ? "/account" : "/settings/tldw"
          useRouteTransitionStore.getState().start(target)
          navigate(target)
        }}
        onToggleTheme={toggleDarkMode}
        themeMode={themeMode}
        onStartSavedChat={
          headerActionPolicy.showChatSessionActions ? startSavedChat : undefined
        }
        onStartTemporaryChat={
          headerActionPolicy.showChatSessionActions
            ? startTemporaryChat
            : undefined
        }
        onStartCharacterChat={
          headerActionPolicy.showChatSessionActions
            ? startCharacterChat
            : undefined
        }
        canSaveTemporaryChat={
          headerActionPolicy.showChatSessionActions &&
          Boolean(temporaryChat) &&
          !serverChatId &&
          (messages?.length ?? 0) > 0
        }
        onSaveTemporaryChat={
          headerActionPolicy.showChatSessionActions
            ? () => {
                if (typeof window !== "undefined") {
                  window.dispatchEvent(
                    new CustomEvent("tldw:save-temporary-chat")
                  )
                }
              }
            : undefined
        }
        activeCharacterName={
          effectiveAssistantState?.kind === "character"
            ? effectiveAssistantState.displayName
            : null
        }
        showChatTitle={headerActionPolicy.showChatTitle}
        showSessionModeBadge={headerActionPolicy.showSessionModeBadge}
        persistenceKind={persistenceKind}
        parentChatTitle={forkParent?.title ?? null}
        onOpenParentChat={forkParent ? () => navigate(buildServerChatPath(forkParent.id)) : undefined}
        onExportChat={shareChatId ? (format) => void exportOpenChat(format) : undefined}
        onEditFolders={savedChatId ? () => void openFolderPicker() : undefined}
        shortcutsExpanded={headerShortcutsExpanded}
        onToggleShortcuts={toggleHeaderShortcuts}
        commandKeyLabel={cmdKey}
        notificationCount={notificationCount}
        onOpenNotifications={onOpenNotifications}
        notificationState={notificationState}
        onRetryNotifications={onRetryNotifications}
        renderAccountMenu={hasPersonalAccount
          ? (onClose) => (
              <AccountMenu
                onClose={onClose}
                onOpenNotifications={onOpenNotifications}
                notificationCount={notificationCount}
                notificationState={notificationState}
                onRetryNotifications={onRetryNotifications}
              />
            )
          : undefined}
      />
      {titleReady && titleOwner.saving && headerActionPolicy.showChatTitle ? (
        <div role="status" className="px-3 py-1 text-sm text-text-muted">
          {t("playground:header.titleSaving", "Saving conversation title…")}
        </div>
      ) : null}
      {titleReady && titleFailure?.owner === titleOwner && headerActionPolicy.showChatTitle ? (
        <div role="alert" className="px-3 py-1 text-sm text-danger">
          {titleFailure.feedback}{" "}
          <button type="button" className="underline" onClick={() => {
            setTitleEdit(titleFailure)
            setTitleFailure(null)
          }}>
            {t("playground:header.titleSaveRetry", "Retry rename")}
          </button>
        </div>
      ) : null}
      {ttsClipsOpen ? (
        <TtsClipsDrawer
          open={ttsClipsOpen}
          onClose={() => setTtsClipsOpen(false)}
        />
      ) : null}
      {folderPicker?.operation.isCurrent() ? (
        <React.Suspense fallback={null}>
          <FolderPickerModal
            open
            conversationId={folderPicker.chatId}
            operation={folderPicker.operation}
            onClose={() => setFolderPicker(null)}
          />
        </React.Suspense>
      ) : null}
      <Modal
        open={shareModalOpen}
        onCancel={closeShareModal}
        title={t("playground:header.shareModalTitle", "Share chat")}
        destroyOnHidden
        footer={null}
      >
        <div className="space-y-3 [overflow-wrap:anywhere]" data-testid="chat-share-modal">
          <LiveRegion announcements={shareAnnouncements} />
          <p className="text-control text-text-muted">
            {t(
              "playground:header.shareModalDescription",
              "Create read-only share links. Shared views hide authoring controls and preserve message citations/artifacts."
            )}
          </p>
          <div
            className="rounded-md border border-border bg-surface2/50 px-2 py-2"
            data-testid="chat-share-role-scope"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-control font-semibold text-text">
                {t("playground:header.shareRoleLabel", "Access role")}
              </span>
              <span className="rounded-full border border-border bg-surface px-2 py-0.5 text-caption font-medium text-text-muted">
                {t("playground:header.shareRoleView", "Read-only viewer")}
              </span>
            </div>
            <p className="mt-1 text-caption text-text-muted">
              {t(
                "playground:header.shareRoleDescription",
                "Recipients can view messages, citations, and artifacts, but cannot send, edit, or delete."
              )}
            </p>
            <div className="mt-2 flex justify-end">
              <Button
                size="small"
                className={compactShareActionClass}
                onClick={openWorkflowAutomation}
                data-testid="chat-share-open-workflows"
              >
                {t(
                  "playground:header.shareAutomationShortcut",
                  "Open automation workflows"
                )}
              </Button>
            </div>
          </div>
          <div className="grid min-w-0 gap-2 sm:grid-cols-[minmax(0,1fr)_fit-content(50%)]">
            <div className="min-w-0 space-y-2">
              <label className="flex flex-col gap-1 text-control text-text-muted">
                <span>{t("playground:header.shareLabel", "Label")}</span>
                <Input
                  className={shareFieldClass}
                  value={shareLabel}
                  placeholder={t(
                    "playground:header.shareLabelPlaceholder",
                    "Optional purpose label"
                  )}
                  onChange={(event) => setShareLabel(event.target.value)}
                />
              </label>
              <label className="flex flex-col gap-1 text-control text-text-muted">
                <span>{t("playground:header.shareTtl", "Expires in (hours)")}</span>
                <InputNumber
                  className={shareFieldClass}
                  min={1}
                  max={24 * 30}
                  value={shareTtlHours}
                  onChange={(value) =>
                    setShareTtlHours(
                      typeof value === "number" && Number.isFinite(value)
                        ? value
                        : 24
                    )
                  }
                />
              </label>
            </div>
            <div className="flex items-end justify-end">
              <Button
                type="primary"
                className={shareActionClass}
                loading={shareCreateLoading}
                onClick={handleCreateShareLink}
                disabled={!serverChatId || temporaryChat}
                data-testid="chat-share-create-button"
              >
                {t("playground:header.shareCreate", "Create link")}
              </Button>
            </div>
          </div>
          {shareError ? (
            <div
              role="alert"
              className="rounded-md border border-danger/30 bg-danger/10 px-2 py-1 text-control text-danger"
            >
              {shareError}
            </div>
          ) : null}
          {manualShareLink && (
            <label className="flex flex-col gap-1 text-control text-text-muted">
              {t("common:requestError.chatShareManualCopyLabel", "Share link to copy")}
              <Input className={shareFieldClass} readOnly value={manualShareLink.url} onFocus={(event) => event.target.select()} />
            </label>
          )}
          <div className="space-y-2 rounded-md border border-border bg-surface2/60 px-2 py-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-control font-medium text-text">
                {t("playground:header.shareExisting", "Share links")}
              </span>
              <span className="text-caption text-text-muted">
                {t("playground:header.shareActiveCount", "{{count}} active", {
                  count: activeShareCount
                })}
              </span>
              <Button size="small" className={compactShareActionClass} disabled={shareLinksLoading} onClick={() => void refreshShareLinks()}>
                {shareListError ? t("common:retry", "Retry") : t("common:refresh", "Refresh")}
              </Button>
            </div>
            {shareListError && <div role="alert" className="text-control text-danger">{shareListError}</div>}
            {shareLinksLoading && (
              <p role="status" className="text-control text-text-muted">
                {t("common:loading.title", "Loading...")}
              </p>
            )}
            {shareLinks.length === 0 ? !shareLinksLoading && !shareListError && (
              <p className="text-control text-text-muted">
                {t(
                  "playground:header.shareEmpty",
                  "No share links yet for this conversation."
                )}
              </p>
            ) : (
              <div className="space-y-2">
                {shareLinks.map((link, index) => {
                  const name = shareLinkNames[index]
                  const copyText = copiedShareId === link.id
                    ? t("common:copied", "Copied")
                    : t("common:copy", "Copy")
                  const revokeText = t("playground:header.shareRevoke", "Revoke")
                  const active = isShareLinkActive(link)
                  const revoked = isShareLinkRevoked(link)
                  const statusText = revoked
                    ? t("playground:header.shareStatusRevoked", "Revoked")
                    : active
                      ? t("playground:header.shareStatusReady", "Active")
                      : t("playground:header.shareStatusExpired", "Expired")
                  return (
                    <div
                      key={link.id}
                      className="rounded border border-border bg-surface px-2 py-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-caption">
                        <span className="font-medium text-text">
                          {name}
                        </span>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-caption ${
                            active
                              ? "border-primary/30 bg-primary/10 text-primaryStrong"
                              : "border-border bg-surface2 text-text-muted"
                          }`}
                        >
                          {statusText}
                        </span>
                      </div>
                      <div className="mt-1 text-caption text-text-muted">
                        {t("playground:header.shareExpiresAt", "Expires: {{value}}", {
                          value: new Date(link.expires_at).toLocaleString()
                        })}
                      </div>
                      <div className="mt-2 flex flex-wrap items-center gap-2">
                        <Tooltip
                          title={
                            !active
                              ? t(
                                  "playground:header.shareCopyUnavailable",
                                  "This share link is unavailable because it is revoked or expired."
                                )
                              : undefined
                          }
                        >
                          <Button
                            size="small"
                            className={compactShareActionClass}
                            aria-label={`${copyText} ${name}`}
                            onClick={() => void handleCopyShareLink(link)}
                            disabled={!active || shareRevokeLoadingId === link.id}
                            data-testid={`chat-share-copy-${link.id}`}
                          >
                            {copyText}
                          </Button>
                        </Tooltip>
                        <Button
                          size="small"
                          className={compactShareActionClass}
                          danger
                          aria-label={`${revokeText} ${name}`}
                          onClick={() => void handleRevokeShareLink(link.id)}
                          disabled={!active || shareRevokeLoadingId !== null}
                          loading={shareRevokeLoadingId === link.id}
                          data-testid={`chat-share-revoke-${link.id}`}
                        >
                          {revokeText}
                        </Button>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
          <div className="flex justify-end">
            <Button className={shareActionClass} onClick={closeShareModal}>
              {t("common:close", "Close")}
            </Button>
          </div>
        </div>
      </Modal>
    </>
  )
}
