import React from "react"
import { useTranslation } from "react-i18next"
import { useLocation, useNavigate } from "react-router-dom"
import { Button, Input, InputNumber, Modal, Tooltip, message } from "antd"
import { useAnnounce } from "@/components/a11y/LiveAnnouncer"
import { isMac } from "@/hooks/keyboard/useKeyboardShortcuts"
import { useActiveChatTitle } from "@/hooks/useActiveChatTitle"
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
import {
  tldwClient,
  type ConversationShareLinkSummary,
} from "@/services/tldw/TldwApiClient"
import {
  buildConversationShareUrl,
  getActiveShareLinkCount,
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
import { runChatExport } from "@/components/Common/chat-export-action"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import type { FolderOperation } from "@/store/folder"
import type { TranscriptFormat } from "@/utils/chat-transcript"
import { resolveChatPersistenceKind } from "@/utils/chat-persistence-status"
import { describeChatTitleDeviceCopyFailure, describeChatTitleRequestError } from "@/utils/server-error-message"

const FolderPickerModal = React.lazy(
  () => import("@/components/Sidepanel/Chat/FolderPickerModal")
)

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
  const [shareModalOpen, setShareModalOpen] = React.useState(false)
  const [shareLinks, setShareLinks] = React.useState<ConversationShareLinkSummary[]>([])
  const [shareLinksLoading, setShareLinksLoading] = React.useState(false)
  const [shareCreateLoading, setShareCreateLoading] = React.useState(false)
  const [shareRevokeLoadingId, setShareRevokeLoadingId] = React.useState<string | null>(null)
  const [shareTtlHours, setShareTtlHours] = React.useState(24)
  const [shareLabel, setShareLabel] = React.useState("")
  const [shareError, setShareError] = React.useState<string | null>(null)
  const [copiedShareId, setCopiedShareId] = React.useState<string | null>(null)
  const headerActionPolicy = React.useMemo(
    () => getHeaderActionPolicy(location.pathname),
    [location.pathname]
  )
  const isChatRoute = headerActionPolicy.showChatSessionActions
  // CM-12: a branch leads back to the chat it came from. Opening it through
  // the chat's address adds a history entry, so Back returns to the branch.
  const forkParent = useForkParentChat(isChatRoute && !temporaryChat ? serverChatId : null)
  // CS-09: the open saved chat can be exported (read from the server) and filed.
  const savedChatId = isChatRoute && !temporaryChat ? serverChatId : null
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
      console.warn("[chat-header] Could not open the folder picker", error)
      if (source.isCurrent())
        message.error(t("sidepanel:multiSelect.organizationLoadError", "Unable to load folders and tags for this account."))
    }
  }, [savedChatId, t])
  const exportOpenChat = React.useCallback(
    async (format: TranscriptFormat) => {
      if (!savedChatId) return
      const source = captureChatDraftSource()
      await runChatExport({
        chatId: savedChatId,
        t,
        announce,
        isCurrent: source.isCurrent,
        run: () => exportServerChat(savedChatId, format, { title: activeTitle })
      })
    },
    [activeTitle, announce, savedChatId, t]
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
        if (result?.deviceCopyFailed && titleIsCurrent()) message.warning(describeChatTitleDeviceCopyFailure(t))
      } catch (error) {
        if (titleIsCurrent()) {
          setTitleFailure({ owner: titleOwner, value, feedback: describeChatTitleRequestError(error, t, Boolean(titleOwner.serverChatId)) })
        }
      }
    },
    [renameTitle, t, titleIsCurrent, titleOwner]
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
    if (!serverChatId) {
      setShareLinks([])
      return
    }
    setShareLinksLoading(true)
    setShareError(null)
    try {
      const response = await tldwClient.listConversationShareLinks(serverChatId)
      const links = Array.isArray(response?.links) ? response.links : []
      setShareLinks(sortShareLinksByCreatedDesc(links))
    } catch {
      setShareError(
        t(
          "playground:header.shareLoadError",
          "Unable to load share links for this chat."
        ) as string
      )
    } finally {
      setShareLinksLoading(false)
    }
  }, [serverChatId, t])

  React.useEffect(() => {
    if (!shareModalOpen) return
    void refreshShareLinks()
  }, [refreshShareLinks, shareModalOpen])

  React.useEffect(() => {
    if (!isChatRoute || temporaryChat || !serverChatId) {
      setShareLinks([])
      return
    }
    void refreshShareLinks()
  }, [isChatRoute, refreshShareLinks, serverChatId, temporaryChat])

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
    setShareError(null)
    setShareModalOpen(true)
  }, [])

  const openWorkflowAutomation = React.useCallback(() => {
    const query = serverChatId
      ? `?source=chat-share&conversationId=${encodeURIComponent(serverChatId)}`
      : "?source=chat-share"
    setShareModalOpen(false)
    navigate(`/workflow-editor${query}`)
  }, [navigate, serverChatId])

  const handleCreateShareLink = React.useCallback(async () => {
    if (!serverChatId || shareCreateLoading) return
    const ttlSeconds = Math.max(300, Math.round((shareTtlHours || 1) * 3600))
    setShareCreateLoading(true)
    setShareError(null)
    try {
      const created = await tldwClient.createConversationShareLink(serverChatId, {
        permission: "view",
        ttl_seconds: ttlSeconds,
        label: shareLabel.trim() || undefined
      })
      const shareUrl = buildConversationShareUrl(
        typeof window !== "undefined" ? window.location.origin : "",
        {
          share_path: created?.share_path,
          token: created?.token
        }
      )
      if (shareUrl && typeof navigator !== "undefined" && navigator.clipboard) {
        await navigator.clipboard.writeText(shareUrl)
      }
      await refreshShareLinks()
      setCopiedShareId(String(created.share_id))
      if (typeof window !== "undefined") {
        window.setTimeout(() => setCopiedShareId((prev) => (prev === String(created.share_id) ? null : prev)), 1800)
      }
    } catch {
      setShareError(
        t(
          "playground:header.shareCreateError",
          "Unable to create a share link."
        ) as string
      )
    } finally {
      setShareCreateLoading(false)
    }
  }, [
    refreshShareLinks,
    serverChatId,
    shareCreateLoading,
    shareLabel,
    shareTtlHours,
    t
  ])

  const handleCopyShareLink = React.useCallback(
    async (link: ConversationShareLinkSummary) => {
      const shareUrl = buildConversationShareUrl(
        typeof window !== "undefined" ? window.location.origin : "",
        link
      )
      if (!shareUrl) {
        setShareError(
          t(
            "playground:header.shareCopyUnavailable",
            "This share link is unavailable because it is revoked or expired."
          ) as string
        )
        return
      }
      try {
        await navigator.clipboard.writeText(shareUrl)
        setCopiedShareId(link.id)
        if (typeof window !== "undefined") {
          window.setTimeout(() => {
            setCopiedShareId((prev) => (prev === link.id ? null : prev))
          }, 1800)
        }
      } catch {
        setShareError(
          t(
            "playground:header.shareCopyError",
            "Unable to copy share link."
          ) as string
        )
      }
    },
    [t]
  )

  const handleRevokeShareLink = React.useCallback(
    async (shareId: string) => {
      if (!serverChatId || !shareId) return
      setShareRevokeLoadingId(shareId)
      setShareError(null)
      try {
        await tldwClient.revokeConversationShareLink(serverChatId, shareId)
        await refreshShareLinks()
      } catch {
        setShareError(
          t(
            "playground:header.shareRevokeError",
            "Unable to revoke share link."
          ) as string
        )
      } finally {
        setShareRevokeLoadingId(null)
      }
    },
    [refreshShareLinks, serverChatId, t]
  )

  const shareButtonDisabled =
    temporaryChat || !serverChatId || (isChatRoute && historyId === "temp")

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
        onOpenSettings={() => navigate(hostedMode ? "/account" : "/settings/tldw")}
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
        onExportChat={savedChatId ? (format) => void exportOpenChat(format) : undefined}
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
        onCancel={() => setShareModalOpen(false)}
        title={t("playground:header.shareModalTitle", "Share conversation")}
        destroyOnHidden
        footer={null}
      >
        <div className="space-y-3" data-testid="chat-share-modal">
          <p className="text-xs text-text-muted">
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
              <span className="text-xs font-semibold text-text">
                {t("playground:header.shareRoleLabel", "Access role")}
              </span>
              <span className="rounded-full border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-text-muted">
                {t("playground:header.shareRoleView", "Read-only viewer")}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-text-muted">
              {t(
                "playground:header.shareRoleDescription",
                "Recipients can view messages, citations, and artifacts, but cannot send, edit, or delete."
              )}
            </p>
            <div className="mt-2 flex justify-end">
              <Button
                size="small"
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
          <div className="grid gap-2 sm:grid-cols-[1fr_auto]">
            <div className="space-y-2">
              <label className="flex flex-col gap-1 text-xs text-text-muted">
                <span>{t("playground:header.shareLabel", "Label")}</span>
                <Input
                  value={shareLabel}
                  placeholder={t(
                    "playground:header.shareLabelPlaceholder",
                    "Optional purpose label"
                  )}
                  onChange={(event) => setShareLabel(event.target.value)}
                />
              </label>
              <label className="flex flex-col gap-1 text-xs text-text-muted">
                <span>{t("playground:header.shareTtl", "Expires in (hours)")}</span>
                <InputNumber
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
              className="rounded-md border border-danger/30 bg-danger/10 px-2 py-1 text-xs text-danger"
            >
              {shareError}
            </div>
          ) : null}
          <div className="space-y-2 rounded-md border border-border bg-surface2/60 px-2 py-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-text">
                {t("playground:header.shareExisting", "Share links")}
              </span>
              <span className="text-[11px] text-text-muted">
                {t("playground:header.shareActiveCount", "{{count}} active", {
                  count: activeShareCount
                })}
              </span>
            </div>
            {shareLinksLoading ? (
              <p className="text-xs text-text-muted">
                {t("common:loading.title", "Loading...")}
              </p>
            ) : shareLinks.length === 0 ? (
              <p className="text-xs text-text-muted">
                {t(
                  "playground:header.shareEmpty",
                  "No share links yet for this conversation."
                )}
              </p>
            ) : (
              <div className="space-y-2">
                {shareLinks.map((link) => {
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
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-text">
                          {link.id.slice(0, 8)}
                        </span>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[10px] ${
                            active
                              ? "border-primary/30 bg-primary/10 text-primaryStrong"
                              : "border-border bg-surface2 text-text-muted"
                          }`}
                        >
                          {statusText}
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] text-text-muted">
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
                            onClick={() => void handleCopyShareLink(link)}
                            disabled={!active}
                            data-testid={`chat-share-copy-${link.id}`}
                          >
                            {copiedShareId === link.id
                              ? t("common:copied", "Copied")
                              : t("common:copy", "Copy")}
                          </Button>
                        </Tooltip>
                        <Button
                          size="small"
                          danger
                          onClick={() => void handleRevokeShareLink(link.id)}
                          disabled={!active}
                          loading={shareRevokeLoadingId === link.id}
                          data-testid={`chat-share-revoke-${link.id}`}
                        >
                          {t("playground:header.shareRevoke", "Revoke")}
                        </Button>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
          <div className="flex justify-end">
            <Button onClick={() => setShareModalOpen(false)}>
              {t("common:close", "Close")}
            </Button>
          </div>
        </div>
      </Modal>
    </>
  )
}
