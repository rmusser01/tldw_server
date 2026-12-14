import logoImage from "@/assets/icon.png"
import { useMessage } from "@/hooks/useMessage"
import { Link } from "react-router-dom"
import { Tooltip } from "antd"
import { Bot, CogIcon, ExternalLink, Layers, Menu, Pencil, Volume2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import React from "react"
import { StatusDot } from "./StatusDot"
import { browser } from "wxt/browser"
import { TtsClipsDrawer } from "./TtsClipsDrawer"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import {
  sidepanelFullPageCopy,
  sidepanelFullPageTarget
} from "./hooks/useSidepanelOpenFullPage"

/**
 * Keyboard focus ring for header controls. A box-shadow ring is used because
 * antd's link reset removes outlines from <a> elements (AX-08).
 */
const HEADER_FOCUS_RING_CLASS =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
const HEADER_ICON_CONTROL_CLASS = `rounded-md p-1.5 text-text-muted hover:bg-surface2 hover:text-text sm:p-2 ${HEADER_FOCUS_RING_CLASS}`

/** Opens an extension full-page route in a new tab (a plain window on the web). */
const openOptionsRoute = (route: string) => {
  const url = browser.runtime?.getURL ? browser.runtime.getURL(`/options.html#${route}` as "/options.html") : route
  if (browser.tabs?.create) {
    browser.tabs.create({ url }).catch(() => {
      window.open(url, "_blank")
    })
    return
  }
  window.open(url, "_blank")
}

type SidepanelHeaderSimpleProps = {
  chatReady?: boolean
  sidebarOpen?: boolean
  setSidebarOpen?: (open: boolean) => void
  activeTitle?: string
  titleTargetKey?: string
  onRenameTitle?: (nextTitle: string) => boolean | void | Promise<boolean | void>
  /**
   * The conversation's full title for an edit to start from. `activeTitle`
   * is the tab label, truncated for display, so it is used only when this is
   * missing or resolves to null.
   */
  loadEditableTitle?: () => Promise<string | null>
  /** The composer's one "Open in full page" action (XP-09). */
  onOpenFullPage?: () => Promise<boolean | void> | boolean | void
  /** The composer's description of what it carries. */
  fullPageDescription?: string
  /** Why the composer can't open it yet (draft not restored or not verified). */
  notReadyReason?: string | null
  /**
   * The page's visually hidden h1; the chat page leaves it as "Chat"
   * (AX-14). `null` for a page that renders its own h1.
   */
  heading?: string | null
}

/**
 * Simplified sidepanel header with minimal controls:
 * - Status dot (connection indicator)
 * - Logo + title
 * - New chat button
 * - Settings link
 *
 * All other controls moved to ControlRow in the composer area.
 */
export const SidepanelHeaderSimple = ({
  chatReady = true,
  sidebarOpen: propSidebarOpen,
  setSidebarOpen: propSetSidebarOpen,
  activeTitle,
  titleTargetKey,
  onRenameTitle,
  loadEditableTitle,
  onOpenFullPage,
  fullPageDescription,
  notReadyReason,
  heading
}: SidepanelHeaderSimpleProps = {}) => {
  const { temporaryChat } = useMessage()
  const { t } = useTranslation(["sidepanel", "common", "option"])
  const fullPageTarget = sidepanelFullPageTarget()
  const { capabilities } = useServerCapabilities()
  const [localSidebarOpen, setLocalSidebarOpen] = React.useState(false)
  const [ttsClipsOpen, setTtsClipsOpen] = React.useState(false)
  const [isEditingTitle, setIsEditingTitle] = React.useState(false)
  const [draftTitle, setDraftTitle] = React.useState(activeTitle || "")
  // The title an edit started from; submitting it unchanged renames nothing.
  const [titleBaseline, setTitleBaseline] = React.useState(activeTitle || "")
  const [titleLoading, setTitleLoading] = React.useState(false)
  const [titleSaving, setTitleSaving] = React.useState(false)
  const titleRequestRef = React.useRef(0)
  const pendingTitleSave = React.useRef<number | null>(null)
  const cancelTitleOnBlur = React.useRef(false)
  const titleInputRef = React.useRef<HTMLInputElement>(null)
  const fullChatHandoffDescriptionId = React.useId()
  const isControlled = typeof propSidebarOpen === "boolean"
  const sidebarOpen = isControlled
    ? (propSidebarOpen as boolean)
    : localSidebarOpen
  const logoSrc =
    typeof logoImage === "string"
      ? logoImage
      : (logoImage as { src?: string })?.src ?? ""
  const sidebarToggleLabel = sidebarOpen
    ? t("common:chatSidebar.collapse", "Collapse sidebar")
    : t("common:chatSidebar.expand", "Expand sidebar")
  const fullPageCopy = sidepanelFullPageCopy(t, fullPageTarget)
  const openFullChatLabel = fullPageCopy.label
  const openFullChatDescription = !chatReady
    ? notReadyReason ?? t("sidepanel:header.restoreBeforeExpand", "Restore or start a conversation before opening it in a full page.")
    : onOpenFullPage
      ? fullPageDescription ?? fullPageCopy.description
      : t("sidepanel:openFullPage.routeOnlyDescription", "Opens the chat page in a new tab. Drafts and page references stay here.")

  const handleSidebarToggle = React.useCallback(() => {
    const next = !sidebarOpen
    if (!isControlled) {
      setLocalSidebarOpen(next)
      return
    }
    propSetSidebarOpen?.(next)
  }, [isControlled, propSetSidebarOpen, sidebarOpen])

  React.useLayoutEffect(() => {
    cancelTitleOnBlur.current = false
    setTitleLoading(false)
    setTitleSaving(false)
    setIsEditingTitle(false)
    return () => {
      titleRequestRef.current += 1
      pendingTitleSave.current = null
    }
  }, [titleTargetKey])

  React.useEffect(() => {
    if (!isEditingTitle || titleLoading) return
    titleInputRef.current?.focus()
    titleInputRef.current?.select()
  }, [isEditingTitle, titleLoading])

  const startTitleEdit = React.useCallback(() => {
    const request = ++titleRequestRef.current
    setDraftTitle(activeTitle || "")
    setTitleBaseline(activeTitle || "")
    setIsEditingTitle(true)
    if (!loadEditableTitle) return
    setTitleLoading(true)
    loadEditableTitle()
      .then((title) => {
        if (request !== titleRequestRef.current || !title?.trim()) return
        setDraftTitle(title)
        setTitleBaseline(title)
      })
      .catch((error) => {
        console.warn("[sidepanel] Could not load the chat's title to rename", error)
      })
      .finally(() => {
        if (request === titleRequestRef.current) setTitleLoading(false)
      })
  }, [activeTitle, loadEditableTitle])

  const cancelTitleEdit = React.useCallback(() => {
    titleRequestRef.current += 1
    setTitleLoading(false)
    setDraftTitle(activeTitle || "")
    setIsEditingTitle(false)
  }, [activeTitle])

  const submitTitleEdit = React.useCallback(async () => {
    if (titleLoading || pendingTitleSave.current !== null) return
    const trimmed = draftTitle.trim()
    if (!trimmed || trimmed === titleBaseline.trim() || !onRenameTitle) {
      cancelTitleEdit()
      return
    }
    const request = titleRequestRef.current
    pendingTitleSave.current = request
    setTitleSaving(true)
    try {
      if ((await onRenameTitle(trimmed)) !== false && request === titleRequestRef.current) {
        setIsEditingTitle(false)
      }
    } finally {
      if (pendingTitleSave.current === request) {
        pendingTitleSave.current = null
        setTitleSaving(false)
      }
    }
  }, [cancelTitleEdit, draftTitle, onRenameTitle, titleBaseline, titleLoading])

  const openFullScreen = React.useCallback(() => {
    if (!chatReady) return
    if (onOpenFullPage) {
      void Promise.resolve(onOpenFullPage()).catch((error) => {
        console.error("[sidepanel] Open in full page failed:", error)
      })
      return
    }
    // Clipper, Companion and Persona have no composer: open the chat page alone.
    openOptionsRoute("/chat")
  }, [chatReady, onOpenFullPage])

  const openFlashcards = React.useCallback(() => openOptionsRoute("/flashcards"), [])

  return (
    <div
      data-istemporary-chat={temporaryChat}
      data-testid="chat-header"
      className="absolute top-0 z-10 flex h-11 w-full items-center justify-between border-b border-border bg-surface/95 px-2 py-2 sm:px-3 text-body text-text backdrop-blur data-[istemporary-chat='true']:bg-purple-50 data-[istemporary-chat='true']:dark:bg-purple-900/30"
    >
      {heading === null ? null : (
        <h1 className="sr-only">
          {heading ?? t("sidepanel:header.modePlayground", "Chat")}
        </h1>
      )}
      {/* Left: Sidebar toggle + Status dot + Logo + Title */}
      <div className="flex min-w-0 flex-1 items-center gap-1 pr-1 sm:gap-2">
        <Tooltip
          title={sidebarToggleLabel}>
          <button
            type="button"
            aria-label={sidebarToggleLabel}
            aria-expanded={sidebarOpen}
            onClick={handleSidebarToggle}
            className={`shrink-0 rounded-md p-1.5 text-text-muted hover:bg-surface2 hover:text-text ${HEADER_FOCUS_RING_CLASS}`}
            title={sidebarToggleLabel}
          >
            <Menu className="size-4" />
          </button>
        </Tooltip>
        <StatusDot />
        <div
          className={`${activeTitle ? "hidden sm:flex" : "flex"} min-w-0 items-center text-text`}>
          <img
            className="h-5 w-auto shrink-0"
            src={logoSrc}
            alt={t("common:pageAssist")}
          />
          <span className="ml-2 min-w-0 truncate text-sm font-medium max-[379px]:hidden">
            {t("common:pageAssist")}
          </span>
        </div>
        {activeTitle && (
          <div className="min-w-0 max-w-[12rem] flex-1 sm:ml-2">
            {isEditingTitle && onRenameTitle ? (
              <input
                ref={titleInputRef}
                value={draftTitle}
                disabled={titleLoading}
                readOnly={titleSaving}
                onChange={(event) => setDraftTitle(event.target.value)}
                onBlur={() => {
                  if (cancelTitleOnBlur.current) {
                    cancelTitleOnBlur.current = false
                    cancelTitleEdit()
                    return
                  }
                  void submitTitleEdit()
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault()
                    void submitTitleEdit()
                  }
                  if (event.key === "Escape") {
                    event.preventDefault()
                    cancelTitleOnBlur.current = true
                    event.currentTarget.blur()
                  }
                }}
                aria-label={t(
                  "sidepanel:header.renameTitle",
                  "Rename conversation"
                )}
                className="w-full rounded-md border border-border bg-surface px-2 py-0.5 text-caption text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              />
            ) : (
              onRenameTitle ? (
                <button
                  type="button"
                  onClick={startTitleEdit}
                  className="group flex min-h-8 w-full min-w-0 items-center gap-1 text-left text-caption text-text-muted hover:text-text"
                  title={activeTitle}
                  aria-label={t(
                    "sidepanel:header.renameTitle",
                    "Rename conversation"
                  )}
                >
                  <span className="min-w-0 flex-1 truncate">{activeTitle}</span>
                  <Pencil
                    className="hidden h-3 w-3 shrink-0 opacity-0 transition-opacity group-hover:opacity-80 sm:block"
                    aria-hidden="true"
                  />
                </button>
              ) : (
                <span
                  className="flex min-w-0 items-center gap-1 text-caption text-text-muted"
                  title={activeTitle}
                >
                  <span className="min-w-0 flex-1 truncate">{activeTitle}</span>
                </span>
              )
            )}
          </div>
        )}
      </div>

      {/* Right: Full-screen + Settings */}
      <div className="flex shrink-0 items-center sm:gap-1">
        <Tooltip title={t("playground:ttsClips.title", "TTS clips")}>
          <button
            type="button"
            onClick={() => setTtsClipsOpen(true)}
            aria-label={t("playground:ttsClips.title", "TTS clips")}
            className={HEADER_ICON_CONTROL_CLASS}
            title={t("playground:ttsClips.title", "TTS clips")}
            data-testid="chat-open-tts-clips"
          >
            <Volume2 className="size-4" aria-hidden="true" />
          </button>
        </Tooltip>
        {capabilities?.hasPersona ? (
          <Tooltip title={t("sidepanel:persona.openPersona", "Open Persona Garden")}>
            <Link
              to="/persona"
              aria-label={t("sidepanel:persona.openPersona", "Open Persona Garden") as string}
              className={HEADER_ICON_CONTROL_CLASS}
              title={t("sidepanel:persona.openPersona", "Open Persona Garden")}
              data-testid="chat-open-persona"
            >
              <Bot className="size-4" aria-hidden="true" />
            </Link>
          </Tooltip>
        ) : null}
        {/* XS-12: named for what it opens, with the Flashcards nav icon. */}
        <Tooltip title={t("sidepanel:header.openFlashcards", "Flashcards")}>
          <button
            type="button"
            onClick={openFlashcards}
            aria-label={t("sidepanel:header.openFlashcards", "Flashcards")}
            className={HEADER_ICON_CONTROL_CLASS}
            title={t("sidepanel:header.openFlashcards", "Flashcards")}
            data-testid="chat-open-flashcards"
          >
            <Layers className="size-4" aria-hidden="true" />
          </button>
        </Tooltip>
        <Tooltip title={openFullChatDescription}>
          <button
            type="button"
            onClick={openFullScreen}
            disabled={!chatReady}
            aria-describedby={fullChatHandoffDescriptionId}
            aria-label={openFullChatLabel}
            className={HEADER_ICON_CONTROL_CLASS}
            title={openFullChatDescription}
            data-testid="chat-open-full-screen"
          >
            <ExternalLink className="size-4" aria-hidden="true" />
          </button>
        </Tooltip>
        <span id={fullChatHandoffDescriptionId} className="sr-only">
          {openFullChatDescription}
        </span>
        <Tooltip title={t("sidepanel:header.settingsShortLabel", "Settings")}>
          <Link
            to="/settings"
            aria-label={t("sidepanel:header.openSettingsAria") as string}
            className={HEADER_ICON_CONTROL_CLASS}
            title={t("sidepanel:header.settingsShortLabel", "Settings")}
          >
            <CogIcon className="size-4" aria-hidden="true" />
          </Link>
        </Tooltip>
      </div>
      {ttsClipsOpen ? (
        <TtsClipsDrawer
          open={ttsClipsOpen}
          onClose={() => setTtsClipsOpen(false)}
        />
      ) : null}
    </div>
  )
}
