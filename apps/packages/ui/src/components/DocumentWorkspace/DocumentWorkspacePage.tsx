import type { QuickIngestOperation } from "@/services/tldw/quick-ingest-authority"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import React, { useState, useEffect, useLayoutEffect, useCallback, useRef, Suspense } from "react"
import { useTranslation } from "react-i18next"
import { useNavigate, useSearchParams } from "react-router-dom"
import { useStorage } from "@plasmohq/storage/hook"
import { Drawer, Dropdown, Modal, notification, Tabs, Tooltip } from "antd"
import {
  FileText,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Lightbulb,
  Image,
  LayoutGrid,
  List,
  Info,
  BookOpen,
  Highlighter,
  Quote,
  GraduationCap,
  Keyboard,
  Plus,
  ChevronDown,
  CircleHelp,
  Maximize2,
  Minimize2,
  ExternalLink,
  Upload,
  FilePlus2,
  SlidersHorizontal,
  X,
  Check,
  FolderOpen,
} from "lucide-react"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import { useDocumentOperation } from "@/hooks/document-workspace/useDocumentOperation"
import type { DocumentChatCache } from "@/hooks/document-workspace/useDocumentChat"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { useMediaQuery, useMobile, useTablet } from "@/hooks/useMediaQuery"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { bgRequest } from "@/services/background-proxy"
import { tldwClient } from "@/services/tldw"
import type { SidebarTab, RightPanelTab } from "./types"
import { DocumentWorkspaceErrorBoundary } from "./DocumentWorkspaceErrorBoundary"
import { DocumentShortcutsModal } from "./DocumentShortcutsModal"
import { DocumentTabBar } from "./DocumentTabBar"
import { SyncStatusIndicator } from "./SyncStatusIndicator"
import { getDocumentMimeType, inferDocumentTypeFromMedia } from "./document-utils"
import { TabIconLabel } from "./TabIconLabel"
import { WorkspaceTour, HighlightTip, MultiDocTip, resetTour, resetAllTips } from "./WorkspaceTips"
import {
  useAnnotations,
  useAnnotationSync,
  useAnnotationSyncOnClose,
  useReadingProgress,
  useReadingProgressAutoSave,
  useReadingProgressSaveOnClose,
  useResizablePanel,
} from "@/hooks/document-workspace"
import { isEditableTarget } from "@/utils/editable-target"

const GenerateDocumentDialog = React.lazy(() => import("./GenerateDocumentDialog"))
const DocumentPickerModal = React.lazy(() => import("./DocumentPickerModal"))
const DocumentViewer = React.lazy(() =>
  import("./DocumentViewer").then((module) => ({
    default: module.DocumentViewer
  }))
)
const QuickInsightsTab = React.lazy(() =>
  import("./LeftSidebar/QuickInsightsTab").then((module) => ({
    default: module.QuickInsightsTab
  }))
)
const PagesTab = React.lazy(() =>
  import("./LeftSidebar/PagesTab").then((module) => ({
    default: module.PagesTab
  }))
)
const FiguresTab = React.lazy(() =>
  import("./LeftSidebar/FiguresTab").then((module) => ({
    default: module.FiguresTab
  }))
)
const TableOfContentsTab = React.lazy(() =>
  import("./LeftSidebar/TableOfContentsTab").then((module) => ({
    default: module.TableOfContentsTab
  }))
)
const DocumentInfoTab = React.lazy(() =>
  import("./LeftSidebar/DocumentInfoTab").then((module) => ({
    default: module.DocumentInfoTab
  }))
)
const ReferencesTab = React.lazy(() =>
  import("./LeftSidebar/ReferencesTab").then((module) => ({
    default: module.ReferencesTab
  }))
)
const DocumentChat = React.lazy(() =>
  import("./RightPanel/DocumentChat").then((module) => ({
    default: module.DocumentChat
  }))
)
const AnnotationsPanel = React.lazy(() =>
  import("./RightPanel/AnnotationsPanel").then((module) => ({
    default: module.AnnotationsPanel
  }))
)
const CitationPanel = React.lazy(() =>
  import("./RightPanel/CitationPanel").then((module) => ({
    default: module.CitationPanel
  }))
)
const QuizPanel = React.lazy(() =>
  import("./RightPanel/QuizPanel").then((module) => ({
    default: module.QuizPanel
  }))
)
const tabPanelFallback = <div className="h-full min-h-0" />
const viewerPanelFallback = (
  <div className="flex h-full items-center justify-center">
    <div className="text-xs text-text-muted">Loading...</div>
  </div>
)

type ErrorWithStatus = {
  status: number
}

const isErrorWithStatus = (err: unknown): err is ErrorWithStatus => {
  if (!err || typeof err !== "object") {
    return false
  }
  return (
    "status" in err && typeof (err as { status?: unknown }).status === "number"
  )
}

/**
 * Left sidebar ("Explore") fixed tab rail: TOC | Pages (PDF) | Figures (PDF) | Refs | Info.
 * Eliminates secondary `More ▾` overflow menus and tab-order jumping (ADR-146).
 */
const LeftSidebarContent: React.FC<{ onHide?: () => void }> = ({ onHide }) => {
  const { t } = useTranslation(["option", "common"])
  const activeSidebarTab = useDocumentWorkspaceStore((s) => s.activeSidebarTab)
  const setActiveSidebarTab = useDocumentWorkspaceStore(
    (s) => s.setActiveSidebarTab
  )
  const activeDocumentType = useDocumentWorkspaceStore((s) => s.activeDocumentType)

  // Adaptive: hide PDF-only tabs (Pages, Figures) for EPUB
  const hiddenTabs: SidebarTab[] =
    activeDocumentType === "epub" ? ["pages", "figures"] : []

  const allSidebarTabs: Array<{
    key: SidebarTab
    label: string
    icon: React.ReactNode
  }> = [
    {
      key: "toc",
      label: t("option:documentWorkspace.tocShort", "TOC"),
      icon: <List className="h-3.5 w-3.5" />
    },
    {
      key: "pages",
      label: t("option:documentWorkspace.pages", "Pages"),
      icon: <LayoutGrid className="h-3.5 w-3.5" />
    },
    {
      key: "figures",
      label: t("option:documentWorkspace.figures", "Figures"),
      icon: <Image className="h-3.5 w-3.5" />
    },
    {
      key: "references",
      label: t("option:documentWorkspace.referencesShort", "Refs"),
      icon: <BookOpen className="h-3.5 w-3.5" />
    },
    {
      key: "info",
      label: t("option:documentWorkspace.info", "Info"),
      icon: <Info className="h-3.5 w-3.5" />
    }
  ]

  const availableTabs = allSidebarTabs.filter(
    (tab) => !hiddenTabs.includes(tab.key)
  )

  // Normalize legacy persisted "insights" or EPUB-hidden tabs to "toc"
  const effectiveTab: SidebarTab = availableTabs.some(
    (tab) => tab.key === activeSidebarTab
  )
    ? activeSidebarTab
    : "toc"

  useEffect(() => {
    if (effectiveTab !== activeSidebarTab) {
      setActiveSidebarTab(effectiveTab)
    }
  }, [activeSidebarTab, effectiveTab, setActiveSidebarTab])

  const renderSidebarTab = (tab: SidebarTab) => {
    switch (tab) {
      case "toc":
        return <TableOfContentsTab onHide={onHide} />
      case "pages":
        return <PagesTab />
      case "figures":
        return <FiguresTab />
      case "references":
        return <ReferencesTab />
      case "info":
        return <DocumentInfoTab />
      case "insights":
        return <QuickInsightsTab />
      default:
        return null
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <Tabs
        activeKey={effectiveTab}
        onChange={(key) => setActiveSidebarTab(key as SidebarTab)}
        items={availableTabs.map((tab) => ({
          key: tab.key,
          label: <TabIconLabel label={tab.label} icon={tab.icon} />,
          children: (
            <div className="h-full min-h-0 overflow-auto overscroll-contain">
              {effectiveTab === tab.key ? (
                <Suspense fallback={tabPanelFallback}>
                  {renderSidebarTab(tab.key)}
                </Suspense>
              ) : null}
            </div>
          )
        }))}
        size="small"
        tabBarGutter={8}
        className="flex-1 min-h-0 [&_.ant-tabs-content]:h-full [&_.ant-tabs-content]:min-h-0 [&_.ant-tabs-content-holder]:flex-1 [&_.ant-tabs-content-holder]:min-h-0 [&_.ant-tabs-tabpane]:h-full [&_.ant-tabs-tabpane]:min-h-0"
        tabBarStyle={{ marginBottom: 0, paddingLeft: 8, paddingRight: 8 }}
      />
    </div>
  )
}

/**
 * Right panel ("Tools") fixed tab rail: Chat | Notes | Insights | Cite | Study.
 * Eliminates secondary `More ▾` overflow menus and keeps scroll containment intact (ADR-146).
 */
const RightPanelContent: React.FC<{
  operation: QuickIngestOperation
  conversations: DocumentChatCache
}> = ({ operation, conversations }) => {
  const { t } = useTranslation(["option", "common"])
  const activeRightTab = useDocumentWorkspaceStore((s) => s.activeRightTab)
  const setActiveRightTab = useDocumentWorkspaceStore(
    (s) => s.setActiveRightTab
  )

  const renderRightTab = (tab: RightPanelTab) => {
    switch (tab) {
      case "chat":
        return <DocumentChat operation={operation} conversations={conversations} />
      case "annotations":
        return <AnnotationsPanel />
      case "insights":
        return <QuickInsightsTab />
      case "citations":
        return <CitationPanel />
      case "quiz":
        return <QuizPanel />
      default:
        return null
    }
  }

  const allRightTabs: Array<{
    key: RightPanelTab
    label: string
    icon: React.ReactNode
  }> = [
    {
      key: "chat",
      label: t("option:documentWorkspace.chat", "Chat"),
      icon: <MessageSquare className="h-3.5 w-3.5" />
    },
    {
      key: "annotations",
      label: t("option:documentWorkspace.notesShort", "Notes"),
      icon: <Highlighter className="h-3.5 w-3.5" />
    },
    {
      key: "insights",
      label: t("option:documentWorkspace.insights", "Insights"),
      icon: <Lightbulb className="h-3.5 w-3.5" />
    },
    {
      key: "citations",
      label: t("option:documentWorkspace.citations", "Cite"),
      icon: <Quote className="h-3.5 w-3.5" />
    },
    {
      key: "quiz",
      label: t("option:documentWorkspace.study", "Study"),
      icon: <GraduationCap className="h-3.5 w-3.5" />
    }
  ]

  return (
    <div className="flex h-full min-h-0 flex-col">
      <Tabs
        activeKey={activeRightTab}
        onChange={(key) => setActiveRightTab(key as RightPanelTab)}
        items={allRightTabs.map((tab) => ({
          key: tab.key,
          label: <TabIconLabel label={tab.label} icon={tab.icon} />,
          children:
            activeRightTab === tab.key ? (
              <div className="h-full min-h-0 overflow-hidden">
                <Suspense fallback={tabPanelFallback}>
                  {renderRightTab(tab.key)}
                </Suspense>
              </div>
            ) : null
        }))}
        size="small"
        tabBarGutter={8}
        className="flex-1 min-h-0 [&_.ant-tabs-content]:h-full [&_.ant-tabs-content]:min-h-0 [&_.ant-tabs-content-holder]:flex-1 [&_.ant-tabs-content-holder]:min-h-0 [&_.ant-tabs-tabpane]:h-full [&_.ant-tabs-tabpane]:min-h-0"
        tabBarStyle={{ marginBottom: 0, paddingLeft: 8, paddingRight: 8 }}
      />
    </div>
  )
}

/**
 * Header bar with pane toggles, Focus Mode, split Open menu, outbound ecosystem menu, and mobile switcher.
 */
const WorkspaceHeader: React.FC<{
  leftPaneOpen: boolean
  rightPaneOpen: boolean
  zenMode: boolean
  isMobile?: boolean
  onToggleLeftPane: () => void
  onToggleRightPane: () => void
  onToggleZenMode: () => void
  onShowShortcuts: () => void
  onGenerate: () => void
  onOpenPicker: (tab: "library" | "upload") => void
  onCloseDocument?: (id: number) => void
  openButtonRef: React.RefObject<HTMLButtonElement | null>
  onRetrySync?: () => void
  hideToggles?: boolean
}> = ({
  leftPaneOpen,
  rightPaneOpen,
  zenMode,
  isMobile = false,
  onToggleLeftPane,
  onToggleRightPane,
  onToggleZenMode,
  onShowShortcuts,
  onOpenPicker,
  onCloseDocument,
  openButtonRef,
  onGenerate,
  onRetrySync,
  hideToggles
}) => {
  const { t } = useTranslation(["option", "common"])
  const navigate = useNavigate()
  const openDocuments = useDocumentWorkspaceStore((s) => s.openDocuments)
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const setActiveDocument = useDocumentWorkspaceStore((s) => s.setActiveDocument)
  const activeDocument = openDocuments.find((d) => d.id === activeDocumentId)

  const leftPaneToggleLabel = leftPaneOpen
    ? t("option:documentWorkspace.collapseExplore", "Collapse explore sidebar")
    : t("option:documentWorkspace.expandExplore", "Expand explore sidebar")
  const rightPaneToggleLabel = rightPaneOpen
    ? t("option:documentWorkspace.collapseTools", "Collapse tools panel")
    : t("option:documentWorkspace.expandTools", "Expand tools panel")
  const zenLabel = zenMode
    ? t("option:documentWorkspace.exitFocusMode", "Exit Focus Mode (Z)")
    : t("option:documentWorkspace.enterFocusMode", "Focus Mode (Z)")

  const openMenuItems = [
    {
      key: "library",
      label: (
        <span className="flex items-center gap-2">
          <FolderOpen className="h-4 w-4" />
          {t("option:documentWorkspace.openFromLibrary", "Open from library")}
        </span>
      ),
      onClick: () => onOpenPicker("library")
    },
    {
      key: "upload",
      label: (
        <span className="flex items-center gap-2">
          <Upload className="h-4 w-4" />
          {t("option:documentWorkspace.uploadDocument", "Upload PDF or EPUB")}
        </span>
      ),
      onClick: () => onOpenPicker("upload")
    },
    { type: "divider" as const },
    {
      key: "generate",
      label: (
        <span className="flex items-center gap-2">
          <FilePlus2 className="h-4 w-4" />
          {t("option:documentWorkspace.generatePdfDraft", "Generate PDF draft…")}
        </span>
      ),
      onClick: onGenerate
    }
  ]

  const outboundMenuItems = activeDocument
    ? [
        {
          key: "media",
          label: t(
            "option:documentWorkspace.openInMediaInspector",
            "Open in Media Inspector"
          ),
          onClick: () => navigate(`/media?id=${activeDocument.id}`)
        },
        {
          key: "research",
          label: t(
            "option:documentWorkspace.openInResearchWorkspace",
            "Open in Research Workspace"
          ),
          onClick: () =>
            navigate(`/research-workspace?media_id=${activeDocument.id}`)
        },
        { type: "divider" as const },
        {
          key: "quiz",
          label: t("option:documentWorkspace.openQuizStudio", "Open Quiz Studio"),
          onClick: () => navigate(`/quiz?media_id=${activeDocument.id}`)
        },
        {
          key: "flashcards",
          label: t(
            "option:documentWorkspace.createFlashcards",
            "Create Flashcards"
          ),
          onClick: () =>
            navigate(`/flashcards?tab=generate&media_id=${activeDocument.id}`)
        },
        {
          key: "highlights",
          label: t("option:documentWorkspace.allHighlights", "All Highlights"),
          onClick: () => navigate("/collections?tab=highlights")
        }
      ]
    : []

  const mobileSwitcherItems = openDocuments.map((doc) => ({
    key: String(doc.id),
    label: (
      <div className="flex max-w-[240px] items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1.5">
          {doc.id === activeDocumentId ? (
            <Check className="h-3.5 w-3.5 shrink-0 text-primary" />
          ) : (
            <span className="h-3.5 w-3.5 shrink-0" />
          )}
          <span className="truncate text-xs">{doc.title}</span>
        </span>
        {onCloseDocument && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation()
              onCloseDocument(doc.id)
            }}
            aria-label={t(
              "option:documentWorkspace.closeDocumentNamed",
              "Close {{title}}",
              { title: doc.title }
            )}
            className="rounded p-0.5 text-text-muted hover:bg-surface2 hover:text-text"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
    ),
    onClick: () => setActiveDocument(doc.id)
  }))

  return (
    <header
      className={`flex h-12 shrink-0 items-center justify-between gap-2 border-b border-border bg-surface px-3 sm:px-4 ${
        zenMode ? "pr-14 sm:pr-14" : ""
      }`}
    >
      <div className="flex min-w-0 items-center gap-2">
        {!hideToggles && !zenMode && (
          <Tooltip title={leftPaneToggleLabel}>
            <button
              type="button"
              onClick={onToggleLeftPane}
              className="flex min-h-11 min-w-11 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8 md:min-w-8"
              data-testid="document-workspace-toggle-left"
              aria-label={leftPaneToggleLabel}
              aria-expanded={leftPaneOpen}
              aria-controls="dw-left-sidebar"
              title={leftPaneToggleLabel}
            >
              {leftPaneOpen ? (
                <PanelLeftClose className="h-5 w-5" />
              ) : (
                <PanelLeftOpen className="h-5 w-5" />
              )}
            </button>
          </Tooltip>
        )}

        {isMobile && openDocuments.length > 0 ? (
          <Dropdown
            menu={{
              items: [
                ...mobileSwitcherItems,
                { type: "divider" as const },
                {
                  key: "open-new",
                  label: (
                    <span className="flex items-center gap-1.5 text-xs font-medium text-primary">
                      <Plus className="h-3.5 w-3.5" />
                      {t("option:documentWorkspace.openDocument", "Open document")}
                    </span>
                  ),
                  onClick: () => onOpenPicker("library")
                }
              ]
            }}
            trigger={["click"]}
          >
            <button
              type="button"
              data-testid="mobile-document-switcher"
              className="flex min-h-11 min-w-0 max-w-[200px] items-center gap-1.5 rounded-md border border-border bg-surface2/60 px-2 py-1 text-left text-sm font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              aria-label={t(
                "option:documentWorkspace.switchOpenDocument",
                "Switch open document ({{count}} open)",
                { count: openDocuments.length }
              )}
            >
              <FileText className="h-4 w-4 shrink-0 text-primary" />
              <span className="truncate">
                {activeDocument?.title ||
                  t("option:documentWorkspace.title", "Document Workspace")}
              </span>
              {openDocuments.length > 1 && (
                <span className="shrink-0 rounded-full bg-surface px-1.5 py-0.5 text-[10px] font-semibold text-text-muted">
                  {openDocuments.length}
                </span>
              )}
              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-text-muted" />
            </button>
          </Dropdown>
        ) : (
          <div className="flex min-w-0 items-center gap-2">
            <FileText className="h-5 w-5 shrink-0 text-primary" />
            <h1 className="truncate text-base font-medium text-text sm:text-lg">
              {activeDocument?.title ||
                t("option:documentWorkspace.title", "Document Workspace")}
            </h1>
          </div>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
        {/* Sync status indicator */}
        <SyncStatusIndicator onRetry={onRetrySync} />

        {zenMode ? (
          <button
            type="button"
            onClick={onToggleZenMode}
            data-testid="document-workspace-zen-toggle"
            aria-pressed={true}
            className="flex min-h-11 items-center gap-1.5 rounded-md border border-border bg-surface2 px-2.5 py-1 text-xs font-medium text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8"
          >
            <Minimize2 className="h-4 w-4" />
            <span>{t("option:documentWorkspace.exitFocus", "Exit Focus")}</span>
          </button>
        ) : (
          <>
            {/* Split + Open ▾ control (ADR-146: houses Library, Upload, and Generate PDF draft) */}
            <div className="inline-flex items-center rounded-md border border-border bg-surface">
              <Tooltip
                title={t(
                  "option:documentWorkspace.openDocument",
                  "Open document"
                )}
              >
                <button
                  ref={openButtonRef}
                  type="button"
                  onClick={() => onOpenPicker("library")}
                  className="flex min-h-11 items-center gap-1 rounded-l-md px-2 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8"
                  aria-label={t(
                    "option:documentWorkspace.openDocument",
                    "Open document"
                  )}
                  data-testid="document-open-picker-button"
                >
                  <Plus className="h-4 w-4" />
                  <span className="hidden sm:inline">
                    {t("common:open", "Open")}
                  </span>
                </button>
              </Tooltip>
              <Dropdown menu={{ items: openMenuItems }} trigger={["click"]}>
                <button
                  type="button"
                  className="flex min-h-11 items-center justify-center rounded-r-md border-l border-border px-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8"
                  aria-label={t(
                    "option:documentWorkspace.moreOpenOptions",
                    "More open and create options"
                  )}
                  data-testid="document-open-menu-button"
                >
                  <ChevronDown className="h-3.5 w-3.5" />
                </button>
              </Dropdown>
            </div>

            {/* Outbound ecosystem handoffs when a document is active */}
            {activeDocument && (
              <Dropdown
                menu={{ items: outboundMenuItems }}
                trigger={["click"]}
              >
                <button
                  type="button"
                  className="hidden min-h-8 items-center gap-1 rounded-md px-2 py-1 text-xs text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus sm:inline-flex"
                  aria-label={t(
                    "option:documentWorkspace.openInOtherViews",
                    "Open document in other views"
                  )}
                  data-testid="document-open-in-menu"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  <span className="hidden md:inline">
                    {t("option:documentWorkspace.openIn", "Open in")}
                  </span>
                  <ChevronDown className="h-3 w-3" />
                </button>
              </Dropdown>
            )}

            {/* 1-click Focus / Zen Mode toggle */}
            <Tooltip title={zenLabel}>
              <button
                type="button"
                onClick={onToggleZenMode}
                data-testid="document-workspace-zen-toggle"
                aria-label={zenLabel}
                aria-pressed={false}
                className="flex min-h-11 min-w-11 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8 md:min-w-8"
              >
                <Maximize2 className="h-4 w-4" />
              </button>
            </Tooltip>

            {/* Help menu */}
            <Dropdown
              menu={{
                items: [
                  {
                    key: "shortcuts",
                    label: (
                      <span className="flex items-center gap-2">
                        <Keyboard className="h-4 w-4" />
                        {t(
                          "option:documentWorkspace.keyboardShortcuts",
                          "Keyboard shortcuts"
                        )}
                        <span className="ml-auto text-xs text-text-muted">?</span>
                      </span>
                    ),
                    onClick: onShowShortcuts
                  },
                  {
                    key: "tips",
                    label: (
                      <span className="flex items-center gap-2">
                        <Lightbulb className="h-4 w-4" />
                        {t(
                          "option:documentWorkspace.showFeatureTips",
                          "Show feature tips"
                        )}
                      </span>
                    ),
                    onClick: () => {
                      resetAllTips()
                    }
                  },
                  {
                    key: "tour",
                    label: (
                      <span className="flex items-center gap-2">
                        <CircleHelp className="h-4 w-4" />
                        {t(
                          "option:documentWorkspace.takeTour",
                          "Take the tour again"
                        )}
                      </span>
                    ),
                    onClick: () => {
                      resetTour()
                    }
                  }
                ]
              }}
              trigger={["click"]}
            >
              <button
                type="button"
                className="flex min-h-11 items-center gap-1 rounded px-1.5 py-1 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8"
                aria-label={t("option:documentWorkspace.help", "Help")}
              >
                <CircleHelp className="h-4 w-4" />
                <span className="hidden text-xs sm:inline">
                  {t("option:documentWorkspace.help", "Help")}
                </span>
                <ChevronDown className="h-3 w-3" />
              </button>
            </Dropdown>

            {!hideToggles && (
              <Tooltip title={rightPaneToggleLabel}>
                <button
                  type="button"
                  onClick={onToggleRightPane}
                  className="flex min-h-11 min-w-11 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus md:min-h-8 md:min-w-8"
                  data-testid="document-workspace-toggle-right"
                  aria-label={rightPaneToggleLabel}
                  aria-expanded={rightPaneOpen}
                  aria-controls="dw-right-panel"
                  title={rightPaneToggleLabel}
                >
                  {rightPaneOpen ? (
                    <PanelRightClose className="h-5 w-5" />
                  ) : (
                    <PanelRightOpen className="h-5 w-5" />
                  )}
                </button>
              </Tooltip>
            )}
          </>
        )}
      </div>
    </header>
  )
}

const STORAGE_KEY_LEFT_PANE = "document-workspace-left-pane"
const STORAGE_KEY_RIGHT_PANE = "document-workspace-right-pane"
const DOCUMENT_FILE_TIMEOUT_MS = 30 * 1000
const LARGE_PDF_STREAM_THRESHOLD_BYTES = 5 * 1024 * 1024

/**
 * DocumentWorkspacePage - Three-panel document reader interface
 *
 * Layout at different breakpoints (ADR-146):
 * - xl+ (1280px+): Simultaneous three-pane layout
 * - md/lg (768-1279px): Viewer main, Explore & Tools as slide-out drawers
 * - sm (<768px): Bottom tab navigation between Explore / Document / Tools
 */
export const DocumentWorkspacePage: React.FC = () => {
  const operation = useDocumentOperation()
  const authority = operation?.isCurrent()
    ? JSON.stringify([operation.authorityKey, operation.authorityRevision])
    : null
  const storedAuthority = useDocumentWorkspaceStore(
    (state) => state.workspaceAuthority
  )
  const { t } = useTranslation(["option"])
  const navigate = useNavigate()
  useLayoutEffect(() => {
    if (storedAuthority === authority) return
    const state = useDocumentWorkspaceStore.getState()
    const urls = new Set([
      ...state.openDocuments.map((doc) => doc.url),
      ...state.recentlyClosed.map((item) => item.doc.url)
    ])
    for (const url of urls) if (url?.startsWith("blob:")) URL.revokeObjectURL(url)
    state.reset()
    useDocumentWorkspaceStore.setState({ workspaceAuthority: authority })
  }, [authority, storedAuthority])

  if (!operation || !authority || storedAuthority !== authority) {
    return (
      <div className="p-4">
        <DesignSystemAlert
          variant="info"
          title={t(
            "option:documentWorkspace.verifyAccount",
            "Connect to verify document access"
          )}
        >
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <span className="text-xs text-text-muted">
              {t(
                "option:documentWorkspace.verifyAccountHint",
                "Configure your tldw server connection in Settings to read and annotate documents."
              )}
            </span>
            <button
              type="button"
              onClick={() => navigate("/settings/tldw")}
              className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {t(
                "option:documentWorkspace.configureServer",
                "Configure Server Connection"
              )}
            </button>
          </div>
        </DesignSystemAlert>
      </div>
    )
  }
  return <OwnedDocumentWorkspace key={authority} operation={operation} />
}

const OwnedDocumentWorkspace: React.FC<{operation: QuickIngestOperation}> = ({operation: owner}) => {
  const { t } = useTranslation(["option", "common"])
  const navigate = useNavigate()
  const isMobile = useMobile()
  const isTablet = useTablet()
  const isCompactDesktop = useMediaQuery("(min-width: 1024px) and (max-width: 1279px)")
  const useDrawers = isTablet || isCompactDesktop
  const message = useAntdMessage()
  const conversations = useRef<DocumentChatCache>(new Map()).current

  // Get active document for hooks
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const activeDocumentType = useDocumentWorkspaceStore((s) => s.activeDocumentType)
  const totalPages = useDocumentWorkspaceStore((s) => s.totalPages)
  const openDocuments = useDocumentWorkspaceStore((s) => s.openDocuments)
  const openDocument = useDocumentWorkspaceStore((s) => s.openDocument)
  const zenMode = useDocumentWorkspaceStore((s) => s.zenMode)
  const setZenMode = useDocumentWorkspaceStore((s) => s.setZenMode)
  const toggleZenMode = useDocumentWorkspaceStore((s) => s.toggleZenMode)
  const setActiveRightTab = useDocumentWorkspaceStore((s) => s.setActiveRightTab)
  const openButtonRef = useRef<HTMLButtonElement>(null)
  const [searchParams, setSearchParams] = useSearchParams()
  const annotationsHealth = useDocumentWorkspaceStore((s) => s.annotationsHealth)
  const progressHealth = useDocumentWorkspaceStore((s) => s.progressHealth)

  // Initialize annotation fetching and sync
  useAnnotations(activeDocumentId)
  const { retrySync, forceSync } = useAnnotationSync(activeDocumentId)
  useAnnotationSyncOnClose(activeDocumentId, forceSync)

  // Initialize reading progress loading and auto-save
  const readingProgress = useReadingProgress(activeDocumentId)
  const { forceSave } = useReadingProgressAutoSave(activeDocumentId, 5000, !readingProgress.isPending && !readingProgress.isError) // Save every 5 seconds
  useReadingProgressSaveOnClose(activeDocumentId, forceSave)

  // Resizable panel widths
  const leftPanel = useResizablePanel({ key: "left", defaultWidth: 288, min: 200, max: 400 })
  const rightPanel = useResizablePanel({ key: "right", defaultWidth: 320, min: 240, max: 480, edge: "left" })

  // Pane state with persistence
  const [leftPaneOpen, setLeftPaneOpen] = useStorage(STORAGE_KEY_LEFT_PANE, true)
  const [rightPaneOpen, setRightPaneOpen] = useStorage(
    STORAGE_KEY_RIGHT_PANE,
    true
  )

  // Drawer state for tablet & compact laptop (768–1279px)
  const [leftDrawerOpen, setLeftDrawerOpen] = useState(false)
  const [rightDrawerOpen, setRightDrawerOpen] = useState(false)

  // Mobile tab state
  const [activeTab, setActiveTab] = useState<"sidebar" | "viewer" | "chat">(
    "viewer"
  )

  const pendingSelectionPrompt = useDocumentWorkspaceStore(state => state.pendingSelectionPrompt)
  useLayoutEffect(() => {
    if (!pendingSelectionPrompt || !owner.isCurrent()) return
    if (pendingSelectionPrompt.documentId !== activeDocumentId) {
      useDocumentWorkspaceStore.setState({ pendingSelectionPrompt: null })
      return
    }
    if (zenMode) setZenMode(false)
    if (isMobile) setActiveTab("chat")
    else if (useDrawers) setRightDrawerOpen(true)
    else if (!rightPaneOpen) setRightPaneOpen(true)
  }, [activeDocumentId, isMobile, useDrawers, owner, pendingSelectionPrompt, rightPaneOpen, setRightPaneOpen, zenMode, setZenMode])

  // Keyboard shortcuts modal state
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [generateOpen, setGenerateOpen] = useState(false)
  const [pickerTab, setPickerTab] = useState<"library" | "upload">("library")
  const [loadingDocumentId, setLoadingDocumentId] = useState<number | null>(null)
  const [openError, setOpenError] = useState<{
    mediaId: number
    reason: "unsupported" | "missing_file"
    title: string
    description: string
  } | null>(null)
  const blobUrlMapRef = useRef(new Map(openDocuments.filter(doc => doc.url?.startsWith("blob:")).map(doc => [doc.id, doc.url])))
  const openDocumentRequestRef = useRef(0)
  const autoOpenHandledRef = useRef<string | null>(null)
  const openingMediaIdRef = useRef<number | null>(null)
  const ownedCloseNotices = useRef(new Set<string>())
  const ownedCloseDialogs = useRef(new Set<ReturnType<typeof Modal.confirm>>())
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    const notices = ownedCloseNotices.current
    const dialogs = ownedCloseDialogs.current
    return () => {
      mounted.current = false
      for (const key of notices) notification.destroy(key)
      notices.clear()
      for (const dialog of dialogs) dialog.destroy()
      dialogs.clear()
    }
  }, [])
  const openAbortRef = useRef<AbortController | null>(null)

  const handleShowShortcuts = useCallback(() => {
    setShortcutsModalOpen(true)
  }, [])

  const handleCloseShortcuts = useCallback(() => {
    setShortcutsModalOpen(false)
  }, [])

  const handleOpenPicker = useCallback((tab: "library" | "upload") => {
    setPickerTab(tab)
    setPickerOpen(true)
  }, [])

  const handleClosePicker = useCallback(() => {
    setPickerOpen(false)
  }, [])

  // Close document with confirmation when annotations are pending
  const closeDocument = useDocumentWorkspaceStore((s) => s.closeDocument)
  const undoCloseDocument = useDocumentWorkspaceStore((s) => s.undoCloseDocument)

  const doClose = useCallback((id: number) => {
    const doc = openDocuments.find((d) => d.id === id)
    closeDocument(id)
    if (id === activeDocumentId && openDocuments.length === 1 && searchParams.has("open")) {
      const next = new URLSearchParams(searchParams)
      next.delete("open")
      setSearchParams(next, {replace: true})
    }
    if (doc) {
      const key = `undo-close-${id}`
      ownedCloseNotices.current.add(key)
      notification.info({
        key,
        message: t("option:documentWorkspace.documentClosed", "Document closed"),
        description: doc.title,
        btn: (
          <button
            className="text-xs text-primary hover:underline font-medium"
            onClick={() => {
              if (!mounted.current || !owner.isCurrent()) return
              undoCloseDocument()
              notification.destroy(key)
              ownedCloseNotices.current.delete(key)
            }}
          >
            {t("option:documentWorkspace.undo", "Undo")}
          </button>
        ),
        duration: 10,
        placement: "bottomRight"
      })
    }
  }, [owner, closeDocument, undoCloseDocument, openDocuments, activeDocumentId, searchParams, setSearchParams, t])

  const handleCloseDocument = useCallback((id: number) => {
    owner.assertCurrent()
    if (useDocumentWorkspaceStore.getState().pendingAnnotations.some(annotation => annotation.documentId === id)) {
      const dialog = Modal.confirm({
        title: t("option:documentWorkspace.unsavedHighlights", "You have unsaved highlights"),
        content: t(
          "option:documentWorkspace.unsavedHighlightsDesc",
          "Some highlights and notes haven't been saved yet. What would you like to do?"
        ),
        okText: t("option:documentWorkspace.saveAndClose", "Save & close"),
        cancelText: t("option:documentWorkspace.keepOpen", "Keep open"),
        closable: false,
        maskClosable: false,
        onOk: async () => {
          await forceSync(id)
          owner.assertCurrent()
          if (useDocumentWorkspaceStore.getState().pendingAnnotations.some(annotation => annotation.documentId === id)) throw new Error("Annotations are still saving")
          doClose(id)
        }
      })
      if (dialog) ownedCloseDialogs.current.add(dialog)
    } else {
      doClose(id)
    }
  }, [owner, doClose, forceSync, t])

  const handleToggleLeftPane = useCallback(() => {
    if (zenMode) {
      setZenMode(false)
    }
    if (isMobile || useDrawers) {
      setLeftDrawerOpen((prev) => !prev)
    } else {
      setLeftPaneOpen((prev) => !prev)
    }
  }, [isMobile, useDrawers, setLeftPaneOpen, zenMode, setZenMode])

  const handleToggleRightPane = useCallback(() => {
    if (zenMode) {
      setZenMode(false)
    }
    if (isMobile || useDrawers) {
      setRightDrawerOpen((prev) => !prev)
    } else {
      setRightPaneOpen((prev) => !prev)
    }
  }, [isMobile, useDrawers, setRightPaneOpen, zenMode, setZenMode])

  // Workspace-level keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const isInputField = isEditableTarget(e.target)
      const mod = e.metaKey || e.ctrlKey

      // Shortcuts that work even in input fields
      if (mod) {
        // Cmd+[ → toggle left sidebar
        if (e.key === "[") {
          e.preventDefault()
          handleToggleLeftPane()
          return
        }
        // Cmd+] → toggle right panel
        if (e.key === "]") {
          e.preventDefault()
          handleToggleRightPane()
          return
        }
        // Cmd+/ → focus chat input
        if (e.key === "/") {
          e.preventDefault()
          if (zenMode) setZenMode(false)
          setActiveRightTab("chat")
          if (isMobile) {
            setActiveTab("chat")
          } else if (useDrawers) {
            setRightDrawerOpen(true)
          } else {
            setRightPaneOpen(true)
          }
          // Focus the chat textarea after a tick
          setTimeout(() => {
            const textarea =
              document.querySelector<HTMLTextAreaElement>(
                '[data-testid="document-chat-input"]'
              ) ??
              document.querySelector<HTMLTextAreaElement>(
                '[aria-label*="Ask about this document"]'
              )
            textarea?.focus()
          }, 100)
          return
        }
      }

      if (isInputField) return

      // Escape exits Focus / Zen mode when no modal is open
      if (
        e.key === "Escape" &&
        zenMode &&
        !shortcutsModalOpen &&
        !pickerOpen &&
        !generateOpen
      ) {
        e.preventDefault()
        setZenMode(false)
        return
      }

      // "z" / "Z" toggles Focus / Zen mode
      if (!mod && !e.altKey && e.key.toLowerCase() === "z") {
        e.preventDefault()
        toggleZenMode()
        return
      }

      // "?" key (Shift + /) — stop immediate propagation so outer OptionLayout help modal doesn't double-open
      if (e.key === "?" || (e.shiftKey && e.key === "/")) {
        e.preventDefault()
        e.stopImmediatePropagation()
        setShortcutsModalOpen(true)
      }
    }

    window.addEventListener("keydown", handleKeyDown, true)
    return () => window.removeEventListener("keydown", handleKeyDown, true)
  }, [
    handleToggleLeftPane,
    handleToggleRightPane,
    isMobile,
    useDrawers,
    setActiveRightTab,
    setRightPaneOpen,
    zenMode,
    setZenMode,
    toggleZenMode,
    shortcutsModalOpen,
    pickerOpen,
    generateOpen,
  ])

  const registerBlobUrl = useCallback((mediaId: number, url: string) => {
    const existing = blobUrlMapRef.current.get(mediaId)
    if (existing && existing !== url && existing.startsWith("blob:")) {
      URL.revokeObjectURL(existing)
    }
    blobUrlMapRef.current.set(mediaId, url)
  }, [])

  const recentlyClosed = useDocumentWorkspaceStore((s) => s.recentlyClosed)

  const cleanupRemovedBlobUrls = useCallback(() => {
    const openIds = new Set(openDocuments.map((doc) => doc.id))
    const closedIds = new Set(recentlyClosed.map((c) => c.doc.id))
    for (const [id, url] of blobUrlMapRef.current.entries()) {
      if (!openIds.has(id) && !closedIds.has(id)) {
        if (url.startsWith("blob:")) {
          URL.revokeObjectURL(url)
        }
        blobUrlMapRef.current.delete(id)
      }
    }
  }, [openDocuments, recentlyClosed])

  useEffect(() => {
    cleanupRemovedBlobUrls()
  }, [cleanupRemovedBlobUrls])

  useEffect(() => {
    // Strict Mode replays setup after cleanup while retaining refs and state.
    // Let the URL effect restart the open that the previous lifetime aborted.
    if (openAbortRef.current?.signal.aborted) {
      autoOpenHandledRef.current = null
      openingMediaIdRef.current = null
      setLoadingDocumentId(null)
    }
    return () => {
      openDocumentRequestRef.current += 1
      openAbortRef.current?.abort()
      openingMediaIdRef.current = null
      setLoadingDocumentId(null)
      // Same-owner route returns reuse the store's still-owned Blob URLs.
    }
  }, [setLoadingDocumentId])

  const openDocumentById = useCallback(
    async (
      mediaId: number,
      docTypeHint?: "pdf" | "epub" | null,
      providedOwner?: QuickIngestOperation,
      options?: { skipStreamToken?: boolean }
    ) => {
      const operation = providedOwner ?? owner
      operation.assertCurrent()
      openAbortRef.current?.abort()
      const controller = new AbortController()
      openAbortRef.current = controller
      const signal = AbortSignal.any([operation.signal, controller.signal])
      const requestId = ++openDocumentRequestRef.current
      openingMediaIdRef.current = mediaId
      setLoadingDocumentId(mediaId)
      try {
        const details = await tldwClient.getMediaDetails(mediaId, {
          include_content: false,
          include_versions: false,
          requestScope: operation.requestScope, signal,
        })
        if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
          return
        }

        const metadataSources = [
          details?.processing?.safe_metadata,
          details?.content?.metadata,
          details?.metadata
        ]
          .map((source) =>
            typeof source === "object" && source !== null
              ? (source as Record<string, unknown>)
              : null
          )
          .filter((source): source is Record<string, unknown> => source !== null)

        const getMetadataValue = (keys: string[]): string | undefined => {
          for (const source of metadataSources) {
            for (const key of keys) {
              if (key in source) {
                const value = source[key]
                if (value !== undefined && value !== null && String(value).trim() !== "") {
                  return String(value)
                }
              }
            }
          }
          return undefined
        }

        const filename =
          getMetadataValue([
            "original_filename",
            "file_name",
            "filename",
            "fileName",
            "FileName",
            "File_Name"
          ]) || details?.filename

        const docType = docTypeHint ?? inferDocumentTypeFromMedia(details?.source?.type || details?.type, filename)

        if (!docType) {
          const unsupportedMsg = t(
            "option:documentWorkspace.unsupportedType",
            "This media type isn’t supported in the document workspace. Open it in Media Inspector instead."
          )
          setOpenError({
            mediaId,
            reason: "unsupported",
            title: t(
              "option:documentWorkspace.unsupportedTypeTitle",
              "Format not supported in Document Reader"
            ),
            description: unsupportedMsg
          })
          message.error(unsupportedMsg)
          return
        }

        const rawFileSize = Number(
          details?.file_size ??
            details?.processing?.file_size ??
            details?.metadata?.file_size ??
            0
        )

        let url: string | null = null
        let streamHttpHeaders: Record<string, string> | undefined
        let streamWithCredentials: boolean | undefined
        let streamExpiresAt: number | undefined
        if (
          !options?.skipStreamToken &&
          docType === "pdf" &&
          Number.isFinite(rawFileSize) &&
          rawFileSize > LARGE_PDF_STREAM_THRESHOLD_BYTES &&
          typeof tldwClient.createMediaFileStreamToken === "function"
        ) {
          try {
            const tokenRes = await tldwClient.createMediaFileStreamToken(
              mediaId,
              "original",
              { requestScope: operation.requestScope, signal }
            )
            if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
              return
            }
            const streamPath = tokenRes?.stream_url || tokenRes?.url
            const serverUrl = operation.requestScope.config.serverUrl || ""
            if (streamPath) {
              url = /^https?:\/\//i.test(streamPath)
                ? streamPath
                : serverUrl
                  ? `${serverUrl.replace(/\/+$/, "")}${streamPath}`
                  : streamPath
              const headers: Record<string, string> = {}
              const runtimeCfg =
                typeof tldwClient.getConfig === "function"
                  ? await tldwClient.getConfig()
                  : null
              if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
                return
              }
              const normalizedScopeServer = serverUrl.trim().replace(/\/+$/, "")
              const normalizedRuntimeServer = (runtimeCfg?.serverUrl || "").trim().replace(/\/+$/, "")
              if (runtimeCfg && normalizedRuntimeServer === normalizedScopeServer) {
                if (
                  operation.requestScope.config.authMode === "single-user" &&
                  operation.requestScope.config.authSource !== "cookie-session" &&
                  runtimeCfg.apiKey?.trim()
                ) {
                  headers["X-API-KEY"] = runtimeCfg.apiKey.trim()
                } else if (
                  operation.requestScope.config.authMode === "multi-user" &&
                  runtimeCfg.accessToken
                ) {
                  headers["Authorization"] = `Bearer ${runtimeCfg.accessToken}`
                }
              }
              if (
                operation.requestScope.config.orgId != null &&
                String(operation.requestScope.config.orgId).trim()
              ) {
                headers["X-TLDW-Org-Id"] = String(operation.requestScope.config.orgId)
              }
              streamHttpHeaders = Object.keys(headers).length > 0 ? headers : undefined
              streamWithCredentials =
                operation.requestScope.config.authSource === "cookie-session" || !streamHttpHeaders
              const ttlSeconds = Math.max(30, Number(tokenRes?.expires_in ?? 300))
              streamExpiresAt = Date.now() + ttlSeconds * 1000
            }
          } catch {
            // Fall through to bgRequest blob download
          }
        }

        if (!url) {
          let data: ArrayBuffer | Blob
          try {
            data = await bgRequest<ArrayBuffer>({
              ...requestScopeFields(operation?.requestScope),
              abortSignal: signal,
              path: `/api/v1/media/${mediaId}/file`,
              method: "GET",
              responseType: "arrayBuffer",
              timeoutMs: DOCUMENT_FILE_TIMEOUT_MS
            })
          } catch (err: unknown) {
            if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
              return
            }
            const status = isErrorWithStatus(err) ? err.status : undefined
            if (status === 404) {
              const missingMsg = t(
                "option:documentWorkspace.missingFile",
                "This document's original file was not preserved when it was imported. View its extracted text in Media Inspector, or re-upload the PDF/EPUB."
              )
              setOpenError({
                mediaId,
                reason: "missing_file",
                title: t(
                  "option:documentWorkspace.missingFileTitle",
                  "Original PDF/EPUB file unavailable"
                ),
                description: missingMsg
              })
              message.error(missingMsg)
              return
            }
            if (status === 0) {
              message.error(
                t(
                  "option:documentWorkspace.fileTimeout",
                  "Document download timed out. Please try again."
                )
              )
              return
            }
            if (status === 401 || status === 403) {
              message.error(
                t(
                  "option:documentWorkspace.fileUnauthorized",
                  "You don't have permission to access this document."
                )
              )
              return
            }
            throw err
          }
          if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
            return
          }

          const blob =
            data instanceof Blob
              ? data
              : new Blob([data], { type: getDocumentMimeType(docType) })
          url = URL.createObjectURL(blob)
          registerBlobUrl(mediaId, url)
        }

        setOpenError(null)

        const titleFromMetadata = getMetadataValue([
          "title",
          "Title",
          "document_title",
          "DocumentTitle",
          "dc:title"
        ])

        openDocument({
          id: mediaId,
          title:
            details?.source?.title ||
            details?.title ||
            titleFromMetadata ||
            `Media ${mediaId}`,
          type: docType,
          url,
          streamHttpHeaders,
          streamWithCredentials,
          streamExpiresAt
        })
      } catch (err) {
        if (openDocumentRequestRef.current !== requestId || !operation.isCurrent() || signal.aborted) {
          return
        }
        message.error(
          err instanceof Error
            ? err.message
            : t(
                "option:documentWorkspace.openFailed",
                "Failed to open document"
              )
        )
      } finally {
        if (openDocumentRequestRef.current === requestId) {
          openingMediaIdRef.current = null
          setLoadingDocumentId(null)
        }
      }
    },
    [owner, message, openDocument, registerBlobUrl, setLoadingDocumentId, t]
  )

  const handleReloadDocument = useCallback(
    (
      mediaId: number,
      docTypeHint?: "pdf" | "epub" | null,
      reloadOptions?: { skipStreamToken?: boolean }
    ) => openDocumentById(mediaId, docTypeHint, undefined, reloadOptions),
    [openDocumentById]
  )

  // Refresh expiring signed stream URLs cleanly when switching back to a streamed tab
  const activeStreamDoc = openDocuments.find((d) => d.id === activeDocumentId)
  useEffect(() => {
    if (!activeStreamDoc?.streamExpiresAt) return
    if (openingMediaIdRef.current === activeStreamDoc.id) return
    const msRemaining = activeStreamDoc.streamExpiresAt - Date.now()
    if (msRemaining <= 30_000) {
      void openDocumentById(activeStreamDoc.id, activeStreamDoc.type)
    }
  }, [activeStreamDoc?.id, activeStreamDoc?.streamExpiresAt, activeStreamDoc?.type, openDocumentById])

  // Handle ?open={mediaId} or ?media_id={mediaId} URL parameter for auto-opening documents
  const autoOpenId = searchParams.get("open") ?? searchParams.get("media_id")

  useEffect(() => () => {
    autoOpenHandledRef.current = null
  }, [])

  useEffect(() => {
    if (!autoOpenId) {
      autoOpenHandledRef.current = null
      return
    }
    if (autoOpenHandledRef.current === autoOpenId) return
    // Wait until we are not already loading another document
    if (loadingDocumentId !== null) return
    const mediaId = Number(autoOpenId)
    if (!Number.isFinite(mediaId) || mediaId <= 0) return

    autoOpenHandledRef.current = autoOpenId
    if (openDocuments.some(doc => doc.id === mediaId)) {
      openingMediaIdRef.current = mediaId
      if (activeDocumentId !== mediaId) useDocumentWorkspaceStore.getState().setActiveDocument(mediaId)
      return
    }
    void openDocumentById(mediaId)
  }, [autoOpenId, activeDocumentId, loadingDocumentId, openDocuments, openDocumentById, searchParams, setSearchParams])

  const citationPage = searchParams.get("page")
  const appliedCitationPage = useRef<string | null>(null)
  useEffect(() => {
    if (!citationPage) {
      appliedCitationPage.current = null
      return
    }
    if (!owner?.isCurrent() || activeDocumentType !== "pdf" ||
      String(activeDocumentId) !== autoOpenId || loadingDocumentId !== null ||
      readingProgress.isPending || totalPages <= 0 || !/^[1-9]\d*$/.test(citationPage)) return
    const key = `${owner.authorityKey}:${owner.authorityRevision}:${autoOpenId}:${citationPage}`
    if (appliedCitationPage.current === key) return
    appliedCitationPage.current = key
    // The cited page is applied once: a reload then returns to the saved reading position.
    const next = new URLSearchParams(searchParams)
    next.delete("page")
    setSearchParams(next, { replace: true })
    const page = Number(citationPage)
    if (!Number.isSafeInteger(page) || page > totalPages) {
      message.error(t("option:documentWorkspace.citationPageUnavailable", "The cited PDF page is outside this document. Check the source reference."))
      return
    }
    useDocumentWorkspaceStore.getState().setCurrentPage(page)
  }, [owner, activeDocumentId, activeDocumentType, autoOpenId, citationPage, loadingDocumentId, readingProgress.isPending, totalPages, searchParams, setSearchParams, message, t])

  useEffect(() => {
    if (openingMediaIdRef.current !== null) {
      if (openingMediaIdRef.current !== activeDocumentId || loadingDocumentId !== null) return
      openingMediaIdRef.current = null
    }
    if (activeDocumentId === null || loadingDocumentId !== null || (autoOpenId && autoOpenHandledRef.current !== autoOpenId)) return
    if (autoOpenId === String(activeDocumentId)) return
    const next = new URLSearchParams(searchParams)
    next.set("open", String(activeDocumentId))
    next.delete("page")
    setSearchParams(next, {replace: true})
  }, [activeDocumentId, loadingDocumentId, autoOpenId, searchParams, setSearchParams])

  const openErrorAlert = openError ? (
    <div className="px-4 pt-2">
      <DesignSystemAlert variant="warning" title={openError.title}>
        <div className="mt-1 space-y-2">
          <p className="text-xs text-text-muted">{openError.description}</p>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => navigate(`/media?id=${openError.mediaId}`)}
              className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              {t(
                "option:documentWorkspace.openInMediaInspector",
                "Open in Media Inspector"
              )}
            </button>
            {openError.reason === "missing_file" && (
              <button
                type="button"
                onClick={() => {
                  setOpenError(null)
                  handleOpenPicker("upload")
                }}
                className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <Upload className="h-3.5 w-3.5" />
                {t(
                  "option:documentWorkspace.reuploadDocument",
                  "Re-upload PDF / EPUB"
                )}
              </button>
            )}
            <button
              type="button"
              onClick={() => setOpenError(null)}
              className="rounded px-2 py-1 text-xs text-text-muted hover:bg-surface2 hover:text-text"
            >
              {t("common:dismiss", "Dismiss")}
            </button>
          </div>
        </div>
      </DesignSystemAlert>
    </div>
  ) : null

  const loadingAlert =
    loadingDocumentId !== null ? (
      <div className="px-4 pt-2">
        <DesignSystemAlert
          variant="info"
          title={t(
            "option:documentWorkspace.loadingDocument",
            "Loading document..."
          )}
        >
          {t(
            "option:documentWorkspace.loadingDocumentHint",
            "Fetching the document file. This can take a moment for large files."
          )}
        </DesignSystemAlert>
      </div>
    ) : null

  const healthIssues: string[] = []
  if (annotationsHealth === "error") {
    healthIssues.push(
      t(
        "option:documentWorkspace.annotationsUnavailable",
        "Annotations storage is unavailable on the server."
      )
    )
  }
  if (progressHealth === "error") {
    healthIssues.push(
      t(
        "option:documentWorkspace.progressUnavailable",
        "Reading progress storage is unavailable on the server."
      )
    )
  }

  const healthAlert =
    healthIssues.length > 0 ? (
      <div className="px-4 pt-2">
        <DesignSystemAlert
          variant="warning"
          title={t(
            "option:documentWorkspace.healthWarningTitle",
            "Document workspace storage unavailable"
          )}
        >
          <div className="space-y-1">
            <ul className="list-disc pl-5">
            {healthIssues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
            </ul>
            <div className="text-xs text-text-muted">
              {t(
                "option:documentWorkspace.healthWarningHint",
                "Some workspace features are temporarily unavailable. This usually resolves after restarting the server. If this persists, contact your administrator."
              )}
            </div>
          </div>
        </DesignSystemAlert>
      </div>
    ) : null

  // Mobile layout (< 768px): Bottom navigation bar + mobile doc switcher
  if (isMobile) {
    const mobileNavItems = [
      {
        key: "sidebar" as const,
        icon: <List className="h-5 w-5" />,
        label: t("option:documentWorkspace.explore", "Explore")
      },
      {
        key: "viewer" as const,
        icon: <FileText className="h-5 w-5" />,
        label: t("option:documentWorkspace.document", "Document")
      },
      {
        key: "chat" as const,
        icon: <SlidersHorizontal className="h-5 w-5" />,
        label: t("option:documentWorkspace.tools", "Tools")
      }
    ]

    const mobileContent = {
      sidebar: <LeftSidebarContent onHide={() => setActiveTab("viewer")} />,
      viewer: (
        <Suspense fallback={viewerPanelFallback}>
          <DocumentViewer
            loadingDocumentId={loadingDocumentId}
            onOpenLibrary={() => handleOpenPicker("library")}
            onOpenUpload={() => handleOpenPicker("upload")}
            onReloadDocument={handleReloadDocument}
          />
        </Suspense>
      ),
      chat: <RightPanelContent operation={owner} conversations={conversations} />
    }

    return (
      <DocumentWorkspaceErrorBoundary>
        <div
          className="flex h-full min-h-0 flex-col bg-bg text-text"
          data-testid="document-workspace-root"
        >
          <WorkspaceHeader
            openButtonRef={openButtonRef}
            leftPaneOpen={false}
            rightPaneOpen={false}
            zenMode={zenMode}
            isMobile
            onToggleLeftPane={handleToggleLeftPane}
            onToggleRightPane={handleToggleRightPane}
            onToggleZenMode={toggleZenMode}
            onShowShortcuts={handleShowShortcuts}
            onOpenPicker={handleOpenPicker}
            onCloseDocument={handleCloseDocument}
            onGenerate={() => setGenerateOpen(true)}
            onRetrySync={retrySync}
            hideToggles
          />
          <DocumentShortcutsModal
            open={shortcutsModalOpen}
            onClose={handleCloseShortcuts}
          />
          <Suspense fallback={null}>
            {generateOpen && <GenerateDocumentDialog operation={owner} onClose={() => setGenerateOpen(false)} onLibrary={() => { setGenerateOpen(false); handleOpenPicker("library") }} onOpenSaved={async id => { await openDocumentById(id, "pdf", owner); owner.assertCurrent(); return useDocumentWorkspaceStore.getState().openDocuments.some(doc => doc.id === id) }} />}
            {pickerOpen && (
              <DocumentPickerModal
                open={pickerOpen}
                initialTab={pickerTab}
                onClose={handleClosePicker}
                onOpenDocument={openDocumentById}
              />
            )}
          </Suspense>
          {openErrorAlert}
          {loadingAlert}
          {healthAlert}
          <WorkspaceTour paused={pickerOpen || generateOpen || shortcutsModalOpen || zenMode} />

          {/* Content area */}
          <div className="relative flex-1 min-h-0 overflow-hidden">
            <HighlightTip />
            {mobileContent[zenMode ? "viewer" : activeTab]}
          </div>

          {/* Fixed bottom navigation bar */}
          {!zenMode && (
            <nav
              className="flex h-12 shrink-0 items-stretch border-t border-border bg-surface"
              role="tablist"
              aria-label={t(
                "option:documentWorkspace.workspaceViews",
                "Workspace views"
              )}
            >
              {mobileNavItems.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === item.key}
                  onClick={() => setActiveTab(item.key)}
                  className={`flex min-h-11 flex-1 flex-col items-center justify-center gap-0.5 transition-colors ${
                    activeTab === item.key
                      ? "text-primary"
                      : "text-text-muted hover:text-text"
                  }`}
                >
                  {item.icon}
                  <span className="text-xs font-medium leading-none">{item.label}</span>
                </button>
              ))}
            </nav>
          )}
        </div>
      </DocumentWorkspaceErrorBoundary>
    )
  }

  const headerLeftOpen = useDrawers ? leftDrawerOpen : !!leftPaneOpen
  const headerRightOpen = useDrawers ? rightDrawerOpen : !!rightPaneOpen
  const showDesktopLeft = !useDrawers && !zenMode && !!leftPaneOpen
  const showDesktopRight = !useDrawers && !zenMode && !!rightPaneOpen

  // Tablet / Compact Laptop / Desktop layout
  return (
    <DocumentWorkspaceErrorBoundary>
      <div
        className="flex h-full min-h-0 flex-col bg-bg text-text"
        data-testid="document-workspace-root"
      >
        <WorkspaceHeader
          openButtonRef={openButtonRef}
          leftPaneOpen={headerLeftOpen}
          rightPaneOpen={headerRightOpen}
          zenMode={zenMode}
          onToggleLeftPane={handleToggleLeftPane}
          onToggleRightPane={handleToggleRightPane}
          onToggleZenMode={toggleZenMode}
          onShowShortcuts={handleShowShortcuts}
          onOpenPicker={handleOpenPicker}
          onCloseDocument={handleCloseDocument}
          onGenerate={() => setGenerateOpen(true)}
          onRetrySync={retrySync}
        />
        <DocumentShortcutsModal
          open={shortcutsModalOpen}
          onClose={handleCloseShortcuts}
        />
        <Suspense fallback={null}>
          {generateOpen && <GenerateDocumentDialog operation={owner} onClose={() => setGenerateOpen(false)} onLibrary={() => { setGenerateOpen(false); handleOpenPicker("library") }} onOpenSaved={async id => { await openDocumentById(id, "pdf", owner); owner.assertCurrent(); return useDocumentWorkspaceStore.getState().openDocuments.some(doc => doc.id === id) }} />}
          {pickerOpen && (
            <DocumentPickerModal
              open={pickerOpen}
              initialTab={pickerTab}
              onClose={handleClosePicker}
              onOpenDocument={openDocumentById}
            />
          )}
        </Suspense>
        {openErrorAlert}
        {loadingAlert}
        {healthAlert}
        <WorkspaceTour paused={pickerOpen || generateOpen || shortcutsModalOpen || zenMode} />

        {/* Document tabs - automatically hidden when <= 1 document is open or in Focus Mode */}
        {!zenMode && (
          <div className="relative">
            <DocumentTabBar
              openButtonRef={openButtonRef}
              onOpenPicker={() => handleOpenPicker("library")}
              onCloseDocument={handleCloseDocument}
              hideSingle
            />
            <MultiDocTip />
          </div>
        )}

        <div className="flex min-h-0 flex-1">
          {/* Left pane - Explore Sidebar (xl+ desktop ≥1280px) */}
          {showDesktopLeft && (
            <aside
              id="dw-left-sidebar"
              className="hidden h-full min-h-0 shrink-0 border-r border-border bg-surface xl:flex xl:flex-col"
              style={{ width: leftPanel.width }}
            >
              <LeftSidebarContent onHide={() => setLeftPaneOpen(false)} />
            </aside>
          )}
          {showDesktopLeft && (
            <div
              className="hidden xl:flex h-full w-2 -mx-0.5 cursor-col-resize items-center justify-center hover:bg-primary/20 active:bg-primary/40 focus-visible:bg-primary/30 focus-visible:outline-none transition-colors"
              onMouseDown={leftPanel.handleMouseDown}
              onPointerDown={leftPanel.handlePointerDown}
              onKeyDown={leftPanel.handleKeyDown}
              tabIndex={0}
              role="separator"
              aria-orientation="vertical"
              aria-label={t(
                "option:documentWorkspace.resizeLeftSidebar",
                "Resize explore sidebar"
              )}
              aria-valuenow={leftPanel.width}
              aria-valuemin={200}
              aria-valuemax={400}
            />
          )}

          {/* Left pane - Explore Drawer (768–1279px) */}
          <Drawer
            title={
              <span className="flex items-center gap-2">
                <List className="h-4 w-4" />
                {t("option:documentWorkspace.explore", "Explore")}
              </span>
            }
            placement="left"
            onClose={() => setLeftDrawerOpen(false)}
            open={useDrawers && !zenMode && leftDrawerOpen}
            size={Math.min(360, typeof window !== "undefined" ? window.innerWidth * 0.85 : 360)}
            className="xl:hidden"
            styles={{ body: { padding: 0, height: "100%", display: "flex", flexDirection: "column" } }}
          >
            {useDrawers && leftDrawerOpen && <LeftSidebarContent onHide={() => setLeftDrawerOpen(false)} />}
          </Drawer>

          {/* Center pane - Document Viewer */}
          <main className="relative flex min-h-0 min-w-0 flex-1 flex-col bg-bg">
            <HighlightTip />
            <Suspense fallback={viewerPanelFallback}>
              <DocumentViewer
                loadingDocumentId={loadingDocumentId}
                onOpenLibrary={() => handleOpenPicker("library")}
                onOpenUpload={() => handleOpenPicker("upload")}
                onReloadDocument={handleReloadDocument}
              />
            </Suspense>
          </main>

          {/* Right pane - Tools (xl+ desktop ≥1280px) */}
          {showDesktopRight && (
            <div
              className="hidden xl:flex h-full w-2 -mx-0.5 cursor-col-resize items-center justify-center hover:bg-primary/20 active:bg-primary/40 focus-visible:bg-primary/30 focus-visible:outline-none transition-colors"
              onMouseDown={rightPanel.handleMouseDown}
              onPointerDown={rightPanel.handlePointerDown}
              onKeyDown={rightPanel.handleKeyDown}
              tabIndex={0}
              role="separator"
              aria-orientation="vertical"
              aria-label={t(
                "option:documentWorkspace.resizeRightPanel",
                "Resize tools panel"
              )}
              aria-valuenow={rightPanel.width}
              aria-valuemin={240}
              aria-valuemax={480}
            />
          )}
          {showDesktopRight && (
            <aside
              id="dw-right-panel"
              className="hidden h-full min-h-0 shrink-0 border-l border-border bg-surface xl:flex xl:flex-col"
              style={{ width: rightPanel.width }}
            >
              <RightPanelContent operation={owner} conversations={conversations} />
            </aside>
          )}

          {/* Right pane - Tools Drawer (768–1279px) */}
          <Drawer
            title={
              <span className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4" />
                {t("option:documentWorkspace.tools", "Tools")}
              </span>
            }
            placement="right"
            onClose={() => setRightDrawerOpen(false)}
            open={useDrawers && !zenMode && rightDrawerOpen}
            size={Math.min(380, typeof window !== "undefined" ? window.innerWidth * 0.85 : 380)}
            className="xl:hidden"
            styles={{ body: { padding: 0, height: "100%", display: "flex", flexDirection: "column" } }}
          >
            {useDrawers && rightDrawerOpen && <RightPanelContent operation={owner} conversations={conversations} />}
          </Drawer>
        </div>
      </div>
    </DocumentWorkspaceErrorBoundary>
  )
}

export default DocumentWorkspacePage
