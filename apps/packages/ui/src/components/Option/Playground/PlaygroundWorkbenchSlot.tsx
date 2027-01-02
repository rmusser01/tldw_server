import { isPanelDismissKey, keepImeEscapeInDialog } from "@/hooks/usePopoverDialog";
import React from "react";
import { WorkspaceSkipLink } from "@/components/Common/WorkspaceFrame";
import { Drawer, Tooltip } from "antd";
import {
  FileCode2,
  FileDiff,
  Maximize2,
  MessageSquareQuote,
  Minimize2,
  Network,
  PanelRight,
  Terminal,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";

const countBadgeClassName =
  "shrink-0 rounded-full bg-primary px-1.5 py-0.5 text-caption font-semibold tabular-nums text-primary-foreground";

export type PlaygroundWorkbenchTab =
  | "inspect"
  | "canvas"
  | "side-chat"
  | "changes"
  | "terminal"
  | "fleet";
export type PlaygroundWorkbenchWidth = "standard" | "wide";

export type PlaygroundWorkbenchSlotProps = {
  activeTab: PlaygroundWorkbenchTab | null;
  chatRegionId?: string;
  onTabChange: (tab: PlaygroundWorkbenchTab | null) => void;
  widthMode?: PlaygroundWorkbenchWidth;
  onWidthModeChange?: (mode: PlaygroundWorkbenchWidth) => void;
  isDesktopViewport: boolean;
  hasCanvas: boolean;
  hasSideChat: boolean;
  /** True when agent mode, an active ACP run, or a workspace/scratch binding is active. */
  hasAgentWorkbench?: boolean;
  changesCount?: number;
  runningTerminalCount?: number;
  runningFleetCount?: number;
  inspectAttentionDot?: boolean;
  canvasUnreadCount?: number;
  inspectContent: React.ReactNode;
  canvasContent: React.ReactNode;
  sideChatContent: React.ReactNode;
  changesContent?: React.ReactNode;
  terminalContent?: React.ReactNode;
  fleetContent?: React.ReactNode;
  onReturnFocus?: (tab: PlaygroundWorkbenchTab) => void;
};

/**
 * Zone 4 single mutually-exclusive right workbench dock (ADR-151).
 * Replaces separate left/right rails and sibling desktop/mobile Artifacts panes
 * with one coherent panel closed by default (`activeTab === null`).
 */
export const PlaygroundWorkbenchSlot: React.FC<PlaygroundWorkbenchSlotProps> = ({
  activeTab,
  chatRegionId,
  onTabChange,
  widthMode = "standard",
  onWidthModeChange,
  isDesktopViewport,
  hasCanvas,
  hasSideChat,
  hasAgentWorkbench = false,
  changesCount = 0,
  runningTerminalCount = 0,
  runningFleetCount = 0,
  inspectAttentionDot = false,
  canvasUnreadCount = 0,
  inspectContent,
  canvasContent,
  sideChatContent,
  changesContent,
  terminalContent,
  fleetContent,
  onReturnFocus,
}) => {
  const { t } = useTranslation(["playground", "common"]);

  const handleClose = React.useCallback(() => {
    const closingTab = activeTab;
    onTabChange(null);
    if (closingTab) {
      onReturnFocus?.(closingTab);
    }
  }, [activeTab, onReturnFocus, onTabChange]);

  React.useEffect(() => {
    if (typeof window === "undefined" || !activeTab || !isDesktopViewport) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (!isPanelDismissKey(event)) {
        return;
      }
      const target = event.target as HTMLElement | null;
      if (
        !target?.closest?.('[data-testid="playground-workbench-slot"]') ||
        target.closest(
          '[role="dialog"], [aria-modal="true"], [role="listbox"], [role="menu"]',
        )
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      handleClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTab, handleClose, isDesktopViewport]);

  if (!activeTab) {
    return null;
  }

  const showCanvasTab = hasCanvas || activeTab === "canvas";
  const showSideChatTab = hasSideChat || activeTab === "side-chat";
  const showChangesTab =
    hasAgentWorkbench || changesCount > 0 || activeTab === "changes";
  const showTerminalTab =
    hasAgentWorkbench || runningTerminalCount > 0 || activeTab === "terminal";
  const showFleetTab =
    hasAgentWorkbench || runningFleetCount > 0 || activeTab === "fleet";
  const tabs: Array<{
    id: PlaygroundWorkbenchTab;
    label: string;
    icon: React.ReactNode;
    badge?: React.ReactNode;
  }> = [
    {
      id: "inspect",
      label: t("playground:workbench.inspect", "Inspect"),
      icon: <PanelRight className="size-3.5 shrink-0" aria-hidden="true" />,
      badge: inspectAttentionDot ? (
        <span
          aria-hidden="true"
          className="size-1.5 shrink-0 rounded-full bg-danger"
        />
      ) : null,
    },
    ...(showCanvasTab
      ? [
          {
            id: "canvas" as const,
            label: t("playground:workbench.canvas", "Canvas"),
            icon: <FileCode2 className="size-3.5 shrink-0" aria-hidden="true" />,
            badge:
              canvasUnreadCount > 0 ? (
                <span className={countBadgeClassName}>
                  {canvasUnreadCount}
                </span>
              ) : null,
          },
        ]
      : []),
    ...(showSideChatTab
      ? [
          {
            id: "side-chat" as const,
            label: t("playground:workbench.sideChat", "Side-Chat"),
            icon: (
              <MessageSquareQuote className="size-3.5 shrink-0" aria-hidden="true" />
            ),
          },
        ]
      : []),
    ...(showChangesTab
      ? [
          {
            id: "changes" as const,
            label: t("playground:workbench.changes", "Changes"),
            icon: <FileDiff className="size-3.5 shrink-0" aria-hidden="true" />,
            badge:
              changesCount > 0 ? (
                <span className={countBadgeClassName}>
                  {changesCount}
                </span>
              ) : null,
          },
        ]
      : []),
    ...(showTerminalTab
      ? [
          {
            id: "terminal" as const,
            label: t("playground:workbench.terminal", "Terminal"),
            icon: <Terminal className="size-3.5 shrink-0" aria-hidden="true" />,
            badge:
              runningTerminalCount > 0 ? (
                <span
                  aria-hidden="true"
                  className="size-1.5 shrink-0 rounded-full bg-primary"
                />
              ) : null,
          },
        ]
      : []),
    ...(showFleetTab
      ? [
          {
            id: "fleet" as const,
            label: t("playground:workbench.fleet", "Fleet"),
            icon: <Network className="size-3.5 shrink-0" aria-hidden="true" />,
            badge:
              runningFleetCount > 0 ? (
                <span className={countBadgeClassName}>
                  {runningFleetCount}
                </span>
              ) : null,
          },
        ]
      : []),
  ];

  const widthToggleLabel =
    widthMode === "wide"
      ? (t("playground:workbench.compactWidth", "Compact workbench") as string)
      : (t("playground:workbench.expandWidth", "Expand workbench") as string);
  const closeWorkbenchLabel = t(
    "playground:workbench.close",
    "Close workbench",
  ) as string;

  const activeContent =
    activeTab === "canvas"
      ? canvasContent
      : activeTab === "side-chat"
        ? sideChatContent
        : activeTab === "changes"
          ? changesContent
          : activeTab === "terminal"
            ? terminalContent
            : activeTab === "fleet"
              ? fleetContent
              : inspectContent;

  const headerBar = (
    <div className="flex shrink-0 flex-wrap items-start gap-2 border-b border-border bg-surface px-3 py-2">
      <div
        role="group"
        aria-label={t("playground:workbench.views", "Workbench views") as string}
        className="flex min-w-0 grow basis-52 flex-wrap items-center gap-1"
      >
        {tabs.map((tab) => {
          const selected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              aria-pressed={selected}
              data-testid={`playground-workbench-tab-${tab.id}`}
              onClick={() => onTabChange(tab.id)}
              className={`inline-flex min-h-11 min-w-0 max-w-full items-center gap-1.5 rounded-lg px-2.5 py-1 text-caption font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus lg:min-h-8 ${
                selected
                  ? "bg-surface2 text-text shadow-sm"
                  : "text-text-muted hover:bg-surface2/60 hover:text-text"
              }`}
            >
              {tab.icon}
              <span className="min-w-0 break-words text-start">{tab.label}</span>
              {tab.badge}
            </button>
          );
        })}
      </div>
      <div className="ms-auto flex max-w-full shrink-0 items-center gap-1">
        {isDesktopViewport && onWidthModeChange && (
          <Tooltip title={widthToggleLabel}>
            <button
              type="button"
              aria-label={widthToggleLabel}
              aria-pressed={widthMode === "wide"}
              data-testid="playground-workbench-width-toggle"
              onClick={() =>
                onWidthModeChange(widthMode === "wide" ? "standard" : "wide")
              }
              className="inline-flex size-8 shrink-0 items-center justify-center rounded-lg text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {widthMode === "wide" ? (
                <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </Tooltip>
        )}
        {!isDesktopViewport && activeTab === "canvas" ? (
          <button
            type="button"
            data-testid="playground-mobile-artifacts-return"
            aria-label={
              t(
                "playground:regions.closeArtifactsDrawer",
                "Close artifacts drawer",
              ) as string
            }
            onClick={handleClose}
            className="min-h-11 min-w-0 break-words rounded-lg border border-border bg-surface2 px-3 py-1 text-caption font-medium text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {t("playground:regions.returnToTimeline", "Back to timeline")}
          </button>
        ) : (
          <Tooltip title={closeWorkbenchLabel}>
            <button
              type="button"
              data-testid="playground-workbench-close"
              aria-label={closeWorkbenchLabel}
              onClick={handleClose}
              className="inline-flex size-11 shrink-0 items-center justify-center rounded-lg text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus lg:size-8"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </Tooltip>
        )}
      </div>
    </div>
  );

  if (!isDesktopViewport) {
    return (
      <Drawer
        open
        placement="right"
        size="min(100vw, 480px)"
        keyboard
        destroyOnHidden
        closable={false}
        onClose={handleClose}
        aria-label={t("playground:workbench.landmark", "Chat workbench") as string}
        styles={{
          header: { display: "none" },
          body: { padding: 0, display: "flex", flexDirection: "column" },
        }}
      >
        <div
          data-testid={
            activeTab === "canvas"
              ? "playground-mobile-artifacts-sheet"
              : "playground-workbench-slot"
          }
          onKeyDown={keepImeEscapeInDialog}
          data-workbench-tab={activeTab}
          className="flex h-full min-h-0 flex-col bg-surface text-text"
        >
          {headerBar}
          <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {activeContent}
          </div>
        </div>
      </Drawer>
    );
  }

  return (
    <aside
      id={chatRegionId && chatRegionId + "-workbench"}
      tabIndex={-1}
      data-testid="playground-workbench-slot"
      data-workbench-tab={activeTab}
      data-workbench-width={widthMode}
      aria-label={t("playground:workbench.landmark", "Chat workbench") as string}
      className={`relative hidden h-full min-h-0 shrink-0 flex-col focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus border-l border-border bg-surface text-text lg:flex ${
        widthMode === "wide"
          ? "w-[min(640px,55vw)] max-w-[calc(100vw-520px)] min-w-[360px]"
          : "w-[360px] min-w-[320px] max-w-[42vw]"
      }`}
    >
      {chatRegionId && (
        <WorkspaceSkipLink
          targetId={chatRegionId}
          label={t("playground:cockpit.backToChat", "Back to chat")}
        />
      )}
      {headerBar}
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        {activeContent}
      </div>
    </aside>
  );
};
