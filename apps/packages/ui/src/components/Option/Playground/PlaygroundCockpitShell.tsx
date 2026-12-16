import React from "react";
import {
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { ChatTranscriptNavigation } from "@/components/Common/ChatTranscriptNavigation";
import { WorkspaceFrame } from "@/components/Common/WorkspaceFrame";
import { COCKPIT_LEFT_RESTORE_WRAPPER_CLASS } from "@/components/Layouts/chat-rail-positioning";
import { useCockpitRails } from "./playground-cockpit-rail-layout";
import {
  SHORT_VIEWPORT_OVERLAY_PANEL,
  useIsShortViewport,
} from "./composer-short-viewport";

export type PlaygroundCockpitMode = "cockpit" | "focus";
export type PlaygroundCockpitMobilePanel = "context" | "runtime" | null;

export type PlaygroundCockpitShellProps = {
  mode: PlaygroundCockpitMode;
  chatRegionId?: string;
  workbenchOpen?: boolean;
  activeSurface?: "desktop" | "mobile";
  themedBackdrop?: boolean;
  leftRailVisible?: boolean;
  rightRailVisible?: boolean;
  onLeftRailVisibleChange?: (visible: boolean) => void;
  onRightRailVisibleChange?: (visible: boolean) => void;
  mobilePanel?: PlaygroundCockpitMobilePanel;
  onMobilePanelChange?: (panel: PlaygroundCockpitMobilePanel) => void;
  leftRail: React.ReactNode;
  rightRail: React.ReactNode;
  /** The composer dock's height: an overlay rail stops above it. */
  overlayBottomInset?: number;
  /** Hide legacy floating side-edge Context/Runtime restore tabs when Zone 4 Workbench dock is active (ADR-151). */
  hideEdgeRestoreTabs?: boolean;
  /** Hide legacy stacked mobile Context/Runtime bar when Zone 4 Workbench dock is active (ADR-151). */
  hideMobileRailBar?: boolean;
  children: React.ReactNode;
};

type CockpitTooltipPlacement = "bottom" | "left" | "right" | "top";

type CockpitTooltipButtonProps =
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    children: React.ReactNode;
    tooltip: string;
    tooltipId?: string;
    tooltipPlacement?: CockpitTooltipPlacement;
    wrapperClassName?: string;
  };

const tooltipPlacementClassNames: Record<CockpitTooltipPlacement, string> = {
  bottom: "left-1/2 top-full mt-2 -translate-x-1/2",
  left: "right-full top-1/2 mr-2 -translate-y-1/2",
  right: "left-full top-1/2 ml-2 -translate-y-1/2",
  top: "bottom-full left-1/2 mb-2 -translate-x-1/2",
};

const CockpitTooltipButton = ({
  children,
  className,
  tooltip,
  tooltipId: tooltipIdProp,
  tooltipPlacement = "top",
  wrapperClassName,
  ...buttonProps
}: CockpitTooltipButtonProps) => {
  const generatedTooltipId = React.useId();
  const tooltipId = tooltipIdProp ?? generatedTooltipId;
  const describedBy = buttonProps["aria-describedby"];
  const ariaDescribedBy =
    typeof describedBy === "string" && describedBy.trim().length > 0
      ? `${describedBy} ${tooltipId}`
      : tooltipId;

  const resolvedWrapperClassName = wrapperClassName
    ? `group inline-flex ${wrapperClassName}`
    : "group relative inline-flex";

  return (
    <span className={resolvedWrapperClassName}>
      <button
        {...buttonProps}
        aria-describedby={ariaDescribedBy}
        className={className}
      >
        {children}
      </button>
      <span
        id={tooltipId}
        role="tooltip"
        className={`pointer-events-none absolute z-50 whitespace-nowrap rounded-md border border-border bg-surface px-2 py-1 text-caption font-medium text-text opacity-0 shadow-md transition-opacity duration-150 group-hover:opacity-100 group-focus-within:opacity-100 ${tooltipPlacementClassNames[tooltipPlacement]}`}
      >
        {tooltip}
      </span>
    </span>
  );
};

const resolveVisibleMobilePanel = (
  resolvedMobilePanel: PlaygroundCockpitMobilePanel,
  leftRailVisible: boolean,
  rightRailVisible: boolean,
): PlaygroundCockpitMobilePanel => {
  if (resolvedMobilePanel === null) return null;
  if (resolvedMobilePanel === "runtime" && rightRailVisible) return "runtime";
  if (resolvedMobilePanel === "context" && leftRailVisible) return "context";
  if (leftRailVisible) return "context";
  if (rightRailVisible) return "runtime";
  return null;
};

const buildModeSummaryKey = (
  focusMode: boolean,
  leftRailVisible: boolean,
  rightRailVisible: boolean,
):
  | "focus"
  | "both-visible"
  | "context-hidden"
  | "runtime-hidden"
  | "both-hidden" => {
  if (focusMode) return "focus";
  if (leftRailVisible && rightRailVisible) return "both-visible";
  if (!leftRailVisible && rightRailVisible) return "context-hidden";
  if (leftRailVisible && !rightRailVisible) return "runtime-hidden";
  return "both-hidden";
};

export const PlaygroundCockpitShell = ({
  mode,
  chatRegionId,
  workbenchOpen,
  activeSurface,
  themedBackdrop = false,
  leftRailVisible = true,
  rightRailVisible = true,
  onLeftRailVisibleChange,
  onRightRailVisibleChange,
  mobilePanel,
  onMobilePanelChange,
  leftRail,
  rightRail,
  overlayBottomInset,
  hideEdgeRestoreTabs = false,
  hideMobileRailBar = false,
  children,
}: PlaygroundCockpitShellProps) => {
  const { t } = useTranslation("playground");
  const [uncontrolledMobilePanel, setUncontrolledMobilePanel] =
    React.useState<PlaygroundCockpitMobilePanel>(
      activeSurface === "mobile" ? null : "context",
    );
  const focusMode = mode === "focus";
  // Width-aware rails (CO-04): measure the body, and when only one rail
  // fits, show the one opened last. The saved preferences stay as they are.
  const fallbackId = React.useId();
  const mainId = chatRegionId ?? fallbackId;
  const bodyRef = React.useRef<HTMLDivElement | null>(null);
  const {
    layout: railLayout,
    bodyHeight,
    openRail,
    closeRail,
    dismissOverlay,
    overlayKeyDown,
  } = useCockpitRails({
    bodyRef,
    contextVisible: leftRailVisible,
    runtimeVisible: rightRailVisible,
    onContextVisibleChange: onLeftRailVisibleChange,
    onRuntimeVisibleChange: onRightRailVisibleChange,
  });
  const overlayStyle =
    overlayBottomInset && overlayBottomInset > 0
      ? { bottom: overlayBottomInset }
      : undefined;
  // Both mobile trays start at the top of the body. Keep the draft reachable
  // as the composer grows, including when extra tool rows wrap on a phone.
  const mobilePanelStyle =
    bodyHeight !== null && overlayBottomInset
      ? { maxHeight: Math.min(260, Math.max(0, bodyHeight - overlayBottomInset)) }
      : undefined;
  const renderMobileSurface = activeSurface !== "desktop";
  const renderDesktopSurface = activeSurface !== "mobile";
  const mobileContextButtonId = "playground-cockpit-mobile-context-tab";
  const mobileRuntimeButtonId = "playground-cockpit-mobile-runtime-tab";
  const mobileContextPanelId = "playground-cockpit-mobile-context-panel";
  const mobileRuntimePanelId = "playground-cockpit-mobile-runtime-panel";
  const mobilePanelSummaryId = "playground-cockpit-mobile-panel-summary";
  const showLeftRail = !focusMode && railLayout.context !== "hidden";
  const showRightRail = !focusMode && railLayout.runtime !== "hidden";
  const leftRailInline = showLeftRail && railLayout.context === "inline";
  const rightRailInline = showRightRail && railLayout.runtime === "inline";
  const resolvedMobilePanel =
    mobilePanel !== undefined ? mobilePanel : uncontrolledMobilePanel;
  // Short viewports (AX-04 review): a saved open panel would push the composer
  // out of the window, so it is not restored on load; a panel the user opens
  // this session overlays the chat. The saved preference is left as it was.
  const shortViewport = useIsShortViewport();
  const [mobilePanelChosen, setMobilePanelChosen] = React.useState(false);
  const setMobilePanel = React.useCallback(
    (panel: PlaygroundCockpitMobilePanel) => {
      setMobilePanelChosen(true);
      if (onMobilePanelChange) {
        onMobilePanelChange(panel);
        return;
      }
      setUncontrolledMobilePanel(panel);
    },
    [onMobilePanelChange],
  );
  const visibleMobilePanel =
    shortViewport && !mobilePanelChosen
      ? null
      : resolveVisibleMobilePanel(
          resolvedMobilePanel,
          leftRailVisible,
          rightRailVisible,
        );
  React.useEffect(() => {
    if (
      typeof window === "undefined" ||
      !renderMobileSurface ||
      focusMode ||
      !visibleMobilePanel
    ) {
      return;
    }
    const onWindowKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing) {
        return;
      }
      const target = event.target as HTMLElement | null;
      if (
        target?.closest?.(
          '[role="dialog"], [aria-modal="true"], [role="listbox"], [role="menu"]',
        )
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const triggerId =
        visibleMobilePanel === "context"
          ? mobileContextButtonId
          : mobileRuntimeButtonId;
      document.getElementById(triggerId)?.focus();
      setMobilePanel(null);
    };
    window.addEventListener("keydown", onWindowKeyDown);
    return () => window.removeEventListener("keydown", onWindowKeyDown);
  }, [
    focusMode,
    mobileContextButtonId,
    mobileRuntimeButtonId,
    renderMobileSurface,
    setMobilePanel,
    visibleMobilePanel,
  ]);
  const mobilePanelSummary =
    visibleMobilePanel === "context"
      ? t(
          "cockpit.mobileContextPanelSummary",
          "Context panel open. Your draft is still available below.",
        )
      : visibleMobilePanel === "runtime"
        ? t(
            "cockpit.mobileRuntimePanelSummary",
            "Runtime panel open. Your draft is still available below.",
          )
        : t(
            "cockpit.mobilePanelsHiddenSummary",
            "Panels hidden. Your draft is still available below.",
          );
  const collapseContextSidechannelLabel = t(
    "cockpit.collapseContextSidechannel",
    "Hide context",
  );
  const collapseRuntimeSidechannelLabel = t(
    "cockpit.collapseRuntimeSidechannel",
    "Hide runtime",
  );
  const restoreContextSidechannelLabel = t(
    "cockpit.restoreContextSidechannel",
    "Show context",
  );
  const restoreRuntimeSidechannelLabel = t(
    "cockpit.restoreRuntimeSidechannel",
    "Show runtime",
  );
  const contextRailTabLabel = t("cockpit.contextRailTab", "Context");
  const runtimeRailTabLabel = t("cockpit.runtimeRailTab", "Runtime");
  const modeSummaryKey = buildModeSummaryKey(
    focusMode,
    showLeftRail,
    showRightRail,
  );
  const modeSummary =
    modeSummaryKey === "focus"
      ? t(
          "cockpit.focusModeSummary",
          "Focus mode hides the side panels. You can still read and write messages.",
        )
      : modeSummaryKey === "both-visible"
        ? t(
            "cockpit.cockpitRailsVisibleSummary",
            "Context and runtime visible.",
          )
        : modeSummaryKey === "context-hidden"
          ? t(
              "cockpit.contextRailHiddenSummary",
              "Context hidden. Runtime visible.",
            )
          : modeSummaryKey === "runtime-hidden"
            ? t(
                "cockpit.runtimeRailHiddenSummary",
                "Runtime hidden. Context visible.",
              )
            : t(
                "cockpit.cockpitRailsHiddenSummary",
                "Side panels hidden. You can still read and write messages.",
              );
  const bodyClassName = focusMode
    ? "flex min-h-0 w-full min-w-0 flex-1 justify-center overflow-hidden"
    : "grid min-h-0 w-full min-w-0 flex-1 grid-cols-1 overflow-hidden lg:[grid-template-columns:var(--cockpit-grid-columns)]";
  const cockpitGridColumns = leftRailInline
    ? rightRailInline
      ? "minmax(220px,280px) minmax(0,1fr) minmax(240px,300px)"
      : "minmax(220px,280px) minmax(0,1fr)"
    : rightRailInline
      ? "minmax(0,1fr) minmax(240px,300px)"
      : "minmax(0,1fr)";
  const cockpitGridStyle = focusMode
    ? undefined
    : ({
        "--cockpit-grid-columns": cockpitGridColumns,
      } as React.CSSProperties);
  const showLeftRestore = !focusMode && !showLeftRail && !hideEdgeRestoreTabs;
  const showRightRestore = !focusMode && !showRightRail && !hideEdgeRestoreTabs;
  const leftRestoreWrapperClassName = showLeftRestore
    ? COCKPIT_LEFT_RESTORE_WRAPPER_CLASS
    : "absolute left-0 top-[clamp(18rem,36vh,24rem)] z-50 hidden";
  const rightRestoreWrapperClassName = showRightRestore
    ? "absolute right-0 top-1/2 z-50 hidden -translate-y-1/2 lg:inline-flex"
    : "absolute right-0 top-1/2 z-50 hidden -translate-y-1/2";

  const revealChat = () => {
    if (focusMode) return;
    if (renderMobileSurface && !hideMobileRailBar && visibleMobilePanel) setMobilePanel(null);
    if (renderDesktopSurface) dismissOverlay();
  };

  return (
    <WorkspaceFrame
      skipLinks={[
        {
          targetId: mainId,
          label: t("cockpit.skipToChat", "Skip to chat"),
          onClick: revealChat,
        },
        ...(workbenchOpen && chatRegionId && activeSurface === "desktop" && !focusMode
          ? [{
              targetId: chatRegionId + "-workbench",
              label: t("cockpit.skipToWorkbench", "Skip to workbench"),
              onClick: dismissOverlay,
            }]
          : []),
      ]}
      data-testid="playground-cockpit-shell"
      data-mode={mode}
      data-left-rail={showLeftRail ? "visible" : "hidden"}
      data-right-rail={showRightRail ? "visible" : "hidden"}
      className={`flex-col overflow-hidden text-text ${
        themedBackdrop ? "backdrop-blur-[1px]" : "bg-bg"
      }`}
    >
      {(focusMode || renderDesktopSurface) && (
        <p
          data-testid="playground-cockpit-mode-summary"
          className={focusMode || !renderMobileSurface ? "sr-only" : "sr-only hidden lg:block"}
        >
          {modeSummary}
        </p>
      )}

      {!focusMode && renderMobileSurface && !hideMobileRailBar && (
        <div
          key="mobile-rails"
          data-testid="playground-cockpit-mobile-rails"
          data-mobile-panel={visibleMobilePanel ?? "none"}
          className="relative grid shrink-0 grid-cols-1 gap-2 border-b border-border bg-surface2/40 p-2 text-xs lg:hidden"
        >
          <div className="flex items-center gap-1">
            <div
              role="group"
              aria-label={t("cockpit.mobilePanelTabs", "Chat panels")}
              className="grid flex-1 grid-cols-2 gap-1 rounded-md border border-border bg-surface p-1"
            >
              <button
                id={mobileContextButtonId}
                type="button"
                aria-controls={mobileContextPanelId}
                aria-expanded={
                  leftRailVisible && visibleMobilePanel === "context"
                }
                onClick={() => {
                  if (visibleMobilePanel === "context") {
                    setMobilePanel(null);
                    return;
                  }
                  if (!leftRailVisible) {
                    onLeftRailVisibleChange?.(true);
                  }
                  setMobilePanel("context");
                }}
                className={`min-h-[44px] rounded-lg px-3 py-2 text-xs font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                  leftRailVisible && visibleMobilePanel === "context"
                    ? "bg-bg text-text shadow-sm"
                    : "text-text-muted hover:bg-bg"
                }`}
              >
                {t("cockpit.context", "Context")}
              </button>
              <button
                id={mobileRuntimeButtonId}
                type="button"
                aria-controls={mobileRuntimePanelId}
                aria-expanded={
                  rightRailVisible && visibleMobilePanel === "runtime"
                }
                onClick={() => {
                  if (visibleMobilePanel === "runtime") {
                    setMobilePanel(null);
                    return;
                  }
                  if (!rightRailVisible) {
                    onRightRailVisibleChange?.(true);
                  }
                  setMobilePanel("runtime");
                }}
                className={`min-h-[44px] rounded-lg px-3 py-2 text-xs font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                  rightRailVisible && visibleMobilePanel === "runtime"
                    ? "bg-bg text-text shadow-sm"
                    : "text-text-muted hover:bg-bg"
                }`}
              >
                {t("cockpit.runtime", "Runtime")}
              </button>
            </div>
            {visibleMobilePanel && (
              <button
                type="button"
                aria-label={
                  visibleMobilePanel === "context"
                    ? t("cockpit.closeContextPanel", "Close Context panel")
                    : t("cockpit.closeRuntimePanel", "Close Runtime panel")
                }
                onClick={() => {
                  document
                    .getElementById(
                      visibleMobilePanel === "context"
                        ? mobileContextButtonId
                        : mobileRuntimeButtonId,
                    )
                    ?.focus();
                  setMobilePanel(null);
                }}
                className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg text-text-muted hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            )}
          </div>
          <p
            id={mobilePanelSummaryId}
            data-testid="playground-cockpit-mobile-panel-summary"
            className="sr-only"
          >
            {mobilePanelSummary}
          </p>
          <section
            id={mobileContextPanelId}
            aria-labelledby={mobileContextButtonId}
            aria-describedby={mobilePanelSummaryId}
            hidden={!leftRailVisible || visibleMobilePanel !== "context"}
            aria-hidden={!leftRailVisible || visibleMobilePanel !== "context"}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                document.getElementById(mobileContextButtonId)?.focus();
                setMobilePanel(null);
              }
            }}
            style={mobilePanelStyle}
            className={`absolute inset-x-0 top-full z-30 max-h-[65dvh] overflow-y-auto border-b border-border bg-surface px-3 pb-3 shadow-lg ${SHORT_VIEWPORT_OVERLAY_PANEL} ${
              !leftRailVisible || visibleMobilePanel !== "context"
                ? "hidden"
                : ""
            }`}
          >
            {activeSurface === "mobile"
              ? leftRailVisible && visibleMobilePanel === "context"
                ? leftRail
                : null
              : leftRail}
          </section>
          <section
            id={mobileRuntimePanelId}
            aria-labelledby={mobileRuntimeButtonId}
            aria-describedby={mobilePanelSummaryId}
            hidden={!rightRailVisible || visibleMobilePanel !== "runtime"}
            aria-hidden={!rightRailVisible || visibleMobilePanel !== "runtime"}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                document.getElementById(mobileRuntimeButtonId)?.focus();
                setMobilePanel(null);
              }
            }}
            style={mobilePanelStyle}
            className={`absolute inset-x-0 top-full z-30 max-h-[65dvh] overflow-y-auto border-b border-border bg-surface px-3 pb-3 shadow-lg ${SHORT_VIEWPORT_OVERLAY_PANEL} ${
              !rightRailVisible || visibleMobilePanel !== "runtime"
                ? "hidden"
                : ""
            }`}
          >
            {activeSurface === "mobile"
              ? rightRailVisible && visibleMobilePanel === "runtime"
                ? rightRail
                : null
              : rightRail}
          </section>
        </div>
      )}

      <div
        ref={bodyRef}
        className={`${bodyClassName} relative`}
        style={cockpitGridStyle}
      >
        {renderDesktopSurface && showLeftRail && (
          <aside
            key="left-rail"
            id="playground-cockpit-left-rail"
            data-testid="playground-cockpit-left-rail"
            data-placement={railLayout.context}
            aria-label={t("cockpit.contextLandmark", "Chat context panel")}
            onKeyDown={leftRailInline ? undefined : overlayKeyDown("context")}
            style={leftRailInline ? undefined : overlayStyle}
            className={`hidden min-h-0 overflow-y-auto border-r border-border bg-surface px-4 py-2 lg:block ${
              leftRailInline
                ? ""
                : "absolute inset-y-0 left-0 z-40 w-[280px] max-w-[85%] shadow-xl"
            }`}
          >
            <div className="sticky top-0 z-10 mb-1 flex min-h-12 items-center justify-between gap-2 border-b border-border bg-surface py-2 text-sm text-text-muted">
              <span className="font-semibold text-text">
                {t("cockpit.context", "Context")}
              </span>
              <CockpitTooltipButton
                type="button"
                aria-label={collapseContextSidechannelLabel}
                aria-controls="playground-cockpit-left-rail"
                aria-expanded="true"
                onClick={() => closeRail("context")}
                tooltip={collapseContextSidechannelLabel}
                tooltipPlacement="left"
                className="inline-flex min-h-[28px] min-w-[28px] items-center justify-center rounded-md border border-border bg-surface2 text-text hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <PanelLeftClose className="h-3.5 w-3.5" aria-hidden="true" />
              </CockpitTooltipButton>
            </div>
            <div className="min-w-0">{leftRail}</div>
          </aside>
        )}

        <div
          key="main"
          id={mainId}
          tabIndex={-1}
          role="region"
          aria-label={t("cockpit.chat", "Chat")}
          data-testid="playground-cockpit-main"
          className={`min-h-0 min-w-0 overflow-hidden focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus ${
            themedBackdrop ? "bg-transparent" : "bg-bg"
          } ${
            focusMode
              ? "w-full max-w-[72rem]"
              : !showLeftRail && !showRightRail
                ? "w-full"
                : ""
          } ${showLeftRestore ? "lg:pl-8" : ""} ${
            showRightRestore ? "lg:pr-9" : ""
          }`}
        >
          <ChatTranscriptNavigation onSkip={revealChat}>{children}</ChatTranscriptNavigation>
        </div>

        {renderDesktopSurface && showRightRail && (
          <aside
            key="right-rail"
            id="playground-cockpit-right-rail"
            data-testid="playground-cockpit-right-rail"
            data-placement={railLayout.runtime}
            aria-label={t("cockpit.runtimeLandmark", "Chat runtime panel")}
            onKeyDown={rightRailInline ? undefined : overlayKeyDown("runtime")}
            style={rightRailInline ? undefined : overlayStyle}
            className={`hidden min-h-0 overflow-y-auto border-l border-border bg-surface px-4 py-2 lg:block ${
              rightRailInline
                ? ""
                : "absolute inset-y-0 right-0 z-40 w-[300px] max-w-[85%] shadow-xl"
            }`}
          >
            <div className="sticky top-0 z-10 mb-1 flex min-h-12 items-center justify-between gap-2 border-b border-border bg-surface py-2 text-sm text-text-muted">
              <span className="font-semibold text-text">
                {t("cockpit.runtime", "Runtime")}
              </span>
              <CockpitTooltipButton
                type="button"
                aria-label={collapseRuntimeSidechannelLabel}
                aria-controls="playground-cockpit-right-rail"
                aria-expanded="true"
                onClick={() => closeRail("runtime")}
                tooltip={collapseRuntimeSidechannelLabel}
                tooltipPlacement="left"
                className="inline-flex min-h-[28px] min-w-[28px] items-center justify-center rounded-md border border-border bg-surface2 text-text hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <PanelRightClose className="h-3.5 w-3.5" aria-hidden="true" />
              </CockpitTooltipButton>
            </div>
            <div className="min-w-0">{rightRail}</div>
          </aside>
        )}

        {renderDesktopSurface && !hideEdgeRestoreTabs && (
          <>
            <CockpitTooltipButton
              key="left-restore"
              type="button"
              data-testid="playground-cockpit-left-rail-restore"
              aria-label={restoreContextSidechannelLabel}
              aria-controls="playground-cockpit-left-rail"
              aria-expanded="false"
              onClick={() => openRail("context")}
              tooltip={restoreContextSidechannelLabel}
              tooltipId="playground-cockpit-left-rail-restore-tooltip"
              tooltipPlacement="right"
              wrapperClassName={leftRestoreWrapperClassName}
              className="inline-flex h-24 w-8 flex-col items-center justify-center gap-1.5 rounded-r-md border-y border-r border-border bg-surface2/95 py-1.5 text-caption font-semibold text-text shadow-md backdrop-blur-sm hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <PanelLeftOpen className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="rotate-180 whitespace-nowrap leading-none [writing-mode:vertical-rl]">
                {contextRailTabLabel}
              </span>
            </CockpitTooltipButton>

            <CockpitTooltipButton
              key="right-restore"
              type="button"
              data-testid="playground-cockpit-right-rail-restore"
              aria-label={restoreRuntimeSidechannelLabel}
              aria-controls="playground-cockpit-right-rail"
              aria-expanded="false"
              onClick={() => openRail("runtime")}
              tooltip={restoreRuntimeSidechannelLabel}
              tooltipId="playground-cockpit-right-rail-restore-tooltip"
              tooltipPlacement="left"
              wrapperClassName={rightRestoreWrapperClassName}
              className="inline-flex h-32 w-9 flex-col items-center justify-center gap-2 rounded-l-md border-y border-l border-border bg-surface2/95 py-2 text-caption font-semibold text-text shadow-md backdrop-blur-sm hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <span className="whitespace-nowrap leading-none [writing-mode:vertical-rl]">
                {runtimeRailTabLabel}
              </span>
              <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
            </CockpitTooltipButton>
          </>
        )}
      </div>
    </WorkspaceFrame>
  );
};
