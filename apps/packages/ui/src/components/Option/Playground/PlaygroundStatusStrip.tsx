import { useTranslation } from "react-i18next";
import {
  DEGRADED_STATE_LABEL,
  ERROR_STATE_LABEL,
  LOADING_STATE_LABEL,
  READY_STATE_LABEL,
} from "@/design-system";
import type { PlaygroundCockpitMode } from "./PlaygroundCockpitShell";
import {
  formatCockpitMessageCount,
  useCockpitMessageCount,
} from "./playground-cockpit-state";
import {
  AlertTriangle,
  CircleCheck,
  Loader2,
  Search,
  Settings2,
  Square,
} from "lucide-react";
import type { ChatModelUsabilityStatus } from "@/utils/chat-model-availability";
import { formatChatModelLabel } from "@/utils/chat-model-label";

type PlaygroundStatusStripCompositionStatus =
  | "idle"
  | "loading"
  | "ready"
  | "error";

type PlaygroundStatusStripRuntimeState =
  | "error"
  | "server-blocked"
  | "streaming"
  | "web-searching"
  | "loading"
  | "model-loading"
  | "missing-model"
  | "provider-unconfigured"
  | "model-unavailable"
  | "degraded"
  | "ready";

type PlaygroundStatusStripSessionStatus =
  | "idle"
  | "loading"
  | "loaded"
  | "failed";

export type PlaygroundStatusStripProps = {
  mode: PlaygroundCockpitMode;
  streaming: boolean;
  selectedProvider?: string | null;
  selectedModel: string | null | undefined;
  messageCount: number;
  sessionLabel: string;
  sessionTitle?: string | null;
  sessionStatus?: PlaygroundStatusStripSessionStatus | null;
  sessionStatusLabel?: string | null;
  sessionDetail?: string | null;
  sessionError?: string | null;
  hasContext: boolean;
  contextSummary?: string[] | null;
  temporaryChat?: boolean;
  characterChatActive?: boolean;
  webSearchInProgress?: boolean;
  degraded?: boolean;
  degradedChecks?: string[];
  errorMessage?: string | null;
  serverBlocked?: boolean;
  modelUsabilityStatus?: ChatModelUsabilityStatus | null;
  modelUsabilityCanSend?: boolean | null;
  modelUsabilityMessage?: string | null;
  modelUnavailable?: boolean;
  modelUnavailableMessage?: string | null;
  compositionStatus?: PlaygroundStatusStripCompositionStatus;
  onStopStreaming?: () => void;
  onOpenSearchContext?: () => void;
  onOpenModelSettings?: () => void;
};

const pillClass =
  "inline-flex min-h-[24px] max-w-full items-center rounded-md border border-border bg-surface px-2 text-xs font-medium text-text";
const mobileAccessiblePillClass =
  `${pillClass} sr-only sm:not-sr-only sm:inline-flex`;
const actionClass =
  "inline-flex min-h-11 sm:min-h-7 sm:[@media(pointer:coarse)]:min-h-11 items-center gap-1 rounded-lg border border-border bg-surface2 px-2 text-xs font-medium text-text hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus";

export const PlaygroundStatusStrip = ({
  streaming,
  selectedProvider,
  selectedModel,
  messageCount,
  sessionLabel,
  sessionTitle,
  sessionStatus,
  sessionStatusLabel,
  sessionDetail,
  sessionError,
  hasContext,
  contextSummary = [],
  temporaryChat,
  characterChatActive = false,
  webSearchInProgress = false,
  degraded = false,
  degradedChecks = [],
  errorMessage,
  serverBlocked = false,
  modelUsabilityStatus = null,
  modelUsabilityCanSend = null,
  modelUsabilityMessage = null,
  modelUnavailable = false,
  modelUnavailableMessage = null,
  compositionStatus = "idle",
  onStopStreaming,
  onOpenSearchContext,
  onOpenModelSettings,
}: PlaygroundStatusStripProps) => {
  const { t } = useTranslation("playground");
  const effectiveMessageCount = useCockpitMessageCount(messageCount);
  const isDegraded = degraded || degradedChecks.length > 0;
  const hasSelectedModel = Boolean(selectedModel?.trim());
  const isContextLoading = compositionStatus === "loading";
  const blockingModelUsabilityState:
    | "server-blocked"
    | "model-loading"
    | "missing-model"
    | "provider-unconfigured"
    | "model-unavailable"
    | null =
    modelUsabilityStatus === "no_server"
      ? "server-blocked"
      : modelUsabilityStatus === "loading"
      ? "model-loading"
      : modelUsabilityStatus === "no_selection"
        ? "missing-model"
        : modelUsabilityStatus === "provider_unconfigured"
          ? "provider-unconfigured"
          : modelUsabilityStatus === "model_unavailable" ||
              modelUsabilityStatus === "selected_missing" ||
              modelUsabilityStatus === "no_models" ||
              (modelUsabilityStatus === "degraded" &&
                modelUsabilityCanSend === false)
            ? "model-unavailable"
            : null;
  const runtimeState: PlaygroundStatusStripRuntimeState = errorMessage
    ? "error"
    : serverBlocked
      ? "server-blocked"
      : streaming
        ? "streaming"
        : webSearchInProgress
          ? "web-searching"
          : isContextLoading
            ? "loading"
            : blockingModelUsabilityState
              ? blockingModelUsabilityState
              : modelUnavailable
                ? "model-unavailable"
                : !hasSelectedModel
                  ? "missing-model"
                  : isDegraded
                    ? "degraded"
                    : "ready";
  // "model (Provider)", never a raw provider:model id (CC-06).
  const routeLabel = hasSelectedModel
    ? formatChatModelLabel({
        modelId: selectedModel,
        provider: selectedProvider,
      })
    : t("cockpit.noModelSelected", "No model selected");
  const runtimeLabel =
    runtimeState === "error"
      ? t("cockpit.error", ERROR_STATE_LABEL)
      : runtimeState === "server-blocked"
        ? t("cockpit.serverUnavailable", "Server unavailable")
        : runtimeState === "streaming"
          ? t("cockpit.streaming", "Streaming")
          : runtimeState === "web-searching"
            ? t("cockpit.searchingWeb", "Searching web")
          : runtimeState === "loading"
            ? t("cockpit.loadingContext", `${LOADING_STATE_LABEL} context`)
            : runtimeState === "model-loading"
              ? t("cockpit.modelChecking", "Checking model")
            : runtimeState === "missing-model"
              ? t("cockpit.noModelSelected", "No model selected")
              : runtimeState === "provider-unconfigured"
                ? t("cockpit.modelSetupNeeded", "Model setup needed")
              : runtimeState === "model-unavailable"
                ? modelUsabilityStatus === "model_unavailable"
                  ? t("cockpit.modelNotCallable", "Model not callable")
                  : t("cockpit.modelUnavailable", "Model unavailable")
                : runtimeState === "degraded"
                  ? t("cockpit.degraded", DEGRADED_STATE_LABEL)
                  : t("cockpit.ready", READY_STATE_LABEL);
  const messageLabel = formatCockpitMessageCount(
    t("cockpit.messageCount", {
      count: effectiveMessageCount,
      defaultValue: "{{count}} messages",
      defaultValue_one: "{{count}} message",
    }),
    effectiveMessageCount,
  );
  const degradedChatAvailableLabel =
    isDegraded &&
    !errorMessage &&
    !serverBlocked &&
    !blockingModelUsabilityState &&
    !modelUnavailable &&
    hasSelectedModel
      ? t("cockpit.degradedChatAvailable", "Chat remains available.")
      : null;
  const serverUnavailableRecoveryReason = t(
    "cockpit.serverUnavailableRecovery",
    "Reconnect to the server or review server settings before sending.",
  );
  const serverBlockedReason =
    runtimeState === "server-blocked"
      ? serverBlocked
        ? serverUnavailableRecoveryReason
        : (modelUsabilityStatus === "no_server" ? modelUsabilityMessage : null) ||
          serverUnavailableRecoveryReason
      : null;
  const missingModelReason =
    runtimeState === "missing-model"
      ? modelUsabilityMessage ||
        (modelUnavailable ? modelUnavailableMessage : null) ||
        t(
          "cockpit.chooseModelBeforeSending",
          "Choose a model before sending.",
        )
      : null;
  const modelUnavailableReason =
    runtimeState === "model-loading" ||
    runtimeState === "provider-unconfigured" ||
    runtimeState === "model-unavailable"
      ? modelUsabilityMessage ||
        (modelUnavailable ? modelUnavailableMessage : null) ||
        t(
          "cockpit.reviewModelBeforeSending",
          "Review model settings before sending.",
        )
      : null;
  const contextLoadingReason =
    runtimeState === "loading"
      ? t(
          "cockpit.contextPreviewLoading",
          "Context preview is loading.",
        )
      : null;
  const webSearchReason =
    runtimeState === "web-searching"
      ? t(
          "cockpit.webSearchInProgress",
          "Gathering web results before the model responds.",
        )
      : null;
  const normalizedSessionTitle = sessionTitle?.trim() || null;
  const normalizedSessionStatusLabel = sessionStatusLabel?.trim() || null;
  const normalizedSessionDetail = sessionDetail?.trim() || null;
  const normalizedSessionError = sessionError?.trim() || null;
  const hasSessionDetail =
    Boolean(normalizedSessionDetail) &&
    normalizedSessionDetail !== normalizedSessionStatusLabel;
  const isCriticalSessionStatus =
    sessionStatus === "loading" || sessionStatus === "failed";
  const sessionDetailLabel =
    normalizedSessionError ||
    (isCriticalSessionStatus && hasSessionDetail ? normalizedSessionDetail : null);
  const showSessionStatusLabel = Boolean(
    isCriticalSessionStatus &&
      normalizedSessionStatusLabel &&
      normalizedSessionStatusLabel !== sessionLabel &&
      normalizedSessionStatusLabel !== READY_STATE_LABEL &&
      normalizedSessionStatusLabel !== t("cockpit.idle", "Idle"),
  );
  const hasCriticalSessionState = showSessionStatusLabel || Boolean(sessionDetailLabel);
  const characterPersistenceLabel = characterChatActive
    ? serverBlocked
      ? t("cockpit.characterLocalDraft", "Local character chat draft")
      : temporaryChat
        ? t("cockpit.characterTemporary", "Temporary character chat")
        : sessionStatus === "loaded"
          ? t("cockpit.characterSaved", "Saved character chat")
          : t("cockpit.characterLocalDraft", "Local character chat draft")
    : null;
  const activeContextSummary = hasContext
    ? (contextSummary || [])
        .map((item) => item.trim())
        .filter((item) => item.length > 0)
    : [];
  const visibleContextSummary = activeContextSummary.slice(0, 4);
  const hiddenContextSummaryCount = Math.max(
    0,
    activeContextSummary.length - visibleContextSummary.length,
  );
  const hiddenContextSummaryLabel =
    hiddenContextSummaryCount > 0
      ? t("cockpit.moreContextSources", {
          count: hiddenContextSummaryCount,
          defaultValue: "+{{count}} more",
        })
      : null;

  return (
    <footer
      role="status"
      data-message-count={effectiveMessageCount}
      aria-label={t("cockpit.chatStatus", "Chat status")}
      aria-live="polite"
      aria-atomic="false"
      className="flex min-w-0 flex-wrap items-center justify-between gap-1 border-t border-border bg-surface px-2 py-1 text-xs text-text-muted sm:gap-3 sm:px-3 sm:py-2"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-1 sm:gap-2">
        <span
          className={`${pillClass} gap-1.5 ${
            runtimeState === "error" || runtimeState === "server-blocked"
              ? "border-danger/40 bg-danger/10 text-danger"
              : runtimeState === "degraded" ||
                  runtimeState === "missing-model" ||
                  runtimeState === "provider-unconfigured" ||
                  runtimeState === "model-unavailable"
                ? "border-warn/40 bg-warn/10 text-warn"
                : runtimeState === "streaming" ||
                    runtimeState === "web-searching" ||
                    runtimeState === "loading" ||
                    runtimeState === "model-loading"
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : "border-success/40 bg-success/10 text-success"
          }`}
        >
          {runtimeState === "error" ||
          runtimeState === "server-blocked" ||
          runtimeState === "missing-model" ||
          runtimeState === "provider-unconfigured" ||
          runtimeState === "model-unavailable" ? (
            <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
          ) : runtimeState === "streaming" ||
            runtimeState === "web-searching" ||
            runtimeState === "loading" ||
            runtimeState === "model-loading" ? (
            <Loader2 className="h-3.5 w-3.5" aria-hidden="true" />
          ) : runtimeState === "degraded" ? (
            <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <CircleCheck className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          {runtimeLabel}
        </span>
        {characterPersistenceLabel ? (
          <span className={`${pillClass} hidden sm:inline-flex`}>
            {characterPersistenceLabel}
          </span>
        ) : null}
        {visibleContextSummary.map((summary, index) => (
          <span
            className={`${pillClass} ${
              index > 0 ? "hidden sm:inline-flex" : ""
            } gap-1 border-primary/40 bg-primary/10 text-primary`}
            key={`context-summary-${index}-${summary}`}
          >
            {index === 0 ? (
              <Search className="h-3.5 w-3.5" aria-hidden="true" />
            ) : null}
            {summary}
          </span>
        ))}
        {hiddenContextSummaryLabel ? (
          <span
            className={`${pillClass} hidden border-primary/40 bg-primary/10 text-primary sm:inline-flex`}
          >
            {hiddenContextSummaryLabel}
          </span>
        ) : null}
        {hasCriticalSessionState ? (
          <>
            <span className={pillClass}>{sessionLabel}</span>
            {normalizedSessionTitle ? (
              <span className={pillClass}>{normalizedSessionTitle}</span>
            ) : null}
            {showSessionStatusLabel ? (
              <span className={pillClass}>{normalizedSessionStatusLabel}</span>
            ) : null}
            {sessionDetailLabel ? (
              <span
                className={`${pillClass} ${
                  normalizedSessionError
                    ? "border-danger/40 bg-danger/10 text-danger"
                    : ""
                }`}
              >
                {sessionDetailLabel}
              </span>
            ) : null}
          </>
        ) : null}
        {errorMessage ? (
          <span className={mobileAccessiblePillClass}>
            {errorMessage}
          </span>
        ) : (
          <>
            {serverBlockedReason ? (
              <span className={mobileAccessiblePillClass}>
                {serverBlockedReason}
              </span>
            ) : null}
            {missingModelReason ? (
              <span className={mobileAccessiblePillClass}>
                {missingModelReason}
              </span>
            ) : null}
            {modelUnavailableReason ? (
              <span className={mobileAccessiblePillClass}>
                {modelUnavailableReason}
              </span>
            ) : null}
            {contextLoadingReason ? (
              <span className={mobileAccessiblePillClass}>
                {contextLoadingReason}
              </span>
            ) : null}
            {webSearchReason ? (
              <span className={mobileAccessiblePillClass}>
                {webSearchReason}
              </span>
            ) : null}
            {!serverBlocked
              ? degradedChecks.map((check, index) => (
                  <span
                    className={mobileAccessiblePillClass}
                    key={`degraded-${index}-${check}`}
                  >
                    {check}
                  </span>
                ))
              : null}
            {degradedChatAvailableLabel ? (
              <span className={mobileAccessiblePillClass}>
                {degradedChatAvailableLabel}
              </span>
            ) : null}
          </>
        )}
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-1 sm:gap-2">
        <span className="hidden max-w-[18rem] truncate font-medium text-text sm:inline">
          {routeLabel}
        </span>
        <span>{messageLabel}</span>
        {streaming && onStopStreaming ? (
          <button
            type="button"
            className={actionClass}
            onClick={onStopStreaming}
            aria-label={t("cockpit.stopGeneration", "Stop generation")}
          >
            <Square className="h-3 w-3" aria-hidden="true" />
            {t("cockpit.stop", "Stop")}
          </button>
        ) : null}
        {hasContext && onOpenSearchContext ? (
          <button
            type="button"
            className={actionClass}
            onClick={onOpenSearchContext}
            aria-label={t("cockpit.openSearchContext", "Open Search & Context")}
          >
            <Search className="h-3 w-3" aria-hidden="true" />
            {t("cockpit.context", "Context")}
          </button>
        ) : null}
        {errorMessage && onOpenModelSettings ? (
          <button
            type="button"
            className={actionClass}
            onClick={onOpenModelSettings}
            aria-label={t(
              "cockpit.reviewModelSettings",
              "Review model settings",
            )}
          >
            <Settings2 className="h-3 w-3" aria-hidden="true" />
            {t("cockpit.reviewSettings", "Review settings")}
          </button>
        ) : (runtimeState === "missing-model" ||
            runtimeState === "provider-unconfigured" ||
            runtimeState === "model-unavailable") &&
          onOpenModelSettings ? (
          <button
            type="button"
            className={actionClass}
            onClick={onOpenModelSettings}
            aria-label={t("cockpit.openModelSettings", "Open model settings")}
          >
            <Settings2 className="h-3 w-3" aria-hidden="true" />
            {t("cockpit.model", "Model")}
          </button>
        ) : null}
      </div>
    </footer>
  );
};
