import React from "react";
import { useTranslation } from "react-i18next";
import {
  DEGRADED_STATE_LABEL,
  ERROR_STATE_LABEL,
  READY_STATE_LABEL,
} from "@/design-system";
import {
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Square,
  Wrench,
} from "lucide-react";
import type { ChatModelUsabilityStatus } from "@/utils/chat-model-availability";
import {
  formatChatModelLabel,
  formatChatProviderName,
  getChatModelLabelParts,
} from "@/utils/chat-model-label";
import {
  formatCockpitMessageCount,
  useCockpitMessageCount,
} from "./playground-cockpit-state";
import {
  cockpitRailDisabledActionClass,
  cockpitRailStyles,
  cockpitRailToneClass,
} from "./playground-cockpit-rail-styles";
import { PlaygroundRailSection } from "./PlaygroundRailSection";

export type RuntimeSettingSummary = {
  label: string;
  value: string;
  source?: "default" | "override";
};

/** Where a cockpit setting's value comes from: set for this chat or model ("override"), or the model default. */
export const runtimeSettingSource = (
  key: string,
  settings: {
    activeSettingsScope?: string;
    scopedSettingsByModelKey?: Record<string, object>;
    chatLevelKeys?: readonly string[];
    globalSettings?: object;
  },
): RuntimeSettingSummary["source"] => {
  const has = (record: object | undefined) =>
    Object.prototype.hasOwnProperty.call(record || {}, key);
  if (settings.chatLevelKeys?.includes(key))
    return has(settings.globalSettings) ? "override" : "default";
  if (!settings.activeSettingsScope) return undefined;
  return has(settings.scopedSettingsByModelKey?.[settings.activeSettingsScope])
    ? "override"
    : "default";
};

export type RuntimeToolStateCount = {
  label: string;
  value: number | string;
};

export type RuntimeToolSummary = {
  state: "available" | "unavailable" | "disabled" | "degraded";
  label: string;
  detail?: string | null;
  stateCounts?: RuntimeToolStateCount[];
  onOpen?: () => void;
};

export type RuntimeToolChoice = "auto" | "required" | "none";

export type PlaygroundRuntimeInspectorProps = {
  streaming: boolean;
  selectedProvider?: string | null | undefined;
  selectedModel: string | null | undefined;
  providerRouteLabel?: string | null;
  modelUsabilityStatus?: ChatModelUsabilityStatus | null;
  modelUsabilityCanSend?: boolean | null;
  modelUsabilityDetail?: string | null;
  runtimeStatus?: "ready" | "streaming" | "loading" | "error" | "degraded";
  runtimeStatusDetail?: string | null;
  messageCount: number;
  threadSearchOpen: boolean;
  onOpenModelSettings: () => void;
  toolChoice?: RuntimeToolChoice;
  onToolChoiceChange?: (choice: RuntimeToolChoice) => void;
  onOpenMcpSettings?: () => void;
  canStopStreaming?: boolean;
  onStopStreaming?: () => void;
  canRegenerate?: boolean;
  onRegenerate?: () => void;
  regenerateUnavailableReason?: string | null;
  emptyAssistantResponse?: boolean;
  emptyAssistantResponseRouteLabel?: string | null;
  settingSummaries?: RuntimeSettingSummary[];
  toolSummary?: RuntimeToolSummary | null;
  setupRecoveryMode?: boolean;
};

const toolStateClass = (state: RuntimeToolSummary["state"]) => {
  if (state === "available") return cockpitRailToneClass("success");
  if (state === "degraded") return cockpitRailToneClass("warning");
  return cockpitRailToneClass("muted");
};

export const PlaygroundRuntimeInspector = ({
  streaming,
  selectedProvider,
  selectedModel,
  providerRouteLabel,
  modelUsabilityStatus = null,
  modelUsabilityCanSend = null,
  modelUsabilityDetail = null,
  runtimeStatus,
  runtimeStatusDetail,
  messageCount,
  threadSearchOpen,
  onOpenModelSettings,
  toolChoice,
  onToolChoiceChange,
  onOpenMcpSettings,
  canStopStreaming = false,
  onStopStreaming,
  canRegenerate = false,
  onRegenerate,
  regenerateUnavailableReason = null,
  emptyAssistantResponse = false,
  emptyAssistantResponseRouteLabel = null,
  settingSummaries = [],
  toolSummary = null,
  setupRecoveryMode = false,
}: PlaygroundRuntimeInspectorProps) => {
  const { t } = useTranslation("playground");
  const runControlsId = React.useId();
  const effectiveMessageCount = useCockpitMessageCount(messageCount);
  const selectedModelHasProvider = Boolean(selectedModel?.includes(":"));
  const selectedModelSeparator = selectedModel?.indexOf(":") ?? -1;
  let displayProvider = selectedProvider || null;
  let displayModel = selectedModel || null;

  if (!selectedProvider && selectedModelSeparator > 0) {
    displayProvider = selectedModel?.slice(0, selectedModelSeparator) || null;
    displayModel = selectedModel?.slice(selectedModelSeparator + 1) || null;
  } else if (
    selectedProvider &&
    selectedModel?.startsWith(`${selectedProvider}:`)
  ) {
    displayModel = selectedModel.slice(selectedProvider.length + 1);
  }

  const routeLabel =
    providerRouteLabel ||
    (selectedModelHasProvider
      ? selectedModel
      : displayProvider && displayModel
        ? `${displayProvider}:${displayModel}`
        : selectedModel || null);
  // Plain names (CC-06): "OpenAI" and "gpt-4.1-mini", never "openai" or
  // "tldw:gpt-4.1-mini". The raw provider:model route stays in the Model
  // settings button's title.
  const providerName = displayProvider
    ? formatChatProviderName(displayProvider)
    : "";
  const modelName = displayModel
    ? getChatModelLabelParts({ modelId: displayModel }).modelName
    : "";
  const modelSummary = [modelName, providerName].filter(Boolean).join(" · ");
  const emptyAssistantRouteLabel =
    typeof emptyAssistantResponseRouteLabel === "string"
      ? emptyAssistantResponseRouteLabel.trim()
        ? formatChatModelLabel({
            modelId: emptyAssistantResponseRouteLabel.trim(),
          })
        : null
      : null;
  const emptyAssistantResponseSummary = emptyAssistantRouteLabel
    ? t("cockpit.emptyAssistantResponseSummaryWithRoute", {
        defaultValue: "{{route}} returned no response text.",
        route: emptyAssistantRouteLabel,
      })
    : t("cockpit.emptyAssistantResponseSummary", "No response text returned.");
  const emptyAssistantResponseDetail = t(
    "cockpit.emptyAssistantResponseDetail",
    "Regenerate this turn, or choose a different model if this provider keeps returning empty output.",
  );
  const modelUsabilityBlocks =
    Boolean(modelUsabilityStatus) &&
    modelUsabilityStatus !== "ready" &&
    !(modelUsabilityStatus === "degraded" && modelUsabilityCanSend !== false);
  const status =
    runtimeStatus ||
    (streaming
      ? "streaming"
      : modelUsabilityStatus === "loading"
        ? "loading"
        : modelUsabilityBlocks
          ? "error"
          : "ready");
  const statusLabel =
    status === "streaming"
      ? t("cockpit.streaming", "Streaming")
      : status === "loading"
        ? t("cockpit.modelChecking", "Checking model")
        : status === "degraded"
          ? t("cockpit.degraded", DEGRADED_STATE_LABEL)
          : status === "error"
            ? t("cockpit.error", ERROR_STATE_LABEL)
            : t("cockpit.ready", READY_STATE_LABEL);
  const messageLabel = formatCockpitMessageCount(
    t("cockpit.messageCount", {
      count: effectiveMessageCount,
      defaultValue: "{{count}} messages",
      defaultValue_one: "{{count}} message",
    }),
    effectiveMessageCount,
  );
  const toolChoices: Array<{ value: RuntimeToolChoice; label: string }> = [
    { value: "auto", label: t("cockpit.toolChoiceAuto", "Auto") },
    { value: "required", label: t("cockpit.toolChoiceRequired", "Required") },
    { value: "none", label: t("cockpit.toolChoiceNone", "None") },
  ];
  const mcpToolsLabel = t("cockpit.mcpTools", "Model tools");
  const toolCardLabel =
    toolSummary?.label === mcpToolsLabel
      ? t("cockpit.chatToolAccess", "Chat tool access")
      : toolSummary?.label;
  const canChooseMcpTools = toolSummary?.state === "available";
  const stopControlEnabled =
    streaming && canStopStreaming && Boolean(onStopStreaming);
  const regenerateControlEnabled =
    !streaming && canRegenerate && Boolean(onRegenerate);
  const stopDisabledReason = stopControlEnabled
    ? null
    : t("cockpit.stopUnavailableIdle", "No turn is running.");
  const regenerateDisabledReason = regenerateControlEnabled
    ? null
    : streaming
      ? t(
          "cockpit.regenerateUnavailableStreaming",
          "Wait for the current turn to finish before regenerating.",
        )
      : regenerateUnavailableReason
        ? regenerateUnavailableReason
        : t(
            "cockpit.regenerateUnavailableNoAssistant",
            "Regenerate becomes available after an assistant response.",
          );
  const stopReasonId = `${runControlsId}-stop-disabled-reason`;
  const regenerateReasonId = `${runControlsId}-regenerate-disabled-reason`;
  const recoveryModeKey = setupRecoveryMode ? "setup" : "standard";

  const overrides = settingSummaries.filter(
    (setting) => setting.source === "override",
  );
  const defaults = settingSummaries.filter(
    (setting) => setting.source !== "override",
  );

  const statusColorClass =
    status === "error"
      ? "text-danger"
      : status === "degraded"
        ? "text-warn"
        : status === "streaming" || status === "loading"
          ? "text-primary"
          : "text-text";
  const showVisibleRegenerateReason = Boolean(
    !regenerateControlEnabled && !streaming && regenerateUnavailableReason,
  );
  const hasSelectedModel = Boolean(modelName || selectedModel);

  return (
    <div
      data-testid="playground-runtime-inspector"
      data-message-count={effectiveMessageCount}
      className={cockpitRailStyles.stack}
    >
      <PlaygroundRailSection
        label={t("cockpit.runControls", "Run controls")}
        title={t("cockpit.currentRun", "Current run")}
      >
        <p className={`text-sm font-semibold ${statusColorClass}`}>
          {statusLabel}
        </p>
        {runtimeStatusDetail && (
          <p className={cockpitRailStyles.muted}>{runtimeStatusDetail}</p>
        )}
        {emptyAssistantResponse && !streaming ? (
          <div
            role="status"
            aria-live="polite"
            aria-label={t(
              "cockpit.emptyAssistantResponse",
              "Empty assistant response",
            )}
            className="mt-2 rounded-md border border-warn/30 bg-warn/10 px-2.5 py-2 text-xs text-text"
          >
            <p className="font-medium">{emptyAssistantResponseSummary}</p>
            <p className="mt-1 opacity-90">{emptyAssistantResponseDetail}</p>
          </div>
        ) : null}

        <div className="mt-3 grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={!stopControlEnabled}
            onClick={stopControlEnabled ? onStopStreaming : undefined}
            className={`${cockpitRailDisabledActionClass} justify-center gap-1.5`}
            title={stopDisabledReason || undefined}
            aria-label={t("cockpit.stopGeneration", "Stop generation")}
            aria-describedby={!stopControlEnabled ? stopReasonId : undefined}
          >
            <Square className="h-3.5 w-3.5" aria-hidden="true" />
            {t("cockpit.stopShort", "Stop")}
          </button>
          <button
            type="button"
            disabled={!regenerateControlEnabled}
            onClick={regenerateControlEnabled ? onRegenerate : undefined}
            className={`${cockpitRailDisabledActionClass} justify-center gap-1.5`}
            title={regenerateDisabledReason || undefined}
            aria-label={t(
              "cockpit.regenerateLastResponse",
              "Regenerate last response",
            )}
            aria-describedby={
              !regenerateControlEnabled ? regenerateReasonId : undefined
            }
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            {t("cockpit.regenerateShort", "Regenerate")}
          </button>
        </div>
        {stopDisabledReason && (
          <p id={stopReasonId} className="sr-only">
            {stopDisabledReason}
          </p>
        )}
        {regenerateDisabledReason && (
          <p
            id={regenerateReasonId}
            className={
              showVisibleRegenerateReason ? cockpitRailStyles.muted : "sr-only"
            }
          >
            {regenerateDisabledReason}
          </p>
        )}
        {(effectiveMessageCount > 0 || threadSearchOpen) && (
          <p className="mt-3 text-xs text-text-muted">
            {messageLabel}
            {threadSearchOpen && (
              <> · {t("cockpit.searchOpen", "Search open")}</>
            )}
          </p>
        )}
      </PlaygroundRailSection>

      <PlaygroundRailSection
        label={t("cockpit.modelRoute", "Model selection")}
        title={t("cockpit.modelAndSettings", "Model & settings")}
      >
        <dl className="mt-1 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-2 text-xs text-text-muted">
          <dt>{t("cockpit.provider", "Provider")}</dt>
          <dd className="break-words text-text">
            {providerName ||
              t("cockpit.noProviderSelected", "No provider selected")}
          </dd>
          <dt>{t("cockpit.model", "Model")}</dt>
          <dd className="break-words font-medium text-text">
            {modelName || t("cockpit.noModelSelected", "No model selected")}
          </dd>
        </dl>
        {modelSummary && (
          <p className="sr-only">
            {t("cockpit.route", `Using ${modelSummary}`, { route: modelSummary })}
          </p>
        )}
        {modelUsabilityDetail &&
          modelUsabilityDetail !== runtimeStatusDetail && (
            <p className={cockpitRailStyles.muted}>{modelUsabilityDetail}</p>
          )}
        <button
          type="button"
          onClick={onOpenModelSettings}
          data-cockpit-model-settings-trigger
          title={routeLabel || undefined}
          className={`${cockpitRailStyles.action} mt-2 gap-1.5`}
          aria-label={t("cockpit.openModelSettings", "Open model settings")}
        >
          <Settings2 className="h-3.5 w-3.5" aria-hidden="true" />
          {t("cockpit.modelSettings", "Model settings")}
        </button>
        {overrides.length > 0 && (
          <dl className="mt-3 grid grid-cols-[minmax(0,1fr)_auto] gap-x-2 gap-y-2 text-xs">
            {overrides.map((setting) => (
              <React.Fragment key={setting.label}>
                <dt className="text-text-muted">{setting.label}</dt>
                <dd className="flex items-center gap-2 font-medium text-text">
                  <span>{setting.value}</span>
                  <span className="text-caption text-text-muted">
                    {t("cockpit.settingOverride", "Override")}
                  </span>
                </dd>
              </React.Fragment>
            ))}
          </dl>
        )}
        {defaults.length > 0 ? (
          <details className="mt-3 text-xs text-text-muted">
            <summary className="cursor-pointer rounded-lg py-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus">
              {t("cockpit.defaultSettings", "Default settings")}
            </summary>
            <dl className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-x-2 gap-y-2">
              {defaults.map((setting) => (
                <React.Fragment key={setting.label}>
                  <dt>{setting.label}</dt>
                  <dd className="font-medium text-text">{setting.value}</dd>
                </React.Fragment>
              ))}
            </dl>
          </details>
        ) : (
          !overrides.length && (
            <p className={cockpitRailStyles.muted}>
              {hasSelectedModel
                ? t(
                    "cockpit.settingsDefault",
                    "Default settings for this provider:model.",
                  )
                : t(
                    "cockpit.settingsSelectModelFirst",
                    "Select a model to view or customize generation settings.",
                  )}
            </p>
          )
        )}
      </PlaygroundRailSection>
      <PlaygroundRailSection
        key={`tools-${recoveryModeKey}`}
        label={mcpToolsLabel}
        title={mcpToolsLabel}
        defaultOpen={!setupRecoveryMode}
      >
        {toolSummary ? (
          <div className="mt-2">
            <div className="flex items-start gap-2">
              <span
                className={`rounded border p-1 ${toolStateClass(
                  toolSummary.state,
                )}`}
              >
                <Wrench className="h-3.5 w-3.5" aria-hidden="true" />
              </span>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium text-text">{toolCardLabel}</p>
                {toolSummary.detail ? (
                  <p className="mt-0.5 text-xs text-text-muted">
                    {toolSummary.detail}
                  </p>
                ) : null}
              </div>
            </div>
            {toolSummary.stateCounts?.length ? (
              <dl
                aria-label={t(
                  "cockpit.mcpToolStateCounts",
                  "Model tool state counts",
                )}
                className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-x-2 gap-y-1 text-caption text-text-muted"
              >
                {toolSummary.stateCounts.map((count) => (
                  <React.Fragment key={count.label}>
                    <dt className="truncate">{count.label}</dt>
                    <dd className="font-medium text-text">{count.value}</dd>
                  </React.Fragment>
                ))}
              </dl>
            ) : null}
            {toolSummary.onOpen ? (
              <button
                type="button"
                className={`${cockpitRailStyles.action} mt-2 gap-1.5`}
                onClick={toolSummary.onOpen}
                aria-label={t("cockpit.openMcpTools", "Open model tools")}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                {t("cockpit.openMcpTools", "Open model tools")}
              </button>
            ) : null}
            {canChooseMcpTools && toolChoice && onToolChoiceChange ? (
              <div
                className="mt-3 grid grid-cols-3 gap-1"
                aria-label={t("cockpit.mcpToolChoice", "Model tool choice")}
              >
                {toolChoices.map((choice) => {
                  const selected = toolChoice === choice.value;
                  return (
                    <button
                      key={choice.value}
                      type="button"
                      className={`${cockpitRailStyles.action} justify-center ${
                        selected
                          ? "border-primary bg-primary/15 text-primaryStrong font-semibold"
                          : ""
                      }`}
                      aria-label={t(
                        `cockpit.mcpToolChoice.${choice.value}`,
                        `Model tool choice ${choice.label}`,
                      )}
                      aria-pressed={selected}
                      onClick={() => onToolChoiceChange(choice.value)}
                    >
                      {choice.label}
                    </button>
                  );
                })}
              </div>
            ) : null}
            {onOpenMcpSettings ? (
              <button
                type="button"
                className={`${cockpitRailStyles.action} mt-2 gap-1.5`}
                onClick={onOpenMcpSettings}
                data-cockpit-mcp-settings-trigger
                aria-label={t(
                  "cockpit.configureMcpTools",
                  "Configure model tools",
                )}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                {t("cockpit.configureMcpTools", "Configure model tools")}
              </button>
            ) : null}
          </div>
        ) : (
          <p className={cockpitRailStyles.muted}>
            {t(
              "cockpit.toolsComposerManaged",
              "Check which tools are available under Tools in the message box.",
            )}
          </p>
        )}
      </PlaygroundRailSection>
    </div>
  );
};
