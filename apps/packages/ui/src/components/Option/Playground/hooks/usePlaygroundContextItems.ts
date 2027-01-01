import React from "react";
import type { TFunction } from "i18next";
import type { ComposerContextItem } from "../ComposerToolbar";
import type { KnowledgeTab } from "@/components/Knowledge";
import type { ChatStyle } from "@/hooks/playground/useChatStyle";
import type { ToolChoice } from "@/store/option/types";
import { toText } from "./utils";
import type { RolePlayState } from "../role-play-state";
import type { RolePlayCompatibility } from "../role-play-compatibility";
import { instructionsSourceLabel, type InstructionsCharacter } from "../InstructionsSheet";
import type { InstructionsSummary } from "../instructions-state";
import { sourcesValueLine, type ToolsRowId } from "../tools-rows";

export type UsePlaygroundContextItemsDeps = {
  selectedModel: string | null | undefined;
  modelSummaryLabel: string;
  isConnectionReady: boolean;
  isSessionDegraded: boolean;
  connectionStatusLabel: string;
  compareModeActive: boolean;
  compareSelectedModels: string[];
  selectedCharacterName: string | null;
  characterPendingApply: boolean;
  /** What the Sources row counts; anything attached, or the sources-only answer mode, shows its chip. */
  sources: { pinned: number; tabs: number; files: number; sourcesOnly: boolean };
  webSearch: boolean;
  instructions: { summary: InstructionsSummary | null; character: InstructionsCharacter | null };
  style: Pick<ChatStyle, "isSet" | "valueLine" | "reset">;
  toolChoice: ToolChoice;
  onToolChoiceChange: (choice: ToolChoice) => void;
  interactive: { on: boolean; onToggle: () => void };
  jsonMode: boolean;
  showTokenBudgetWarning: boolean;
  tokenBudgetRiskLevel: string;
  tokenBudgetRiskLabel: string;
  projectedBudgetUtilizationPercent: number | null | undefined;
  nonMessageContextPercent: number | null | undefined;
  showNonMessageContextWarning: boolean;
  temporaryChat: boolean;
  openModelApiSelector: () => void;
  focusConnectionCard: () => void;
  setOpenModelSettings: (open: boolean) => void;
  handleToggleWebSearch: () => void;
  openKnowledgePanel: (tab: KnowledgeTab) => void;
  openContextWindowModal: () => void;
  updateChatModelSetting: (key: string, value: any) => void;
  /** Opens Tools with this row focused: every option and content chip's body. */
  onFocusToolsRow: (id: ToolsRowId) => void;
  rolePlayState?: RolePlayState | null;
  rolePlayCompatibility?: RolePlayCompatibility | null;
  onClearRolePlayIdentity?: () => void;
  onDisableCompareMode?: () => void;
  onOpenRolePlaySetup?: () => void;
  t: (key: string, defaultValueOrOptions?: any, options?: any) => string;
};

const SHOWN_INSTRUCTIONS: ReadonlyArray<InstructionsSummary["kind"]> = ["template", "library", "typed"];

/** The composer's status chips: option chips turn their option off from ×, content chips only open their row. */
export function usePlaygroundContextItems(
  deps: UsePlaygroundContextItemsDeps,
): ComposerContextItem[] {
  const {
    selectedModel,
    modelSummaryLabel,
    isConnectionReady,
    isSessionDegraded,
    connectionStatusLabel,
    compareModeActive,
    compareSelectedModels,
    selectedCharacterName,
    characterPendingApply,
    sources,
    webSearch,
    instructions,
    style,
    toolChoice,
    onToolChoiceChange,
    interactive,
    jsonMode,
    showTokenBudgetWarning,
    tokenBudgetRiskLevel,
    tokenBudgetRiskLabel,
    projectedBudgetUtilizationPercent,
    nonMessageContextPercent,
    showNonMessageContextWarning,
    temporaryChat,
    openModelApiSelector,
    focusConnectionCard,
    setOpenModelSettings,
    handleToggleWebSearch,
    openKnowledgePanel,
    openContextWindowModal,
    updateChatModelSetting,
    onFocusToolsRow,
    rolePlayState,
    rolePlayCompatibility,
    onClearRolePlayIdentity,
    onDisableCompareMode,
    onOpenRolePlaySetup,
    t,
  } = deps;

  return React.useMemo<ComposerContextItem[]>(() => {
    // The row helpers take i18next's TFunction; this hook's t is the same function, typed loosely.
    const rowT = t as unknown as TFunction<["playground"]>;
    const items: ComposerContextItem[] = [];
    const roleIdentity = rolePlayState?.active ? rolePlayState.identity : null;
    items.push({
      id: "model",
      label: t("playground:composer.context.model", "Model"),
      value: selectedModel ? modelSummaryLabel : t("common:none", "None"),
      tone: selectedModel ? "active" : "warning",
      onClick: openModelApiSelector,
    });
    if (isConnectionReady && isSessionDegraded) {
      items.push({
        id: "sessionStatus",
        label: t("playground:composer.context.sessionStatus", "Session status"),
        value: connectionStatusLabel,
        tone: "warning",
        onClick: focusConnectionCard,
      });
    }

    if (compareModeActive) {
      items.push({
        id: "compare",
        label: t("playground:composer.context.compare", "Compare"),
        value:
          compareSelectedModels.length > 0
            ? String(
                t("playground:composer.context.compareCount", {
                  defaultValue: "{{count}} models",
                  count: compareSelectedModels.length,
                } as any),
              )
            : String(t("playground:composer.context.compareOn", "On")),
        tone: "active",
        onClick: openModelApiSelector,
        ...(onDisableCompareMode
          ? {
              onDismiss: onDisableCompareMode,
              dismissLabel: toText(t("playground:composer.context.compareOff", "Turn compare off")),
            }
          : {}),
      });
    }

    const characterName = roleIdentity
      ? roleIdentity.name || roleIdentity.id || null
      : selectedCharacterName;
    if (characterName) {
      const characterLabel = toText(t("playground:composer.context.character", "Character"));
      items.push({
        id: "character",
        label: characterLabel,
        value: characterPendingApply
          ? toText(
              t(
                "playground:composer.context.characterPendingSelection",
                "{{name}} (pending selection)",
                { name: characterName } as any,
              ),
            )
          : characterName,
        tone: characterPendingApply ? "warning" : "active",
        onClick: () => onFocusToolsRow("character"),
        ...(onClearRolePlayIdentity
          ? {
              onDismiss: onClearRolePlayIdentity,
              dismissLabel: toText(
                t("playground:composer.clearIdentity", "Clear {{label}}", { label: characterLabel } as any),
              ),
            }
          : {}),
      });
    }

    if (
      roleIdentity &&
      rolePlayCompatibility &&
      rolePlayCompatibility.status !== "none"
    ) {
      const isPersona = roleIdentity.kind === "persona";
      const label = isPersona
        ? toText(
            t("playground:composer.context.personaSetup", "Persona setup"),
          )
        : toText(
            t(
              "playground:composer.context.characterSetup",
              "Character setup",
            ),
          );
      const valueByStatus: Record<
        Exclude<RolePlayCompatibility["status"], "none">,
        string
      > = {
        included: toText(
          t(
            "playground:composer.rolePlayCompatibility.selected",
            "Selected",
          ),
        ),
        blended: toText(
          t(
            "playground:composer.rolePlayCompatibility.selectedWithSources",
            "Selected with sources",
          ),
        ),
        excluded: toText(
          t(
            "playground:composer.rolePlayCompatibility.excluded",
            "Excluded in this mode",
          ),
        ),
        "override-risk": toText(
          t(
            "playground:composer.rolePlayCompatibility.overrideRisk",
            "Prompt override risk",
          ),
        ),
      };
      const actionByReason: Partial<
        Record<RolePlayCompatibility["reasonCode"], () => void>
      > = {
        // Opens the row like every chip body; editing happens there (no one-click loss of instructions).
        custom_prompt: () => onFocusToolsRow("instructions"),
        rag_sources: () => openKnowledgePanel("search"),
        compare_mode:
          onDisableCompareMode ?? (() => setOpenModelSettings(true)),
        context_files: openContextWindowModal,
        documents: openContextWindowModal,
        image_command: onOpenRolePlaySetup,
      };
      items.push({
        id: "rolePlayCompatibility",
        label,
        value: valueByStatus[rolePlayCompatibility.status],
        tone:
          rolePlayCompatibility.status === "included" ? "neutral" : "warning",
        ...(actionByReason[rolePlayCompatibility.reasonCode]
          ? { onClick: actionByReason[rolePlayCompatibility.reasonCode] }
          : {}),
      });
    }

    if (sources.pinned + sources.tabs + sources.files > 0 || sources.sourcesOnly) {
      items.push({
        id: "sources",
        label: toText(t("playground:composer.context.sources", "Sources")),
        value: sourcesValueLine({ ...sources, savedRoleplay: false }, rowT).value,
        tone: "active",
        onClick: () => onFocusToolsRow("sources"),
      });
    }

    if (webSearch && !sources.sourcesOnly) {
      items.push({
        id: "webSearch",
        label: toText(t("playground:composer.context.webSearch", "Web search")),
        value: toText(t("common:on", "On")),
        tone: "active",
        onClick: () => onFocusToolsRow("webSearch"),
        onDismiss: handleToggleWebSearch,
        dismissLabel: toText(
          t("playground:cockpit.disableWebSearch", "Disable web search"),
        ),
      });
    }

    if (instructions.summary && SHOWN_INSTRUCTIONS.includes(instructions.summary.kind)) {
      items.push({
        id: "instructions",
        label: toText(t("playground:composer.context.instructions", "Instructions")),
        value: instructionsSourceLabel(instructions.summary, rowT, instructions.character),
        tone: "active",
        onClick: () => onFocusToolsRow("instructions"),
      });
    }

    if (style.isSet) {
      items.push({
        id: "style",
        label: toText(t("playground:composer.context.style", "Style")),
        value: style.valueLine,
        tone: "active",
        onClick: () => onFocusToolsRow("style"),
        onDismiss: style.reset,
        dismissLabel: toText(t("playground:composer.context.styleReset", "Use the model default")),
      });
    }

    if (toolChoice !== "none") {
      items.push({
        id: "modelTools",
        label: toText(t("playground:composer.context.modelTools", "Model tools")),
        value:
          toolChoice === "required"
            ? toText(t("playground:composer.toolChoiceRequired", "Always"))
            : toText(t("playground:composer.toolChoiceAuto", "Auto")),
        tone: "active",
        onClick: () => onFocusToolsRow("modelTools"),
        onDismiss: () => onToolChoiceChange("none"),
        dismissLabel: toText(t("playground:composer.context.modelToolsOff", "Turn model tools off")),
      });
    }

    if (interactive.on) {
      items.push({
        id: "interactive",
        label: toText(t("playground:composer.context.interactive", "Interactive answer")),
        value: toText(t("playground:composer.context.nextMessage", "Next message")),
        tone: "active",
        onClick: () => onFocusToolsRow("interactive"),
        onDismiss: interactive.onToggle,
        dismissLabel: toText(t("playground:composer.context.interactiveOff", "Turn interactive answer off")),
      });
    }

    if (jsonMode) {
      items.push({
        id: "json",
        label: toText(t("playground:composer.context.json", "JSON mode")),
        value: toText(
          t("playground:composer.context.jsonShort", "Object responses"),
        ),
        tone: "active",
        onClick: () => setOpenModelSettings(true),
        onDismiss: () => updateChatModelSetting("jsonMode", undefined),
        dismissLabel: toText(
          t("playground:composer.disableJsonMode", "Disable JSON mode"),
        ),
      });
    }

    if (showTokenBudgetWarning) {
      items.push({
        id: "budget",
        label: toText(t("playground:composer.context.budget", "Budget")),
        value: `${tokenBudgetRiskLabel}${
          projectedBudgetUtilizationPercent != null
            ? ` • ${Math.round(projectedBudgetUtilizationPercent)}%`
            : ""
        }`,
        tone: "warning",
        onClick: openContextWindowModal,
      });
    }
    if (tokenBudgetRiskLevel !== "unknown" && !showTokenBudgetWarning) {
      items.push({
        id: "truncationRisk",
        label: toText(
          t("playground:composer.context.truncationRisk", "Truncation"),
        ),
        value: tokenBudgetRiskLabel,
        tone:
          tokenBudgetRiskLevel === "high" || tokenBudgetRiskLevel === "critical"
            ? "warning"
            : "neutral",
        onClick: openContextWindowModal,
      });
    }
    if (nonMessageContextPercent != null) {
      items.push({
        id: "contextMix",
        label: toText(
          t("playground:composer.context.contextMix", "Context mix"),
        ),
        value: toText(
          t(
            "playground:composer.context.nonMessageShare",
            "{{percent}}% non-message",
            {
              percent: Math.max(0, Math.round(nonMessageContextPercent)),
            } as any,
          ),
        ),
        tone: showNonMessageContextWarning ? "warning" : "neutral",
        onClick: openContextWindowModal,
      });
    }

    if (temporaryChat) {
      items.push({
        id: "temporary",
        label: toText(t("playground:composer.context.temporary", "Temporary")),
        value: toText(t("playground:composer.context.notSaved", "Not saved")),
        tone: "warning",
      });
    }

    return items;
  }, [
    characterPendingApply,
    compareModeActive,
    compareSelectedModels.length,
    connectionStatusLabel,
    focusConnectionCard,
    handleToggleWebSearch,
    instructions,
    interactive,
    isConnectionReady,
    isSessionDegraded,
    jsonMode,
    modelSummaryLabel,
    nonMessageContextPercent,
    onClearRolePlayIdentity,
    onDisableCompareMode,
    onFocusToolsRow,
    onOpenRolePlaySetup,
    onToolChoiceChange,
    openContextWindowModal,
    openKnowledgePanel,
    openModelApiSelector,
    projectedBudgetUtilizationPercent,
    rolePlayCompatibility,
    rolePlayState,
    selectedCharacterName,
    selectedModel,
    setOpenModelSettings,
    showNonMessageContextWarning,
    showTokenBudgetWarning,
    sources,
    style,
    t,
    temporaryChat,
    tokenBudgetRiskLabel,
    tokenBudgetRiskLevel,
    toolChoice,
    updateChatModelSetting,
    webSearch,
  ]);
}
