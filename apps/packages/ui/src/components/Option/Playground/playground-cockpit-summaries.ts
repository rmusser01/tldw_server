import type { PlaygroundAssistantSummary } from "./PlaygroundAssistantContext";
import type { AssistantSelection } from "@/types/assistant-selection";
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider";
import type { PlaygroundPromptSummary } from "./PlaygroundContextRail";
import type {
  RuntimeToolStateCount,
  RuntimeToolSummary,
} from "./PlaygroundRuntimeInspector";
import type { McpHealthState } from "@/store/mcp-tools";
import { getDesignSystemState, READY_STATE_LABEL } from "@/design-system";
import type { ChatToolFilterCounts } from "@/utils/chat-tools";
import type { ChatPersistenceKind } from "@/utils/chat-persistence-status";

type LegacyCharacterSelection = {
  id?: string | number;
  name?: string | null;
};

type PersonaMemoryMode = "read_only" | "read_write";
type CockpitMcpHealthState = McpHealthState | "degraded";
type CockpitSessionLoadState = "idle" | "loading" | "loaded" | "failed";

type AssistantSummaryCopy = Partial<{
  assistantFallbackName: string;
  characterSelected: string;
  legacyCharacterFallbackName: (id: string | number) => string;
  memoryReadOnly: string;
  memoryReadWrite: string;
  noAssistantAttachedToNextMessage: string;
  noAssistantSelected: string;
  personaFallbackName: string;
  personaSelected: string;
  personaSelectedWithMemoryMode: (memoryMode: string) => string;
}>;

type PromptSummaryCopy = Partial<{
  customPromptLabel: string;
  inlineSystemPromptSelectedDetail: string;
  loadingPromptDetail: string;
  noPromptContextDetail: string;
  noPromptSelectedLabel: string;
  selectedPromptUnavailableDetail: string;
  selectedPromptDetail: string;
  systemPromptLabel: string;
}>;

type McpSummaryCopy = Partial<{
  availableDetail: (chatToolCount: number, discoveredCount: number) => string;
  chatEnabledLabel: string;
  discoveredLabel: string;
  emptyDetail: string;
  executableLabel: string;
  loadingDetail: string;
  nameConflictsLabel: string;
  offlineDetail: string;
  toolsLabel: string;
  unavailableDetail: string;
  unavailableLabel: string;
  unavailableToolsLabel: string;
  userDisabledLabel: string;
}>;

type SessionSummaryCopy = Partial<{
  failedDetail: string;
  failedStatusLabel: string;
  historyLinkedDetail: string;
  idleStatusLabel: string;
  loadingDetail: string;
  loadingStatusLabel: string;
  localChatLabel: string;
  localHistoryStatusLabel: string;
  noSavedHistoryDetail: string;
  readyDetail: string;
  readyStatusLabel: string;
  savingDetail: string;
  savingStatusLabel: string;
  saveFailedDetail: string;
  saveFailedStatusLabel: string;
  saveUnconfirmedDetail: string;
  saveUnconfirmedStatusLabel: string;
  serverChatLabel: string;
  temporaryChatLabel: string;
  temporaryDetail: string;
  temporaryStatusLabel: string;
}>;

const defaultAssistantCopy = {
  assistantFallbackName: "Assistant",
  characterSelected: "Character selected",
  legacyCharacterFallbackName: (id: string | number) => `Character ${id}`,
  memoryReadOnly: "memory read-only",
  memoryReadWrite: "memory read/write",
  noAssistantAttachedToNextMessage: "No assistant attached to next message",
  noAssistantSelected: "No assistant selected",
  personaFallbackName: "Persona",
  personaSelected: "Persona selected",
  personaSelectedWithMemoryMode: (memoryMode: string) =>
    `Persona selected - ${memoryMode}`,
} satisfies Required<AssistantSummaryCopy>;

const defaultPromptCopy = {
  customPromptLabel: "Custom prompt",
  inlineSystemPromptSelectedDetail: "Inline system prompt selected",
  loadingPromptDetail: "Loading prompt details...",
  noPromptContextDetail: "No additional system prompt selected.",
  noPromptSelectedLabel: "No prompt selected",
  selectedPromptUnavailableDetail: "Prompt details unavailable",
  selectedPromptDetail: "System prompt",
  systemPromptLabel: "System prompt",
} satisfies Required<PromptSummaryCopy>;

const defaultMcpCopy = {
  availableDetail: (chatToolCount: number, discoveredCount: number) => {
    const chatToolsLabel = formatCountLabel(
      chatToolCount,
      "chat tool",
      "chat tools",
    );
    const discoveredSuffix =
      discoveredCount > chatToolCount ? ` (${discoveredCount} discovered)` : "";
    return `${chatToolsLabel} available${discoveredSuffix}`;
  },
  chatEnabledLabel: "Chat-enabled",
  discoveredLabel: "Discovered",
  emptyDetail: "No model tools available",
  executableLabel: "Executable",
  loadingDetail: "Loading tools...",
  nameConflictsLabel: "Name conflicts",
  offlineDetail: "Model tools are offline",
  toolsLabel: "Model tools",
  unavailableDetail: "Model tools unavailable",
  unavailableLabel: "Tools unavailable",
  unavailableToolsLabel: getDesignSystemState("unavailable").label,
  userDisabledLabel: "User-disabled",
} satisfies Required<McpSummaryCopy>;

const defaultSessionCopy = {
  failedDetail: "Failed to load conversation",
  failedStatusLabel: "Load failed",
  historyLinkedDetail: "History linked",
  idleStatusLabel: "Idle",
  loadingDetail: "Loading conversation",
  loadingStatusLabel: "Loading conversation",
  localChatLabel: "Local chat",
  localHistoryStatusLabel: "Local history",
  noSavedHistoryDetail: "No saved history yet",
  readyDetail: "Conversation ready",
  readyStatusLabel: READY_STATE_LABEL,
  savingDetail: "Waiting for your tldw server to confirm the latest changes.",
  savingStatusLabel: "Saving…",
  saveFailedDetail: "Saved on this device. Your tldw server did not confirm the latest changes.",
  saveFailedStatusLabel: "Couldn't save",
  saveUnconfirmedDetail: "Linked to server history. Reload history to confirm the latest turn.",
  saveUnconfirmedStatusLabel: "Save unconfirmed",
  serverChatLabel: "Server chat",
  temporaryChatLabel: "Temporary chat",
  temporaryDetail: "Not saved",
  temporaryStatusLabel: "Local only",
} satisfies Required<SessionSummaryCopy>;

const normalizeText = (value: string | null | undefined): string | null => {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
};

const formatPersonaMemoryMode = (
  personaMemoryMode: PersonaMemoryMode | null | undefined,
  copy: Required<AssistantSummaryCopy>,
): string | null => {
  if (personaMemoryMode === "read_only") return copy.memoryReadOnly;
  if (personaMemoryMode === "read_write") return copy.memoryReadWrite;
  return null;
};

const formatCountLabel = (
  count: number,
  singular: string,
  plural: string,
): string => `${count} ${count === 1 ? singular : plural}`;

const buildMcpToolStateCounts = (
  counts: ChatToolFilterCounts | null | undefined,
  copy: Required<McpSummaryCopy>,
): RuntimeToolStateCount[] | undefined => {
  if (!counts || counts.discovered <= 0) return undefined;
  const unavailableCount = Math.max(0, counts.discovered - counts.executable);
  const stateCounts: RuntimeToolStateCount[] = [
    { label: copy.discoveredLabel, value: counts.discovered },
    { label: copy.executableLabel, value: counts.executable },
    { label: copy.chatEnabledLabel, value: counts.chatEnabled },
    { label: copy.userDisabledLabel, value: counts.disabled },
  ];

  if (unavailableCount > 0) {
    stateCounts.push({
      label: copy.unavailableToolsLabel,
      value: unavailableCount,
    });
  }

  if (counts.colliding > 0) {
    stateCounts.push({
      label: copy.nameConflictsLabel,
      value: counts.colliding,
    });
  }

  return stateCounts;
};

export function buildCockpitAssistantSummary(input: {
  selectedAssistant: AssistantSelection | null | undefined;
  selectedCharacter: LegacyCharacterSelection | null | undefined;
  personaMemoryMode?: PersonaMemoryMode | null;
  copy?: AssistantSummaryCopy;
}): PlaygroundAssistantSummary {
  const copy = { ...defaultAssistantCopy, ...input.copy };
  const selectedAssistant = input.selectedAssistant;
  if (selectedAssistant?.kind === "persona") {
    const memoryMode = formatPersonaMemoryMode(input.personaMemoryMode, copy);
    return {
      mode: "persona",
      name: normalizeText(selectedAssistant.name) || copy.personaFallbackName,
      detail: memoryMode
        ? copy.personaSelectedWithMemoryMode(memoryMode)
        : copy.personaSelected,
    };
  }

  if (selectedAssistant?.kind === "character") {
    return {
      mode: "character",
      name: normalizeText(selectedAssistant.name) || copy.assistantFallbackName,
      detail: copy.characterSelected,
    };
  }

  const legacyCharacter = input.selectedCharacter;
  if (legacyCharacter) {
    const legacyName =
      normalizeText(legacyCharacter.name) ||
      (legacyCharacter.id != null
        ? copy.legacyCharacterFallbackName(legacyCharacter.id)
        : null);
    if (legacyName) {
      return {
        mode: "character",
        name: legacyName,
        detail: copy.characterSelected,
      };
    }
  }

  return {
    mode: "none",
    name: null,
    detail: copy.noAssistantSelected,
    compositionTitle: copy.noAssistantAttachedToNextMessage,
    compositionDetail: null,
  };
}

export function buildCockpitPromptSummary(input: {
  selectedSystemPrompt: string | null | undefined;
  selectedSystemPromptRecord?: {
    id?: string;
    title?: string;
    name?: string;
  } | null;
  selectedSystemPromptStatus?: "idle" | "loading" | "loaded" | "unavailable";
  selectedQuickPrompt: string | null | undefined;
  systemPrompt: string | null | undefined;
  copy?: PromptSummaryCopy;
}): PlaygroundPromptSummary {
  const copy = { ...defaultPromptCopy, ...input.copy };
  const selectedSystemPrompt = normalizeText(input.selectedSystemPrompt);
  if (selectedSystemPrompt) {
    const selectedSystemPromptRecordId = normalizeText(
      input.selectedSystemPromptRecord?.id,
    );
    const recordMatchesSelection =
      selectedSystemPromptRecordId === selectedSystemPrompt;
    const selectedPromptLabel = recordMatchesSelection
      ? normalizeText(input.selectedSystemPromptRecord?.title) ||
        normalizeText(input.selectedSystemPromptRecord?.name)
      : null;
    const selectedPromptDetail =
      input.selectedSystemPromptStatus === "loading"
        ? copy.loadingPromptDetail
        : input.selectedSystemPromptStatus === "unavailable"
          ? copy.selectedPromptUnavailableDetail
          : selectedPromptLabel
            ? copy.selectedPromptDetail
            : selectedSystemPrompt;
    return {
      state: "system",
      label: selectedPromptLabel || copy.systemPromptLabel,
      detail: selectedPromptDetail,
    };
  }

  if (normalizeText(input.systemPrompt)) {
    return {
      state: "custom",
      label: copy.customPromptLabel,
      detail: copy.inlineSystemPromptSelectedDetail,
    };
  }

  return {
    state: "none",
    label: copy.noPromptSelectedLabel,
    detail: copy.noPromptContextDetail,
  };
}

export function buildCockpitMcpSummary(input: {
  hasMcp: boolean;
  healthState: CockpitMcpHealthState;
  toolsLoading: boolean;
  discoveredCount: number;
  chatToolCount: number;
  toolCounts?: ChatToolFilterCounts | null;
  disabledReason?: string;
  copy?: McpSummaryCopy;
}): RuntimeToolSummary {
  const copy = { ...defaultMcpCopy, ...input.copy };
  const resolvedToolCounts =
    input.toolCounts && input.toolCounts.discovered > 0
      ? input.toolCounts
      : null;
  const toolStateCounts = buildMcpToolStateCounts(resolvedToolCounts, copy);
  const discoveredCount =
    resolvedToolCounts?.discovered ?? input.discoveredCount;
  const chatToolCount = resolvedToolCounts?.chatEnabled ?? input.chatToolCount;
  if (!input.hasMcp || input.healthState === "unavailable") {
    return {
      state: "unavailable",
      label: copy.unavailableLabel,
      detail: input.disabledReason || copy.unavailableDetail,
    };
  }

  if (input.healthState === "unhealthy" || input.healthState === "degraded") {
    return {
      state: "degraded",
      label: copy.toolsLabel,
      detail: input.disabledReason || copy.offlineDetail,
      stateCounts: toolStateCounts,
    };
  }

  if (input.toolsLoading) {
    return {
      state: "disabled",
      label: copy.toolsLabel,
      detail: input.disabledReason || copy.loadingDetail,
      stateCounts: toolStateCounts,
    };
  }

  if (chatToolCount <= 0) {
    return {
      state: "disabled",
      label: copy.toolsLabel,
      detail: input.disabledReason || copy.emptyDetail,
      stateCounts: toolStateCounts,
    };
  }

  return {
    state: "available",
    label: copy.toolsLabel,
    detail: copy.availableDetail(chatToolCount, discoveredCount),
    stateCounts: toolStateCounts,
  };
}

export function buildCockpitProviderRouteSummary(input: {
  selectedProvider: string | null | undefined;
  selectedModel: string | null | undefined;
}): {
  selectedProvider: string | null;
  selectedModel: string | null;
  providerRouteLabel: string | null;
} {
  const rawProvider = normalizeText(input.selectedProvider);
  const rawModel = normalizeText(input.selectedModel);
  if (!rawModel) {
    return {
      selectedProvider: rawProvider,
      selectedModel: null,
      providerRouteLabel: null,
    };
  }

  const providerSelection = parseProviderQualifiedModelSelection(rawModel);
  const apiModelId = providerSelection.modelId;
  const selectedProvider = providerSelection.provider || rawProvider;
  const providerRouteLabel =
    providerSelection.isProviderQualified || !selectedProvider
      ? rawModel
      : `${selectedProvider}:${apiModelId}`;

  return {
    selectedProvider,
    selectedModel: apiModelId,
    providerRouteLabel,
  };
}

export function buildCockpitSessionSummary(input: {
  temporaryChat: boolean;
  serverChatId: string | null | undefined;
  historyId: string | null | undefined;
  serverChatTitle?: string | null;
  serverChatLoadState?: CockpitSessionLoadState | null;
  serverChatLoadRecovery?: string | null;
  serverChatState?: string | null;
  serverChatTopic?: string | null;
  serverChatSource?: string | null;
  persistenceKind?: ChatPersistenceKind | null;
  copy?: SessionSummaryCopy;
}): {
  label: string;
  title: string | null;
  detail: string;
  status: CockpitSessionLoadState;
  statusLabel: string;
  error: string | null;
} {
  const copy = { ...defaultSessionCopy, ...input.copy };
  const hasServerChat = Boolean(normalizeText(input.serverChatId));

  if (input.temporaryChat || input.persistenceKind === "temporary") {
    return {
      label: copy.temporaryChatLabel,
      title: null,
      detail: copy.temporaryDetail,
      status: "idle",
      statusLabel: copy.temporaryStatusLabel,
      error: null,
    };
  }

  if (!hasServerChat) {
    const hasHistory = Boolean(normalizeText(input.historyId));
    return {
      label: copy.localChatLabel,
      title: null,
      detail: hasHistory ? copy.historyLinkedDetail : copy.noSavedHistoryDetail,
      status: hasHistory ? "loaded" : "idle",
      statusLabel: hasHistory
        ? copy.localHistoryStatusLabel
        : copy.idleStatusLabel,
      error: null,
    };
  }

  const status = input.serverChatLoadState || "idle";
  const recovery = normalizeText(input.serverChatLoadRecovery);
  if (status === "loading") {
    return {
      label: copy.serverChatLabel,
      title: normalizeText(input.serverChatTitle),
      detail: copy.loadingDetail,
      status,
      statusLabel: copy.loadingStatusLabel,
      error: null,
    };
  }

  if (status === "failed" || input.persistenceKind === "serverNotLoaded") {
    return {
      label: copy.serverChatLabel,
      title: normalizeText(input.serverChatTitle),
      detail: recovery || copy.failedDetail,
      status: "failed",
      statusLabel: copy.failedStatusLabel,
      error: recovery,
    };
  }

  if (input.persistenceKind === "serverSaving") {
    return {
      label: copy.serverChatLabel,
      title: normalizeText(input.serverChatTitle),
      detail: copy.savingDetail,
      status: "loading",
      statusLabel: copy.savingStatusLabel,
      error: null,
    };
  }

  if (input.persistenceKind === "serverFailed") {
    return {
      label: copy.serverChatLabel,
      title: normalizeText(input.serverChatTitle),
      detail: copy.saveFailedDetail,
      status: "failed",
      statusLabel: copy.saveFailedStatusLabel,
      error: copy.saveFailedDetail,
    };
  }

  if (input.persistenceKind === "serverUnconfirmed") {
    return {
      label: copy.serverChatLabel,
      title: normalizeText(input.serverChatTitle),
      detail: copy.saveUnconfirmedDetail,
      status: "idle",
      statusLabel: copy.saveUnconfirmedStatusLabel,
      error: null,
    };
  }

  const detailParts = [
    normalizeText(input.serverChatTopic),
    normalizeText(input.serverChatState),
    normalizeText(input.serverChatSource),
  ].filter((part): part is string => Boolean(part));

  return {
    label: copy.serverChatLabel,
    title: normalizeText(input.serverChatTitle),
    detail: detailParts.length > 0 ? detailParts.join(" - ") : copy.readyDetail,
    status: status === "loaded" ? "loaded" : "idle",
    statusLabel:
      status === "loaded" ? copy.readyStatusLabel : copy.idleStatusLabel,
    error: null,
  };
}
