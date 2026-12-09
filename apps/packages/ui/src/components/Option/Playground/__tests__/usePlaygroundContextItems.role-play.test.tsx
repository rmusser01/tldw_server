import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { usePlaygroundContextItems } from "../hooks/usePlaygroundContextItems";
import type { RolePlayState } from "../role-play-state";

const t = (key: string, defaultValueOrOptions?: any, options?: any) => {
  const defaultValue =
    typeof defaultValueOrOptions === "string"
      ? defaultValueOrOptions
      : defaultValueOrOptions?.defaultValue;
  const interpolation =
    typeof defaultValueOrOptions === "object" ? defaultValueOrOptions : options;
  return String(defaultValue || key).replace(/\{\{(\w+)\}\}/g, (_match, name) =>
    String(interpolation?.[name] ?? ""),
  );
};

const baseRolePlayState: RolePlayState = {
  active: true,
  identity: null,
  behavior: null,
  scene: null,
  generationStyle: null,
  context: {
    pinnedCount: 0,
    hasExternalContext: false,
  },
};

const createDeps = (
  overrides: Partial<Parameters<typeof usePlaygroundContextItems>[0]> = {},
): Parameters<typeof usePlaygroundContextItems>[0] => ({
  selectedModel: "gpt-4.1",
  modelSummaryLabel: "GPT-4.1",
  isSessionDegraded: false,
  connectionStatusLabel: "Connected",
  isConnectionReady: true,
  compareModeActive: false,
  compareSelectedModels: [],
  currentPreset: null,
  selectedCharacterName: null,
  characterPendingApply: false,
  contextToolsOpen: false,
  ragPinnedResultsLength: 0,
  webSearch: false,
  sessionUsageTotalTokens: 0,
  sessionUsageLabel: "0 tokens",
  selectedSystemPrompt: null,
  selectedQuickPrompt: null,
  systemPrompt: "",
  promptSummaryLabel: "No prompt",
  jsonMode: false,
  showTokenBudgetWarning: false,
  tokenBudgetRiskLevel: "unknown",
  tokenBudgetRiskLabel: "Unknown",
  projectedBudgetUtilizationPercent: null,
  nonMessageContextPercent: null,
  showNonMessageContextWarning: false,
  temporaryChat: false,
  openModelApiSelector: vi.fn(),
  focusConnectionCard: vi.fn(),
  setOpenModelSettings: vi.fn(),
  setOpenActorSettings: vi.fn(),
  setContextToolsOpen: vi.fn(),
  handleToggleWebSearch: vi.fn(),
  openKnowledgePanel: vi.fn(),
  openContextWindowModal: vi.fn(),
  openSessionInsightsModal: vi.fn(),
  updateChatModelSetting: vi.fn(),
  t,
  ...overrides,
});

describe("usePlaygroundContextItems role-play state", () => {
  it("does not add a duplicate offline session status chip", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          isSessionDegraded: true,
          connectionStatusLabel: "Offline",
          isConnectionReady: false,
        }),
      ),
    );

    expect(
      result.current.find((item) => item.id === "sessionStatus"),
    ).toBeUndefined();
  });

  it("keeps the session status chip for connected degraded sessions", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          isSessionDegraded: true,
          connectionStatusLabel: "Degraded",
          isConnectionReady: true,
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "sessionStatus",
          value: "Degraded",
          tone: "warning",
        }),
      ]),
    );
  });

  it("labels applied behavior templates by name instead of as anonymous prompt state", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayState: {
            ...baseRolePlayState,
            behavior: {
              source: "template",
              templateId: "character-actor",
              title: "Character Actor",
              modified: false,
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayBehavior",
          label: "Behavior",
          value: "Character Actor",
          tone: "neutral",
        }),
      ]),
    );
    expect(result.current.find((item) => item.id === "prompt")).toBeUndefined();
  });

  it("shows freeform system prompt state as a custom system prompt", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayState: {
            ...baseRolePlayState,
            behavior: {
              source: "custom",
              title: "Custom",
              modified: false,
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayBehavior",
          label: "System prompt",
          value: "Custom",
        }),
      ]),
    );
  });

  it("marks edited behavior templates as modified", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayState: {
            ...baseRolePlayState,
            behavior: {
              source: "modified-template",
              templateId: "character-actor",
              title: "Character Actor",
              modified: true,
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayBehavior",
          value: "Character Actor modified",
        }),
      ]),
    );
  });

  it("inspects character setup on click and clears identity only via explicit dismiss", () => {
    const onClearRolePlayIdentity = vi.fn();
    const onOpenRolePlaySetup = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          onClearRolePlayIdentity,
          onOpenRolePlaySetup,
          rolePlayState: {
            ...baseRolePlayState,
            identity: {
              kind: "character",
              id: "char-mira",
              name: "Mira",
            },
          },
        }),
      ),
    );

    const chip = result.current.find((item) => item.id === "rolePlayIdentity");
    act(() => {
      chip?.onClick?.();
    });
    expect(onOpenRolePlaySetup).toHaveBeenCalledTimes(1);
    expect(onClearRolePlayIdentity).not.toHaveBeenCalled();

    act(() => {
      chip?.onDismiss?.();
    });
    expect(onClearRolePlayIdentity).toHaveBeenCalledTimes(1);
  });

  it("opens setup on generation style click and resets only via explicit dismiss", () => {
    const onResetRolePlayGenerationStyle = vi.fn();
    const onOpenRolePlaySetup = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          onResetRolePlayGenerationStyle,
          onOpenRolePlaySetup,
          rolePlayState: {
            ...baseRolePlayState,
            generationStyle: {
              key: "creative",
              label: "Creative",
            },
          },
        }),
      ),
    );

    const chip = result.current.find(
      (item) => item.id === "rolePlayGenerationStyle",
    );
    act(() => {
      chip?.onClick?.();
    });
    expect(onOpenRolePlaySetup).toHaveBeenCalledTimes(1);
    expect(onResetRolePlayGenerationStyle).not.toHaveBeenCalled();

    act(() => {
      chip?.onDismiss?.();
    });
    expect(onResetRolePlayGenerationStyle).toHaveBeenCalledTimes(1);
  });

  it("summarizes pinned role-play context without a source-management click action", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayState: {
            ...baseRolePlayState,
            context: {
              pinnedCount: 2,
              hasExternalContext: true,
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayContext",
          label: "Context",
          value: "2 pinned + external",
        }),
      ]),
    );
    expect(
      result.current.find((item) => item.id === "rolePlayContext")?.onClick,
    ).toBeUndefined();
  });

  it("shows selected character setup without a save or prompt-use claim", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayCompatibility: {
            status: "included",
            reasonCode: "character_flow",
            messageKey:
              "playground:composer.rolePlayCompatibility.character_flow",
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: {
              kind: "character",
              id: "char-mira",
              name: "Mira",
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayCompatibility",
          label: "Character setup",
          value: "Selected",
          tone: "neutral",
        }),
      ]),
    );
  });

  it("keeps selected character sources and their review action visible", () => {
    const openKnowledgePanel = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          openKnowledgePanel,
          rolePlayCompatibility: {
            status: "blended",
            reasonCode: "rag_sources",
            messageKey: "playground:composer.rolePlayCompatibility.rag_sources",
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: { kind: "character", id: "selected-mira", name: "Mira" },
          },
        }),
      ),
    );
    const chip = result.current.find((item) => item.id === "rolePlayCompatibility");
    expect(chip).toEqual(expect.objectContaining({
      label: "Character setup",
      value: "Selected with sources",
      tone: "warning",
    }));
    act(() => { chip?.onClick?.(); });
    expect(openKnowledgePanel).toHaveBeenCalledWith("search");
  });

  it("shows a warning and cleanup action when custom prompt may override character behavior", () => {
    const onClearRolePlayBehavior = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          onClearRolePlayBehavior,
          rolePlayCompatibility: {
            status: "override-risk",
            reasonCode: "custom_prompt",
            messageKey:
              "playground:composer.rolePlayCompatibility.custom_prompt",
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: {
              kind: "character",
              id: "char-mira",
              name: "Mira",
            },
          },
        }),
      ),
    );

    const chip = result.current.find(
      (item) => item.id === "rolePlayCompatibility",
    );
    expect(chip).toEqual(
      expect.objectContaining({
        label: "Character setup",
        value: "Prompt override risk",
        tone: "warning",
      }),
    );

    act(() => {
      chip?.onClick?.();
    });

    expect(onClearRolePlayBehavior).toHaveBeenCalledTimes(1);
  });

  it("shows excluded character context with a compare-mode action", () => {
    const onDisableCompareMode = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          onDisableCompareMode,
          rolePlayCompatibility: {
            status: "excluded",
            reasonCode: "compare_mode",
            messageKey:
              "playground:composer.rolePlayCompatibility.compare_mode",
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: {
              kind: "character",
              id: "char-mira",
              name: "Mira",
            },
          },
        }),
      ),
    );

    const chip = result.current.find(
      (item) => item.id === "rolePlayCompatibility",
    );
    expect(chip).toEqual(
      expect.objectContaining({
        label: "Character setup",
        value: "Excluded in this mode",
        tone: "warning",
      }),
    );

    act(() => {
      chip?.onClick?.();
    });

    expect(onDisableCompareMode).toHaveBeenCalledTimes(1);
  });

  it("uses persona-specific copy for persona compatibility", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayCompatibility: {
            status: "included",
            reasonCode: "persona_flow",
            messageKey:
              "playground:composer.rolePlayCompatibility.persona_flow",
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: {
              kind: "persona",
              id: "persona-mentor",
              name: "Stern Mentor",
            },
          },
        }),
      ),
    );

    expect(result.current).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "rolePlayCompatibility",
          label: "Persona setup",
          value: "Selected",
        }),
      ]),
    );
  });
  it("does not show a pending quick insertion as a prompt context chip", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({ selectedQuickPrompt: "Pending review" }),
      ),
    );
    expect(result.current.find((item) => item.id === "prompt")).toBeUndefined();
  });

  it("labels an enabled local scene as a draft rather than active behavior", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          rolePlayState: { ...baseRolePlayState, scene: { active: true } },
        }),
      ),
    );
    expect(
      result.current.find((item) => item.id === "rolePlayScene")?.value,
    ).toBe("Draft enabled");
  });
});
