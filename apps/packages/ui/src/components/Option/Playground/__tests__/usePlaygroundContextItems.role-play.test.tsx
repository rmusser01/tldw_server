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
  selectedCharacterName: null,
  characterPendingApply: false,
  sources: { pinned: 0, tabs: 0, files: 0, sourcesOnly: false },
  webSearch: false,
  instructions: { summary: null, character: null },
  style: { isSet: false, valueLine: "Model default", reset: vi.fn() },
  toolChoice: "none",
  onToolChoiceChange: vi.fn(),
  interactive: { on: false, onToggle: vi.fn() },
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
  handleToggleWebSearch: vi.fn(),
  openKnowledgePanel: vi.fn(),
  openContextWindowModal: vi.fn(),
  updateChatModelSetting: vi.fn(),
  onFocusToolsRow: vi.fn(),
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

  // Stage 4: the Behavior and Scene layers fold into the Instructions and Character chips; Generation style is the Style chip.
  it("folds role-play behavior and scene into the Instructions and Character chips", () => {
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          instructions: {
            summary: { kind: "template", title: "Character Actor", edited: false, text: "", revertText: null, defaultSentFirst: false },
            character: { name: "Mira", saved: false },
          },
          rolePlayState: {
            ...baseRolePlayState,
            identity: { kind: "character", id: "char-mira", name: "Mira" },
            behavior: { source: "template", templateId: "character-actor", title: "Character Actor", modified: false },
            scene: { active: true, summary: "A quiet library" },
            generationStyle: { key: "creative", label: "Creative" },
            context: { pinnedCount: 2, hasExternalContext: true },
          } as RolePlayState,
        }),
      ),
    );
    const ids = result.current.map((item) => item.id);
    expect(ids).toEqual(expect.arrayContaining(["character", "instructions"]));
    for (const gone of ["rolePlayIdentity", "rolePlayBehavior", "rolePlayScene", "rolePlayGenerationStyle", "rolePlayContext"]) {
      expect(ids).not.toContain(gone);
    }
    expect(result.current.find((item) => item.id === "instructions")?.value).toBe("Template · Character Actor");
    expect(result.current.find((item) => item.id === "character")?.value).toBe("Mira");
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

  // Final review, Important 2: a chip body opens its row; this warning must not delete instructions.
  it("opens Instructions from the prompt-override warning instead of clearing the prompt", () => {
    const onFocusToolsRow = vi.fn();
    const { result } = renderHook(() =>
      usePlaygroundContextItems(
        createDeps({
          onFocusToolsRow,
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

    expect(onFocusToolsRow).toHaveBeenCalledExactlyOnceWith("instructions");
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
});
