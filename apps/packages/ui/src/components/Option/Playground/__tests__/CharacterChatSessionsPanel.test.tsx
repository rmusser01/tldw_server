// @vitest-environment jsdom
import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ServerChatHistoryItem } from "@/hooks/useServerChatHistory";
import { CharacterChatSessionsPanel } from "../CharacterChatSessionsPanel";

const ownerMock = vi.hoisted(() => ({
  ownerKey: "account-A",
  requestScope: {
    userId: "A",
    config: { serverUrl: "https://chat.test", authMode: "multi-user" },
  },
  isCurrent: () => true,
}));
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ownerMock,
}));
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({ isConnected: true }),
}));
vi.mock("@/store/connection", () => ({
  useConnectionStore: { getState: () => ({ state: { isConnected: true } }) },
}));
const historyHookMock = vi.hoisted(() => vi.fn());
const selectServerChatMock = vi.hoisted(() => vi.fn());
const formatRelativeTimeMock = vi.hoisted(() =>
  vi.fn((value: string) => `relative:${value}`),
);

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValueOrOptions?: string | { defaultValue?: string },
      interpolationOptions?: Record<string, unknown>,
    ) => {
      const defaultValue =
        typeof defaultValueOrOptions === "string"
          ? defaultValueOrOptions
          : defaultValueOrOptions?.defaultValue || _key;
      const values =
        typeof defaultValueOrOptions === "object" && defaultValueOrOptions
          ? defaultValueOrOptions
          : interpolationOptions;

      return defaultValue.replace(/\{\{(\w+)\}\}/g, (_match, key) =>
        values?.[key] == null ? `{{${key}}}` : String(values[key]),
      );
    },
  }),
}));

vi.mock("@/hooks/useServerChatHistory", () => ({
  SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE: 25,
  useServerChatHistory: (...args: unknown[]) => historyHookMock(...args),
}));

vi.mock("@/hooks/chat/useSelectServerChat", () => ({
  useSelectServerChat: () => selectServerChatMock,
}));

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: (...args: Parameters<typeof formatRelativeTimeMock>) =>
    formatRelativeTimeMock(...args),
}));

const makeChat = (
  id: string,
  overrides: Partial<ServerChatHistoryItem> = {},
): ServerChatHistoryItem =>
  ({
    id,
    title: `Chat ${id}`,
    created_at: "2026-05-20T00:00:00.000Z",
    updated_at: "2026-05-20T00:10:00.000Z",
    createdAtMs: Date.parse("2026-05-20T00:00:00.000Z"),
    updatedAtMs: Date.parse("2026-05-20T00:10:00.000Z"),
    state: "in-progress",
    ...overrides,
  }) as ServerChatHistoryItem;

describe("CharacterChatSessionsPanel", () => {
  beforeEach(() => {
    historyHookMock.mockReset();
    selectServerChatMock.mockReset();
    formatRelativeTimeMock.mockClear();
    historyHookMock.mockReturnValue({
      data: [],
      total: 0,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: false,
      isShowingStaleData: false,
    });
  });

  it("fetches character-scoped recent sessions and prioritizes the active character", () => {
    const currentCharacterChat = makeChat("chat-current", {
      title: "Mira Act I",
      character_id: "7",
    });
    const nextMiraChat = makeChat("chat-next", {
      title: "Mira Act II",
      character_id: "7",
    });
    const otherCharacterChat = makeChat("chat-other", {
      title: "Rook Side Quest",
      character_id: "9",
    });
    historyHookMock.mockReturnValue({
      data: [otherCharacterChat, nextMiraChat, currentCharacterChat],
      total: 3,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
    });

    render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId="chat-current"
      />,
    );

    expect(historyHookMock).toHaveBeenCalledWith(
      "",
      expect.objectContaining({
        enabled: true,
        filterMode: "character",
        characterId: 7,
        limit: 5,
        mode: "overview",
        page: 1,
      }),
    );

    const region = screen.getByRole("region", { name: "Character chats" });
    expect(within(region).queryByRole("region")).toBeNull();
    const toggle = within(region).getByRole("button", { name: "Collapse Character chats" });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(within(region).queryByRole("list")).toBeNull();
    fireEvent.click(within(region).getByRole("button", { name: "Expand Character chats" }));

    const currentCharacterList = screen.getByRole("list", {
      name: "Recent chats for Mira",
    });
    expect(
      within(currentCharacterList).getByText("Mira Act I"),
    ).toBeInTheDocument();
    expect(
      within(currentCharacterList).getByText("Mira Act II"),
    ).toBeInTheDocument();
    expect(
      within(currentCharacterList).queryByText("Rook Side Quest"),
    ).not.toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", {
        name: "Recent chats with other characters",
      }),
    );
    const otherCharactersList = screen.getByRole("list", {
      name: "Other character chats",
    });
    expect(
      within(otherCharactersList).getByText("Rook Side Quest"),
    ).toBeInTheDocument();

    expect(
      screen.getByRole("button", { name: "Current Mira Act I" }),
    ).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Resume Mira Act II" }));
    expect(selectServerChatMock).toHaveBeenCalledWith(nextMiraChat);
  });

  it("uses character assistant identity when character_id is missing", () => {
    const assistantBackedChat = makeChat("chat-assistant-backed", {
      title: "Mira Assistant Identity",
      character_id: null,
      assistant_kind: "character",
      assistant_id: "7",
    });
    const personaBackedChat = makeChat("chat-persona", {
      title: "Garden Helper",
      character_id: null,
      assistant_kind: "persona",
      assistant_id: "7",
    });
    historyHookMock.mockReturnValue({
      data: [personaBackedChat, assistantBackedChat],
      total: 2,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
    });

    render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    const currentCharacterList = screen.getByRole("list", {
      name: "Recent chats for Mira",
    });
    expect(
      within(currentCharacterList).getByText("Mira Assistant Identity"),
    ).toBeInTheDocument();
    expect(
      within(currentCharacterList).queryByText("Garden Helper"),
    ).not.toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", {
        name: "Recent chats with other characters",
      }),
    );
    expect(screen.queryByText("Garden Helper")).not.toBeInTheDocument();
    expect(
      screen.getByText(
        "Some chats on this page could not be verified for this character. Retry to refresh.",
      ),
    ).toBeInTheDocument();
  });

  it("offers a primary resume-last action and shows character session metadata", () => {
    const lastCharacterChat = makeChat("chat-last", {
      title: "Campfire opening",
      character_id: "7",
      character_name: "Mira",
      topic_label: "Act I",
      message_count: 6,
      source: "webui-character-chat",
    } as Partial<ServerChatHistoryItem>);
    historyHookMock.mockReturnValue({
      data: [lastCharacterChat],
      total: 1,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
    });

    render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    const resumeLast = screen.getByRole("button", {
      name: "Resume last character chat: Campfire opening",
    });
    fireEvent.click(resumeLast);
    expect(selectServerChatMock).toHaveBeenCalledWith(lastCharacterChat);

    const row = screen.getByRole("listitem");
    const card = within(row);
    expect(card.getByText("Campfire opening")).toHaveClass("text-body");
    expect(card.getByText("Act I").parentElement).toHaveClass("text-caption");
    expect(card.getByText("Resume")).toHaveClass("text-caption");
    expect(row).toHaveTextContent("Mira");
    expect(row).toHaveTextContent("Act I");
    expect(row).toHaveTextContent("6 messages");
    expect(row).toHaveTextContent("Saved");
  });

  it("shows local loading, empty, and refresh-error states distinct from saved setups", () => {
    historyHookMock.mockReturnValueOnce({
      data: [],
      total: 0,
      isLoading: true,
      sidebarRefreshState: "idle",
      hasUsableData: false,
      isShowingStaleData: false,
    });
    const { rerender } = render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );
    expect(
      screen.getByText("Loading character chats..."),
    ).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(
      "Loading character chats...",
    );

    historyHookMock.mockReturnValueOnce({
      data: [],
      total: 0,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: false,
      isShowingStaleData: false,
    });
    rerender(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );
    expect(
      screen.getByText("No chats with this character yet."),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "Recent character chats stay separate from saved setups.",
      ),
    ).toBeInTheDocument();

    historyHookMock.mockReturnValueOnce({
      data: [],
      total: 0,
      isLoading: false,
      sidebarRefreshState: "recoverable-error",
      hasUsableData: false,
      isShowingStaleData: false,
    });
    rerender(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );
    expect(
      screen.getByText("Unable to refresh character chats right now."),
    ).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Unable to refresh character chats right now.",
    );
  });

  it("announces stale and hard-failure session states", () => {
    const staleChat = makeChat("chat-stale", {
      title: "Stale Mira",
      character_id: "7",
    });
    historyHookMock.mockReturnValueOnce({
      data: [staleChat],
      total: 1,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: true,
    });
    const { rerender } = render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    expect(screen.getByRole("status")).toHaveTextContent(
      "Showing character chats from the last successful refresh.",
    );

    historyHookMock.mockReturnValueOnce({
      data: [],
      total: 0,
      isLoading: false,
      sidebarRefreshState: "hard-error",
      hasUsableData: false,
      isShowingStaleData: false,
    });
    rerender(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent(
      "Character chats could not be loaded.",
    );
  });

  it("normalizes timestamps before rendering relative session age", () => {
    const chatWithPaddedTimestamp = makeChat("chat-padded", {
      title: "Padded Timestamp",
      character_id: "7",
      updated_at: "  2026-05-20T00:10:00.000Z  ",
    });
    historyHookMock.mockReturnValue({
      data: [chatWithPaddedTimestamp],
      total: 1,
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
    });

    render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    expect(formatRelativeTimeMock).toHaveBeenCalledWith(
      "2026-05-20T00:10:00.000Z",
      expect.any(Function),
      { compact: true },
    );
    expect(
      screen.getByText("relative:2026-05-20T00:10:00.000Z"),
    ).toBeInTheDocument();
  });

  it("shows hard history load failures as an error instead of an empty state", () => {
    historyHookMock.mockReturnValue({
      data: [],
      total: 0,
      isLoading: false,
      sidebarRefreshState: "hard-error",
      hasUsableData: false,
      isShowingStaleData: false,
    });

    render(
      <CharacterChatSessionsPanel
        activeCharacterId="7"
        activeCharacterName="Mira"
        activeServerChatId={null}
      />,
    );

    expect(
      screen.getByText("Character chats could not be loaded."),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("No chats with this character yet."),
    ).not.toBeInTheDocument();
  });
});
