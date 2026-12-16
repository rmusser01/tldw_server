import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { RpgTurnComposer } from "../RpgTurnComposer";

const api = vi.hoisted(() => ({
  session: vi.fn(),
  getChat: vi.fn(),
  appendRoleplayResumeInput: vi.fn(),
  completeCharacterChatTurn: vi.fn(),
}));
vi.mock("@/services/tldw/rpg", () => ({ rpg: { session: api.session } }));
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }));
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async () => ({
    requestScope: {},
    scopeSignal: new AbortController().signal,
    scopeKey: "owner",
    release: vi.fn(),
  }),
}));
vi.mock("@/services/tldw/server-capabilities", () => ({
  getServerCapabilities: async () => ({ hasRoleplayResumeV1: true }),
}));

describe("linked RPG actions", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    api.session.mockResolvedValue({ linked_chat_id: "chat", status: "active" });
    api.getChat.mockResolvedValue({
      id: "chat",
      scope_type: "global",
      workspace_id: null,
      resume_eligible: true,
      resume_ineligible_reason: null,
      settings_version: 1,
      history_version: 1,
      behavior_snapshot: {
        status: "valid",
        schema_version: 1,
        digest: "sha256:" + "b".repeat(64),
      },
      tail: { message_id: null, message_version: null },
    });
    api.appendRoleplayResumeInput.mockImplementation(async (_, input) => ({
      conversation_id: "chat",
      version: 1,
      message_id: input.message_id,
      message_version: 1,
      parent_message_id: null,
      fence: {
        ...input.expected,
        history_version: 2,
        tail: { message_id: input.message_id, message_version: 1 },
      },
    }));
    api.completeCharacterChatTurn.mockImplementation(
      async (_, { tldw_roleplay_resume_v1: req }) => ({
        chat_id: "chat",
        character_id: 4,
        saved: true,
        provider: "local",
        model: "test",
        user_message_id: req.input_message_id,
        assistant_message_id: req.assistant_message_id,
        assistant_content: "The bell rings.",
        tldw_roleplay_resume_v1: {
          version: 1,
          input_message_id: req.input_message_id,
          input_message_version: 1,
          assistant_message_id: req.assistant_message_id,
          assistant_message_version: 1,
          expected: req.expected,
          unsaved_reason: null,
          fence: {
            ...req.expected,
            history_version: 3,
            tail: { message_id: req.assistant_message_id, message_version: 1 },
          },
        },
      }),
    );
  });
  const send = () => {
    render(
      <RpgTurnComposer sessionId={12} chatId="chat" onRefresh={vi.fn()} />,
    );
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Wait for the boat" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send action" }));
  };
  it("sends the explicit RPG session with the saved action and reuses the same turn on retry", async () => {
    api.completeCharacterChatTurn.mockRejectedValueOnce(new Error("offline"));
    send();
    fireEvent.click(await screen.findByRole("button", { name: "Retry turn" }));
    expect(await screen.findByText("The bell rings.")).toBeTruthy();
    expect(api.appendRoleplayResumeInput).toHaveBeenCalledTimes(1);
    const [first, retry] = api.completeCharacterChatTurn.mock.calls;
    expect(first[1].tldw_roleplay_resume_v1.rpg_session_id).toBe(12);
    expect(retry[1]).toEqual(first[1]);
  });
  it("does not append to a previously linked chat after another tab unlinks it", async () => {
    api.session.mockResolvedValue({ linked_chat_id: null, status: "active" });
    send();
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled();
  });
  it("stops before append when the saved conversation is unavailable", async () => {
    api.getChat.mockResolvedValue(null);
    send();
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled();
  });
});
