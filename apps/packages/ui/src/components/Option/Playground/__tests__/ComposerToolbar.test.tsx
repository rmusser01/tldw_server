import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import React from "react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { COMPOSER_TOOLBAR_TOKENS } from "@/components/Chat/composer/composer-toolbar-tokens";
import { OPEN_PROMPT_SELECT_EVENT } from "../playground-cockpit-actions";
import { ComposerToolbar } from "../ComposerToolbar";
import { useOpenToolsRow } from "../ComposerToolsPanel";
import { RowsPanel } from "./harness/tools-rows-panel";
const assistantSelectMock = vi.hoisted(() => vi.fn());
const promptSelectMock = vi.hoisted(() => vi.fn());

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      (typeof fallback === "string" ? fallback : fallback?.defaultValue) || key,
  }),
}));

vi.mock("antd", () => ({
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Switch: ({ checked, onChange, disabled, "aria-label": ariaLabel, "data-testid": dataTestId }: {
    checked?: boolean; onChange?: (value: boolean) => void; disabled?: boolean; "aria-label"?: string; "data-testid"?: string
  }) => (
    <button type="button" role="switch" aria-checked={Boolean(checked)} aria-label={ariaLabel}
      data-testid={dataTestId} disabled={disabled} onClick={() => onChange?.(!checked)} />
  ),
  Modal: ({ open, children }: { open?: boolean; children: React.ReactNode }) =>
    open ? <div data-testid="toolbar-modal">{children}</div> : null,
}));

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) =>
    React.useState(defaultValue),
}));

vi.mock("@/components/Common/PromptSelect", () => ({
  PromptSelect: (props: unknown) => {
    promptSelectMock(props);
    return <div data-testid="prompt-select" />;
  },
}));

vi.mock("@/components/Common/AssistantSelect", () => ({
  AssistantSelect: (props: { variant?: string }) => {
    assistantSelectMock(props);
    return (
      <div data-testid="character-select" data-variant={props.variant ?? ""} />
    );
  },
}));

vi.mock("@/components/Layouts/ConnectionStatus", () => ({
  ConnectionStatus: () => <div data-testid="connection-status" />,
}));

vi.mock("@/components/Common/Button", () => ({
  Button: ({
    children,
    onClick,
  }: {
    children: React.ReactNode;
    onClick?: () => void;
  }) => (
    <button type="button" onClick={onClick}>
      {children}
    </button>
  ),
}));

vi.mock("../playground-features", () => ({
  ParameterPresets: ({ compact }: { compact?: boolean }) => (
    <div data-testid="parameter-presets" data-compact={String(Boolean(compact))} />
  ),
  ParameterPresetsDropdown: () => (
    <div data-testid="parameter-presets-dropdown" />
  ),
  SessionCostEstimation: () => <div data-testid="session-cost" />,
}));


const createProps = (
  overrides: Partial<React.ComponentProps<typeof ComposerToolbar>> = {},
): React.ComponentProps<typeof ComposerToolbar> => ({
  isProMode: false,
  onToggleOptions: vi.fn(),
  isMobile: false,
  isConnectionReady: true,
  isSending: false,
  modelSelectButton: <button type="button">Model selector</button>,
  sendControl: <button type="button">Send</button>,
  attachmentButton: <button type="button">Attach</button>,
  toolsButton: <button type="button">More tools</button>,
  voiceChatButton: null,
  temporaryChat: false,
  onToggleTemporaryChat: vi.fn(),
  privateChatLocked: false,
  isFireFoxPrivateMode: false,
  persistenceTooltip: "Persist",
  hasDictation: false,
  speechAvailable: false,
  speechUsesServer: false,
  isListening: false,
  isServerDictating: false,
  voiceChatEnabled: false,
  speechTooltip: "Dictation unavailable",
  onDictationToggle: vi.fn(),
  selectedDocumentsCount: 0,
  uploadedFilesCount: 0,
  serverChatId: null,
  showServerPersistenceHint: false,
  onDismissServerPersistenceHint: vi.fn(),
  onFocusConnectionCard: vi.fn(),
  contextItems: [
    {
      id: "model",
      label: "Model",
      value: "deepseek-chat",
      tone: "active",
      onClick: vi.fn(),
    },
  ],
  ...overrides,
});

const ToolbarHarness = (
  props: Partial<React.ComponentProps<typeof ComposerToolbar>>,
) => {
  const [expanded, setExpanded] = React.useState(
    props.optionsExpanded ?? false,
  );
  return (
    <ComposerToolbar
      {...createProps(props)}
      optionsExpanded={expanded}
      onToggleOptions={() => setExpanded(!expanded)}
    />
  );
};

describe("calm composer", () => {
  it.each([
    { label: "desktop", isMobile: false, isProMode: false },
    { label: "pro", isMobile: false, isProMode: true },
    { label: "mobile", isMobile: true, isProMode: false },
  ])(
    "keeps essential actions available with tools closed on $label",
    (layout) => {
      render(<ToolbarHarness {...layout} />);
      for (const name of ["Model selector", "Attach", "Tools", "Send"]) {
        expect(screen.getByRole("button", { name })).toBeVisible();
      }
      expect(
        screen.queryByRole("region", { name: "Composer tools" }),
      ).toBeNull();
      expect(
        screen.queryByRole("button", { name: "Search & Context" }),
      ).toBeNull();
      expect(
        screen.queryByRole("button", { name: "Advanced controls" }),
      ).toBeNull();
    },
  );

  it.each([false, true])(
    "keeps More tools immediately before History with Tools closed (mobile: %s)",
    async (isMobile) => {
      render(<ToolbarHarness isMobile={isMobile} />);
      const moreTools = screen.getByRole("button", { name: "More tools" });
      expect(moreTools).toBeVisible();
      moreTools.focus();
      await userEvent.setup().tab();
      expect(
        screen.getByRole("button", { name: "Chat history: History on" }),
      ).toHaveFocus();
    },
  );

  it("reveals the tool groups with one labelled disclosure", () => {
    render(<ToolbarHarness toolsPanel={<RowsPanel />} />);
    const toggle = screen.getByRole("button", { name: "Tools" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(
      screen.getByRole("region", { name: "Composer tools" }),
    ).toHaveAttribute("id", toggle.getAttribute("aria-controls"));
    expect(screen.getByRole("group", { name: "This chat" })).toBeVisible();
    expect(screen.getByRole("group", { name: "Next message only" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Search & Context" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Modes" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Formatting guide" })).toBeNull();
    fireEvent.click(toggle);
    expect(screen.queryByRole("region", { name: "Composer tools" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Model selector" }),
    ).toBeVisible();
  });

  it("honors an already expanded preference", () => {
    render(<ToolbarHarness optionsExpanded />);
    expect(
      screen.getByRole("region", { name: "Composer tools" }),
    ).toBeVisible();
  });

  it("closes Tools with Escape and restores focus to its trigger", () => {
    render(<ToolbarHarness optionsExpanded />);
    const tools = screen.getByRole("region", { name: "Composer tools" });
    expect(fireEvent.keyDown(tools, { key: "Escape", keyCode: 229 })).toBe(true);
    expect(tools).toBeVisible();
    fireEvent.keyDown(tools, {
      key: "Escape",
    });
    expect(screen.queryByRole("region", { name: "Composer tools" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Tools" }),
    ).toHaveFocus();
  });

  it.each([false, true])(
    "keeps active context and warnings actionable while tools are closed (mobile %s)",
    (isMobile) => {
      const onWeb = vi.fn();
      const onWarning = vi.fn();
      render(
        <ToolbarHarness
          isMobile={isMobile}
          contextItems={[
            {
              id: "web",
              label: "Web",
              value: "On",
              tone: "active",
              onClick: onWeb,
            },
            {
              id: "truncationRisk",
              label: "Context",
              value: "Near limit",
              tone: "warning",
              onClick: onWarning,
            },
            {
              id: "messageCount",
              label: "Messages",
              value: "0",
              tone: "neutral",
            },
          ]}
        />,
      );
      fireEvent.click(screen.getByTitle("Web: On"));
      fireEvent.click(screen.getByTitle("Context: Near limit"));
      expect(onWeb).toHaveBeenCalledOnce();
      expect(onWarning).toHaveBeenCalledOnce();
      expect(screen.queryByTitle("Messages: 0")).toBeNull();
    },
  );

  it("leaves a warning visible even when its ordinary status is hidden", () => {
    render(
      <ToolbarHarness
        contextItems={[
          {
            id: "providerStatus",
            label: "Provider",
            value: "Unavailable",
            tone: "warning",
          },
        ]}
      />,
    );
    expect(screen.getByTitle("Provider: Unavailable")).toBeVisible();
  });

  it("keeps temporary-chat state visible and respects its privacy lock", () => {
    const onToggleTemporaryChat = vi.fn();
    render(
      <ToolbarHarness
        temporaryChat
        privateChatLocked
        onToggleTemporaryChat={onToggleTemporaryChat}
      />,
    );
    const temporary = screen.getByRole("button", {
      name: "Chat history: Temporary",
    });
    expect(temporary).toBeVisible();
    expect(temporary).toBeDisabled();
    fireEvent.click(temporary);
    expect(onToggleTemporaryChat).not.toHaveBeenCalled();
  });

  it("keeps active dictation visible so it can be stopped with Tools closed", () => {
    const onDictationToggle = vi.fn();
    render(
      <ToolbarHarness
        hasDictation
        speechAvailable
        isListening
        onDictationToggle={onDictationToggle}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Stop dictation" }));
    expect(onDictationToggle).toHaveBeenCalledOnce();
  });

  // Decision [3]: toolbar controls use the size tokens (32px desktop, 44px touch).
  it("sizes Tools, persistence and dictation with the text-control token", () => {
    render(
      <ToolbarHarness hasDictation speechAvailable isListening optionsExpanded />,
    );
    for (const control of [
      screen.getByTestId("composer-options-toggle"),
      screen.getByTestId("composer-persistence"),
      screen.getByTestId("dictation-button"),
    ]) {
      for (const className of COMPOSER_TOOLBAR_TOKENS.textControl.split(" ")) {
        expect(control).toHaveClass(className);
      }
      expect(control.className).not.toMatch(/(^|\s)(min-h-9|text-sm)(\s|$)/);
    }
  });

  // AX-04 (#3124), decision [14]: in short viewports (max-height 500px, e.g.
  // 400% zoom) the toolbar row collapses behind one "Composer options" button
  // first; the input and Send stay. The layout is measured in
  // e2e/smoke/composer-calm.spec.ts.
  it("shows Improve just before Send", () => {
    render(<ComposerToolbar {...createProps({ improveAction: <button type="button">Improve</button> })} />);
    const slot = screen.getByRole("button", { name: "Improve" }).closest('[data-testid="composer-improve-action"]');
    expect(slot?.nextElementSibling).toHaveAttribute("data-testid", "composer-inline-send-control");
  });

  it("shows the token meter beside the model picker", () => {
    render(<ComposerToolbar {...createProps({ tokenMeter: <button type="button">Token meter</button> })} />);
    const meter = screen.getByRole("button", { name: "Token meter" });
    expect(meter.closest("#composer-options-panel")).toBeNull();
    const slot = meter.closest('[data-testid="composer-token-meter"]');
    expect(slot?.nextElementSibling).toContainElement(screen.getByRole("button", { name: "Model selector" }));
  });

  it("hides the token meter on short viewports", () => {
    render(<ComposerToolbar {...createProps({ tokenMeter: <button type="button">Token meter</button> })} />);
    expect(
      screen.getByRole("button", { name: "Token meter" }).closest('[class*="[@media(max-height:500px)]:hidden"]'),
    ).not.toBeNull();
  });

  it("collapses the toolbar row in short viewports but keeps Send", () => {
    const shortHidden = "[@media(max-height:500px)]:hidden";
    render(<ToolbarHarness hasDictation speechAvailable isListening />);
    const toggle = screen.getByTestId("composer-short-options-toggle");
    expect(toggle).toHaveAccessibleName("Composer options");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle.className).toContain("[@media(max-height:500px)]:inline-flex");
    const collapsed = [
      screen.getByRole("button", { name: "Attach" }),
      screen.getByTestId("composer-options-toggle"),
      screen.getByTestId("composer-persistence"),
      screen.getByRole("button", { name: "Model selector" }),
      screen.getByTestId("dictation-button"),
    ];
    for (const control of collapsed) {
      expect(control.closest(`[class*="${shortHidden}"]`)).not.toBeNull();
    }
    const send = screen.getByRole("button", { name: "Send" });
    expect(send.closest(`[class*="${shortHidden}"]`)).toBeNull();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute("aria-expanded", "true");
    for (const control of collapsed) {
      expect(control.closest(`[class*="${shortHidden}"]`)).toBeNull();
    }
  });

  // AX-04 review: a prompt or assistant picker opened from elsewhere reveals
  // the collapsed row first, so it doesn't anchor to a hidden panel.
  it("reveals the collapsed short-viewport row when a picker is opened by event", () => {
    render(<ToolbarHarness />);
    const toggle = screen.getByTestId("composer-short-options-toggle");
    expect(toggle).toHaveAttribute("aria-expanded", "false");

    act(() => {
      window.dispatchEvent(new Event(OPEN_PROMPT_SELECT_EVENT));
    });

    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("composer-options-panel").className).not.toContain(
      "[@media(max-height:500px)]:hidden",
    );
  });

  it("keeps the paperclip reachable on short viewports", () => {
    const onToggleOptions = vi.fn();
    render(<ComposerToolbar {...createProps({ onToggleOptions })} />);
    const toggle = screen.getByTestId("composer-short-options-toggle");

    act(() => {
      window.dispatchEvent(new Event(OPEN_PROMPT_SELECT_EVENT));
    });

    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(
      screen
        .getByRole("button", { name: "Attach" })
        .closest('[class*="[@media(max-height:500px)]:hidden"]'),
    ).toBeNull();
    // Saved prompts open from the paperclip, so Tools stays closed.
    expect(onToggleOptions).not.toHaveBeenCalled();
  });

  it("controls the whole toolbar it collapses", () => {
    render(<ToolbarHarness />);
    const toggle = screen.getByTestId("composer-short-options-toggle");
    const controlled = document.getElementById(
      toggle.getAttribute("aria-controls") ?? "",
    );
    expect(controlled).toBe(screen.getByTestId("composer-toolbar"));
  });

  it("flags hidden warnings and active context on Composer options", () => {
    const { rerender } = render(<ToolbarHarness />);
    const toggle = screen.getByTestId("composer-short-options-toggle");
    expect(toggle).not.toHaveAttribute("data-attention");
    expect(toggle).not.toHaveAttribute("aria-describedby");

    rerender(
      <ToolbarHarness
        contextItems={[
          { id: "model", label: "Model", value: "None", tone: "warning" },
        ]}
      />,
    );
    expect(toggle).toHaveAttribute("data-attention", "warning");
    expect(toggle).toHaveAccessibleDescription(
      "Some hidden options need attention.",
    );

    rerender(<ToolbarHarness selectedDocumentsCount={2} />);
    expect(toggle).toHaveAttribute("data-attention", "active");
    expect(toggle).toHaveAccessibleDescription("Some hidden options are in use.");
  });

  it("keeps the existing web-search handler behind Tools", () => {
    const onToggleWebSearch = vi.fn();
    render(
      <ToolbarHarness optionsExpanded toolsPanel={<RowsPanel onToggleWebSearch={onToggleWebSearch} />} />,
    );
    fireEvent.click(screen.getByRole("switch", { name: "Web search" }));
    expect(onToggleWebSearch).toHaveBeenCalledOnce();
  });

  it("can't turn web search on without the server capability, and says why", () => {
    render(<ToolbarHarness optionsExpanded toolsPanel={<RowsPanel hasWebSearch={false} />} />);
    const toggle = screen.getByRole("switch", { name: "Web search" });
    expect(toggle).toBeDisabled();
    expect(screen.getByText("This server doesn't offer web search")).toBeInTheDocument();
  });

  // CC-09: the Pro presets read as named styles, not four bare icons; on a
  // phone they stay compact (named for assistive tech) so Tools fits.
  // CC-11: '@' mentions work only in the extension with tab mentions on.
  it("names '@' mentions in the shortcut hint only where they work", () => {
    const { unmount } = render(<ToolbarHarness />);
    expect(screen.getByText("/ commands")).toBeVisible();
    expect(screen.queryByText(/@ mentions/)).toBeNull();
    unmount();

    render(<ToolbarHarness mentionsAvailable />);
    expect(screen.getByText("/ commands · @ mentions")).toBeVisible();
  });
});

describe("composer starter events", () => {
  // Modes is gone; its keyboard shortcut opens Tools. The assistant picker opens in Character & scene.
  it("opens Tools for the old Modes shortcut", () => {
    render(<ToolbarHarness toolsPanel={<RowsPanel />} />);
    act(() => {
      window.dispatchEvent(new CustomEvent("tldw:toggle-mode-launcher"));
    });
    expect(
      screen.getByRole("region", { name: "Composer tools" }),
    ).toBeVisible();
  });
});

describe("composer keyboard disclosure", () => {
  it("closes Tools when Escape is pressed on its opening trigger", () => {
    render(<ToolbarHarness />);
    const toggle = screen.getByRole("button", { name: "Tools" });
    fireEvent.click(toggle);
    toggle.focus();
    fireEvent.keyDown(toggle, { key: "Escape" });
    expect(
      screen.getByRole("button", { name: "Tools" }),
    ).toHaveAttribute("aria-expanded", "false");
  });
});

// PlaygroundForm wires every chip body through useOpenToolsRow (Stage 4, Task 19, finding 7).
const ChipToRowHarness = () => {
  const [expanded, setExpanded] = React.useState(false);
  const openRow = useOpenToolsRow(expanded, setExpanded);
  return (
    <ComposerToolbar
      {...createProps({})}
      optionsExpanded={expanded}
      onToggleOptions={() => setExpanded(!expanded)}
      toolsPanel={<RowsPanel webSearch />}
      contextItems={[
        { id: "webSearch", label: "Web search", value: "On", tone: "active", onClick: () => openRow("webSearch") },
      ]}
    />
  );
};

describe("composer context review actions", () => {
  it("keeps context review and removal separate at the shared control sizes", async () => {
    const user = userEvent.setup();
    const onClick = vi.fn();
    const onDismiss = vi.fn();
    const value = "Document".repeat(16);
    render(
      <ToolbarHarness
        contextItems={[
          { id: "web", label: "Web", value: "On", tone: "active", onClick },
          { id: "document", label: "File", value, tone: "active", onClick, onDismiss, dismissLabel: "Remove file" },
        ]}
      />,
    );
    const review = screen.getByTitle("File: " + value);
    const remove = screen.getByRole("button", { name: "Remove file" });
    for (const control of [review, screen.getByTitle("Web: On")]) {
      expect(control).toHaveClass(...COMPOSER_TOOLBAR_TOKENS.textControl.split(" "));
    }
    expect(remove).toHaveClass(...COMPOSER_TOOLBAR_TOKENS.iconButton.split(" "));
    expect(screen.getByText(value)).toHaveClass("[overflow-wrap:anywhere]");
    review.focus();
    await user.keyboard("{Enter}{Tab}");
    expect(remove).toHaveFocus();
    expect(onClick).toHaveBeenCalledOnce();
    expect(onDismiss).not.toHaveBeenCalled();
    await user.keyboard(" ");
    expect(onDismiss).toHaveBeenCalledOnce();
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("opens Tools and focuses the row when a chip is clicked", async () => {
    render(<ChipToRowHarness />);
    expect(screen.queryByRole("region", { name: "Composer tools" })).toBeNull();
    fireEvent.click(screen.getByTitle("Web search: On"));
    await waitFor(() => expect(screen.getByTestId("web-search-toggle")).toHaveFocus());
    expect(document.getElementById("composer-options-panel")).toBeVisible();
  });

  it("drops neutral chips from the strip now that every selection chip is active", () => {
    render(
      <ToolbarHarness
        contextItems={[
          { id: "character", label: "Character", value: "Mira", tone: "neutral", onClick: vi.fn() },
          { id: "instructions", label: "Instructions", value: "Typed", tone: "active", onClick: vi.fn() },
        ]}
      />,
    );
    expect(screen.queryByTitle("Character: Mira")).toBeNull();
    expect(screen.getByTitle("Instructions: Typed")).toBeVisible();
  });

  it("keeps at-rest budget readouts out of Tools and surfaces them only as warnings", () => {
    const readouts = (tone: "neutral" | "warning") => [
      { id: "truncationRisk", label: "Truncation", value: "Low risk", tone, onClick: vi.fn() },
      { id: "contextMix", label: "Context mix", value: "0% non-message", tone },
    ];
    const view = render(
      <ToolbarHarness optionsExpanded contextItems={readouts("neutral")} />,
    );
    expect(screen.queryByText(/Truncation/)).toBeNull();
    expect(screen.queryByText(/Context mix/)).toBeNull();
    view.unmount();
    render(<ToolbarHarness contextItems={readouts("warning")} />);
    expect(screen.getByTitle("Truncation: Low risk")).toBeVisible();
    expect(screen.getByTitle("Context mix: 0% non-message")).toBeVisible();
  });

  it.each([false, true])(
    "keeps one Search & Context name and shows open state without renaming (open %s)",
    (open) => {
      render(<ToolbarHarness optionsExpanded toolsPanel={<RowsPanel contextToolsOpen={open} />} />);
      const toggle = screen.getByTestId("knowledge-search-toggle");
      expect(toggle).toHaveAccessibleName("Search & Context");
      expect(toggle).toHaveAttribute("aria-expanded", String(open));
      expect(toggle).not.toHaveAttribute("aria-pressed");
    },
  );

  // The muted text class won over text-primaryStrong in the stylesheet, so an
  // "on" toggle showed only a faint tint (seen in the 2026-12-10 review).
  it("gives every on toggle the primary text colour without the muted one", () => {
    render(<ToolbarHarness hasDictation speechAvailable isListening />);
    // The Tools rows use switches, which show their state; the toolbar's own toggle keeps the colour rule.
    const toggle = screen.getByTestId("dictation-button");
    expect(toggle).toHaveClass("text-primaryStrong");
    expect(toggle).not.toHaveClass("text-text-muted");
  });

});

const AudioHarness = ({ mode }: { mode: "dictation" | "voice" }) => {
  const [active, setActive] = React.useState(false);
  return (
    <ToolbarHarness
      optionsExpanded
      {...(mode === "dictation"
        ? {
            hasDictation: true,
            speechAvailable: true,
            isListening: active,
            onDictationToggle: () => setActive(!active),
          }
        : {
            voiceChatEnabled: active,
            voiceChatButton: (
              <button type="button" onClick={() => setActive(!active)}>
                {active ? "Stop voice chat" : "Start voice chat"}
              </button>
            ),
          })}
    />
  );
};

describe("composer audio focus", () => {
  it.each(["dictation", "voice"] as const)(
    "keeps focus through %s start and stop",
    (mode) => {
      render(<AudioHarness mode={mode} />);
      const startName =
        mode === "dictation" ? "Start dictation" : "Start voice chat";
      const stopName =
        mode === "dictation" ? "Stop dictation" : "Stop voice chat";
      const start = screen.getByRole("button", { name: startName });
      start.focus();
      fireEvent.click(start);
      const stop = screen.getByRole("button", { name: stopName });
      expect(stop).toHaveFocus();
      fireEvent.click(stop);
      expect(screen.getByRole("button", { name: startName })).toHaveFocus();
    },
  );

  it("keeps focus on Start dictation when stopping dictation with Tools closed", () => {
    render(<AudioHarness mode="dictation" />);
    fireEvent.click(screen.getByRole("button", { name: "Start dictation" }));
    fireEvent.click(screen.getByTestId("composer-options-toggle"));
    const stop = screen.getByRole("button", { name: "Stop dictation" });
    stop.focus();
    fireEvent.click(stop);
    expect(screen.getByRole("button", { name: "Start dictation" })).toHaveFocus();
  });

  it("returns focus to Tools when stopping voice with Tools closed", () => {
    render(<AudioHarness mode="voice" />);
    fireEvent.click(screen.getByRole("button", { name: "Start voice chat" }));
    fireEvent.click(screen.getByTestId("composer-options-toggle"));
    const stop = screen.getByRole("button", { name: "Stop voice chat" });
    stop.focus();
    fireEvent.click(stop);
    expect(screen.getByTestId("composer-options-toggle")).toHaveFocus();
  });
});

describe("history mode labels", () => {
  it.each(
    [
      { name: "Casual desktop", isMobile: false, isProMode: false },
      { name: "Pro desktop", isMobile: false, isProMode: true },
      { name: "mobile", isMobile: true, isProMode: false },
    ].flatMap((layout) =>
      [false, true].map((temporaryChat) => ({ ...layout, temporaryChat })),
    ),
  )(
    "$name history toggle agrees with Temporary=$temporaryChat and responds to keyboard",
    async (layout) => {
      const onToggleTemporaryChat = vi.fn();
      render(
        <ComposerToolbar
          {...createProps({ ...layout, onToggleTemporaryChat })}
        />,
      );
      const stateLabel = layout.temporaryChat ? "Temporary" : "History on";
      const toggle = screen.getByRole("button", {
        name: `Chat history: ${stateLabel}`,
      });
      expect(toggle).toHaveTextContent(stateLabel);
      expect(toggle).toHaveAttribute(
        "aria-pressed",
        String(!layout.temporaryChat),
      );
      toggle.focus();
      await userEvent.setup().keyboard("{Enter}");
      expect(onToggleTemporaryChat).toHaveBeenCalledWith(!layout.temporaryChat);
    },
  );
});
