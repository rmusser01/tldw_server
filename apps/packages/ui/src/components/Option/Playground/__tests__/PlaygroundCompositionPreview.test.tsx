// @vitest-environment jsdom
import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { PlaygroundCompositionPreview } from "../PlaygroundCompositionPreview";
import type { PlaygroundCompositionPreviewSummary } from "../playground-composition-preview";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback,
  }),
}));

const summary = (
  overrides: Partial<PlaygroundCompositionPreviewSummary> = {},
): PlaygroundCompositionPreviewSummary => ({
  overallState: "ready",
  settingsScopeLabel: "openai:gpt-4.1-mini",
  entries: [
    {
      id: "prompt",
      kind: "prompt",
      label: "Prompt",
      title: "Research brief",
      detail: "System prompt",
      state: "active",
    },
    {
      id: "assistant",
      kind: "assistant",
      label: "Assistant",
      title: "Research Persona",
      detail: "Persona selected - memory read/write",
      state: "active",
    },
    {
      id: "model",
      kind: "model",
      label: "Model",
      title: "openai:gpt-4.1-mini",
      detail: "openai",
      state: "active",
    },
    {
      id: "settings",
      kind: "settings",
      label: "Model settings",
      title: "openai:gpt-4.1-mini",
      detail: "Temperature: 0.31",
      state: "active",
    },
    {
      id: "context",
      kind: "context",
      label: "Context",
      title: "1 selected source",
      detail: "1 configured source",
      state: "active",
    },
    {
      id: "tools",
      kind: "tools",
      label: "Model tools",
      title: "Model tools",
      detail: "2 chat tools available",
      state: "active",
    },
  ],
  contextStack: [
    {
      id: "prompt",
      kind: "prompt",
      label: "Prompt",
      title: "Research brief",
      detail: "System prompt",
      state: "active",
    },
    {
      id: "assistant",
      kind: "assistant",
      label: "Assistant",
      title: "Research Persona",
      detail: "Persona selected - memory read/write",
      state: "active",
    },
    {
      id: "source-knowledge-1",
      kind: "knowledge",
      label: "Knowledge",
      title: "Launch notes",
      detail: "2 snippets",
      state: "active",
    },
    {
      id: "tools",
      kind: "tools",
      label: "Model tools",
      title: "Model tools",
      detail: "2 chat tools available",
      state: "active",
    },
  ],
  footprint: {
    providerMessageCount: 1,
    previewSectionCount: 1,
    contextPieceCount: 1,
    warningCount: 0,
    readiness: "ready",
  },
  ...overrides,
});

describe("PlaygroundCompositionPreview", () => {
  it("renders a scannable next-message composition summary", () => {
    render(<PlaygroundCompositionPreview summary={summary()} />);

    const region = screen.getByRole("region", {
      name: "Request preview",
    });

    expect(
      within(region).getByRole("heading", { name: "Request preview" }),
    ).toHaveClass("text-body");
    expect(within(region).getByText("Preview ready")).toHaveClass("text-caption");
    expect(within(region).getByText("Prompt")).toHaveClass("text-label");
    expect(within(region).getByText("Research brief")).toHaveClass("text-body");
    expect(within(region).getByText("System prompt")).toHaveClass("text-caption");
    const label = within(region).getByText("Show request details");
    expect(label.closest("button")).toHaveClass("text-control");
    expect(label).not.toHaveClass("text-caption");
    expect(within(region).getByText("Research Persona")).toBeInTheDocument();
    expect(within(region).getAllByText("openai:gpt-4.1-mini")).toHaveLength(2);
    expect(
      within(region).getAllByText("Model tools").length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      within(region).getByText("Model · openai:gpt-4.1-mini"),
    ).toBeInTheDocument();
  });

  it("names the section from its heading and wraps the model when expanded", () => {
    const model = "long-model-".repeat(20) + " (Local)"
    render(<PlaygroundCompositionPreview summary={summary({ settingsScopeLabel: model })} defaultOpen={false} />)
    const region = screen.getByRole("region", { name: "Request preview" })
    const heading = within(region).getByRole("heading", { name: "Request preview" })
    expect(heading.id).not.toBe("")
    expect(region).toHaveAttribute("aria-labelledby", heading.id)
    expect(within(region).queryByText(model, { exact: false })).toBeNull()
    fireEvent.click(within(region).getByRole("button", { name: "Expand Request preview" }))
    const label = within(region).getByText(model, { exact: false })
    expect(label).not.toHaveClass("truncate")
    expect(label).toHaveClass("[overflow-wrap:anywhere]")
  })

  it("keeps composition/status rows visible in the closed summary", () => {
    render(
      <PlaygroundCompositionPreview
        summary={summary({
          entries: [
            {
              id: "composition-loading",
              kind: "composition",
              label: "Context preview",
              title: "Context preview loading",
              detail: "Checking the next message stack.",
              state: "loading",
            },
          ],
        })}
      />,
    );

    const region = screen.getByRole("region", {
      name: "Request preview",
    });

    expect(within(region).getByText("Context preview")).toBeInTheDocument();
    expect(
      within(region).getByText("Context preview loading"),
    ).toBeInTheDocument();
    expect(within(region).getByText("Loading")).toBeInTheDocument();
  });

  it("keeps detailed context stack and footprint behind a disclosure", () => {
    render(<PlaygroundCompositionPreview summary={summary()} />);

    expect(screen.queryByText("Launch notes")).not.toBeInTheDocument();

    const toggle = screen.getByRole("button", { name: "Show request details" });
    expect(toggle).toHaveClass("min-h-11", "sm:min-h-8", "rounded-lg", "text-control");
    expect(screen.getByRole("button", { name: "Collapse Request preview" })).toHaveClass(
      "h-11", "w-11", "sm:h-8", "sm:w-8", "rounded-lg",
    );
    fireEvent.click(toggle);

    expect(screen.getByText("Message context")).toHaveClass("text-label");
    expect(screen.getByText("Request counts")).toHaveClass("text-label");
    expect(screen.getByText("Launch notes")).toHaveClass("text-body");
    expect(
      screen.getByText("1 provider message").closest(".text-caption"),
    ).toBeInTheDocument();
    expect(screen.getByText("1 preview section")).toBeInTheDocument();
    expect(screen.getByText("1 context piece")).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: "Hide request details" }),
    );

    expect(screen.queryByText("Launch notes")).not.toBeInTheDocument();
  });

  it("labels degraded and unavailable rows without presenting them as ready", () => {
    render(
      <PlaygroundCompositionPreview
        summary={summary({
          overallState: "degraded",
          entries: [
            {
              id: "model",
              kind: "model",
              label: "Model",
              title: "openai:gpt-4.1-mini",
              detail: null,
              state: "active",
            },
            {
              id: "tools",
              kind: "tools",
              label: "Model tools",
              title: "Tools unavailable",
              detail: "Model tools unavailable",
              state: "unavailable",
            },
          ],
          contextStack: [
            {
              id: "tools",
              kind: "tools",
              label: "Model tools",
              title: "Tools unavailable",
              detail: "Model tools unavailable",
              state: "unavailable",
            },
          ],
        })}
      />,
    );

    expect(screen.getByText("Degraded")).toBeInTheDocument();
    expect(screen.getByText("Tools unavailable")).toBeInTheDocument();
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.queryByText("Preview ready")).not.toBeInTheDocument();
  });

  it("uses the design-system empty state label for absent composition rows", () => {
    render(
      <PlaygroundCompositionPreview
        summary={summary({
          overallState: "unavailable",
          settingsScopeLabel: null,
          entries: [
            {
              id: "prompt",
              kind: "prompt",
              label: "Prompt",
              title: "No prompt selected",
              detail: "No system prompt will be added.",
              state: "disabled",
            },
            {
              id: "assistant",
              kind: "assistant",
              label: "Assistant",
              title: "No assistant attached to next message",
              detail: "No persona or character will shape replies.",
              state: "disabled",
            },
            {
              id: "settings",
              kind: "settings",
              label: "Model settings",
              title: "Default model settings",
              detail: null,
              state: "disabled",
            },
          ],
          contextStack: [],
        })}
      />,
    );

    expect(screen.getAllByText("Empty")).toHaveLength(3);
    expect(screen.queryByText("Disabled")).not.toBeInTheDocument();
  });
  it("shows an unknown footprint and selection labels without claiming request readiness", () => {
    render(
      <PlaygroundCompositionPreview
        summary={summary({
          overallState: "planned",
          footprint: {
            providerMessageCount: null,
            previewSectionCount: null,
            contextPieceCount: null,
            warningCount: null,
            readiness: "unavailable",
          },
        })}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Show request details" }),
    );
    expect(screen.getByText("Not previewed")).toBeInTheDocument();
    expect(screen.queryByText("0 provider messages")).not.toBeInTheDocument();
    expect(screen.queryByText("Active")).not.toBeInTheDocument();
  });
});
