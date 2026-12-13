// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { SavedRolePlaySetupsPanel } from "../SavedRolePlaySetupsPanel"
import {
  createStartupTemplateBundle,
  type StartupTemplateBundle
} from "../startup-template-bundles"

const makeSetup = (
  name: string,
  identityName: string,
  kind: "character" | "persona" = "character"
) =>
  createStartupTemplateBundle({
    name,
    source: "role-play-setup",
    selectedModel: null,
    systemPrompt: "",
    rolePlay: {
      source: "role-play-setup",
      identity: { kind, id: "setup-identity", name: identityName },
      behavior: null,
      scene: null,
      generation: null,
      context: null
    }
  })

const panelProps = (setups: StartupTemplateBundle[]) => ({
  setups,
  draftName: "",
  nameFallback: "New setup",
  onDraftNameChange: vi.fn(),
  onSaveCurrent: vi.fn(),
  onPreviewSetup: vi.fn(),
  onApplySetup: vi.fn(),
  onRenameSetup: vi.fn(),
  onDeleteSetup: vi.fn(),
  t: (key: string, fallback?: string, values?: { name: string }) =>
    (fallback ?? key).replace("{{name}}", values?.name ?? "")
})

describe("SavedRolePlaySetupsPanel typography", () => {
  it("uses shared roles for a saved setup summary and its delete confirmation", () => {
    render(
      <SavedRolePlaySetupsPanel {...panelProps([makeSetup("Scout setup", "Scout")])} />
    )

    const item = screen.getByRole("listitem", {
      name: /^Scout setup (?:role-play )?setup$/
    })
    expect(within(item).getByText("Scout setup")).toHaveClass("text-body")
    expect(
      within(item).getByText("Character: Scout").closest(".text-caption")
    ).toBeInTheDocument()

    fireEvent.click(
      within(item).getByRole("button", { name: "Delete Scout setup" })
    )
    expect(within(item).getByRole("alert")).toHaveClass("text-caption")
  })

  it("uses shared roles for the panel heading and empty guidance", () => {
    render(<SavedRolePlaySetupsPanel {...panelProps([])} />)

    expect(
      screen.getByRole("heading", { name: /^Saved (?:role-play )?setups$/ })
    ).toHaveClass("text-body")
    expect(screen.getByText(/^No saved (?:role-play )?setups yet\.$/)).toHaveClass(
      "text-caption"
    )
  })
})
