// @vitest-environment jsdom
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ArtifactsPanel } from "../ArtifactsPanel"
import { useArtifactsStore, type ArtifactItem } from "@/store/artifacts"

// XS-18: in a 420px side panel the footer actions must wrap instead of
// running off-screen, and it must not offer a "Run" that can never run.

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback || _key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue, vi.fn()]
}))

vi.mock("antd", () => ({
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  message: { error: vi.fn(), success: vi.fn() }
}))

vi.mock("wxt/browser", () => ({
  browser: {
    runtime: { getURL: vi.fn((path: string) => path) },
    tabs: { create: vi.fn() }
  }
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: any) => unknown) =>
    selector({ serverChatId: "chat-1", serverChatTitle: "Chat title" })
}))

const tableArtifact: ArtifactItem = {
  id: "table-abc",
  title: "Option",
  content: "Option,Pros,Cons\nA,Fast,Less flexible",
  language: "csv",
  kind: "table",
  table: { headers: ["Option", "Pros", "Cons"], rows: [["A", "Fast", "Less flexible"]] }
}

const codeArtifact: ArtifactItem = {
  id: "code-abc",
  title: "Script",
  content: "print('hi')",
  language: "python",
  kind: "code",
  lineCount: 1
}

const resetArtifactsStore = () => {
  useArtifactsStore.setState((state) => ({
    ...state,
    active: null,
    isOpen: false,
    isPinned: false,
    history: [],
    unreadCount: 0
  }))
}

describe("ArtifactsPanel footer at side-panel widths (XS-18)", () => {
  beforeEach(resetArtifactsStore)
  afterEach(() => {
    vi.unstubAllGlobals()
    document.body.innerHTML = ""
    resetArtifactsStore()
  })

  it("opens the rename field from a compact icon button", () => {
    useArtifactsStore.getState().openArtifact(codeArtifact)
    render(<ArtifactsPanel />)
    const rename = screen.getByTestId("canvas-rename-trigger")
    expect(rename).toHaveClass("size-7", "shrink-0")
    fireEvent.click(rename)
    expect(screen.getByTestId("canvas-rename-input")).toHaveValue("Script")
  })

  it("announces a failed copy when the clipboard is unavailable", async () => {
    useArtifactsStore.getState().openArtifact(codeArtifact)
    vi.stubGlobal("navigator", { clipboard: undefined })
    render(<LiveAnnouncer><ArtifactsPanel /></LiveAnnouncer>)
    fireEvent.click(screen.getByRole("button", { name: "Copy" }))
    expect(await within(screen.getByTestId("live-announcer-assertive")).findByText("Failed to copy")).toBeVisible()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
    expect(screen.getByRole("button", { name: "Copy" })).toBeEnabled()
  })

  it.each([
    ["table", tableArtifact],
    ["code", codeArtifact]
  ] as const)("does not offer a Run action that can never run (%s)", (_kind, artifact) => {
    useArtifactsStore.getState().openArtifact(artifact)
    render(<ArtifactsPanel />)
    expect(screen.queryByRole("button", { name: /run/i })).not.toBeInTheDocument()
    expect(screen.queryByText("Run (N/A)")).not.toBeInTheDocument()
  })

  it("exposes artifact source as code with a decorative gutter", () => {
    useArtifactsStore.getState().openArtifact(codeArtifact)
    render(<ArtifactsPanel />)

    const code = screen.getByRole("code")
    expect(code).toHaveTextContent(codeArtifact.content)
    expect(within(code).getByText("1")).toHaveAttribute("aria-hidden", "true")
  })

  it("lets the table actions wrap onto more lines instead of overflowing", () => {
    useArtifactsStore.getState().openArtifact(tableArtifact)
    render(<ArtifactsPanel />)
    const actions = screen.getByRole("group", { name: "Artifact actions" })
    expect(screen.getByText("Artifact")).toHaveClass("text-label", "uppercase")
    expect(screen.getByTestId("canvas-local-provenance-chip")).toHaveClass("text-caption")
    expect(screen.getByRole("columnheader", { name: "Pros" })).toHaveClass("text-caption")
    expect(screen.getByTestId("canvas-revision-select")).toHaveClass("text-control", "max-w-full", "rounded-lg")
    expect(actions).toHaveClass("flex-wrap")
    for (const name of ["Jump to source", "Copy", "Download", "Save to Data Tables"]) {
      expect(within(actions).getByText(name)).toBeInTheDocument()
    }
  })
})
