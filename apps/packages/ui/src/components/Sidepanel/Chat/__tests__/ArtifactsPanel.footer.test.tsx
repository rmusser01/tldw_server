// @vitest-environment jsdom
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import React from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ArtifactsPanel } from "../ArtifactsPanel"
import { useArtifactsStore, type ArtifactItem } from "@/store/artifacts"

// XS-18: in a 420px side panel the footer actions must wrap instead of
// running off-screen, and it must not offer a "Run" that can never run.

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue: string; [name: string]: unknown }) =>
      typeof fallback === "string" ? fallback :
        fallback?.defaultValue.replace(/\{\{(\w+)\}\}/g, (_, name) => String(fallback[name])) ?? key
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
    activeDocumentId: null,
    documents: {},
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

  it.each(["Enter", "Escape"])("retains focus through rename and %s without intercepting composition", key => {
    useArtifactsStore.getState().openArtifact(codeArtifact)
    render(<ArtifactsPanel />)
    const rename = screen.getByTestId("canvas-rename-trigger")
    expect(rename).toHaveClass("size-7", "shrink-0")
    rename.focus()
    fireEvent.click(rename)
    const field = screen.getByRole("textbox", { name: "Canvas document title" })
    expect(field).toHaveFocus()
    expect(field).toHaveValue("Script")
    fireEvent.change(field, { target: { value: "Report" } })
    fireEvent.keyDown(field, { key, isComposing: true })
    fireEvent.keyDown(field, { key, keyCode: 229 })
    expect(field).toHaveFocus()
    fireEvent.keyDown(field, { key })
    expect(screen.getByRole("button", { name: "Rename artifact" })).toHaveFocus()
    expect(screen.getByText(key === "Enter" ? "Report" : "Script")).toBeVisible()
  })

  it.each(["Cancel", "Save new revision"])("returns focus to Edit after %s", action => {
    useArtifactsStore.getState().openArtifact(codeArtifact)
    render(<ArtifactsPanel />)
    const edit = screen.getByRole("button", { name: "Edit" })
    edit.focus()
    fireEvent.click(edit)
    const field = screen.getByRole("textbox", { name: "Source" })
    expect(field).toHaveFocus()
    fireEvent.change(field, { target: { value: "print(123)" } })
    fireEvent.click(screen.getByRole("button", { name: action }))
    expect(screen.getByRole("button", { name: "Edit" })).toHaveFocus()
    expect(useArtifactsStore.getState().active?.content).toBe(action === "Cancel" ? codeArtifact.content : "print(123)")
  })

  it("leaves focus on revision navigation when a different revision closes the editor", () => {
    const store = useArtifactsStore.getState()
    store.openArtifact(codeArtifact)
    store.createRevision(codeArtifact.id, { content: "print(2)" })
    render(<ArtifactsPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    const revisions = screen.getByRole<HTMLSelectElement>("combobox", { name: "Select revision" })
    revisions.focus()
    fireEvent.change(revisions, { target: { value: revisions.options[0].value } })
    expect(screen.queryByRole("textbox", { name: "Source" })).toBeNull()
    expect(revisions).toHaveFocus()
  })

  it.each(["revision", "close", "retry"])("ignores a pending copy superseded by %s", async (change) => {
    const store = useArtifactsStore.getState()
    store.openArtifact(codeArtifact)
    let settle!: (success: boolean) => void
    const pending = new Promise<void>((resolve, reject) => {
      settle = success => success ? resolve() : reject(new Error("Denied"))
    })
    const writeText = vi.fn().mockReturnValueOnce(pending).mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    render(<LiveAnnouncer><ArtifactsPanel /></LiveAnnouncer>)
    const copy = screen.getByRole("button", { name: "Copy" })
    copy.focus()
    fireEvent.click(copy)
    expect(writeText).toHaveBeenCalledWith(codeArtifact.content)
    const polite = screen.getByTestId("live-announcer-polite")
    const urgent = screen.getByTestId("live-announcer-assertive")
    expect(polite).toBeEmptyDOMElement()
    if (change === "retry") {
      fireEvent.click(copy)
      await within(polite).findByText("Copied")
    } else if (change === "close") {
      act(() => store.closeArtifact())
    } else {
      act(() => {
        expect(store.createRevision(codeArtifact.id, { content: "print(2)" }).ok).toBe(true)
      })
    }
    await act(async () => { settle(change === "revision") })
    expect(urgent).toBeEmptyDOMElement()
    if (change !== "retry") expect(polite).toBeEmptyDOMElement()
    if (change === "close") return
    if (change === "revision") {
      fireEvent.click(copy)
      await within(polite).findByText("Copied")
      expect(writeText).toHaveBeenLastCalledWith("print(2)")
    }
    expect(polite.children).toHaveLength(1)
    expect(copy).toHaveFocus()
    expect(copy).toHaveAccessibleName("Copy")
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

  it("keeps column labels and source CSV in sync when a table revision changes", async () => {
    const store = useArtifactsStore.getState()
    store.openArtifact(tableArtifact)
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    render(<ArtifactsPanel />)
    const table = screen.getByRole("table")
    expect(table).toHaveAttribute("data-stackable")
    expect(table).toHaveClass("markdown-table")
    expect(screen.getByRole("columnheader", { name: "Pros" })).toHaveAttribute("scope", "col")
    expect(screen.getByRole("cell", { name: "Fast" })).toHaveAttribute("data-column-label", "Pros")
    const csv = "Name,,Cost\nA,Fast,10"
    act(() => {
      store.createRevision(tableArtifact.id, {
        content: csv,
        table: { headers: ["Name", "", "Cost"], rows: [["A", "Fast", "10"]] }
      })
    })
    const region = screen.getByRole("region", { name: "Table: Name, Column 2, Cost" })
    expect(region).toHaveClass("markdown-table-scroll-region")
    expect(within(region).getByRole("columnheader", { name: "Column 2" })).toBeEmptyDOMElement()
    expect(within(region).getByRole("cell", { name: "Fast" })).toHaveAttribute("data-column-label", "Column 2")
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Copy" })) })
    expect(writeText).toHaveBeenCalledWith(csv)
  })

  it("preserves keyboard scrolling without incorrect labels for uneven rows", () => {
    useArtifactsStore.getState().openArtifact({
      ...tableArtifact,
      table: { headers: ["Name", "Value"], rows: [["A"], ["B", "10"]] }
    })
    render(<ArtifactsPanel />)
    const region = screen.getByRole("region", { name: "Table: Name, Value" })
    expect(region).toHaveAttribute("tabindex", "0")
    region.focus()
    expect(region).toHaveFocus()
    expect(within(region).getByRole("table")).not.toHaveAttribute("data-stackable")
    expect(within(region).getByRole("cell", { name: "10" })).not.toHaveAttribute("data-column-label")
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
