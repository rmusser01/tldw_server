import { describe, it, expect, beforeEach, afterEach, vi } from "vitest"
import { act, render, screen, cleanup, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createRef, type ReactNode } from "react"
import { DocumentTabBar } from "../DocumentTabBar"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import type { OpenDocument } from "../types"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: string) => defaultValue || _key
  })
}))

vi.mock("antd", () => ({
  Tooltip: ({ children }: { children: ReactNode }) => <>{children}</>
}))

describe("DocumentTabBar accessibility", () => {
  const openDocuments: OpenDocument[] = [
    { id: 1, title: "First Doc", type: "pdf" },
    { id: 2, title: "Second Doc", type: "epub" },
    { id: 3, title: "Third Doc", type: "pdf" }
  ]

  beforeEach(() => {
    useDocumentWorkspaceStore.setState({ openDocuments, activeDocumentId: 1 })
    if (!Element.prototype.scrollIntoView) {
      Element.prototype.scrollIntoView = vi.fn()
    }
  })

  afterEach(() => {
    cleanup()
    useDocumentWorkspaceStore.getState().reset()
    vi.clearAllMocks()
  })

  it("keeps the open button outside the tablist", () => {
    render(<DocumentTabBar onOpenPicker={vi.fn()} />)

    const tablist = screen.getByRole("tablist", { name: "Open documents" })
    const openButton = screen.getByRole("button", { name: "Open document" })

    expect(within(tablist).getAllByRole("tab")).toHaveLength(openDocuments.length)
    expect(tablist.contains(openButton)).toBe(false)
  })

  it("moves focus and selection together, including wrapping at the ends", async () => {
    const user = userEvent.setup()
    render(<DocumentTabBar />)
    const tabs = screen.getAllByRole("tab")
    tabs[0].focus()
    for (const [key, index] of [
      ["{ArrowLeft}", 2], ["{Home}", 0], ["{ArrowRight}", 1],
      ["{Enter}", 1], [" ", 1], ["{End}", 2], ["{ArrowRight}", 0]
    ] as const) {
      await user.keyboard(key)
      expect(tabs[index]).toHaveFocus()
      expect(screen.getByRole("tab", { selected: true })).toBe(tabs[index])
      expect(tabs.map(tab => tab.tabIndex)).toEqual(tabs.map((_, i) => i === index ? 0 : -1))
    }
  })

  it("closes the named document with the keyboard or pointer and returns focus to the active tab", async () => {
    const user = userEvent.setup()
    render(<DocumentTabBar />)
    const close = screen.getByRole("button", { name: "Close Second Doc" })
    close.focus()
    await user.keyboard("{End}")
    expect(screen.getByRole("tab", { selected: true })).toHaveAccessibleName("First Doc")
    await user.keyboard("{Enter}")
    expect(screen.queryByRole("tab", { name: "Second Doc" })).toBeNull()
    expect(screen.getByRole("tab", { name: "First Doc" })).toHaveFocus()
    await user.click(screen.getByRole("button", { name: "Close First Doc" }))
    expect(screen.getByRole("tab", { name: "Third Doc", selected: true })).toHaveFocus()
  })

  it("waits for a confirmed close before moving focus to the persistent Open button", async () => {
    const user = userEvent.setup()
    useDocumentWorkspaceStore.setState({ openDocuments: openDocuments.slice(0, 1) })
    const openButtonRef = createRef<HTMLButtonElement>()
    render(<>
      <button ref={openButtonRef}>Open document</button>
      <DocumentTabBar onCloseDocument={() => {}} openButtonRef={openButtonRef} />
    </>)
    const close = screen.getByRole("button", { name: "Close First Doc" })
    close.focus()
    await user.keyboard(" ")
    expect(close).toHaveFocus()
    act(() => useDocumentWorkspaceStore.getState().closeDocument(1))
    expect(screen.getByRole("button", { name: "Open document" })).toHaveFocus()
  })
})
