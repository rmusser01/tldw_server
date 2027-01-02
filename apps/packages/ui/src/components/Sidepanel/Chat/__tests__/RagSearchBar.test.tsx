import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { RagSearchBar } from "../RagSearchBar"

const { ragSearch, optionState } = vi.hoisted(() => ({
  ragSearch: vi.fn(),
  optionState: {
    ragPinnedResults: [],
    setRagPinnedResults: vi.fn(),
    setRagSearchMode: vi.fn(),
    setRagTopK: vi.fn(),
    setRagEnableGeneration: vi.fn(),
    setRagEnableCitations: vi.fn(),
    setRagSources: vi.fn(),
    setRagAdvancedOptions: vi.fn()
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, value?: string | { defaultValue?: string }) =>
      typeof value === "string" ? value : value?.defaultValue ?? key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: function useStorage<T>(_key: string, initialValue: T) {
    return React.useState(initialValue)
  }
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: typeof optionState) => unknown) =>
    selector(optionState)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { initialize: vi.fn().mockResolvedValue(undefined), ragSearch }
}))

vi.mock("@/components/Knowledge/hooks", () => ({
  withFullMediaTextIfAvailable: vi.fn(async (result: unknown) => result)
}))

describe("RagSearchBar input ownership", () => {
  const props = { onInsert: vi.fn(), onAsk: vi.fn() }
  let frames: Map<number, FrameRequestCallback>
  let nextFrame: number

  const flushFrames = () => {
    const pending = [...frames.values()]
    frames.clear()
    act(() => pending.forEach((callback) => callback(0)))
  }

  beforeEach(() => {
    ragSearch.mockReset().mockResolvedValue({ results: [] })
    frames = new Map()
    nextFrame = 0
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      frames.set(++nextFrame, callback)
      return nextFrame
    })
    vi.stubGlobal("cancelAnimationFrame", (id: number) => frames.delete(id))
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("lets readers dismiss the search hint without closing the panel", () => {
    render(<RagSearchBar {...props} open />)
    const hint = screen.getByText(/Search your knowledge base and insert results/)
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    expect(hint).not.toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Search query" })).toBeVisible()
  })

  it("focuses the query input after opening and reopening the panel", () => {
    const { rerender } = render(<RagSearchBar {...props} open={false} />)
    rerender(<RagSearchBar {...props} open />)
    flushFrames()
    expect(screen.getByRole("textbox", { name: "Search query" })).toHaveFocus()

    rerender(<RagSearchBar {...props} open={false} />)
    rerender(<RagSearchBar {...props} open />)
    flushFrames()
    expect(screen.getByRole("textbox", { name: "Search query" })).toHaveFocus()
  })

  it("leaves focus alone when autofocus is disabled", () => {
    render(<RagSearchBar {...props} open autoFocus={false} />)
    flushFrames()
    expect(screen.getByRole("textbox", { name: "Search query" })).not.toHaveFocus()
  })

  it("cancels pending input focus when autofocus is disabled", () => {
    const { rerender } = render(<RagSearchBar {...props} open />)
    const input = screen.getByRole("textbox", { name: "Search query" })
    const focus = vi.spyOn(input, "focus")
    rerender(<RagSearchBar {...props} open autoFocus={false} />)
    flushFrames()
    expect(focus).not.toHaveBeenCalled()
  })

  it("formats multiline matches without changing pinned content", async () => {
    vi.unstubAllGlobals()
    const content = "# Example\n\n**Orbital** mechanics"
    ragSearch.mockResolvedValueOnce({ results: [{ content, metadata: { title: "Space" } }] })
    render(<RagSearchBar {...props} open autoFocus={false} />)
    const input = screen.getByRole("textbox", { name: "Search query" })
    fireEvent.change(input, { target: { value: "orbital" } })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter", charCode: 13 })
    const pin = await screen.findByRole("button", { name: "Pin" })
    const match = screen.getByText("Orbital", { selector: "mark" })
    expect(match.parentElement).toHaveTextContent(/^Example Orbital mechanics$/)
    fireEvent.click(pin)
    expect(optionState.setRagPinnedResults).toHaveBeenCalledWith([expect.objectContaining({ snippet: content })])
  })

  it.each(["result", "preview"])("supports keyboard copying from the %s", async (surface) => {
    vi.unstubAllGlobals()
    const user = userEvent.setup()
    ragSearch.mockResolvedValueOnce({
      results: [{ content: "Orbital mechanics", metadata: { title: "Space" } }]
    })
    render(<LiveAnnouncer><RagSearchBar {...props} open autoFocus={false} /></LiveAnnouncer>)
    const input = screen.getByRole("textbox", { name: "Search query" })
    fireEvent.change(input, { target: { value: "orbit" } })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter", charCode: 13 })
    const preview = await screen.findByRole("button", { name: "Preview" })
    if (surface === "preview") await user.click(preview)
    const scope = surface === "preview" ? within(await screen.findByRole("dialog")) : screen
    const copy = scope.getByRole("button", { name: "Copy" })
    expect(copy).toHaveAttribute("aria-haspopup", "menu")
    copy.focus()
    await user.keyboard("{Enter}")
    const first = await screen.findByRole("menuitem", { name: "Copy as Markdown" })
    await waitFor(() => expect(first).toHaveFocus())
    if (surface === "preview") expect(first.closest('[role="dialog"]')).toBe(copy.closest('[role="dialog"]'))
    expect(copy).toHaveAttribute("aria-expanded", "true")
    await user.keyboard("{Escape}")
    expect(copy).toHaveFocus()
    expect(copy).toHaveAttribute("aria-expanded", "false")
    await user.keyboard("{Enter}")
    const text = await screen.findByRole("menuitem", { name: "Copy as text" })
    text.focus()
    fireEvent.keyDown(text, { key: "Enter", keyCode: 13 })
    expect(await navigator.clipboard.readText()).toBe("Space\n\nOrbital mechanics")
    const polite = screen.getByTestId("live-announcer-polite")
    const urgent = screen.getByTestId("live-announcer-assertive")
    await waitFor(() => expect(polite).toHaveTextContent(/^Copied$/))
    expect(copy).toHaveFocus()

    const markdown = async () => {
      await user.keyboard("{Enter}")
      const item = await screen.findByRole("menuitem", { name: "Copy as Markdown" })
      await waitFor(() => expect(item).toHaveFocus())
      fireEvent.keyDown(item, { key: "Enter", keyCode: 13 })
      expect(copy).toHaveFocus()
    }
    const write = vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("private detail"))
    try {
      await markdown()
      await waitFor(() => expect(urgent).toHaveTextContent(/Couldn't copy.*Select the text/))
      expect(urgent).not.toHaveTextContent("private detail")
      expect(polite.children).toHaveLength(1)
      await markdown()
      expect(await navigator.clipboard.readText()).toBe("**Space**\n\nOrbital mechanics")
      await waitFor(() => expect(polite.children).toHaveLength(2))
    } finally {
      write.mockRestore()
    }
  })

  it("submits the edited query and filters through the search state hook", async () => {
    render(<RagSearchBar {...props} open autoFocus={false} />)
    const input = screen.getByRole("textbox", { name: "Search query" })
    fireEvent.change(input, { target: { value: "  orbital mechanics  " } })
    fireEvent.change(screen.getByRole("textbox", { name: "Keyword filter" }), {
      target: { value: "space" }
    })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter", charCode: 13 })

    await waitFor(() => expect(ragSearch).toHaveBeenCalledWith(
      "orbital mechanics",
      expect.objectContaining({ keyword_filter: "space" })
    ))
  })
})
