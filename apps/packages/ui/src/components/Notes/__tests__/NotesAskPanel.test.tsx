import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const { askNotes } = vi.hoisted(() => ({ askNotes: vi.fn() }))
vi.mock("@/services/notes-ask", async () => ({
  ...(await vi.importActual<typeof import("@/services/notes-ask")>("@/services/notes-ask")),
  askNotes
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, options?: { defaultValue?: string; [k: string]: unknown }) =>
      (options?.defaultValue ?? _key).replace(/\{\{(\w+)\}\}/g, (_m, name) => String(options?.[name] ?? ""))
  })
}))
vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: ({ content }: { content: string }) => <div data-testid="md">{content}</div>
}))

import { NotesAskPanel } from "../NotesAskPanel"

const answer = {
  answer: "Ferns need shade [1].",
  sources: [{ index: 1, noteId: "n2", title: "Ferns", excerpt: "…" }]
}
const setup = (props: Partial<React.ComponentProps<typeof NotesAskPanel>> = {}) => {
  const onInsert = vi.fn()
  const onOpenNote = vi.fn()
  render(
    <NotesAskPanel noteId="n1" isOnline onInsert={onInsert} onOpenInChat={vi.fn()} onOpenNote={onOpenNote} {...props} />
  )
  return { onInsert, onOpenNote }
}
const ask = (text: string) => {
  fireEvent.change(screen.getByLabelText("Ask about your notes"), { target: { value: text } })
  fireEvent.click(screen.getByRole("button", { name: "Ask" }))
}

describe("NotesAskPanel", () => {
  beforeEach(() => {
    askNotes.mockReset().mockResolvedValue(answer)
  })

  it("shows the answer with a link to the cited note", async () => {
    setup()
    ask("Light?")
    expect(await screen.findByTestId("md")).toHaveTextContent("Ferns need shade [1].")
    expect(screen.getByRole("link", { name: "Ferns" })).toHaveAttribute("href", "/notes?note=n2")
    expect(askNotes).toHaveBeenCalledWith("Light?", { kind: "note", noteId: "n1" }, expect.anything())
  })

  it("opens a cited note on a plain click only", async () => {
    const { onOpenNote } = setup()
    ask("Light?")
    const link = await screen.findByRole("link", { name: "Ferns" })
    fireEvent.click(link, { ctrlKey: true })
    expect(onOpenNote).not.toHaveBeenCalled()
    fireEvent.click(link)
    expect(onOpenNote).toHaveBeenCalledWith("n2")
  })

  it("inserts the formatted answer", async () => {
    const { onInsert } = setup()
    ask("Light?")
    fireEvent.click(await screen.findByRole("button", { name: "Insert answer" }))
    expect(onInsert).toHaveBeenCalledWith("**Q:** Light?\n\nFerns need shade [1].\n\nSources: [1] [[id:n2]]")
  })

  it("says what failed, offers Retry and keeps the question", async () => {
    askNotes.mockRejectedValueOnce(new Error("boom"))
    setup()
    ask("Light?")
    expect(await screen.findByText(/Couldn't get an answer: boom/)).toBeInTheDocument()
    expect(screen.getByLabelText("Ask about your notes")).toHaveValue("Light?")
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByTestId("md")).toBeInTheDocument()
  })

  // #59: a radio group moves with the arrow keys, like any other.
  it("moves the scope with the arrow keys", async () => {
    setup()
    const thisNote = screen.getByRole("radio", { name: "This note" })
    expect(thisNote).toBeChecked()
    fireEvent.keyDown(thisNote, { key: "ArrowRight" })
    expect(screen.getByRole("radio", { name: "All notes" })).toBeChecked()
    ask("Light?")
    await waitFor(() => expect(askNotes).toHaveBeenCalledWith("Light?", { kind: "all" }, expect.anything()))
  })

  it("announces the answer in a polite live region", async () => {
    setup()
    const live = screen.getByTestId("notes-ask-live")
    expect(live).toHaveAttribute("aria-live", "polite")
    ask("Light?")
    expect(live).toContainElement(await screen.findByTestId("notes-ask-answer"))
  })

  it("keeps its controls at 44 px below sm", () => {
    setup()
    expect(screen.getByRole("button", { name: "Ask" }).className).toContain("min-h-[44px]")
    expect(screen.getByRole("button", { name: "Open in Chat" }).className).toContain("min-h-[44px]")
    expect(screen.getByRole("radio", { name: "This note" }).closest("label")?.className).toContain("min-h-[44px]")
  })

  // #64: a failed account check is an error the user can retry, never a silent reset.
  it("shows a retryable error when the account check fails", async () => {
    askNotes.mockRejectedValueOnce(Object.assign(new Error("raw"), { code: "owner_check_failed" }))
    setup()
    ask("Light?")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't get an answer: Your account could not be confirmed."
    )
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByTestId("md")).toBeInTheDocument()
  })

  it("shows translated copy when no answer comes back", async () => {
    askNotes.mockRejectedValueOnce(Object.assign(new Error("raw"), { code: "no_answer" }))
    setup()
    ask("Light?")
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Couldn't get an answer: No answer came back.")
    expect(alert).not.toHaveTextContent("raw")
  })

  // Ruling 26 (M5): Ask reads the saved note, so say when the screen is ahead of it.
  it("says unsaved edits are not included while asking about this note", () => {
    const hint = "Your latest edits aren't saved yet, so Ask won't see them."
    const view = render(
      <NotesAskPanel noteId="n1" isOnline isDirty onInsert={vi.fn()} onOpenInChat={vi.fn()} />
    )
    expect(screen.getByText(hint)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("radio", { name: "All notes" }))
    expect(screen.queryByText(hint)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("radio", { name: "This note" }))
    view.rerender(<NotesAskPanel noteId="n1" isOnline isDirty={false} onInsert={vi.fn()} onOpenInChat={vi.fn()} />)
    expect(screen.queryByText(hint)).not.toBeInTheDocument()
  })

  it("disables Ask offline", () => {
    setup({ isOnline: false })
    expect(screen.getByText("Asking needs a connection.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled()
  })

  it("aborts on a note switch and shows nothing from the late answer or an abort", async () => {
    let signal: AbortSignal | undefined
    let resolve: (value: typeof answer) => void = () => {}
    askNotes.mockImplementationOnce((_q, _s, options) => {
      signal = options.signal
      return new Promise((r) => { resolve = r })
    })
    const view = render(<NotesAskPanel noteId="n1" isOnline onInsert={vi.fn()} onOpenInChat={vi.fn()} />)
    ask("Light?")
    view.rerender(<NotesAskPanel noteId="n3" isOnline onInsert={vi.fn()} onOpenInChat={vi.fn()} />)
    expect(signal?.aborted).toBe(true)
    resolve(answer)
    await waitFor(() => expect(screen.queryByTestId("md")).not.toBeInTheDocument())
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("aborts the earlier request when asked again", async () => {
    const signals: AbortSignal[] = []
    askNotes.mockImplementation((_q, _s, options) => {
      signals.push(options.signal)
      return new Promise(() => {})
    })
    setup()
    ask("One?")
    fireEvent.click(screen.getByRole("button", { name: "Asking…" }))
    expect(signals).toHaveLength(2)
    expect(signals[0].aborted).toBe(true)
    expect(signals[1].aborted).toBe(false)
  })
})
