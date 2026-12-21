import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"

// One test per file: the gated chunk loads only once per module registry.
const { askNotes, chunk } = vi.hoisted(() => {
  let release = () => {}
  const ready = new Promise<void>((resolve) => { release = resolve })
  return { askNotes: vi.fn(), chunk: { ready, release: () => release() } }
})
vi.mock("@/services/notes-ask", async () => ({
  ...(await vi.importActual<typeof import("@/services/notes-ask")>("@/services/notes-ask")),
  askNotes
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? _key
  })
}))
vi.mock("@/components/Common/MarkdownPreview", async () => {
  await chunk.ready
  return { MarkdownPreview: ({ content }: { content: string }) => <div data-testid="md">{content}</div> }
})

import { NotesAskPanel } from "../NotesAskPanel"

// The plain-text stand-in shown while the preview chunk loads must not be
// announced, or screen readers hear the answer twice.
it("announces the answer once, after the preview chunk loads", async () => {
  askNotes.mockResolvedValue({ answer: "Ferns need shade.", sources: [] })
  render(<NotesAskPanel noteId="n1" isOnline onInsert={vi.fn()} onOpenInChat={vi.fn()} />)
  const live = screen.getByTestId("notes-ask-live")
  fireEvent.change(screen.getByLabelText("Ask about your notes"), { target: { value: "Light?" } })
  fireEvent.click(screen.getByRole("button", { name: "Ask" }))

  const fallback = await screen.findByText("Ferns need shade.")
  expect(live).not.toContainElement(fallback)
  expect(live).not.toBeVisible()

  await act(async () => {
    chunk.release()
    await chunk.ready
  })
  expect(await screen.findByTestId("md")).toHaveTextContent("Ferns need shade.")
  expect(live).toBeVisible()
  expect(live).toContainElement(screen.getByTestId("notes-ask-answer"))
})
