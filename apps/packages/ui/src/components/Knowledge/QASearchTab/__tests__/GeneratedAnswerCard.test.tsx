import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { GeneratedAnswerCard } from "../GeneratedAnswerCard"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback ?? _key
  })
}))

describe("GeneratedAnswerCard", () => {
  it("waits for a confirmed copy, exposes failure and clears feedback on replacement", async () => {
    let complete!: () => void
    const pending = new Promise<void>((resolve) => { complete = resolve })
    const onCopy = vi.fn().mockReturnValueOnce(pending).mockRejectedValueOnce(new Error("private"))
    const card = (answer: string) => <GeneratedAnswerCard answer={answer} onCopy={onCopy} onInsert={vi.fn()} />
    const { rerender } = render(card("First"))
    const copy = screen.getByRole("button", { name: /Copy/ })
    fireEvent.click(copy)
    expect(screen.queryByText("Copied")).toBeNull()
    await act(async () => { complete(); await pending })
    expect(screen.getByRole("status")).toHaveTextContent("Copied")
    await act(async () => { fireEvent.click(copy) })
    expect(screen.getByRole("status")).toHaveTextContent("Couldn't copy")
    expect(screen.getByRole("status")).toHaveTextContent("Ctrl+C")
    expect(screen.queryByText(/private/)).toBeNull()
    rerender(card("Second"))
    expect(screen.getByRole("status")).toBeEmptyDOMElement()
  })

  it("renders markdown content instead of plain raw markdown text", () => {
    render(
      <GeneratedAnswerCard
        answer={"# Answer Title\n\n- first bullet\n- second bullet"}
        onCopy={vi.fn()}
        onInsert={vi.fn()}
      />
    )

    expect(
      screen.getByRole("heading", { name: "Answer Title" })
    ).toBeInTheDocument()
    expect(screen.getByText("first bullet")).toBeInTheDocument()
    expect(screen.getByText("second bullet")).toBeInTheDocument()
  })

  it("does not render executable HTML from answer content", () => {
    const { container } = render(
      <GeneratedAnswerCard
        answer={"Safe text <script>alert('xss')</script>"}
        onCopy={vi.fn()}
        onInsert={vi.fn()}
      />
    )

    expect(container.querySelector("script")).toBeNull()
    expect(container.textContent).toContain("Safe text <script>alert('xss')</script>")
  })
})
