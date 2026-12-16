import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MermaidPreviewDialog } from "../MermaidPreviewDialog"

vi.mock("antd", () => ({
  Modal: ({ children, open, title }: any) =>
    open ? (
      <div aria-label={title} role="dialog">
        <h2>{title}</h2>
        {children}
      </div>
    ) : null,
  Tooltip: ({ children }: any) => <>{children}</>
}))

describe("MermaidPreviewDialog", () => {
  const source = "sequenceDiagram\n  Alice->>Bob: hello"
  const generatedSvg =
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40"><text>Rendered diagram</text></svg>'
  let writeText: ReturnType<typeof vi.fn>
  let createObjectURL: ReturnType<typeof vi.fn>
  let revokeObjectURL: ReturnType<typeof vi.fn>
  let clickSpy: ReturnType<typeof vi.spyOn>
  let blobParts: BlobPart[] | undefined

  beforeEach(() => {
    writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText }
    })

    createObjectURL = vi.fn(() => "blob:mermaid-preview")
    revokeObjectURL = vi.fn()
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL,
      revokeObjectURL
    })

    blobParts = undefined
    vi.stubGlobal(
      "Blob",
      vi.fn(function BlobMock(this: Blob, parts: BlobPart[]) {
        blobParts = parts
      }) as unknown as typeof Blob
    )
    clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("renders generated SVG content in the preview viewport", () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    expect(
      screen.getByRole("dialog", { name: "Mermaid diagram preview" })
    ).toBeInTheDocument()
    expect(screen.getByTestId("mermaid-preview-canvas").innerHTML).toContain(
      "Rendered diagram"
    )
  })

  it("renders and downloads the already sanitized generated SVG", () => {
    const sanitizedSvg =
      '<svg xmlns="http://www.w3.org/2000/svg"><text>Safe diagram</text></svg>'

    render(
      <MermaidPreviewDialog
        generatedSvg={sanitizedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const renderedSvg = screen.getByTestId("mermaid-preview-canvas").innerHTML
    expect(renderedSvg).toContain("Safe diagram")
    expect(renderedSvg).toBe(sanitizedSvg)

    fireEvent.click(screen.getByRole("button", { name: "Download Mermaid SVG" }))

    const downloadedSvg = blobParts?.join("")
    expect(downloadedSvg).toContain("Safe diagram")
    expect(downloadedSvg).toBe(sanitizedSvg)
  })

  it("updates the zoom label and transform, then resets them", () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const canvas = screen.getByTestId("mermaid-preview-canvas")

    expect(screen.getByText("100%")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }))

    expect(screen.getByText("125%")).toBeInTheDocument()
    expect(canvas).toHaveStyle("transform: translate(0px, 0px) scale(1.25)")

    fireEvent.click(screen.getByRole("button", { name: "Reset zoom and pan" }))

    expect(screen.getByText("100%")).toBeInTheDocument()
    expect(canvas).toHaveStyle("transform: translate(0px, 0px) scale(1)")
  })

  it("changes pan translation when the viewport is dragged", () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const viewport = screen.getByLabelText("Mermaid diagram viewport")
    const canvas = screen.getByTestId("mermaid-preview-canvas")

    fireEvent.pointerDown(viewport, { clientX: 10, clientY: 15, pointerId: 1 })
    fireEvent.pointerMove(viewport, { clientX: 32, clientY: 44, pointerId: 1 })
    fireEvent.pointerUp(viewport, { pointerId: 1 })

    expect(canvas).toHaveStyle("transform: translate(22px, 29px) scale(1)")
  })

  it("makes the viewport focusable and pans with arrow keys", async () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const viewport = screen.getByLabelText("Mermaid diagram viewport")
    const canvas = screen.getByTestId("mermaid-preview-canvas")

    expect(viewport).toHaveAttribute("tabindex", "0")
    fireEvent.keyDown(viewport, { key: "ArrowRight" })
    fireEvent.keyDown(viewport, { key: "ArrowDown" })

    expect(canvas).toHaveStyle("transform: translate(24px, 24px) scale(1)")

    const arrowEvent = new KeyboardEvent("keydown", {
      bubbles: true,
      cancelable: true,
      key: "ArrowLeft"
    })
    await act(async () => {
      viewport.dispatchEvent(arrowEvent)
    })

    expect(arrowEvent.defaultPrevented).toBe(true)
    expect(canvas).toHaveStyle("transform: translate(0px, 24px) scale(1)")
  })

  it("copies Mermaid source instead of generated SVG", async () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Copy Mermaid source" }))

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(source)
    })
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Copied"))
    expect(writeText).not.toHaveBeenCalledWith(generatedSvg)
  })

  it("does not show copied state when clipboard API is unavailable", async () => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: undefined
    })

    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const copyButton = screen.getByRole("button", {
      name: "Copy Mermaid source"
    })
    fireEvent.click(copyButton)

    await act(async () => {
      await Promise.resolve()
    })
    expect(copyButton.querySelector(".text-success")).not.toBeInTheDocument()
    const status = await screen.findByRole("status")
    expect(status).toHaveTextContent("Couldn't copy")
    expect(status).toHaveTextContent("Ctrl+C")
    const manual = screen.getByRole("textbox", { name: "Mermaid source" }) as HTMLTextAreaElement
    expect(manual).toHaveAttribute("readonly")
    expect(manual).toHaveValue(source)
    manual.focus()
    expect([manual.selectionStart, manual.selectionEnd]).toEqual([0, source.length])
  })

  it("does not show copied state when clipboard write fails", async () => {
    writeText.mockRejectedValueOnce(new Error("clipboard denied"))

    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    const copyButton = screen.getByRole("button", {
      name: "Copy Mermaid source"
    })
    fireEvent.click(copyButton)

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(source)
    })
    expect(copyButton.querySelector(".text-success")).not.toBeInTheDocument()
    const status = await screen.findByRole("status")
    expect(status).toHaveTextContent("Couldn't copy")
    expect(status).toHaveTextContent("Ctrl+C")
    const manual = screen.getByRole("textbox", { name: "Mermaid source" }) as HTMLTextAreaElement
    expect(manual).toHaveAttribute("readonly")
    expect(manual).toHaveValue(source)
    manual.focus()
    expect([manual.selectionStart, manual.selectionEnd]).toEqual([0, source.length])
  })

  it("ignores a delayed copy after closing and reopening the preview", async () => {
    let complete!: () => void
    const pending = new Promise<void>(resolve => { complete = resolve })
    writeText.mockReturnValueOnce(pending)
    const view = (open: boolean) => (
      <MermaidPreviewDialog generatedSvg={generatedSvg} onClose={vi.fn()} open={open} source={source} />
    )
    const { rerender } = render(view(true))
    fireEvent.click(screen.getByRole("button", { name: "Copy Mermaid source" }))
    expect(screen.getByRole("status")).toBeEmptyDOMElement()
    rerender(view(false))
    rerender(view(true))
    await act(async () => { complete(); await pending })
    expect(screen.getByRole("status")).toBeEmptyDOMElement()
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
  })

  it("downloads the generated SVG", () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Download Mermaid SVG" }))

    expect(blobParts).toEqual([generatedSvg])
    expect(createObjectURL).toHaveBeenCalled()
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:mermaid-preview")
    expect(clickSpy).toHaveBeenCalled()
  })

  it("calls onClose from the close control", () => {
    const onClose = vi.fn()
    render(
      <MermaidPreviewDialog
        generatedSvg={generatedSvg}
        onClose={onClose}
        open
        source={source}
      />
    )

    fireEvent.click(
      screen.getByRole("button", { name: "Close Mermaid preview" })
    )

    expect(onClose).toHaveBeenCalled()
  })

  it("shows raw source fallback and omits SVG download without generated SVG", () => {
    render(
      <MermaidPreviewDialog
        generatedSvg={undefined}
        onClose={vi.fn()}
        open
        source={source}
      />
    )

    expect(
      screen.getByText(
        (_, element) =>
          element?.tagName === "PRE" && element.textContent === source
      )
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Download Mermaid SVG" })
    ).not.toBeInTheDocument()
  })
})
