import React from "react"
import { cleanup, fireEvent, render } from "@testing-library/react"
import { JSDOM } from "jsdom"
import { afterAll, afterEach, describe, expect, it, vi } from "vitest"
import { getDesignSystemState } from "@/design-system"
import { WritingActionBar } from "../WritingActionBar"
import { WRITING_REVISION_PRESETS } from "../writing-revision-presets"
import type {
  WritingRevisionAction,
  WritingRevisionTarget
} from "../writing-revision-types"

const registryLabels = vi.hoisted(() => ({
  ready: "Registry Ready"
}))

vi.mock("@/design-system", async (importActual) => {
  const actual = await importActual<typeof import("@/design-system")>()

  return {
    ...actual,
    getDesignSystemState: vi.fn(
      (key: Parameters<typeof actual.getDesignSystemState>[0]) => {
        const state = actual.getDesignSystemState(key)

        return {
          ...state,
          label: key === "ready" ? registryLabels.ready : state.label
        }
      }
    )
  }
})

const dom = new JSDOM("<!doctype html><html><body></body></html>", {
  url: "http://localhost/"
})
const requestAnimationFrame = (callback: FrameRequestCallback) =>
  dom.window.setTimeout(() => callback(Date.now()), 0)
const cancelAnimationFrame = (id: number) => {
  dom.window.clearTimeout(id)
}

Object.defineProperties(globalThis, {
  window: { value: dom.window, configurable: true },
  document: { value: dom.window.document, configurable: true },
  navigator: { value: dom.window.navigator, configurable: true },
  HTMLElement: { value: dom.window.HTMLElement, configurable: true },
  SVGElement: { value: dom.window.SVGElement, configurable: true },
  Element: { value: dom.window.Element, configurable: true },
  ShadowRoot: { value: dom.window.ShadowRoot, configurable: true },
  Node: { value: dom.window.Node, configurable: true },
  MutationObserver: {
    value: dom.window.MutationObserver,
    configurable: true
  },
  requestAnimationFrame: {
    value: requestAnimationFrame,
    configurable: true
  },
  cancelAnimationFrame: {
    value: cancelAnimationFrame,
    configurable: true
  },
  ResizeObserver: {
    value: class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
    configurable: true
  },
  getComputedStyle: {
    value: dom.window.getComputedStyle.bind(dom.window),
    configurable: true
  }
})

Object.assign(dom.window, {
  requestAnimationFrame,
  cancelAnimationFrame
})

afterAll(() => {
  dom.window.close()
})

afterEach(() => {
  cleanup()
})

const selectionTarget: WritingRevisionTarget = {
  mode: "selection",
  start: 0,
  end: 16,
  beforeText: "The old sentence",
  anchor: {
    documentFingerprint: "fingerprint-1",
    prefix: "",
    suffix: ""
  },
  label: "Selection: 16 chars",
  requiresConfirmation: false
}

const documentTarget: WritingRevisionTarget = {
  ...selectionTarget,
  mode: "document",
  start: 0,
  end: 1200,
  beforeText: "Whole document",
  label: "Whole document: 1,200 chars",
  requiresConfirmation: true,
  confirmationReason: "This will rewrite the full draft."
}

describe("WritingActionBar", () => {
  it("locks preset changes while continuation owns the editor and unlocks them afterward", () => {
    const onPresetChange = vi.fn()
    const view = render(
      <WritingActionBar generationAvailable target={selectionTarget}
        presetDisabled onPresetChange={onPresetChange} onRequest={vi.fn()} />
    )
    const preset = view.getByRole("radio", { name: /make concise/i }) as HTMLInputElement
    fireEvent.click(preset)
    expect(preset.disabled).toBe(true)
    expect(onPresetChange).not.toHaveBeenCalled()
    view.rerender(
      <WritingActionBar generationAvailable target={selectionTarget}
        presetDisabled={false} onPresetChange={onPresetChange} onRequest={vi.fn()} />
    )
    fireEvent.click(view.getByRole("radio", { name: /make concise/i }))
    expect(onPresetChange).toHaveBeenCalledWith("make_concise")
  })

  it("lets the preset row scroll when it is wider than its card", () => {
    const view = render(
      <WritingActionBar generationAvailable target={selectionTarget} onRequest={vi.fn()} />
    )

    const row = view.getByRole("radiogroup").parentElement
    expect(row?.classList.contains("overflow-x-auto")).toBe(true)
  })

  it("scrolls the selected preset into view without moving the page", () => {
    let resized = () => {}
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized = callback }
      observe() {}
      unobserve() {}
      disconnect() {}
    })
    const rect = (left: number, right: number) => ({ left, right }) as DOMRect
    const measure = vi
      .spyOn(dom.window.HTMLElement.prototype, "getBoundingClientRect")
      .mockImplementation(function (this: HTMLElement) {
        if (this.classList.contains("overflow-x-auto")) return rect(0, 300)
        return this.textContent === "Expand sensory detail" ? rect(540, 700) : rect(-90, 10)
      })
    try {
      const props = { generationAvailable: true, target: selectionTarget, onRequest: vi.fn() }
      const view = render(<WritingActionBar {...props} selectedPresetId="expand_sensory_detail" />)
      const row = view.getByRole("radiogroup").parentElement as HTMLElement
      expect(row.scrollLeft).toBe(400)

      view.rerender(<WritingActionBar {...props} selectedPresetId="draft_freely" />)
      expect(row.scrollLeft).toBe(310)

      resized()
      expect(row.scrollLeft).toBe(220)
    } finally {
      vi.unstubAllGlobals()
      measure.mockRestore()
    }
  })

  it("disables actions when generation is unavailable", () => {
    const onRequest = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable={false}
        target={selectionTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(view.getByRole("button", { name: /rewrite/i }))

    expect(onRequest).not.toHaveBeenCalled()
    expect(
      (view.getByRole("button", { name: /rewrite/i }) as HTMLButtonElement)
        .disabled
    ).toBe(true)
    expect(
      view.getByRole("button", { name: /rewrite/i }).querySelector("svg")
    ).toBeTruthy()
    expect(view.getByText(/generation unavailable/i)).toBeTruthy()
  })

  it("uses the design-system registry label for ready generation status", () => {
    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        onRequest={vi.fn()}
      />
    )

    expect(view.getByText(registryLabels.ready)).toBeTruthy()
    expect(vi.mocked(getDesignSystemState)).toHaveBeenCalledWith("ready")
  })

  it("renders the six workflow presets and shows the selected preset instruction", () => {
    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        onRequest={vi.fn()}
      />
    )

    for (const preset of WRITING_REVISION_PRESETS) {
      expect(view.getByText(preset.label)).toBeTruthy()
    }

    fireEvent.click(view.getByRole("radio", { name: /make concise/i }))

    expect(
      view.getByText(WRITING_REVISION_PRESETS[4].instruction)
    ).toBeTruthy()
  })

  it("can be controlled by a persisted workflow preset", () => {
    const onPresetChange = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        selectedPresetId="preserve_voice"
        onPresetChange={onPresetChange}
        onRequest={vi.fn()}
      />
    )

    expect(
      view.getByText(
        "Keep the author's diction, cadence, point of view, and stylistic fingerprints."
      )
    ).toBeTruthy()

    fireEvent.click(view.getByRole("radio", { name: /make concise/i }))

    expect(onPresetChange).toHaveBeenCalledWith("make_concise")
  })

  it("shows the resolved target summary before sending Custom requests", () => {
    const onRequest = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        onRequest={onRequest}
      />
    )

    expect(view.getByText("Selection: 16 chars")).toBeTruthy()

    fireEvent.click(view.getByRole("button", { name: /custom/i }))
    fireEvent.change(view.getByRole("textbox", { name: /custom instruction/i }), {
      target: { value: "Make this more direct." }
    })
    fireEvent.click(view.getByRole("button", { name: /send custom/i }))

    expect(onRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "custom",
        instruction: "Make this more direct.",
        target: selectionTarget
      })
    )
  })

  it("requires explicit confirmation before sending whole-document text-changing requests", () => {
    const onRequest = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable
        target={documentTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(view.getByRole("button", { name: /rewrite/i }))
    expect(onRequest).not.toHaveBeenCalled()
    expect(view.getAllByText(/this will rewrite the full draft/i).length).toBe(2)
    expect(
      view
        .getAllByText(/this will rewrite the full draft/i)[1]
        .closest('[data-ds-component="Alert"]')
    ).toBeTruthy()

    fireEvent.click(
      view.getByLabelText(/confirm whole-document text change/i)
    )
    fireEvent.click(view.getByRole("button", { name: /rewrite/i }))

    expect(onRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "rewrite",
        target: documentTarget
      })
    )
  })

  it("requires fresh confirmation when the broad target changes", () => {
    const onRequest = vi.fn()
    const nextDocumentTarget: WritingRevisionTarget = {
      ...documentTarget,
      start: 20,
      end: 1400,
      beforeText: "Different full document",
      anchor: {
        ...documentTarget.anchor,
        documentFingerprint: "fingerprint-2"
      }
    }

    const view = render(
      <WritingActionBar
        generationAvailable
        target={documentTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(
      view.getByLabelText(/confirm whole-document text change/i)
    )
    fireEvent.click(view.getByRole("button", { name: /rewrite/i }))
    expect(onRequest).toHaveBeenCalledTimes(1)

    view.rerender(
      <WritingActionBar
        generationAvailable
        target={nextDocumentTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(view.getByRole("button", { name: /rewrite/i }))
    expect(onRequest).toHaveBeenCalledTimes(1)
    expect(view.getAllByText(/this will rewrite the full draft/i).length).toBe(2)
  })

  it("exposes a direction/custom instruction input for Tone", () => {
    const onRequest = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(view.getByRole("button", { name: /tone/i }))
    const toneInput = view.getByRole("textbox", { name: /tone direction/i })
    fireEvent.change(toneInput, {
      target: { value: "warmer and more confident" }
    })
    fireEvent.input(toneInput, {
      target: { value: "warmer and more confident" }
    })
    fireEvent.click(view.getByRole("button", { name: /send tone/i }))

    expect(onRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "tone" satisfies WritingRevisionAction,
        instruction: "warmer and more confident"
      })
    )
  })

  it("defaults Outline to advisory copy", () => {
    const onRequest = vi.fn()

    const view = render(
      <WritingActionBar
        generationAvailable
        target={selectionTarget}
        onRequest={onRequest}
      />
    )

    fireEvent.click(view.getByRole("button", { name: /outline/i }))

    expect(onRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        action: "outline",
        operation: "advisory",
        instruction: expect.stringMatching(/outline/i)
      })
    )
  })
})
