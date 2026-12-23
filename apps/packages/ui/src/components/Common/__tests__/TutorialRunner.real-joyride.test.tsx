/**
 * TutorialRunner against the real react-joyride (NO-N1, NO-02).
 *
 * TutorialRunner.retry.test.tsx mocks react-joyride, so it cannot see how the
 * real library behaves when a step target is missing. These tests drive the
 * real tour through the DOM.
 */
import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { TutorialRunner } from "../TutorialRunner"
import { useTutorialStore } from "@/store/tutorials"
import { useGuideSlot } from "../PersonaBuddy/guide-slot"

const speech = vi.hoisted(() => ({ speak: vi.fn(), cancel: vi.fn() }))
vi.mock("@/hooks/useTTS", () => ({ useTTS: () => speech }))

const step = (id: string, extra: Record<string, unknown> = {}) => ({
  target: `[data-testid="${id}"]`,
  titleKey: `tutorials:test.${id}.title`,
  titleFallback: `Title ${id}`,
  contentKey: `tutorials:test.${id}.content`,
  contentFallback: `Content ${id}`,
  placement: "bottom" as const,
  disableBeacon: true,
  ...extra
})

const tutorialRegistry: Record<string, { id: string; steps: ReturnType<typeof step>[] } & Record<string, unknown>> = {}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback || _key
  })
}))

vi.mock("@/tutorials", () => ({
  getTutorialById: (tutorialId: string) => tutorialRegistry[tutorialId]
}))

const defineTutorial = (id: string, steps: ReturnType<typeof step>[]) => {
  tutorialRegistry[id] = {
    id,
    routePattern: "/test",
    labelKey: "tutorials:test.label",
    labelFallback: "Test tour",
    descriptionKey: "tutorials:test.description",
    descriptionFallback: "Test tour",
    steps
  }
}

const renderTour = (targets: React.ReactNode) =>
  render(
    <MemoryRouter>
      {targets}
      <TutorialRunner />
    </MemoryRouter>
  )

const startTour = (id: string) => {
  act(() => {
    useTutorialStore.getState().startTutorial(id)
  })
}

const clickPrimary = () => {
  const tooltip = document.querySelector(".react-joyride__tooltip")
  const primary = tooltip?.querySelector<HTMLButtonElement>(
    'button[data-action="primary"]'
  )
  if (!primary) throw new Error("No tour tooltip primary button")
  fireEvent.click(primary)
}

const pendingTimeouts = new Map<string, { completion: Promise<void>; complete: () => void }>()
const suiteSetTimeout = globalThis.setTimeout
const suiteClearTimeout = globalThis.clearTimeout

const ownRealTimeouts = () => {
  const realSetTimeout = globalThis.setTimeout
  const realClearTimeout = globalThis.clearTimeout
  vi.spyOn(globalThis, "setTimeout").mockImplementation((
    (callback: (...args: unknown[]) => void, delay?: number, ...args: unknown[]) => {
      if (typeof callback !== "function") return realSetTimeout(callback, delay, ...args)
      let complete: () => void
      const completion = new Promise<void>((resolve) => { complete = resolve })
      const handle = realSetTimeout(function (this: unknown, ...callbackArgs: unknown[]) {
        try {
          Reflect.apply(callback, this, callbackArgs)
        } finally {
          pendingTimeouts.delete(String(handle))
          complete()
        }
      }, delay, ...args)
      // Native handles and their public numeric IDs must cancel the same work.
      pendingTimeouts.set(String(handle), { completion, complete })
      return handle
    }
  ) as typeof setTimeout)
  vi.spyOn(globalThis, "clearTimeout").mockImplementation((handle) => {
    realClearTimeout(handle)
    const owned = pendingTimeouts.get(String(handle))
    pendingTimeouts.delete(String(handle))
    owned?.complete()
  })
}

const endTourAndDrain = async (cancelFrames: () => void) => {
  await act(async () => {
    useTutorialStore.getState().endTutorial()
  })
  cleanup()
  // Cancel deferred Popper animation frames, but drain owned timeout callbacks.
  cancelFrames()
  // Keep the environment alive until callback/microtask descendants settle.
  do {
    await Promise.all([...pendingTimeouts.values()].map(({ completion }) => completion))
    await new Promise<void>((resolve) => {
      const { port1, port2 } = new MessageChannel()
      port1.onmessage = () => {
        port1.close()
        port2.close()
        resolve()
      }
      port2.postMessage(null)
    })
    cancelFrames()
  } while (pendingTimeouts.size > 0)
}

describe("TutorialRunner with the real react-joyride", { timeout: 30_000 }, () => {
  let cancelFrames: () => void

  afterAll(() => {
    expect(globalThis.setTimeout).toBe(suiteSetTimeout)
    expect(globalThis.clearTimeout).toBe(suiteClearTimeout)
  })

  beforeEach(() => {
    vi.clearAllMocks()
    expect(pendingTimeouts.size).toBe(0)
    ownRealTimeouts()
    localStorage.clear()
    useTutorialStore.setState({
      guideEnabled: true,
      completedTutorials: [],
      seenPromptPages: [],
      activeTutorialId: null,
      activeRun: null,
      activeStepIndex: 0
    })
    // jsdom has no layout; give every element a measurable box.
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      new DOMRect(10, 10, 120, 40)
    )
    vi.spyOn(console, "warn").mockImplementation(() => undefined)
    const frames = vi.spyOn(globalThis, "requestAnimationFrame")
    cancelFrames = () => {
      for (const { value } of frames.mock.results) cancelAnimationFrame(value)
    }
  })

  afterEach(async () => {
    try {
      await endTourAndDrain(cancelFrames)
      expect(pendingTimeouts.size).toBe(0)
    } finally {
      vi.restoreAllMocks()
    }
  })

  it("guides the visible steps, preserves the dialog name and releases the avatar on finish", async () => {
    defineTutorial("guided", [step("a"), step("missing", { optional: true }), step("b")])
    renderTour(<><div data-testid="a" /><div data-testid="b" /></>)
    startTour("guided")
    await screen.findByRole("alertdialog", { name: "Title a" })
    expect(await screen.findByTestId("tutorial-guide")).toHaveAttribute("aria-hidden", "true")
    expect(screen.getByTestId("tutorial-guide").querySelector("img")).toBeTruthy()
    clickPrimary()
    await screen.findByText("Content b")
    expect(await screen.findByTestId("tutorial-guide")).toBeInTheDocument()
    clickPrimary()
    await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
    expect(screen.queryByTestId("tutorial-guide")).toBeNull()
  })

  it("only narrates displayed authored steps on request and stops when dismissed", async () => {
    defineTutorial("voice", [step("a"), step("missing", { optional: true }), step("b")])
    renderTour(
      <>
        <div data-testid="a" />
        <div data-testid="b" />
      </>
    )
    startTour("voice")
    fireEvent.click(await screen.findByRole("button", { name: "Narrate tour" }))
    await waitFor(() =>
      expect(speech.speak).toHaveBeenCalledWith({
        utterance: "Content a",
        saveClip: false
      })
    )
    expect(useGuideSlot.getState().expression).toBe("greeting")
    clickPrimary()
    await waitFor(() =>
      expect(speech.speak).toHaveBeenCalledWith({
        utterance: "Content b",
        saveClip: false
      })
    )
    expect(speech.speak).toHaveBeenCalledTimes(2)
    expect(useGuideSlot.getState().expression).toBe("success")
    expect(speech.cancel).toHaveBeenCalled()
    speech.cancel.mockClear()
    fireEvent.click(screen.getByRole("button", { name: "Stop narration" }))
    await waitFor(() => expect(speech.cancel).toHaveBeenCalled())
    expect(screen.getByText("Content b")).toBeVisible()
    clickPrimary()
    await waitFor(() => expect(useGuideSlot.getState().slot).toBeNull())
  })

  it("never narrates an AI pointer or saves its answer as progress", async () => {
    defineTutorial("point", [step("a")])
    renderTour(<div data-testid="a" />)
    act(() =>
      useTutorialStore.getState().startTutorial("point", undefined, {
        element: screen.getByTestId("a"),
        stepIndex: 0,
        message: "Look here",
        expression: "happy"
      })
    )
    await screen.findByTestId("tutorial-guide")
    expect(screen.getByText("Look here")).toBeVisible()
    expect(useGuideSlot.getState().expression).toBe("happy")
    expect(screen.queryByRole("button", { name: "Narrate tour" })).toBeNull()
    expect(speech.speak).not.toHaveBeenCalled()
    clickPrimary()
    await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
    expect(useTutorialStore.getState().completedTutorials).toEqual([])
  })

  it("keeps standard Joyride when the guide is disabled", async () => {
    useTutorialStore.setState({ guideEnabled: false })
    defineTutorial("plain", [step("a")])
    renderTour(<div data-testid="a" />)
    startTour("plain")
    await screen.findByText("Content a")
    expect(screen.queryByTestId("tutorial-guide")).toBeNull()
  })

  it("returns a displayed pointer to its opener when an ancestor hides the target", async () => {
    let pageY = 30
    vi.spyOn(window, "scrollY", "get").mockImplementation(() => pageY)
    const scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {})
    defineTutorial("hidden", [step("a")])
    renderTour(
      <>
        <button>Guide opener</button>
        <section data-testid="pane">
          <div data-testid="a" />
        </section>
      </>
    )
    const opener = screen.getByRole("button", { name: "Guide opener" })
    act(() =>
      useTutorialStore.getState().startTutorial(
        "hidden",
        {
          target: opener,
          route: JSON.stringify(["default", "/", "", ""]),
          isCurrent: () => true,
          dispose: () => {}
        },
        {
          element: screen.getByTestId("a"),
          stepIndex: 0,
          message: "Over here",
          expression: "thinking"
        }
      )
    )
    await screen.findByTestId("tutorial-guide")
    const finish = document.querySelector<HTMLButtonElement>('button[data-action="primary"]')
    expect(finish).not.toBeNull()
    finish?.focus()
    scrollTo.mockClear()
    pageY = 250
    screen.getByTestId("pane").hidden = true
    await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
    await waitFor(() => expect(opener).toHaveFocus())
    expect(scrollTo).toHaveBeenCalledWith(0, 30)
    expect(useTutorialStore.getState().completedTutorials).toEqual([])
  })

  it("uses authored guide dialogue only for guided tours", async () => {
    defineTutorial("dialogue", [step("a", {
      guide: { key: "tutorials:test.welcome", fallback: "Let's explore your library." }
    })])
    renderTour(<div data-testid="a" />)
    startTour("dialogue")
    expect(await screen.findByText("Let's explore your library.")).toBeInTheDocument()
    act(() => useTutorialStore.getState().setGuideEnabled(false))
    expect(await screen.findByText("Content a")).toBeInTheDocument()
    expect(screen.queryByTestId("tutorial-guide")).toBeNull()
  })

  it("drains teardown work chained through real timers and microtasks", async () => {
    defineTutorial("owned-teardown", [step("a")])
    renderTour(<div data-testid="a">A</div>)
    startTour("owned-teardown")
    expect(await screen.findByText("Content a")).toBeInTheDocument()

    const completed: string[] = []
    const token = {}
    const cancelled = setTimeout(() => completed.push("cancelled"), 0)
    clearTimeout(Number(cancelled))
    const cancelFrame = vi.spyOn(globalThis, "cancelAnimationFrame")
    const frame = requestAnimationFrame(() => undefined)
    queueMicrotask(() => {
      const handle = setTimeout(function (this: unknown, value: string, argument: object) {
        completed.push(this === handle && argument === token ? value : "wrong invocation")
        Promise.resolve().then(() => Promise.resolve()).then(() => {
          setTimeout(() => completed.push("nested"), 0)
        })
      }, 0, "first", token)
    })

    await endTourAndDrain(cancelFrames)

    expect(completed).toEqual(["first", "nested"])
    expect(cancelFrame).toHaveBeenCalledWith(frame)
    expect(pendingTimeouts.size).toBe(0)
    expect(screen.queryByText("Content a")).not.toBeInTheDocument()
    expect(useTutorialStore.getState().activeRun).toBeNull()
  })

  it("skips a step whose target never mounts and still records completion (NO-N1)", async () => {
    defineTutorial("missing-middle", [step("a"), step("b"), step("c")])
    renderTour(
      <>
        <div data-testid="a">A</div>
        <div data-testid="c">C</div>
      </>
    )
    startTour("missing-middle")

    expect(await screen.findByText("Content a")).toBeInTheDocument()
    clickPrimary()

    // Step b's target is missing: the tour must move on to c rather than
    // hang with no tooltip.
    expect(
      await screen.findByText("Content c", {}, { timeout: 8_000 })
    ).toBeInTheDocument()
    clickPrimary()

    await waitFor(() => {
      expect(useTutorialStore.getState().completedTutorials).toContain(
        "missing-middle"
      )
    })
    expect(useTutorialStore.getState().activeRun).toBeNull()
  })

  it("shows a step whose target mounts while the runner is retrying", async () => {
    // jsdom has no scrollIntoView; the runner scrolls a late target into view.
    const scrollIntoView = vi.fn()
    Object.defineProperty(Element.prototype, "scrollIntoView", {
      configurable: true,
      writable: true,
      value: scrollIntoView
    })
    const lateTarget = document.createElement("div")
    lateTarget.dataset.testid = "late"
    lateTarget.textContent = "Late"
    try {
      defineTutorial("late-target", [step("a"), step("late"), step("c")])
      renderTour(
        <>
          <div data-testid="a">A</div>
          <div data-testid="c">C</div>
        </>
      )
      startTour("late-target")
      expect(await screen.findByText("Content a")).toBeInTheDocument()
      clickPrimary()

      // The target appears shortly after the step was requested, without
      // re-rendering the runner: only its own retry can pick it up.
      await new Promise((resolve) => setTimeout(resolve, 200))
      document.body.appendChild(lateTarget)

      expect(
        await screen.findByText("Content late", {}, { timeout: 8_000 })
      ).toBeInTheDocument()
      expect(scrollIntoView).toHaveBeenCalled()
      expect(screen.queryByText("Content c")).not.toBeInTheDocument()
    } finally {
      lateTarget.remove()
      delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView
    }
  })

  it("counts only the steps it can show when optional targets are absent (NO-02)", async () => {
    defineTutorial("optional-step", [
      step("a"),
      step("needs-selection", { optional: true }),
      step("c")
    ])
    renderTour(
      <>
        <div data-testid="a">A</div>
        <div data-testid="c">C</div>
      </>
    )
    startTour("optional-step")

    expect(await screen.findByText("Content a")).toBeInTheDocument()
    const tooltip = document.querySelector(".react-joyride__tooltip")
    // "Step 1 of 2", not "of 3": the optional step has no target to show.
    expect(tooltip?.textContent).toMatch(/1\s*of\s*2/)
  })

  it("puts the window scroll position back when the tour is skipped (NO-02)", async () => {
    // jsdom does not scroll; model the window scroll position.
    let pageY = 0
    vi.spyOn(window, "scrollY", "get").mockImplementation(() => pageY)
    vi.spyOn(window, "scrollTo").mockImplementation(((
      xOrOptions?: number | ScrollToOptions,
      y?: number
    ) => {
      pageY =
        typeof xOrOptions === "object"
          ? Number(xOrOptions?.top ?? pageY)
          : Number(y ?? pageY)
    }) as typeof window.scrollTo)

    defineTutorial("scroll-restore", [step("a"), step("c")])
    renderTour(
      <>
        <div data-testid="a">A</div>
        <div data-testid="c">C</div>
      </>
    )
    startTour("scroll-restore")
    expect(await screen.findByText("Content a")).toBeInTheDocument()

    // The tour scrolled the page to reach a target.
    pageY = 315
    const skip = document.querySelector<HTMLButtonElement>(
      '.react-joyride__tooltip button[data-action="skip"]'
    )
    if (!skip) throw new Error("No skip button")
    fireEvent.click(skip)

    await waitFor(() => {
      expect(useTutorialStore.getState().activeRun).toBeNull()
    })
    expect(pageY).toBe(0)
  })

  it("leaves pane scrolling alone on viewport-framed routes (NO-02)", async () => {
    defineTutorial("framed-pane", [step("in-pane"), step("c")])
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <div data-testid="pane" style={{ overflow: "auto" }}>
          <div data-testid="in-pane">In pane</div>
        </div>
        <div data-testid="c">C</div>
        <TutorialRunner />
      </MemoryRouter>
    )
    startTour("framed-pane")
    expect(await screen.findByText("Content in-pane")).toBeInTheDocument()
    // Joyride's scroll-parent fix sets overflow: initial on a pane that is
    // not scrolling yet, which breaks the pane once its content grows.
    expect(screen.getByTestId("pane").style.overflow).toBe("auto")
  })

  it("retires a point when the same DOM node ceases to be the offered control", async () => {
    defineTutorial("point-change", [step("a")])
    renderTour(<button data-testid="a">Before</button>)
    const element = screen.getByTestId("a")
    act(() =>
      useTutorialStore
        .getState()
        .startTutorial("point-change", undefined, {
          element,
          stepIndex: 0,
          message: "Look here",
          expression: "happy"
        })
    )
    await screen.findByTestId("tutorial-guide")
    await act(async () => {
      element.setAttribute("data-testid", "b")
    })
    await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
  })

  it.each(["account change", "tab switch"])(
    "stops narration on %s between steps",
    async (reason) => {
      defineTutorial("gap", [step("a"), step("later")])
      renderTour(<div data-testid="a" />)
      startTour("gap")
      fireEvent.click(await screen.findByRole("button", { name: "Narrate tour" }))
      await waitFor(() => expect(speech.speak).toHaveBeenCalledTimes(1))
      clickPrimary()
      await waitFor(() => expect(speech.cancel).toHaveBeenCalled())
      if (reason === "account change") {
        act(() => {
          window.dispatchEvent(new Event("tldw:auth-principal-changed"))
        })
      } else {
        const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true)
        act(() => {
          document.dispatchEvent(new Event("visibilitychange"))
        })
        hidden.mockReturnValue(false)
        act(() => {
          document.dispatchEvent(new Event("visibilitychange"))
        })
      }
      const node = document.createElement("div")
      node.scrollIntoView = vi.fn()
      node.dataset.testid = "later"
      document.body.appendChild(node)
      try {
        await screen.findByText("Content later", {}, { timeout: 2000 })
        await screen.findByTestId("tutorial-guide")
        expect(speech.speak).toHaveBeenCalledTimes(1)
        expect(screen.getByRole("button", { name: "Narrate tour" })).toBeVisible()
      } finally {
        node.remove()
      }
    }
  )
})
