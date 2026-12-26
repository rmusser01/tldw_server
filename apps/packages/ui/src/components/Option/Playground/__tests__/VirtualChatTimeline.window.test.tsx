// Stage 3 (WP-03) windowed rendering for the web Playground transcript:
// PlaygroundChat renders through VirtualChatTimeline (already virtualized on
// dev; see TASK-13511). This suite pins the Stage 3 success criterion at the
// engine level with the REAL @tanstack/react-virtual instance: a
// 1,000-block transcript mounts a bounded window, and the streaming last
// block is reachable at the window end.
import { useVirtualizer } from "@tanstack/react-virtual"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import React from "react"
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest"
import { VirtualChatTimeline } from "../VirtualChatTimeline"

// Record the real instance so the test can observe updates after React unmounts.
vi.mock("@tanstack/react-virtual", async (original) => {
  const actual = await original<typeof import("@tanstack/react-virtual")>()
  return { ...actual, useVirtualizer: vi.fn(actual.useVirtualizer) }
})

const scrollDescriptor = Object.getOwnPropertyDescriptor(
  HTMLElement.prototype,
  "scrollTo"
)

const resize = new WeakMap<Element, () => void>()

beforeAll(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      private targets = new Set<Element>()
      constructor(private callback: () => void) {}
      observe(target: Element) {
        this.targets.add(target)
        resize.set(target, this.callback)
      }
      unobserve(target: Element) {
        this.targets.delete(target)
        resize.delete(target)
      }
      disconnect() {
        this.targets.forEach(target => this.unobserve(target))
      }
    }
  )
  Object.defineProperty(HTMLElement.prototype, "scrollTo", {
    configurable: true,
    value(this: HTMLElement, options?: ScrollToOptions | number) {
      if (typeof options === "object") this.scrollTop = options.top ?? 0
    }
  })
})

// vitest's restoreMocks (config) restores and detaches every spy right
// before each test body runs, i.e. AFTER user beforeEach hooks: create the
// layout spies afresh inside each test that needs a measurable viewport.
const applyLayoutStubs = () => {
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
    return this.hasAttribute("data-timeline-block") ? 160 : 640
  })
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(800)
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(640)
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) {
    const timeline = this.firstElementChild as HTMLElement | null
    return Number.parseFloat(timeline?.style.height ?? "") || 640
  })
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(
    () => ({
      x: 0,
      y: 0,
      top: 0,
      left: 0,
      right: 800,
      bottom: 160,
      width: 800,
      height: 160,
      toJSON() {
        return {}
      }
    })
  )
}

afterAll(() => {
  if (scrollDescriptor) {
    Object.defineProperty(HTMLElement.prototype, "scrollTo", scrollDescriptor)
  } else {
    delete (HTMLElement.prototype as Partial<HTMLElement>).scrollTo
  }
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const MESSAGE_COUNT = 1000

type Harness = {
  unmount: () => void
  parent: HTMLElement
  renderedIndexes: Set<number>
  refreshMessages: (busy?: boolean) => void
}

const renderTimeline = (count = MESSAGE_COUNT): Harness => {
  applyLayoutStubs()
  const renderedIndexes = new Set<number>()
  function Case({ busy = false }: { busy?: boolean }) {
    const parent = React.useRef<HTMLDivElement>(null)
    const blocks = React.useMemo(
      () => Array.from({ length: count }, (_unused, index) => `row-${index}`),
      [count]
    )
    const indexes = new Map(blocks.map((_block, index) => [index, index]))
    return (
      <>
        <div ref={parent} data-testid="timeline-parent">
          <VirtualChatTimeline
            blocks={blocks}
            getKey={(index) => blocks[index]}
            messageBlocks={indexes}
            scrollParentRef={parent}
            log={{
              label: "Chat messages",
              busy,
              formatTurnLabel: (position: number) => `Chat turn ${position} of ${count}`
            }}
            renderBlock={(block, index) => {
              renderedIndexes.add(index)
              return (
                <>
                  <article tabIndex={-1}>
                    {block}
                    {index === 1 && <textarea aria-label="Edit message" />}
                  </article>
                  {index === 1 && (
                    <article aria-label="Compared reply" tabIndex={-1}>
                      <button>Reply to this model</button>
                    </article>
                  )}
                </>
              )
            }}
          />
        </div>
        <button>Outside transcript</button>
      </>
    )
  }
  const page = render(<Case />)
  return {
    unmount: page.unmount,
    parent: page.getByTestId("timeline-parent"),
    renderedIndexes,
    refreshMessages: busy => page.rerender(<Case busy={busy} />)
  }
}

describe("VirtualChatTimeline windowed rendering (Stage 3, WP-03)", () => {
  it("keeps the streaming turn through settlement while the reader stays at the start", () => {
    const { parent, refreshMessages, renderedIndexes } = renderTimeline()
    const first = screen.getByText("row-0")
    first.focus()
    refreshMessages(true)
    const answer = screen.getByText("row-999")
    refreshMessages(false)
    expect(screen.getByText("row-999")).toBe(answer)
    expect(first).toHaveFocus()
    expect(parent.scrollTop).toBe(0)
    expect(renderedIndexes.size).toBeLessThan(60)
  })

  it("mounts a bounded window for a 1,000-block transcript without a parent update", async () => {
    const { parent, renderedIndexes } = renderTimeline()

    await vi.waitFor(() => {
      expect(parent.textContent).toContain("row-0")
    })
    // Plan success criterion: <= ~20 shells; e2e bound < 60.
    expect(renderedIndexes.size).toBeLessThan(60)
    expect(renderedIndexes.size).toBeGreaterThan(0)
    // The un-mounted majority must not be in the DOM.
    expect(parent.textContent).not.toContain("row-999")
  })

  it("retires the pending scroll reset when the transcript unmounts", () => {
    vi.useFakeTimers()
    try {
      const hook = vi.mocked(useVirtualizer)
      const { parent, unmount } = renderTimeline()
      fireEvent.scroll(parent)
      const instance = hook.mock.results.at(-1)!.value as ReturnType<typeof useVirtualizer>
      expect(instance.isScrolling).toBe(true)
      const changed = vi.spyOn(instance.options, "onChange")
      unmount()
      vi.advanceTimersByTime(instance.options.isScrollingResetDelay)
      expect(changed).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it("mounts the last (streaming) block when the window is pinned to the end", async () => {
    const { parent, renderedIndexes } = renderTimeline()

    parent.scrollTop = 10_000_000
    fireEvent.scroll(parent)

    await vi.waitFor(() => {
      expect(parent.textContent).toContain(`row-${MESSAGE_COUNT - 1}`)
    })
    // The end window stays bounded too.
    expect(renderedIndexes.size).toBeLessThan(60)
    expect(renderedIndexes.has(MESSAGE_COUNT - 1)).toBe(true)
  })
})

describe("Chat turn keyboard navigation", () => {
  it("focuses the named reply when a macro card follows it", () => {
    render(
      <VirtualChatTimeline
        blocks={["Reply"]}
        getKey={() => "reply"}
        messageBlocks={new Map([[0, 0]])}
        log={{
          label: "Chat messages",
          busy: false,
          formatTurnLabel: () => "Chat item 1 of 1"
        }}
        renderBlock={() => (
          <>
            <article tabIndex={0} aria-label="Assistant message 1 of 1, model Atlas">Reply</article>
            <div><button>View macro run</button></div>
          </>
        )}
      />
    )
    const log = screen.getByRole("log")
    log.focus()
    fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })
    expect(within(log).getByRole("article", { name: /model Atlas/ })).toHaveFocus()
  })

  it("leaves Alt+Arrow available when there are no turns", () => {
    renderTimeline(0)
    const log = screen.getByRole("log")
    expect(log).not.toHaveAttribute("aria-keyshortcuts")
    expect(fireEvent.keyDown(log, { altKey: true, key: "ArrowDown" })).toBe(true)
  })

  it("keeps a rendered reply navigable when search maps it to a later Compare group", () => {
    const blocks = ["Earlier Compare reply", "Compare group"]
    render(
      <VirtualChatTimeline
        blocks={blocks}
        getKey={(index) => blocks[index]}
        messageBlocks={new Map([[0, 1], [1, 1]])}
        log={{
          label: "Chat messages",
          busy: false,
          formatTurnLabel: (position, total) => `Chat turn ${position} of ${total}`
        }}
        renderBlock={(block) => <article tabIndex={-1}>{block}</article>}
      />
    )

    const log = screen.getByRole("log", { name: "Chat messages" })
    const reply = within(log).getByText("Earlier Compare reply")
    log.focus()
    fireEvent.keyDown(log, { altKey: true, key: "ArrowDown" })
    expect(reply).toHaveFocus()
    expect(within(log).getByRole("group", { name: "Chat turn 1 of 2" })).toContainElement(reply)
  })

  it("moves in order from the transcript and stops at each boundary", () => {
    renderTimeline(3)
    const log = screen.getByRole("log", { name: "Chat messages" })
    log.focus()
    expect(log).toHaveFocus()
    expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")

    const [first, second, last] = within(log).getAllByRole("group")
    const firstMessage = within(first).getByRole("article")
    const lastMessage = within(last).getByRole("article")
    fireEvent.keyDown(log, { altKey: true, key: "ArrowDown" })
    expect(firstMessage).toHaveFocus()
    fireEvent.keyDown(firstMessage, { altKey: true, key: "ArrowUp" })
    expect(firstMessage).toHaveFocus()
    fireEvent.keyDown(firstMessage, { altKey: true, key: "ArrowDown" })
    expect(second).toHaveFocus()
    const comparedReply = within(second).getByRole("article", { name: "Compared reply" })
    comparedReply.focus()
    fireEvent.keyDown(comparedReply, { altKey: true, key: "ArrowDown" })
    expect(lastMessage).toHaveFocus()
    fireEvent.keyDown(lastMessage, { altKey: true, key: "ArrowDown" })
    expect(lastMessage).toHaveFocus()
    fireEvent.keyDown(lastMessage, { altKey: true, key: "ArrowUp" })
    expect(second).toHaveFocus()
  })

  it("visits visible Compare messages in both directions without entering the card controls or a nested log", () => {
    render(
      <VirtualChatTimeline
        blocks={["before", "compare", "after"]}
        getKey={String}
        messageBlocks={new Map()}
        log={{ label: "Transcript", busy: false, formatTurnLabel: String }}
        renderBlock={block => block === "compare" ? (
          <div>
            <div role="article" data-transcript-message="" tabIndex={-1}>Question</div>
            <div role="article" aria-label="Model card">
              <button>Choose this answer</button>
              <article data-transcript-message="" tabIndex={0}>Atlas</article>
            </div>
            <div role="log">
              <article data-transcript-message="" tabIndex={-1}>Embedded</article>
            </div>
            <div><article data-transcript-message="" tabIndex={0}>Iris</article></div>
          </div>
        ) : <article tabIndex={-1}>{block}</article>}
      />
    )
    const log = screen.getByRole("log", { name: "Transcript" })
    const order = ["before", "Question", "Atlas", "Iris", "after"]
    for (const key of ["ArrowDown", "ArrowUp"]) {
      log.focus()
      for (const text of key === "ArrowDown" ? order : [...order].reverse()) {
        fireEvent.keyDown(document.activeElement!, { altKey: true, key })
        expect(screen.getByText(text)).toHaveFocus()
      }
    }
    for (const text of ["Choose this answer", "Embedded"]) {
      const control = screen.getByText(text)
      control.focus()
      expect(fireEvent.keyDown(control, { altKey: true, key: "ArrowDown" })).toBe(true)
      expect(control).toHaveFocus()
    }
  })

  it("leaves inline controls and other keyboard chords alone", () => {
    renderTimeline(3)
    const editor = screen.getByRole("textbox", { name: "Edit message" })
    editor.focus()
    expect(fireEvent.keyDown(editor, { altKey: true, key: "ArrowUp" })).toBe(true)
    expect(editor).toHaveFocus()

    const compareAction = screen.getByRole("button", { name: "Reply to this model" })
    compareAction.focus()
    expect(fireEvent.keyDown(compareAction, { altKey: true, key: "ArrowDown" })).toBe(true)
    expect(compareAction).toHaveFocus()

    const turn = screen.getByRole("group", { name: "Chat turn 1 of 3" })
    turn.focus()
    expect(fireEvent.keyDown(turn, { altKey: true, keyCode: 229, key: "ArrowDown" })).toBe(true)
    expect(fireEvent.keyDown(turn, { altKey: true, shiftKey: true, key: "ArrowDown" })).toBe(true)
    expect(turn).toHaveFocus()
  })

  it("moves from the transcript to an offscreen turn without mounting the whole chat", async () => {
    const { parent, renderedIndexes } = renderTimeline()
    const log = screen.getByRole("log", { name: "Chat messages" })
    const last = { name: "Chat turn 1000 of 1000" }
    expect(within(log).queryByRole("group", last)).not.toBeInTheDocument()
    log.focus()

    fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })
    fireEvent.scroll(parent)
    const lastTurn = await within(log).findByRole("group", last)
    await waitFor(() => expect(within(lastTurn).getByRole("article")).toHaveFocus())
    expect(renderedIndexes.size).toBeLessThan(60)
  })

  it.each(["article", "action"])("keeps the focused %s mounted while scrolling, then releases it", async (target) => {
    const { parent, refreshMessages } = renderTimeline()
    const log = screen.getByRole("log")
    const focused = target === "article"
      ? within(log).getByText("row-0")
      : within(log).getByRole("button", { name: "Reply to this model" })
    focused.focus()
    parent.scrollTop = 10_000_000
    fireEvent.scroll(parent)

    await within(log).findByText("row-999")
    expect(focused).toHaveFocus()
    expect(within(log).getAllByRole("group").length).toBeLessThan(60)
    screen.getByRole("button", { name: "Outside transcript" }).focus()
    refreshMessages()
    await waitFor(() => expect(focused).not.toBeInTheDocument())
  })

  it.each(["reading", "left", "scrolled"])("checks late row measurements only for the current reader (%s)", async state => {
    const { parent } = renderTimeline()
    const log = screen.getByRole("log")
    log.focus()
    fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })
    fireEvent.scroll(parent)
    const article = await within(log).findByText("row-999")
    await waitFor(() => expect(article).toHaveFocus())
    const align = vi.fn()
    article.scrollIntoView = align
    resize.get(log)?.()
    expect(align).not.toHaveBeenCalled()
    if (state === "left") screen.getByRole("button", { name: "Outside transcript" }).focus()
    if (state === "scrolled") parent.scrollTop -= 500
    // Preceding rows can grow after focus, shifting the destination below the viewport.
    article.getBoundingClientRect = () => new DOMRect(0, 500, 800, 160)
    resize.get(log)?.()
    if (state === "reading") expect(align).toHaveBeenCalledWith({ block: "nearest" })
    else expect(align).not.toHaveBeenCalled()
    resize.get(log)?.()
    expect(align).toHaveBeenCalledTimes(state === "reading" ? 1 : 0)
  })

  it("keeps outside focus if the reader leaves before the destination mounts", async () => {
    const { parent } = renderTimeline()
    const log = screen.getByRole("log", { name: "Chat messages" })
    const outside = screen.getByRole("button", { name: "Outside transcript" })
    log.focus()
    fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })
    outside.focus()
    fireEvent.scroll(parent)

    expect(await within(log).findByRole("group", { name: "Chat turn 1000 of 1000" })).toBeInTheDocument()
    expect(outside).toHaveFocus()
  })

  it("completes the focus move when a message refresh keeps the same turn", async () => {
    const { parent, refreshMessages } = renderTimeline()
    const log = screen.getByRole("log", { name: "Chat messages" })
    log.focus()
    fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })
    refreshMessages()
    fireEvent.scroll(parent)

    const last = await within(log).findByRole("group", { name: "Chat turn 1000 of 1000" })
    expect(within(last).getByRole("article")).toHaveFocus()
  })
})
