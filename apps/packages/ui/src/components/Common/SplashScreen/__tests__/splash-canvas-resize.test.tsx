import { act, fireEvent, render, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { getSplashCardByName } from "@/data/splash-cards"
import SplashOverlay from "../SplashOverlay"

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it("keeps the running typewriter inside its parent in portrait and landscape", async () => {
  const media = window.matchMedia("(prefers-reduced-motion: reduce)")
  vi.spyOn(window, "matchMedia").mockReturnValue({ ...media, matches: false })
  vi.stubGlobal("ResizeObserver", undefined)
  let width = 800
  let height = 480
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect")
    .mockImplementation(() => new DOMRect(0, 0, width, height))
  const fillRect = vi.fn<CanvasRenderingContext2D["fillRect"]>()
  const fillText = vi.fn<CanvasRenderingContext2D["fillText"]>()
  vi.spyOn(HTMLCanvasElement.prototype, "getContext")
    .mockReturnValue({ fillRect, fillText } as unknown as CanvasRenderingContext2D)
  const frames = new Map<number, FrameRequestCallback>()
  let nextFrame = 0
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
    frames.set(++nextFrame, cb)
    return nextFrame
  })
  vi.stubGlobal("cancelAnimationFrame", (id: number) => frames.delete(id))
  const runFrame = (now: number) => {
    expect(frames.size).toBe(1)
    const [id, callback] = [...frames][0]
    frames.delete(id)
    fillRect.mockClear()
    fillText.mockClear()
    act(() => callback(now))
  }

  const view = render(<SplashOverlay
    card={{ ...getSplashCardByName("minimal_fade")!, duration: 10_000 }}
    message="Preview" onDismiss={vi.fn()}
  />)
  await waitFor(() => expect(frames.size).toBe(1))
  runFrame(1)
  for (const [w, h] of [[320, 800], [800, 480]]) {
    width = w
    height = h
    fireEvent(window, new Event("resize"))
    runFrame(2501)
    expect(fillRect.mock.calls.at(-1)).toEqual([0, 0, w, h])
    const glyphs = fillText.mock.calls
    expect(glyphs).toHaveLength(36)
    expect(glyphs.every(([, x, y]) => x >= 0 && x < w && y >= h / 2 && y < h * 0.55)).toBe(true)
  }
  view.unmount()
  expect(frames.size).toBe(0)
})
