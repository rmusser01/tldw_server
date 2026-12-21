import { act, renderHook } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { useTextSelection } from "../useTextSelection"

afterEach(() => {
  vi.restoreAllMocks()
  document.getSelection()?.removeAllRanges()
})

it("captures a keyboard selection on its PDF page and keeps it when moving focus to an action", () => {
  const viewer = document.createElement("div")
  viewer.innerHTML = '<div data-page-number="4">Selected passage</div>'
  const node = viewer.firstChild!.firstChild!
  const range = document.createRange()
  range.selectNodeContents(node)
  range.getBoundingClientRect = () => new DOMRect(10, 30, 80, 12)
  const removeAllRanges = vi.fn()
  const nativeSelection = {
    rangeCount: 1, anchorNode: node, focusNode: node, isCollapsed: false,
    toString: () => "Selected passage", getRangeAt: () => range, removeAllRanges
  }
  vi.spyOn(window, "getSelection").mockReturnValue(nativeSelection as unknown as Selection)
  const { result } = renderHook(() => useTextSelection({ current: viewer }))
  act(() => { document.dispatchEvent(new Event("selectionchange")) })
  expect(result.current.selection).toMatchObject({ text: "Selected passage", page: 4 })
  nativeSelection.isCollapsed = true
  act(() => { document.dispatchEvent(new Event("selectionchange")) })
  expect(result.current.selection?.text).toBe("Selected passage")
  act(() => result.current.clearSelection())
  expect(result.current.selection).toBeNull()
  expect(removeAllRanges).toHaveBeenCalledOnce()
})

it("normalizes PDF highlight rects against .react-pdf__Page__canvas and merges same-line fragments", () => {
  const viewer = document.createElement("div")
  viewer.innerHTML =
    '<div data-page-number="2"><canvas class="react-pdf__Page__canvas"></canvas><div class="react-pdf__Page__textContent"><span>Deep reading passage</span></div></div>'
  const outerPage = viewer.firstChild as HTMLElement
  const canvas = outerPage.querySelector(".react-pdf__Page__canvas") as HTMLElement
  const span = outerPage.querySelector("span")!
  const textNode = span.firstChild!

  // Outer wrapper has a 20px vertical offset vs the rendered canvas
  outerPage.getBoundingClientRect = () => new DOMRect(100, 180, 612, 820)
  canvas.getBoundingClientRect = () => new DOMRect(100, 200, 612, 792)

  const range = document.createRange()
  range.selectNodeContents(textNode)
  range.getClientRects = () =>
    [
      new DOMRect(161.2, 279.2, 100, 15.84),
      new DOMRect(261.2, 279.2, 83.6, 15.84),
    ] as unknown as DOMRectList
  range.getBoundingClientRect = () => new DOMRect(161.2, 279.2, 183.6, 15.84)

  const nativeSelection = {
    rangeCount: 1,
    anchorNode: textNode,
    focusNode: textNode,
    isCollapsed: false,
    toString: () => "Deep reading passage",
    getRangeAt: () => range,
    removeAllRanges: vi.fn(),
  }
  vi.spyOn(window, "getSelection").mockReturnValue(nativeSelection as unknown as Selection)

  const { result } = renderHook(() => useTextSelection({ current: viewer }))
  act(() => {
    document.dispatchEvent(new Event("selectionchange"))
  })

  expect(result.current.selection?.page).toBe(2)
  expect(result.current.selection?.rects).toEqual([
    { x: 0.1, y: 0.1, width: 0.3, height: 0.02 },
  ])
})
