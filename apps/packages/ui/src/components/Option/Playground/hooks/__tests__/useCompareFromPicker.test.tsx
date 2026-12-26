import { act, renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { useCompareFromPicker } from "../useCompareFromPicker"

const setup = () => {
  const toggle = vi.fn()
  const announce = vi.fn()
  const view = renderHook(({ active }) => useCompareFromPicker({ active, toggle, announce }), {
    initialProps: { active: false }
  })
  return { toggle, announce, view }
}

describe("useCompareFromPicker", () => {
  it("turns Compare on, says so and opens Add models", () => {
    const { toggle, announce, view } = setup()
    act(() => view.result.current.start())
    expect(toggle).toHaveBeenCalledOnce()
    expect(announce).toHaveBeenCalledOnce()
    expect(view.result.current.addModelsRequest).toBe(1)
  })

  it("opens Add models again without announcing when Compare is already on", () => {
    const { toggle, announce, view } = setup()
    view.rerender({ active: true })
    act(() => view.result.current.start())
    act(() => view.result.current.start())
    expect(toggle).not.toHaveBeenCalled()
    expect(announce).not.toHaveBeenCalled()
    expect(view.result.current.addModelsRequest).toBe(2)
  })

  it("forgets the request when Compare turns off", () => {
    const { view } = setup()
    view.rerender({ active: true })
    act(() => view.result.current.start())
    view.rerender({ active: false })
    expect(view.result.current.addModelsRequest).toBe(0)
  })
})
