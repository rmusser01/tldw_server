import React from "react"
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useQuizTimer } from "../useQuizTimer"

const startedAt = "2026-02-18T10:00:00Z"
const timed = { attemptId: 7, startedAt, timeLimitSeconds: 2, enabled: true }

describe("timed quiz attempts", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date(startedAt))
  })
  afterEach(() => { vi.useRealTimers() })

  it("keeps the clock stable across parent renders and uses the latest expiry callback", () => {
    vi.setSystemTime(new Date("2026-02-18T10:00:00.250Z"))
    const initial = vi.fn()
    const latest = vi.fn()
    const render = vi.fn()
    const view = renderHook(({ onExpire }) => {
      render()
      return useQuizTimer({ startedAt, timeLimitSeconds: timed.timeLimitSeconds, onExpire })
    }, { initialProps: { onExpire: () => initial() } })
    const settled = render.mock.calls.length
    for (let i = 0; i < 12; i++) view.rerender({ onExpire: () => latest() })
    expect(render).toHaveBeenCalledTimes(settled + 12)
    expect(view.result.current?.formattedTime).toBe("0:02")
    act(() => { vi.advanceTimersByTime(750) })
    expect(view.result.current?.formattedTime).toBe("0:01")
    expect(latest).not.toHaveBeenCalled()
    act(() => { vi.advanceTimersByTime(1000) })
    expect(view.result.current?.isExpired).toBe(true)
    expect(initial).not.toHaveBeenCalled()
    expect(latest).toHaveBeenCalledOnce()
    expect(vi.getTimerCount()).toBe(0)
  })

  it("expires each attempt once when it opens past the deadline, including StrictMode replay", () => {
    vi.setSystemTime(new Date("2026-02-18T10:00:05Z"))
    const expired = vi.fn()
    const view = renderHook(({ attemptId, onExpire }) => useQuizTimer({ ...timed, attemptId, onExpire }), {
      initialProps: { attemptId: 7, onExpire: () => expired(7) },
      wrapper: React.StrictMode
    })
    expect(view.result.current?.formattedTime).toBe("0:00")
    expect(expired.mock.calls).toEqual([[7]])
    view.rerender({ attemptId: 8, onExpire: () => expired(8) })
    view.rerender({ attemptId: 8, onExpire: () => expired(8) })
    act(() => { vi.advanceTimersByTime(5000) })
    expect(expired.mock.calls).toEqual([[7], [8]])
    expect(vi.getTimerCount()).toBe(0)
  })

  it("restarts for a new deadline and releases its timer on disable and unmount", () => {
    const onExpire = vi.fn()
    type Settings = { attemptId: number; startedAt: string; timeLimitSeconds: number | null; enabled: boolean }
    const view = renderHook((settings: Settings) => useQuizTimer({ ...settings, onExpire }), { initialProps: timed })
    act(() => { vi.advanceTimersByTime(2000) })
    expect(onExpire).toHaveBeenCalledOnce()
    const next = { ...timed, attemptId: 8, startedAt: new Date().toISOString(), timeLimitSeconds: 4 }
    view.rerender(next)
    expect(view.result.current?.formattedTime).toBe("0:04")
    expect(vi.getTimerCount()).toBe(1)
    view.rerender({ ...next, enabled: false })
    expect(view.result.current).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
    view.rerender({ ...next, timeLimitSeconds: null })
    expect(view.result.current).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
    view.rerender(next)
    view.unmount()
    expect(vi.getTimerCount()).toBe(0)
    act(() => { vi.advanceTimersByTime(5000) })
    expect(onExpire).toHaveBeenCalledOnce()
  })
})
