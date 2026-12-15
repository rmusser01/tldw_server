// @vitest-environment jsdom
import React from "react"
import { renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { useGreetingHistorySync } from "../useGreetingHistorySync"

it("projects the same transcript once on mount and again when greetings change", () => {
  const history = vi.fn()
  const messages = { current: [] }
  const project = vi.fn(() => [])
  const view = renderHook(
    (enabled) => useGreetingHistorySync(messages, enabled, project, history),
    { initialProps: true, wrapper: React.StrictMode }
  )
  expect(history).toHaveBeenCalledTimes(1)
  view.rerender(false)
  expect(history).toHaveBeenCalledTimes(2)
  view.result.current()
  expect(history).toHaveBeenCalledTimes(3)
})
