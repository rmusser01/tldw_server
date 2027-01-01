import { renderHook } from "@testing-library/react"
import { expect, it } from "vitest"
import { useWatchlistDraftGuard } from "../useWatchlistDraftGuard"

it("protects unsaved edits only until saved, dismissed or unmounted", () => {
  const mayLeave = () => window.dispatchEvent(new Event("beforeunload", { cancelable: true }))
  const { rerender, unmount } = renderHook(useWatchlistDraftGuard, { initialProps: false })
  expect(mayLeave()).toBe(true)
  rerender(true)
  expect(mayLeave()).toBe(false)
  rerender(false)
  expect(mayLeave()).toBe(true)
  rerender(true)
  unmount()
  expect(mayLeave()).toBe(true)
})
