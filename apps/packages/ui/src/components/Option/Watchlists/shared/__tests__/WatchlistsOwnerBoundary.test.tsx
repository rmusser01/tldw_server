// @vitest-environment jsdom
import React from "react"
import { act, renderHook } from "@testing-library/react"
import type { StorageAreaName } from "@plasmohq/storage"
import { expect, it, vi } from "vitest"
import * as safeStorage from "@/utils/safe-storage"
import { useWatchlistsOwnerSignal, WatchlistsOwnerBoundary } from "../WatchlistsOwnerBoundary"

it("preserves a known owner and fences even consecutive invalid storage notifications", () => {
  const storage = safeStorage.createSafeStorage()
  const watch = vi.spyOn(storage, "watch").mockReturnValue(true)
  const unwatch = vi.spyOn(storage, "unwatch").mockReturnValue(true)
  vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
  const changed = vi.fn()
  const { result, unmount } = renderHook(useWatchlistsOwnerSignal, {
    wrapper: ({ children }) => (
      <WatchlistsOwnerBoundary onOwnerChange={changed}>
        <WatchlistsOwnerBoundary>{children}</WatchlistsOwnerBoundary>
      </WatchlistsOwnerBoundary>
    )
  })
  const previous = result.current
  const config = { serverUrl: "https://one.test", authMode: "single-user", apiKey: "fixture" }
  const notify = (oldValue: unknown, newValue: unknown) =>
    watch.mock.calls[0][0].tldwConfig({ oldValue, newValue }, "local" as StorageAreaName)
  act(() => { notify(config, { ...config }) })
  expect(previous.aborted).toBe(false)
  act(() => {
    notify({}, {})
    expect(previous.aborted).toBe(true)
    notify(config, { ...config, serverUrl: "https://two.test" })
  })
  expect(changed).toHaveBeenCalledTimes(2)
  expect(result.current.aborted).toBe(false)
  expect(result.current).not.toBe(previous)
  unmount()
  expect(unwatch).toHaveBeenCalledWith(watch.mock.calls[0][0])
})
