// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { TFunction } from "i18next"
import {
  ItemsCleanupModal,
  type ItemsCleanupOptions,
  type ItemsCleanupPreviewResult
} from "../ItemsCleanupModal"

const interpolate = (template: string, values?: Record<string, unknown>) => {
  if (!values) return template
  return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
    const value = values[token]
    return value == null ? "" : String(value)
  })
}

const t = ((
  key: string,
  fallbackOrOptions?: string | { defaultValue?: string },
  maybeOptions?: Record<string, unknown>
) => {
  if (typeof fallbackOrOptions === "string") {
    return interpolate(fallbackOrOptions, maybeOptions)
  }
  if (fallbackOrOptions && typeof fallbackOrOptions === "object" && fallbackOrOptions.defaultValue) {
    return interpolate(fallbackOrOptions.defaultValue, maybeOptions)
  }
  return key
}) as unknown as TFunction<["watchlists", "common"]>

const createDeferred = <TValue,>() => {
  let resolve!: (value: TValue | PromiseLike<TValue>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<TValue>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const makePreview = (
  overrides: Partial<ItemsCleanupPreviewResult> = {}
): ItemsCleanupPreviewResult => ({
  deletable: 12,
  skipped_queued_count: 0,
  capped: false,
  limit: 10000,
  ...overrides
})

describe("ItemsCleanupModal", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("initializes 'read' preset defaults, previews on open, and renders scope and live counts", async () => {
    const onPreview = vi.fn(async () =>
      makePreview({ deletable: 14, skipped_queued_count: 3, capped: true, limit: 500 })
    )
    const onConfirm = vi.fn(async () => {})
    const onClose = vi.fn()

    render(
      <ItemsCleanupModal
        open
        preset="read"
        scopeLabel="Tech Daily"
        onPreview={onPreview}
        onConfirm={onConfirm}
        onClose={onClose}
        t={t}
      />
    )

    expect(await screen.findByTestId("watchlists-items-cleanup-modal")).toBeInTheDocument()
    expect(screen.getByText("Tech Daily")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-exclude-queued")).toBeChecked()

    await waitFor(() => {
      expect(onPreview).toHaveBeenCalledWith({
        olderThanDays: undefined,
        readOnly: true,
        excludeQueued: true
      })
    })

    expect(await screen.findByText("Will delete 14 updates")).toBeInTheDocument()
    expect(screen.getByText("3 items queued for a briefing will be kept.")).toBeInTheDocument()
    expect(screen.getByText(/500/)).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeEnabled()
  })

  it("initializes older7 and older30 presets accurately", async () => {
    const onPreview = vi.fn(async () => makePreview({ deletable: 5 }))

    const { rerender } = render(
      <ItemsCleanupModal
        open
        preset="older7"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    await waitFor(() => {
      expect(onPreview).toHaveBeenCalledWith({
        olderThanDays: 7,
        readOnly: false,
        excludeQueued: true
      })
    })

    rerender(
      <ItemsCleanupModal
        open
        preset="older30"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    await waitFor(() => {
      expect(onPreview).toHaveBeenLastCalledWith({
        olderThanDays: 30,
        readOnly: false,
        excludeQueued: true
      })
    })
  })

  it("re-previews on option changes and ignores stale out-of-order responses", async () => {
    const first = createDeferred<ItemsCleanupPreviewResult>()
    const second = createDeferred<ItemsCleanupPreviewResult>()
    const onPreview = vi.fn((options: ItemsCleanupOptions) => {
      if (options.excludeQueued) return first.promise
      return second.promise
    })

    render(
      <ItemsCleanupModal
        open
        preset="custom"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    expect(await screen.findByTestId("watchlists-items-cleanup-confirm")).toBeDisabled()

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-exclude-queued"))

    await waitFor(() => {
      expect(onPreview).toHaveBeenLastCalledWith({
        olderThanDays: undefined,
        readOnly: false,
        excludeQueued: false
      })
    })

    // Resolve the newer response first, then the stale response.
    second.resolve(makePreview({ deletable: 9 }))
    expect(await screen.findByText("Will delete 9 updates")).toBeInTheDocument()

    first.resolve(makePreview({ deletable: 99 }))
    await Promise.resolve()
    expect(screen.getByText("Will delete 9 updates")).toBeInTheDocument()
    expect(screen.queryByText("Will delete 99 updates")).not.toBeInTheDocument()
  })

  it("shows error state and disables confirm when preview fails", async () => {
    const onPreview = vi.fn(async () => {
      throw new Error("boom")
    })

    render(
      <ItemsCleanupModal
        open
        preset="read"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    expect(await screen.findByRole("alert")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeDisabled()
  })

  it("disables confirm when deletable count is zero", async () => {
    render(
      <ItemsCleanupModal
        open
        preset="read"
        scopeLabel="All Feeds"
        onPreview={async () => makePreview({ deletable: 0, skipped_queued_count: 2 })}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    expect(await screen.findByText("Will delete 0 updates")).toBeInTheDocument()
    expect(screen.getByText("2 items queued for a briefing will be kept.")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeDisabled()
  })

  it("passes updated options to onConfirm when confirmed", async () => {
    const onPreview = vi.fn(async () => makePreview({ deletable: 7 }))
    const onConfirm = vi.fn(async () => {})

    render(
      <ItemsCleanupModal
        open
        preset="custom"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={onConfirm}
        onClose={vi.fn()}
        t={t}
      />
    )

    await screen.findByText("Will delete 7 updates")

    const ageSelect = screen.getByRole("combobox", { name: "Age" })
    fireEvent.mouseDown(ageSelect)
    fireEvent.click(await screen.findByText("Older than 14 days"))

    fireEvent.click(screen.getByRole("checkbox", { name: "Read items only" }))

    await waitFor(() => {
      expect(onPreview).toHaveBeenLastCalledWith({
        olderThanDays: 14,
        readOnly: true,
        excludeQueued: true
      })
    })

    await screen.findByText("Will delete 7 updates")
    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-confirm"))

    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalledWith({
        olderThanDays: 14,
        readOnly: true,
        excludeQueued: true
      })
    })
  })

  it("clears stale preview and disables confirm when reopened with the same preset", async () => {
    const secondPreview = createDeferred<ItemsCleanupPreviewResult>()
    const onPreview = vi
      .fn<(options: ItemsCleanupOptions) => Promise<ItemsCleanupPreviewResult>>()
      .mockResolvedValueOnce(makePreview({ deletable: 12 }))
      .mockReturnValueOnce(secondPreview.promise)

    const { rerender } = render(
      <ItemsCleanupModal
        open
        preset="read"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    expect(await screen.findByText("Will delete 12 updates")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeEnabled()

    rerender(
      <ItemsCleanupModal
        open={false}
        preset="read"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    rerender(
      <ItemsCleanupModal
        open
        preset="read"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={vi.fn(async () => {})}
        onClose={vi.fn()}
        t={t}
      />
    )

    await waitFor(() => expect(onPreview).toHaveBeenCalledTimes(2))
    expect(screen.queryByText("Will delete 12 updates")).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeDisabled()

    secondPreview.resolve(makePreview({ deletable: 4 }))
    expect(await screen.findByText("Will delete 4 updates")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-confirm")).toBeEnabled()
  })
})
