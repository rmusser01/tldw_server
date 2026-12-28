// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { TFunction } from "i18next"
import { ItemsActionBar, type ItemsActionBarProps } from "../ItemsActionBar"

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

const makeProps = (overrides: Partial<ItemsActionBarProps> = {}): ItemsActionBarProps => ({
  allPageItemsSelected: false,
  somePageItemsSelected: false,
  singleFeedSelected: false,
  checkingFeeds: false,
  checkFeedsDisabled: false,
  pageUnreviewedCount: 3,
  allFilteredUnreadEstimate: 12,
  busy: false,
  canCleanup: true,
  onToggleSelectPage: vi.fn(),
  onCheckFeeds: vi.fn(),
  onMarkPageRead: vi.fn(),
  onMarkAllFilteredRead: vi.fn(),
  onMarkOlderThanDaysRead: vi.fn(),
  onOpenCleanup: vi.fn(),
  t,
  ...overrides
})

describe("ItemsActionBar", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("renders always-visible controls with Check feeds when multiple feeds are in scope", () => {
    const props = makeProps()
    render(<ItemsActionBar {...props} />)

    const bar = screen.getByTestId("watchlists-items-tools")
    expect(bar).toBeInTheDocument()
    expect(bar.tagName).not.toBe("DETAILS")

    expect(screen.getByTestId("watchlists-items-select-page")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-check-feeds")).toHaveTextContent("Check feeds")
    expect(screen.getByTestId("watchlists-items-mark-page")).toHaveTextContent("Mark page read")
    expect(screen.getByTestId("watchlists-items-mark-all-filtered")).toHaveTextContent(
      "Mark all filtered read"
    )
    expect(screen.getByTestId("watchlists-items-cleanup-menu")).toBeEnabled()
  })

  it("labels the check button 'Check feed' when a single feed is selected", () => {
    render(<ItemsActionBar {...makeProps({ singleFeedSelected: true })} />)

    expect(screen.getByTestId("watchlists-items-check-feeds")).toHaveTextContent("Check feed")
  })

  it("wires select page, check feeds, mark page read, and mark all filtered read callbacks", () => {
    const props = makeProps()
    render(<ItemsActionBar {...props} />)

    fireEvent.click(screen.getByTestId("watchlists-items-select-page"))
    expect(props.onToggleSelectPage).toHaveBeenCalledWith(true)

    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    expect(props.onCheckFeeds).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    expect(props.onMarkPageRead).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    expect(props.onMarkAllFilteredRead).toHaveBeenCalledTimes(1)
  })

  it("disables mark buttons when counts are zero or busy", () => {
    render(
      <ItemsActionBar
        {...makeProps({
          pageUnreviewedCount: 0,
          allFilteredUnreadEstimate: 0
        })}
      />
    )

    expect(screen.getByTestId("watchlists-items-mark-page")).toBeDisabled()
    expect(screen.getByTestId("watchlists-items-mark-all-filtered")).toBeDisabled()
  })

  it("disables Clean up with tooltip explaining to select a Watchlist first when canCleanup is false", async () => {
    const user = userEvent.setup()
    render(<ItemsActionBar {...makeProps({ canCleanup: false })} />)

    const trigger = screen.getByTestId("watchlists-items-cleanup-menu")
    expect(trigger).toBeDisabled()

    await user.hover(trigger.parentElement ?? trigger)
    expect(await screen.findByText("Select a Watchlist first")).toBeInTheDocument()
  })

  it("opens Clean up popover menu and dispatches mark-older and delete presets", async () => {
    const props = makeProps()
    render(<ItemsActionBar {...props} />)

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    expect(await screen.findByRole("menuitem", { name: "Mark older than 7 days read" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Mark older than 30 days read" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Delete read items" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Delete older than 7 days" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Delete older than 30 days" })).toBeInTheDocument()
    expect(screen.getByRole("menuitem", { name: "Custom cleanup…" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("menuitem", { name: "Mark older than 7 days read" }))
    expect(props.onMarkOlderThanDaysRead).toHaveBeenCalledWith(7)

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Mark older than 30 days read" }))
    expect(props.onMarkOlderThanDaysRead).toHaveBeenCalledWith(30)

    const cases: Array<[string, "read" | "older7" | "older30" | "custom"]> = [
      ["Delete read items", "read"],
      ["Delete older than 7 days", "older7"],
      ["Delete older than 30 days", "older30"],
      ["Custom cleanup…", "custom"]
    ]
    for (const [label, expectedPreset] of cases) {
      fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
      fireEvent.click(await screen.findByRole("menuitem", { name: label }))
      await waitFor(() => {
        expect(props.onOpenCleanup).toHaveBeenLastCalledWith(expectedPreset)
      })
    }
  })
})
