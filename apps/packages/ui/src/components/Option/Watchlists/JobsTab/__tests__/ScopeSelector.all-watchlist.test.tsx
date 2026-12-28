// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import type { JobScope } from "@/types/watchlists"
import { ScopeSelector } from "../ScopeSelector"

const servicesMock = vi.hoisted(() => ({
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistGroups: vi.fn(),
  fetchWatchlistTags: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      maybeOptions?: Record<string, unknown>
    ) => {
      const raw =
        typeof fallbackOrOptions === "string"
          ? fallbackOrOptions
          : fallbackOrOptions &&
              typeof fallbackOrOptions === "object" &&
              typeof fallbackOrOptions.defaultValue === "string"
            ? fallbackOrOptions.defaultValue
            : key
      if (!maybeOptions) return raw
      return raw.replace(/\{\{(\w+)\}\}/g, (_match, token) =>
        maybeOptions[token] == null ? "" : String(maybeOptions[token])
      )
    }
  })
}))

interface MockOption {
  value: string | number
  label: string
  disabled?: boolean
}

interface MockTabItem {
  key: string
  label: React.ReactNode
  children: React.ReactNode
}

vi.mock("antd", () => ({
  Select: ({
    placeholder,
    value = [],
    onChange,
    options = []
  }: {
    placeholder?: string
    value?: Array<string | number>
    onChange?: (next: Array<string | number>) => void
    options?: MockOption[]
  }) => (
    <select
      aria-label={placeholder}
      data-testid="scope-select"
      value={Array.isArray(value) ? (value[0] ?? "") : ""}
      onChange={(event) => {
        const val = event.currentTarget.value
        onChange?.(val ? [Number.isNaN(Number(val)) ? val : Number(val)] : [])
      }}
    >
      <option value="" />
      {options.map((opt) => (
        <option
          key={String(opt.value)}
          value={String(opt.value)}
          disabled={Boolean(opt.disabled)}
        >
          {String(opt.label)}
        </option>
      ))}
    </select>
  ),
  Tabs: ({
    activeKey,
    onChange,
    items
  }: {
    activeKey?: string
    onChange?: (key: string) => void
    items?: MockTabItem[]
  }) => (
    <div data-testid="scope-tabs" data-active-key={activeKey}>
      <div>
        {items?.map((item) => (
          <button
            key={item.key}
            type="button"
            data-testid={`tab-btn-${item.key}`}
            onClick={() => onChange?.(item.key)}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div>{items?.find((item) => item.key === activeKey)?.children}</div>
    </div>
  ),
  Tag: ({ children }: { children?: React.ReactNode }) => <span>{children}</span>
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistSources: (...args: unknown[]) => servicesMock.fetchWatchlistSources(...args),
  fetchWatchlistGroups: (...args: unknown[]) => servicesMock.fetchWatchlistGroups(...args),
  fetchWatchlistTags: (...args: unknown[]) => servicesMock.fetchWatchlistTags(...args)
}))

const sampleSources = [
  {
    id: 1,
    name: "Alpha Feed",
    url: "https://example.com/alpha.xml",
    source_type: "rss",
    active: true,
    tags: ["news"],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: null,
    last_scraped_at: null,
    status: "healthy"
  },
  {
    id: 2,
    name: "Beta Feed",
    url: "https://example.com/beta.xml",
    source_type: "rss",
    active: false,
    tags: ["tech"],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: null,
    last_scraped_at: null,
    status: "paused"
  },
  {
    id: 3,
    name: "Gamma Feed",
    url: "https://example.com/gamma.xml",
    source_type: "rss",
    active: true,
    tags: ["science"],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: null,
    last_scraped_at: null,
    status: "healthy"
  }
]

describe("ScopeSelector all-watchlist dynamic mode", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    servicesMock.fetchWatchlistSources.mockResolvedValue({
      items: sampleSources,
      total: sampleSources.length
    })
    servicesMock.fetchWatchlistGroups.mockResolvedValue({
      items: [{ id: 10, name: "Priority" }],
      total: 1
    })
    servicesMock.fetchWatchlistTags.mockResolvedValue({
      items: [{ name: "news" }],
      total: 1
    })
  })

  it("shows 'all' mode first and selects it by default when watchlistId is set and scope is empty", async () => {
    render(<ScopeSelector watchlistId={7} value={{}} onChange={vi.fn()} />)

    const allTab = await screen.findByTestId("watchlists-scope-mode-all")
    expect(allTab).toHaveTextContent("All feeds in this Watchlist")
    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "all")
    const tabButtons = screen.getAllByRole("button")
    expect(tabButtons[0]).toContainElement(allTab)
  })

  it("counts all loaded feeds including paused warnings when all_watchlist_sources is true", async () => {
    render(
      <ScopeSelector
        watchlistId={7}
        value={{ all_watchlist_sources: true }}
        onChange={vi.fn()}
      />
    )

    await waitFor(() => {
      expect(screen.getByTestId("scope-resolved-feed-count")).toHaveTextContent(
        "3 unique feeds matched"
      )
    })
    expect(screen.getByTestId("scope-paused-selection-warning")).toHaveTextContent(
      "1 matched feed(s) are paused"
    )
  })

  it("clears explicit selections when switching to 'all' and clears all_watchlist_sources when switching to explicit modes", async () => {
    const onChange = vi.fn<(scope: JobScope) => void>()
    const Harness = () => {
      const [scope, setScope] = React.useState<JobScope>({
        sources: [1],
        groups: [10],
        tags: ["news"]
      })
      return (
        <ScopeSelector
          watchlistId={7}
          value={scope}
          onChange={(next) => {
            onChange(next)
            setScope(next)
          }}
        />
      )
    }

    render(<Harness />)

    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "sources")

    fireEvent.click(screen.getByTestId("tab-btn-all"))
    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "all")
    expect(onChange).toHaveBeenLastCalledWith({ all_watchlist_sources: true })

    fireEvent.click(screen.getByTestId("tab-btn-groups"))
    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "groups")
    expect(onChange).toHaveBeenLastCalledWith({})
  })

  it("omits 'all' mode when watchlistId is absent and scope is explicit", async () => {
    render(<ScopeSelector watchlistId={null} value={{}} onChange={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "sources")
    })
    expect(screen.queryByTestId("watchlists-scope-mode-all")).not.toBeInTheDocument()
  })

  it("switches active tab to 'all' when value transitions externally to all_watchlist_sources", async () => {
    const { rerender } = render(
      <ScopeSelector watchlistId={7} value={{ sources: [1] }} onChange={vi.fn()} />
    )

    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "sources")

    rerender(
      <ScopeSelector watchlistId={7} value={{ all_watchlist_sources: true }} onChange={vi.fn()} />
    )

    await waitFor(() => {
      expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "all")
    })
  })
})
