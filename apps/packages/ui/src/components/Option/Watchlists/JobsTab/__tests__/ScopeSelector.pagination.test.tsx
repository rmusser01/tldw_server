import React from "react"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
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
          : fallbackOrOptions && typeof fallbackOrOptions === "object" && typeof fallbackOrOptions.defaultValue === "string"
            ? fallbackOrOptions.defaultValue
            : key
      if (!maybeOptions) return raw
      return raw.replace(/\{\{(\w+)\}\}/g, (_match, token) =>
        maybeOptions[token] == null ? "" : String(maybeOptions[token])
      )
    }
  })
}))

vi.mock("antd", () => ({
  Select: ({ placeholder, value = [], onChange, options = [] }: any) => (
    <div>
      <select
        aria-label={placeholder}
        data-testid="select"
        value={Array.isArray(value) ? (value[0] ?? "") : ""}
        onChange={(e) => {
          const val = e.currentTarget.value
          onChange?.(val ? [Number.isNaN(Number(val)) ? val : Number(val)] : [])
        }}
      >
        <option value="" />
        {options.map((opt: any) => (
          <option key={String(opt.value)} value={String(opt.value)} disabled={Boolean(opt.disabled)}>
            {String(opt.label)}
          </option>
        ))}
      </select>
    </div>
  ),
  Tabs: ({ activeKey, onChange, items }: any) => (
    <div data-testid="scope-tabs" data-active-key={activeKey}>
      <div>
        {items?.map((item: any) => (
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
      <div>{items?.find((item: any) => item.key === activeKey)?.children}</div>
    </div>
  ),
  Tag: ({ children }: { children: unknown }) => <span>{children as any}</span>
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistSources: (...args: unknown[]) => servicesMock.fetchWatchlistSources(...args),
  fetchWatchlistGroups: (...args: unknown[]) => servicesMock.fetchWatchlistGroups(...args),
  fetchWatchlistTags: (...args: unknown[]) => servicesMock.fetchWatchlistTags(...args)
}))

const makeSources = (count: number, start = 1) =>
  Array.from({ length: count }, (_entry, index) => {
    const id = start + index
    return {
      id,
      name: `Source ${id}`,
      url: `https://example.com/${id}`,
      source_type: "rss",
      active: true,
      tags: [],
      created_at: "2026-01-01T00:00:00Z",
      updated_at: null,
      last_scraped_at: null,
      status: null
    }
  })

describe("ScopeSelector source pagination", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    servicesMock.fetchWatchlistGroups.mockResolvedValue({ items: [], total: 0 })
    servicesMock.fetchWatchlistTags.mockResolvedValue({ items: [], total: 0 })
  })

  it("includes feed 501 in the same scoped catalog", async () => {
    servicesMock.fetchWatchlistSources
      .mockResolvedValueOnce({ items: makeSources(200), total: 501 })
      .mockResolvedValueOnce({ items: makeSources(200, 201), total: 501 })
      .mockResolvedValueOnce({ items: makeSources(101, 401), total: 501 })
    const view = render(<ScopeSelector watchlistId={9} value={{}} onChange={vi.fn()} />)
    fireEvent.click(view.getByTestId("tab-btn-sources"))
    await waitFor(() => expect(view.getByTestId("select")).toHaveTextContent("Source 501"))
    expect(servicesMock.fetchWatchlistSources).toHaveBeenLastCalledWith(
      { page: 3, size: 200, watchlist_id: 9 }, expect.any(AbortSignal)
    )
  })

  it("loads sources with backend-safe page size", async () => {
    servicesMock.fetchWatchlistSources
      .mockResolvedValueOnce({ items: makeSources(200, 1), total: 250 })
      .mockResolvedValueOnce({ items: makeSources(50, 201), total: 250 })

    render(<ScopeSelector value={{}} onChange={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalledTimes(2)
    })

    expect(servicesMock.fetchWatchlistSources).toHaveBeenNthCalledWith(1, {
      page: 1,
      size: 200
    }, expect.any(AbortSignal))
    expect(servicesMock.fetchWatchlistSources).toHaveBeenNthCalledWith(2, {
      page: 2,
      size: 200
    }, expect.any(AbortSignal))
  })

  it("shares a scope catalog request between selectors for the same watchlist", async () => {
    servicesMock.fetchWatchlistSources.mockResolvedValue({ items: makeSources(1), total: 1 })

    render(<>
      <ScopeSelector value={{}} onChange={vi.fn()} watchlistId={4} />
      <ScopeSelector value={{}} onChange={vi.fn()} watchlistId={4} />
    </>)

    await waitFor(() => expect(servicesMock.fetchWatchlistSources).toHaveBeenCalledTimes(1))
    expect(servicesMock.fetchWatchlistSources).toHaveBeenCalledWith(
      { watchlist_id: 4, page: 1, size: 200 },
      expect.any(AbortSignal)
    )
  })

  it("keeps active tab when editing selections, shows selection counts, and explains inactive feeds", async () => {
    servicesMock.fetchWatchlistSources.mockResolvedValue({
      items: [
        ...makeSources(1, 1),
        { ...makeSources(1, 2)[0], active: false, name: "Paused Feed" }
      ],
      total: 2
    })
    servicesMock.fetchWatchlistGroups.mockResolvedValue({
      items: [{ id: 10, name: "Security" }],
      total: 1
    })

    const Harness = () => {
      const [scope, setScope] = React.useState<{ sources?: number[]; groups?: number[]; tags?: string[] }>({
        sources: [1]
      })
      return <ScopeSelector value={scope} onChange={setScope} />
    }

    render(<Harness />)

    expect(await screen.findByTestId("scope-inactive-feeds-hint")).toHaveTextContent(
      /Inactive or paused feeds are disabled/
    )
    expect(screen.getByTestId("scope-count-sources")).toHaveTextContent("(1)")

    // Switch to Groups tab and select a group — active tab MUST remain "groups", never snap back to "sources"
    fireEvent.click(screen.getByTestId("tab-btn-groups"))
    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "groups")

    const groupSelect = screen.getByLabelText("Select groups to include")
    fireEvent.change(groupSelect, { target: { value: "10" } })

    expect(screen.getByTestId("scope-tabs")).toHaveAttribute("data-active-key", "groups")
    expect(screen.getByTestId("scope-count-groups")).toHaveTextContent("(1)")
    expect(screen.getByTestId("scope-union-explainer")).toHaveTextContent(/combined \(OR\)/i)
    expect(screen.getByTestId("scope-resolved-feed-count")).toHaveTextContent("1 unique feeds matched")
  })
})
