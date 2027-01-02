// @vitest-environment jsdom

import React from "react"
import i18next from "i18next"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { SourcesTab } from "../SourcesTab"
import commonEn from "@/assets/locale/en/common.json"
import watchlistsEn from "@/assets/locale/en/watchlists.json"

const ADVANCED_COLUMNS_STORAGE_KEY = "watchlists:sources:advanced-columns:v1"

type SourceRecord = {
  id: number
  name: string
  url: string
  source_type: "rss" | "site" | "forum"
  active: boolean
  tags: string[]
  group_ids?: number[]
  watchlist_ids?: number[]
  settings?: Record<string, unknown> | null
  status: string
  created_at: string
  updated_at: string
  last_scraped_at: string | null
}

const mocks = vi.hoisted(() => ({
  fetchWatchlistSourcesMock: vi.fn(),
  fetchWatchlistTagsMock: vi.fn(),
  fetchWatchlistGroupsMock: vi.fn(),
  fetchWatchlistJobsMock: vi.fn(),
  getSourceSeenStatsMock: vi.fn(),
  exportOpmlMock: vi.fn(),
  checkWatchlistSourcesNowMock: vi.fn(),
  modalConfirmMock: vi.fn(),
  createWatchlistSourceMock: vi.fn(),
  deleteWatchlistSourceMock: vi.fn(),
  restoreWatchlistSourceMock: vi.fn(),
  updateWatchlistSourceMock: vi.fn(),
  updateWatchlistJobMock: vi.fn(),
  messageSuccessMock: vi.fn(),
  messageInfoMock: vi.fn(),
  messageWarningMock: vi.fn(),
  messageErrorMock: vi.fn(),
  sourceFormModalProps: { current: null as any },
  groupsTreeProps: { current: null as any },
  showUndoNotificationMock: vi.fn(),
  i18nRef: { current: null as ReturnType<typeof i18next.createInstance> | null },
  translate: (key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
    const fallback = typeof defaultValue === "string" ? defaultValue : undefined
    return mocks.i18nRef.current?.t(key, { defaultValue: fallback, ...options }) ?? key
  },
  storeStateRef: { current: {} as Record<string, any> },
  viewportRef: { isConstrained: false }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mocks.translate
  })
}))

vi.mock("antd", () => {
  const Button = ({ children, onClick, loading, disabled, danger: _danger, ...rest }: any) => (
    <button
      type="button"
      disabled={Boolean(loading || disabled)}
      onClick={(event) => onClick?.(event)}
      {...rest}
    >
      {children}
    </button>
  )

  const Search = ({ value, onChange, onSearch }: any) => (
    <input
      value={value || ""}
      onChange={(event) => onChange?.(event)}
      onKeyDown={(event) => {
        if (event.key === "Enter") onSearch?.(event.currentTarget.value)
      }}
    />
  )

  const Select = ({
    value,
    onChange,
    options = [],
    placeholder,
    allowClear: _allowClear,
    className: _className,
    size: _size,
    ...rest
  }: any) => (
    <select
      aria-label={placeholder ?? "select"}
      value={value ?? ""}
      onChange={(event) => onChange?.(event.currentTarget.value || null)}
      {...rest}
    >
      <option value="" />
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)}>
          {String(option.label)}
        </option>
      ))}
    </select>
  )

  const Table = ({ dataSource = [], columns = [], rowSelection }: any) => (
    <table data-testid="sources-table">
      <tbody>
        {dataSource.map((record: SourceRecord, rowIndex: number) => (
          <tr key={record.id ?? rowIndex}>
            {rowSelection ? (
              <td>
                <input
                  type="checkbox"
                  aria-label={`Select ${record.name}`}
                  checked={rowSelection.selectedRowKeys.includes(record.id)}
                  onChange={() => {
                    const nextKeys = rowSelection.selectedRowKeys.includes(record.id)
                      ? rowSelection.selectedRowKeys.filter((key: React.Key) => key !== record.id)
                      : [...rowSelection.selectedRowKeys, record.id]
                    rowSelection.onChange(nextKeys)
                  }}
                />
              </td>
            ) : null}
            {columns.map((column: any, columnIndex: number) => {
              const key = String(column.key ?? column.dataIndex ?? columnIndex)
              const value = column.dataIndex ? record[column.dataIndex as keyof SourceRecord] : undefined
              const content = column.render ? column.render(value, record, rowIndex) : value
              return <td key={key}>{content}</td>
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )

  return {
    Alert: ({ title, description, action }: any) => (
      <div>
        <div>{title}</div>
        <div>{description}</div>
        {action}
      </div>
    ),
    Button,
    Empty: ({ description, children }: any) => (
      <div>
        <div>{description}</div>
        {children}
      </div>
    ),
    Input: { Search },
    Modal: { confirm: (...args: unknown[]) => mocks.modalConfirmMock(...args) },
    Popover: ({ children, content, open, onOpenChange }: any) => (
      <span data-testid="mock-popover">
        <span onClick={() => onOpenChange?.(!open)}>{children}</span>
        {open ? <div data-testid="mock-popover-content">{content}</div> : null}
      </span>
    ),
    Select,
    Space: ({ children }: any) => <>{children}</>,
    Switch: ({ checked, onChange, ...rest }: any) => (
      <button
        type="button"
        role="switch"
        aria-checked={Boolean(checked)}
        onClick={() => onChange?.(!checked)}
        {...rest}
      />
    ),
    Table,
    Tag: ({ children }: any) => <span>{children}</span>,
    Tooltip: ({ children }: any) => <>{children}</>,
    message: {
      success: (...args: unknown[]) => mocks.messageSuccessMock(...args),
      info: (...args: unknown[]) => mocks.messageInfoMock(...args),
      warning: (...args: unknown[]) => mocks.messageWarningMock(...args),
      error: (...args: unknown[]) => mocks.messageErrorMock(...args)
    }
  }
})

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({
    showUndoNotification: (...args: any[]) => mocks.showUndoNotificationMock(...args)
  })
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

vi.mock("@/services/watchlists", () => ({
  getWatchlistSettings: vi.fn().mockResolvedValue({ forums_enabled: false }),
  checkWatchlistSourcesNow: (...args: any[]) => mocks.checkWatchlistSourcesNowMock(...args),
  createWatchlistSource: (...args: any[]) => mocks.createWatchlistSourceMock(...args),
  deleteWatchlistSource: (...args: any[]) => mocks.deleteWatchlistSourceMock(...args),
  restoreWatchlistSource: (...args: any[]) => mocks.restoreWatchlistSourceMock(...args),
  exportOpml: (...args: any[]) => mocks.exportOpmlMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  getSourceSeenStats: (...args: any[]) => mocks.getSourceSeenStatsMock(...args),
  fetchWatchlistSources: (...args: any[]) => mocks.fetchWatchlistSourcesMock(...args),
  fetchWatchlistGroups: (...args: any[]) => mocks.fetchWatchlistGroupsMock(...args),
  fetchWatchlistTags: (...args: any[]) => mocks.fetchWatchlistTagsMock(...args),
  updateWatchlistJob: (...args: any[]) => mocks.updateWatchlistJobMock(...args),
  updateWatchlistSource: (...args: any[]) => mocks.updateWatchlistSourceMock(...args)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: any) => unknown) =>
    selector(mocks.storeStateRef.current)
}))

vi.mock("../../shared/useWatchlistsViewport", () => ({
  useWatchlistsViewport: () => mocks.viewportRef
}))

vi.mock("../SourceFormModal", () => ({
  SourceFormModal: (props: any) => {
    mocks.sourceFormModalProps.current = props
    if (!props.open) return null
    const initialValues = props.initialValues || {}
    return (
      <div data-testid="source-form-modal">
        <div data-testid="source-form-mode">{props.mode || ""}</div>
        <div data-testid="source-form-name">{initialValues.name || ""}</div>
        <div data-testid="source-form-url">{initialValues.url || ""}</div>
        <button
          type="button"
          data-testid="source-form-submit"
          onClick={() =>
            props.onSubmit({
              name: initialValues.name,
              url: "https://copy.example.com/feed.xml",
              source_type: initialValues.source_type,
              tags: initialValues.tags,
              settings: initialValues.settings
            })
          }
        >
          submit
        </button>
      </div>
    )
  }
}))

vi.mock("../GroupsTree", () => ({
  GroupsTree: (props: any) => {
    mocks.groupsTreeProps.current = props
    return null
  }
}))

vi.mock("../SourcesBulkImport", () => ({
  SourcesBulkImport: () => null
}))

vi.mock("../SourceSeenDrawer", () => ({
  SourceSeenDrawer: () => null
}))

const buildSource = (id: number): SourceRecord => ({
  id,
  name: `Feed ${id}`,
  url: `https://example.com/feed-${id}.xml`,
  source_type: "rss",
  active: true,
  tags: ["tech", "ai"],
  group_ids: [7],
  watchlist_ids: [3],
  settings: {
    fetch_mode: "rss",
    dedupe_identity: ["canonical_url", "title"]
  },
  status: "healthy",
  created_at: "2026-02-20T00:00:00Z",
  updated_at: "2026-02-20T00:00:00Z",
  last_scraped_at: "2026-02-21T00:00:00Z"
})

const baseState = (overrides: Record<string, unknown> = {}) => ({
  sources: [buildSource(101)],
  sourcesLoading: false,
  sourcesTotal: 1,
  sourcesSearch: "",
  sourcesPage: 1,
  sourcesPageSize: 20,
  tags: [],
  groups: [],
  groupsLoading: false,
  selectedGroupId: null,
  selectedTagName: null,
  selectedWatchlistId: 42,
  sourceFormOpen: false,
  sourceFormEditId: null,
  setSources: vi.fn(),
  setSourcesLoading: vi.fn(),
  setSourcesSearch: vi.fn(),
  setSourcesPage: vi.fn(),
  setSourcesPageSize: vi.fn(),
  setTags: vi.fn(),
  setGroups: vi.fn(),
  setGroupsLoading: vi.fn(),
  setActiveTab: vi.fn(),
  setSelectedGroupId: vi.fn(),
  setSelectedTagName: vi.fn(),
  openSourceForm: vi.fn((editId?: number | null) => {
    mocks.storeStateRef.current = {
      ...mocks.storeStateRef.current,
      sourceFormOpen: true,
      sourceFormEditId: editId ?? null
    }
  }),
  openJobForm: vi.fn(),
  closeSourceForm: vi.fn(() => {
    mocks.storeStateRef.current = {
      ...mocks.storeStateRef.current,
      sourceFormOpen: false,
      sourceFormEditId: null
    }
  }),
  addSource: vi.fn(),
  updateSourceInList: vi.fn(),
  removeSource: vi.fn(),
  ...overrides
})

describe("SourcesTab advanced details disclosure", () => {
  beforeAll(async () => {
    const instance = i18next.createInstance()
    await instance.init({
      lng: "en",
      fallbackLng: false,
      resources: {
        en: {
          common: commonEn,
          watchlists: watchlistsEn
        }
      },
      ns: ["watchlists", "common"],
      defaultNS: "watchlists",
      interpolation: { escapeValue: false }
    })
    mocks.i18nRef.current = instance
  })

  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.removeItem(ADVANCED_COLUMNS_STORAGE_KEY)
    mocks.viewportRef.isConstrained = false

    mocks.storeStateRef.current = baseState()
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [buildSource(101)],
      total: 1,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.fetchWatchlistTagsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistGroupsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.getSourceSeenStatsMock.mockResolvedValue({
      source_id: 101,
      defer_until: null,
      consec_not_modified: 0
    })
    mocks.exportOpmlMock.mockResolvedValue("<opml></opml>")
    mocks.checkWatchlistSourcesNowMock.mockResolvedValue({ items: [] })
    mocks.createWatchlistSourceMock.mockResolvedValue({})
    mocks.deleteWatchlistSourceMock.mockResolvedValue({})
    mocks.restoreWatchlistSourceMock.mockResolvedValue({})
    mocks.updateWatchlistSourceMock.mockResolvedValue(buildSource(101))
    mocks.updateWatchlistJobMock.mockResolvedValue({ id: 1 })
  })

  afterEach(() => {
    localStorage.removeItem(ADVANCED_COLUMNS_STORAGE_KEY)
  })

  it("starts with compact summaries and expands advanced columns on demand", async () => {
    render(<SourcesTab />)

    expect(await screen.findByTestId("source-compact-summary-101")).toHaveTextContent("1 group • 2 tags")
    const healthyBadge = screen
      .getAllByText("Healthy")
      .map((el) => el.closest("[data-ds-component='Badge']"))
      .find(Boolean)
    expect(healthyBadge).toHaveAttribute("data-ds-variant", "success")

    fireEvent.click(screen.getByTestId("watchlists-sources-tools-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-sources-advanced-toggle"))

    await waitFor(() => {
      expect(screen.getByText("tech")).toBeInTheDocument()
      expect(screen.getByText("ai")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("source-compact-summary-101")).not.toBeInTheDocument()
    expect(localStorage.getItem(ADVANCED_COLUMNS_STORAGE_KEY)).toBe("1")
  })

  it("binds source actions to each record name", async () => {
    const sources = [
      { ...buildSource(101), name: "BBC" },
      { ...buildSource(102), name: "NPR" },
      { ...buildSource(103), name: "The Guardian" }
    ]
    mocks.storeStateRef.current = baseState({ sources, sourcesTotal: sources.length })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: sources,
      total: sources.length,
      page: 1,
      size: 20,
      has_more: false
    })

    render(<SourcesTab />)

    for (const name of ["BBC", "NPR", "The Guardian"]) {
      expect(await screen.findByRole("switch", { name: `Toggle active: ${name}` })).toBeVisible()
      expect(screen.getByRole("button", { name: `Check now: ${name}` })).toBeVisible()
      expect(screen.getByRole("link", { name: `Open feed website: ${name}` })).toBeVisible()
      expect(screen.getByRole("button", { name: `Edit feed: ${name}` })).toBeVisible()
      expect(screen.getByRole("button", { name: `Open feed health: ${name}` })).toBeVisible()
      expect(screen.getByRole("button", { name: `Delete feed: ${name}` })).toBeVisible()
    }
  })

  it("separates constrained source selection from uniquely named website and record actions", async () => {
    const sources = [
      { ...buildSource(101), name: "BBC", url: "https://bbc.example/feed" },
      { ...buildSource(102), name: "NPR", url: "https://npr.example/feed" },
      { ...buildSource(103), name: "The Guardian", url: "https://guardian.example/feed" }
    ]
    mocks.viewportRef.isConstrained = true
    mocks.storeStateRef.current = baseState({ sources, sourcesTotal: sources.length })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: sources,
      total: sources.length,
      page: 1,
      size: 20,
      has_more: false
    })

    render(<SourcesTab />)

    for (const name of ["BBC", "NPR", "The Guardian"]) {
      const checkbox = await screen.findByRole("checkbox", { name: `Select ${name}` })
      const website = screen.getByRole("link", { name: `Open feed website: ${name}` })

      expect(screen.getAllByRole("checkbox", { name: `Select ${name}` })).toHaveLength(1)
      expect(screen.getAllByRole("link", { name: `Open feed website: ${name}` })).toHaveLength(1)
      expect(screen.getAllByRole("button", { name: `Check now: ${name}` })).toHaveLength(1)
      for (const actionName of [
        `Check now: ${name}`,
        `Open feed health: ${name}`,
        `Clone ${name}`,
        `Edit feed: ${name}`,
        `Delete feed: ${name}`
      ]) {
        expect(screen.getByRole("button", { name: actionName })).toHaveClass("min-h-11", "min-w-11")
      }
      expect(website).not.toHaveTextContent("https://")

      fireEvent.click(website)
      expect(checkbox).not.toBeChecked()
      expect(mocks.checkWatchlistSourcesNowMock).not.toHaveBeenCalled()
    }
  })

  it("keeps selected row checks record-specific and exposes one named bulk check", async () => {
    const sources = [
      { ...buildSource(101), name: "BBC" },
      { ...buildSource(102), name: "NPR" },
      { ...buildSource(103), name: "The Guardian" }
    ]
    mocks.storeStateRef.current = baseState({ sources, sourcesTotal: sources.length })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: sources,
      total: sources.length,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.checkWatchlistSourcesNowMock.mockResolvedValue({ success: 1, failed: 0, items: [] })

    render(<SourcesTab />)

    fireEvent.click(await screen.findByRole("checkbox", { name: "Select BBC" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPR" }))

    for (const name of ["BBC", "NPR", "The Guardian"]) {
      expect(screen.getAllByRole("button", { name: `Check now: ${name}` })).toHaveLength(1)
    }

    fireEvent.click(screen.getByRole("button", { name: "Check now: BBC" }))
    await waitFor(() => expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledWith([101], { watchlist_id: 42 }))

    fireEvent.click(screen.getByRole("button", { name: "Check now: NPR" }))
    await waitFor(() => expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledWith([102], { watchlist_id: 42 }))

    const bulkCheck = screen.getByRole("button", { name: "Check now for 2 selected sources" })
    expect(screen.getAllByRole("button", { name: "Check now for 2 selected sources" })).toHaveLength(1)
    fireEvent.click(bulkCheck)
    expect(mocks.modalConfirmMock).toHaveBeenCalledTimes(1)
    await mocks.modalConfirmMock.mock.calls[0][0].onOk()
    await waitFor(() => expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledWith([101, 102], { watchlist_id: 42 }))
  })

  it.each([1, 10, 50])(
    "keeps feed table summaries actionable for %i feeds in compact and advanced density modes",
    async (feedCount) => {
      const sources = Array.from({ length: feedCount }, (_unused, index) => buildSource(1000 + index))
      mocks.storeStateRef.current = baseState({
        sources,
        sourcesTotal: feedCount
      })
      mocks.fetchWatchlistSourcesMock.mockResolvedValue({
        items: sources,
        total: feedCount,
        page: 1,
        size: feedCount,
        has_more: false
      })

      render(<SourcesTab />)

      await waitFor(() => {
        expect(screen.getByTestId("source-compact-summary-1000")).toBeInTheDocument()
      })
      expect(document.querySelectorAll("[data-testid^='source-compact-summary-']")).toHaveLength(feedCount)

      fireEvent.click(screen.getByTestId("watchlists-sources-tools-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-sources-advanced-toggle"))

      await waitFor(() => {
        expect(screen.getAllByText("tech").length).toBeGreaterThan(0)
      })
      expect(localStorage.getItem(ADVANCED_COLUMNS_STORAGE_KEY)).toBe("1")
    }
  )

  it("filters a selected group through the paginated sources API", async () => {
    const source = buildSource(301)
    mocks.storeStateRef.current = baseState({
      selectedGroupId: 7,
      groups: [{ id: 7, name: "Priority", description: null, parent_group_id: null }],
      sources: [source],
      sourcesTotal: 41,
      sourcesPage: 3,
      sourcesPageSize: 10
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [source],
      total: 41,
      page: 3,
      size: 10,
      has_more: false
    })

    render(<SourcesTab />)

    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith({
        watchlist_id: 42,
        q: undefined,
        tags: undefined,
        groups: [7],
        page: 3,
        size: 10
      }, expect.any(AbortSignal))
    })
    expect(mocks.exportOpmlMock).not.toHaveBeenCalled()
  })

  it("does not treat a defensive zero group id as an empty selection", async () => {
    const source = buildSource(302)
    mocks.storeStateRef.current = baseState({
      selectedGroupId: 0,
      groups: [{ id: 0, name: "Defensive", description: null, parent_group_id: null }],
      sources: [source],
      sourcesTotal: 1
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [source],
      total: 1,
      page: 1,
      size: 25,
      has_more: false
    })

    render(<SourcesTab />)

    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith(
        expect.objectContaining({ groups: [0] }),
        expect.any(AbortSignal)
      )
    })
  })

  it("passes source_type directly to server-side fetchWatchlistSources", async () => {
    const rssSource = buildSource(502)
    const currentPageSource = { ...buildSource(503), source_type: "site" as const }

    mocks.storeStateRef.current = baseState({
      selectedGroupId: 7,
      groups: [{ id: 7, name: "Priority", description: null, parent_group_id: null }],
      sources: [currentPageSource],
      sourcesTotal: 201,
      sourcesPage: 2,
      sourcesPageSize: 1
    })
    mocks.fetchWatchlistSourcesMock.mockImplementation(async ({ source_type }) => {
      if (source_type === "rss") {
        return {
          items: [rssSource],
          total: 1,
          page: 2,
          size: 1,
          has_more: false
        }
      }
      return {
        items: [currentPageSource],
        total: 201,
        page: 2,
        size: 1,
        has_more: true
      }
    })

    render(<SourcesTab />)

    expect(await screen.findByText("Feed 503")).toBeInTheDocument()
    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith(
        expect.objectContaining({ groups: [7], page: 2, size: 1 }),
        expect.any(AbortSignal)
      )
    })
    mocks.fetchWatchlistSourcesMock.mockClear()

    fireEvent.change(screen.getByLabelText("Filter by type"), {
      target: { value: "rss" }
    })

    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledTimes(1)
    })
    expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith(
      expect.objectContaining({ groups: [7], source_type: "rss", page: 2, size: 1 }),
      expect.any(AbortSignal)
    )
    expect(await screen.findByText("Feed 502")).toBeInTheDocument()
    expect(mocks.exportOpmlMock).not.toHaveBeenCalled()
  })

  it("opens cloned feeds in the source form before creating so duplicate URLs can be edited", async () => {
    const source = {
      ...buildSource(101),
      group_ids: [7, 8],
      watchlist_ids: [11],
      settings: {
        fetch: { user_agent: "tldw-test" },
        extraction: { title_selector: "h1" },
        dedupe: { identity: ["canonical_url", "title"] }
      }
    }
    mocks.storeStateRef.current = baseState({
      sources: [source],
      sourcesTotal: 1,
      selectedWatchlistId: 42
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [source],
      total: 1,
      page: 1,
      size: 20,
      has_more: false
    })

    render(<SourcesTab />)

    fireEvent.click(await screen.findByRole("button", { name: "Clone Feed 101" }))

    expect(mocks.createWatchlistSourceMock).not.toHaveBeenCalled()
    expect(mocks.storeStateRef.current.openSourceForm).toHaveBeenCalledWith()
    expect(await screen.findByTestId("source-form-modal")).toBeInTheDocument()
    expect(screen.getByTestId("source-form-mode")).toHaveTextContent("create")
    expect(screen.getByTestId("source-form-name")).toHaveTextContent("Feed 101 copy")
    expect(screen.getByTestId("source-form-url")).toHaveTextContent("https://example.com/feed-101.xml")

    fireEvent.click(screen.getByTestId("source-form-submit"))

    await waitFor(() => {
      expect(mocks.createWatchlistSourceMock).toHaveBeenCalledWith({
        name: "Feed 101 copy",
        url: "https://copy.example.com/feed.xml",
        source_type: "rss",
        active: false,
        tags: ["tech", "ai"],
        settings: source.settings,
        group_ids: [7, 8],
        watchlist_id: 42
      })
    })
  })

  it("says a feed is paused and resumes it without one request per feed", async () => {
    const paused = { ...buildSource(101), active: false, status: "paused:404", consec_errors: 10 }
    mocks.storeStateRef.current = baseState({ sources: [paused] })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({ items: [paused], total: 1 })
    mocks.updateWatchlistSourceMock.mockResolvedValue({ ...paused, active: true })
    render(<SourcesTab />)

    expect(await screen.findByText("Paused: Not found (404)")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Resume feed: Feed 101" }))

    await waitFor(() => expect(mocks.updateWatchlistSourceMock).toHaveBeenCalledWith(101, { active: true }))
    expect(mocks.getSourceSeenStatsMock).not.toHaveBeenCalled()
  })

  it("wires server health_status filtering, paused_count bulk resume across pages, and server group source counts", async () => {
    const activeFeed = buildSource(101)
    const pausedPageTwoFeed = { ...buildSource(202), active: false, status: "paused:404", consec_errors: 6 }
    mocks.storeStateRef.current = baseState({
      sources: [activeFeed],
      sourcesTotal: 25,
      selectedWatchlistId: 9,
      groups: [
        { id: 7, name: "Security", description: null, parent_group_id: null, source_count: 14 }
      ]
    })
    mocks.fetchWatchlistSourcesMock.mockImplementation(async (params: any) => {
      if (params?.health_status === "paused") {
        return {
          items: [pausedPageTwoFeed],
          total: 1,
          paused_count: 1,
          page: 1,
          size: params.size ?? 20,
          has_more: false
        }
      }
      return {
        items: [activeFeed],
        total: 25,
        paused_count: 3,
        page: 1,
        size: params?.size ?? 20,
        has_more: true
      }
    })
    mocks.fetchWatchlistGroupsMock.mockResolvedValue({
      items: [{ id: 7, name: "Security", description: null, parent_group_id: null, source_count: 14 }],
      total: 1
    })
    mocks.updateWatchlistSourceMock.mockResolvedValue({ ...pausedPageTwoFeed, active: true })

    render(<SourcesTab />)

    await waitFor(() => {
      expect(mocks.fetchWatchlistGroupsMock).toHaveBeenCalledWith(
        expect.objectContaining({ watchlist_id: 9 }),
        expect.any(AbortSignal)
      )
    })
    await waitFor(() => {
      expect(mocks.groupsTreeProps.current?.sourceCountsByGroupId).toEqual({ 7: 14 })
    })

    // Server-provided paused_count appears even when page 1 only contains active sources
    const resumePausedBtn = await screen.findByTestId("watchlists-sources-resume-paused")
    expect(resumePausedBtn).toHaveTextContent("Resume paused (3)")

    // Clicking Resume paused fetches server-filtered paused sources across pages and resumes them
    fireEvent.click(resumePausedBtn)
    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith(
        expect.objectContaining({ health_status: "paused", watchlist_id: 9 })
      )
    })
    await waitFor(() => {
      expect(mocks.updateWatchlistSourceMock).toHaveBeenCalledWith(202, { active: true })
    })

    // Selecting "Error / Backoff" sends health_status: "error" to the server
    mocks.fetchWatchlistSourcesMock.mockClear()
    fireEvent.change(screen.getByTestId("watchlists-sources-health-filter"), {
      target: { value: "error" }
    })
    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalledWith(
        expect.objectContaining({ health_status: "error", watchlist_id: 9 }),
        expect.any(AbortSignal)
      )
    })
  })

  it("exposes Check all feeds, renames Feed tools Refresh to Reload list, and navigates to Updates", async () => {
    const sources = [buildSource(101), buildSource(102)]
    mocks.storeStateRef.current = baseState({ sources, sourcesTotal: 2, selectedWatchlistId: 42 })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: sources,
      total: 2,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.checkWatchlistSourcesNowMock.mockResolvedValue({
      total: 2,
      success: 2,
      failed: 0,
      ingested: 4,
      items: []
    })

    render(<SourcesTab />)

    const checkAllBtn = await screen.findByTestId("watchlists-sources-check-all")
    expect(checkAllBtn).toHaveTextContent("Check all feeds")
    await waitFor(() => {
      expect(checkAllBtn).not.toBeDisabled()
    })

    fireEvent.click(screen.getByTestId("watchlists-sources-tools-menu"))
    expect(await screen.findByText("Reload list")).toBeInTheDocument()

    fireEvent.click(checkAllBtn)
    expect(mocks.modalConfirmMock).toHaveBeenCalledTimes(1)
    await mocks.modalConfirmMock.mock.calls[0][0].onOk()

    await waitFor(() => {
      expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledWith([], {
        watchlist_id: 42,
        all_watchlist_sources: true
      })
    })
    await waitFor(() => {
      expect(mocks.messageSuccessMock).toHaveBeenCalled()
    })
    const toastArg = mocks.messageSuccessMock.mock.calls.at(-1)?.[0] as {
      content?: React.ReactNode
    }
    const { container } = render(<>{toastArg?.content}</>)
    expect(container).toHaveTextContent("4 new updates")
    fireEvent.click(screen.getByRole("button", { name: "View in Updates" }))
    expect(mocks.storeStateRef.current.setActiveTab).toHaveBeenCalledWith("items")
  })

  it("shows Not scheduled badge with Set up schedule when no active scheduled monitors exist", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0, has_more: false })

    render(<SourcesTab />)

    const badge = await screen.findByTestId("watchlists-source-not-scheduled-101")
    expect(badge).toHaveTextContent("Not scheduled")

    fireEvent.click(screen.getByRole("button", { name: "Set up schedule" }))
    expect(mocks.storeStateRef.current.setActiveTab).toHaveBeenCalledWith("jobs")
    expect(mocks.storeStateRef.current.openJobForm).toHaveBeenCalled()
  })

  it("attaches an unscheduled feed directly when exactly one explicit scheduled monitor exists", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        {
          id: 55,
          name: "Morning News",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { sources: [200] },
          created_at: "2026-02-01T00:00:00Z"
        }
      ],
      total: 1,
      has_more: false
    })

    render(<SourcesTab />)

    expect(await screen.findByTestId("watchlists-source-not-scheduled-101")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Include in monitor" }))

    await waitFor(() => {
      expect(mocks.updateWatchlistJobMock).toHaveBeenCalledWith(55, {
        scope: { sources: [200, 101] }
      })
    })
  })

  it("opens a monitor picker popover when multiple explicit scheduled monitors exist", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        {
          id: 55,
          name: "Morning News",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { sources: [200] },
          created_at: "2026-02-01T00:00:00Z"
        },
        {
          id: 56,
          name: "Evening Digest",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 18 * * *",
          scope: { sources: [201] },
          created_at: "2026-02-01T00:00:00Z"
        }
      ],
      total: 2,
      has_more: false
    })

    render(<SourcesTab />)

    expect(await screen.findByTestId("watchlists-source-not-scheduled-101")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Include in monitor" }))
    fireEvent.click(await screen.findByRole("button", { name: "Evening Digest" }))

    await waitFor(() => {
      expect(mocks.updateWatchlistJobMock).toHaveBeenCalledWith(56, {
        scope: { sources: [201, 101] }
      })
    })
  })

  it("hides Not scheduled badge when covered by an active scheduled all_watchlist_sources monitor", async () => {
    const source = { ...buildSource(101), watchlist_ids: [42] }
    mocks.storeStateRef.current = baseState({ sources: [source], sourcesTotal: 1, selectedWatchlistId: 42 })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [source],
      total: 1,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        {
          id: 77,
          name: "All Feeds Daily",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { all_watchlist_sources: true },
          created_at: "2026-02-01T00:00:00Z"
        }
      ],
      total: 1,
      has_more: false
    })

    render(<SourcesTab />)

    await screen.findByText("Feed 101")
    await waitFor(() => {
      expect(mocks.fetchWatchlistJobsMock).toHaveBeenCalled()
    })
    expect(screen.queryByTestId("watchlists-source-not-scheduled-101")).not.toBeInTheDocument()
  })

  it("shows a follow-up not-scheduled note after creating a feed when no all-feeds schedule exists", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    const { rerender } = render(<SourcesTab />)

    await screen.findByText("Feed 101")
    await waitFor(() => {
      expect(mocks.fetchWatchlistJobsMock).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByRole("button", { name: "Add Feed" }))
    rerender(<SourcesTab />)
    fireEvent.click(await screen.findByTestId("source-form-submit"))

    await waitFor(() => {
      expect(mocks.createWatchlistSourceMock).toHaveBeenCalledTimes(1)
      expect(mocks.messageSuccessMock).toHaveBeenCalledWith("Added · Not on a schedule yet")
    })
  })

  it("serializes Include in monitor per monitor id across concurrent clicks on different feeds", async () => {
    const sources = [buildSource(101), buildSource(102)]
    mocks.storeStateRef.current = baseState({ sources, sourcesTotal: 2, selectedWatchlistId: 42 })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: sources,
      total: 2,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        {
          id: 55,
          name: "Morning News",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { sources: [200] },
          created_at: "2026-02-01T00:00:00Z"
        }
      ],
      total: 1,
      has_more: false
    })

    let resolvePatch!: (value: { id: number }) => void
    mocks.updateWatchlistJobMock.mockReturnValueOnce(
      new Promise<{ id: number }>((resolve) => {
        resolvePatch = resolve
      })
    )

    render(<SourcesTab />)

    const firstAttach = await screen.findByTestId("watchlists-source-include-monitor-101")
    const secondAttach = screen.getByTestId("watchlists-source-include-monitor-102")

    fireEvent.click(firstAttach)

    await waitFor(() => {
      expect(mocks.updateWatchlistJobMock).toHaveBeenCalledTimes(1)
      expect(secondAttach).toBeDisabled()
    })

    fireEvent.click(secondAttach)
    expect(mocks.updateWatchlistJobMock).toHaveBeenCalledTimes(1)

    resolvePatch({ id: 55 })
    await waitFor(() => {
      expect(secondAttach).not.toBeDisabled()
    })
  })

  it("keeps Check all feeds enabled with generic Watchlist confirmation when filters hide feeds", async () => {
    mocks.storeStateRef.current = baseState({
      sources: [],
      sourcesTotal: 0,
      sourcesSearch: "zzz-no-match",
      selectedWatchlistId: 42
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 20,
      has_more: false
    })

    render(<SourcesTab />)

    const checkAllBtn = await screen.findByTestId("watchlists-sources-check-all")
    await waitFor(() => {
      expect(mocks.fetchWatchlistSourcesMock).toHaveBeenCalled()
    })
    expect(checkAllBtn).not.toBeDisabled()

    fireEvent.click(checkAllBtn)
    expect(mocks.modalConfirmMock).toHaveBeenCalledTimes(1)
    expect(mocks.modalConfirmMock.mock.calls[0][0].title).toBe(
      "Check all active feeds in this Watchlist now?"
    )
  })

  it("checks group/tag scheduled coverage on single-feed create before showing unscheduled toast", async () => {
    mocks.storeStateRef.current = baseState({
      sources: [buildSource(101)],
      sourcesTotal: 1,
      selectedWatchlistId: 42
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [buildSource(101)],
      total: 1,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        {
          id: 55,
          name: "Security Group Monitor",
          watchlist_id: 42,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { groups: [7] },
          created_at: "2026-02-01T00:00:00Z"
        }
      ],
      total: 1,
      has_more: false
    })
    mocks.createWatchlistSourceMock.mockResolvedValue({
      ...buildSource(305),
      group_ids: [7],
      watchlist_ids: [42]
    })

    render(<SourcesTab />)
    await waitFor(() => {
      expect(mocks.fetchWatchlistJobsMock).toHaveBeenCalled()
    })

    await mocks.sourceFormModalProps.current.onSubmit({
      name: "Group Feed",
      url: "https://example.com/group.xml",
      source_type: "rss",
      tags: [],
      group_ids: [7]
    })

    expect(mocks.messageSuccessMock).toHaveBeenCalledWith("Feed created")
    expect(mocks.messageSuccessMock).not.toHaveBeenCalledWith("Added · Not on a schedule yet")
  })
})
