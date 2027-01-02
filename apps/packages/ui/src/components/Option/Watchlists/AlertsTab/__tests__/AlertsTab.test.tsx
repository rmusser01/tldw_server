// @vitest-environment jsdom

import React from "react"
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  alertSeed: null as { title: string; sourceId: number } | null,
  setAlertSeed: vi.fn(),
  preview: vi.fn(),
  createRule: vi.fn(),
  deleteRule: vi.fn(),
  fetchAlerts: vi.fn(),
  fetchClaimClusters: vi.fn(),
  fetchJobClaimClusters: vi.fn(),
  fetchScrapedItem: vi.fn(),
  fetchJobs: vi.fn(),
  fetchSources: vi.fn(),
  fetchRules: vi.fn(),
  subscribeCluster: vi.fn(),
  unsubscribeCluster: vi.fn(),
  updateAlert: vi.fn(),
  updateRule: vi.fn(),
  selectedWatchlistId: 42 as number | null,
  alertsItemFilter: null as number | null,
  alertsRuleFilter: null as number | null,
  setAlertsItemFilter: vi.fn(),
  setAlertsRuleFilter: vi.fn(),
  setActiveTab: vi.fn(),
  setItemsSelectedSourceId: vi.fn(),
  setItemsSearchQuery: vi.fn(),
  setSourcesSearch: vi.fn(),
  setRunsJobFilter: vi.fn(),
  setRunsStatusFilter: vi.fn(),
  openRunDetail: vi.fn(),
  openJobForm: vi.fn(),
  modalConfirm: vi.fn(),
  messageInfo: vi.fn(),
  accountGeneration: 1
}))

vi.mock("@/services/watchlists-account-boundary", () => ({
  getWatchlistsAccountGeneration: () => mocks.accountGeneration,
  watchWatchlistsAccountChanges: () => () => {}
}))

vi.mock("react-i18next", () => {
  const t = (key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
    if (typeof defaultValue !== "string") return key
    if (!options) return defaultValue
    return defaultValue.replace(/\{\{(\w+)\}\}/g, (_, token) => String(options[token] ?? ""))
  }
  return { useTranslation: () => ({ t }) }
})

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  const Alert = ({ title, message, description, action, children }: any) => (
    <div>
      <div>{message || title}</div>
      <div>{description}</div>
      <div>{action}</div>
      {children}
    </div>
  )
  const Button = ({ children, icon, onClick, disabled, type: _type, loading: _loading, danger: _danger, ...rest }: any) => (
    <button type="button" onClick={(event) => onClick?.(event)} disabled={Boolean(disabled)} {...rest}>
      {icon}
      {children}
    </button>
  )
  const Checkbox = ({ checked, onChange, children, indeterminate: _ind, ...rest }: any) => (
    <label>
      <input
        type="checkbox"
        checked={Boolean(checked)}
        onChange={(event) => onChange?.({ target: { checked: event.currentTarget.checked } })}
        {...rest}
      />
      {children}
    </label>
  )
  const Drawer = ({ open, title, children }: any) =>
    open ? (
      <div role="dialog" aria-label={typeof title === "string" ? title : "Drawer"}>
        {title && <div>{title}</div>}
        {children}
      </div>
    ) : null
  const Empty = ({ description }: any) => <div>{description}</div>
  const Input = ({ value, onChange, status: _status, ...rest }: any) => (
    <input value={value ?? ""} onChange={(event) => onChange?.(event)} {...rest} />
  )
  const Segmented = ({ value, options = [], onChange, "aria-label": ariaLabel, ...rest }: any) => (
    <div role="radiogroup" aria-label={ariaLabel} {...rest}>
      {options.map((option: any) => (
        <button
          key={String(option.value)}
          type="button"
          role="radio"
          aria-checked={value === option.value}
          onClick={() => onChange?.(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  )
  const Select = ({
    value,
    options = [],
    onChange,
    mode,
    allowClear: _allowClear,
    optionRender: _optionRender,
    virtual: _virtual,
    onClear: _onClear,
    loading: _loading,
    "aria-label": ariaLabel,
    ...rest
  }: any) => {
    if (mode === "tags") {
      return (
        <input
          aria-label={ariaLabel}
          value={Array.isArray(value) ? value.join(", ") : String(value ?? "")}
          onChange={(event) =>
            onChange?.(
              event.currentTarget.value
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean)
            )
          }
          {...rest}
        />
      )
    }
    return (
      <select
        aria-label={ariaLabel}
        value={value == null ? "" : String(value)}
        onChange={(event) => onChange?.(event.currentTarget.value)}
        {...rest}
      >
        {options.map((option: any) => (
          <option
            key={String(option.value)}
            value={String(option.value)}
            disabled={Boolean(option.disabled)}
          >
            {option.label}
          </option>
        ))}
      </select>
    )
  }
  const Switch = ({ checked, onChange, checkedChildren: _cc, unCheckedChildren: _uc, loading: _l, ...rest }: any) => (
    <button type="button" aria-pressed={Boolean(checked)} onClick={() => onChange?.(!checked)} {...rest} />
  )
  const Tag = ({ children }: any) => <span>{children}</span>
  const Tooltip = ({ children }: any) => <>{children}</>
  const Modal = Object.assign(actual.Modal, {
    confirm: (config: Record<string, unknown>) => mocks.modalConfirm(config),
    useModal: () => [
      { confirm: (config: Record<string, unknown>) => mocks.modalConfirm(config) },
      null
    ]
  })
  const message = {
    ...actual.message,
    info: (...args: unknown[]) => mocks.messageInfo(...args)
  }
  return { ...actual, Alert, Button, Checkbox, Drawer, Empty, Input, Modal, Segmented, Select, Switch, Tag, Tooltip, message }
})

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      alertSeed: mocks.alertSeed,
      setAlertSeed: mocks.setAlertSeed,
      selectedWatchlistId: mocks.selectedWatchlistId,
      alertsItemFilter: mocks.alertsItemFilter,
      alertsRuleFilter: mocks.alertsRuleFilter,
      setAlertsItemFilter: mocks.setAlertsItemFilter,
      setAlertsRuleFilter: mocks.setAlertsRuleFilter,
      setActiveTab: mocks.setActiveTab,
      setItemsSelectedSourceId: mocks.setItemsSelectedSourceId,
      setItemsSearchQuery: mocks.setItemsSearchQuery,
      setSourcesSearch: mocks.setSourcesSearch,
      setRunsJobFilter: mocks.setRunsJobFilter,
      setRunsStatusFilter: mocks.setRunsStatusFilter,
      openRunDetail: mocks.openRunDetail,
      openJobForm: mocks.openJobForm
    })
}))

vi.mock("@/services/background-proxy", () => ({ bgRequest: mocks.preview }))

vi.mock("@/services/watchlists", () => ({
  createWatchlistContentAlertRule: (...args: unknown[]) => mocks.createRule(...args),
  deleteWatchlistContentAlertRule: (...args: unknown[]) => mocks.deleteRule(...args),
  fetchClaimClusters: (...args: unknown[]) => mocks.fetchClaimClusters(...args),
  fetchJobClaimClusters: (...args: unknown[]) => mocks.fetchJobClaimClusters(...args),
  fetchScrapedItem: (...args: unknown[]) => mocks.fetchScrapedItem(...args),
  fetchWatchlistContentAlertRules: (...args: unknown[]) => mocks.fetchRules(...args),
  fetchWatchlistContentAlerts: (...args: unknown[]) => mocks.fetchAlerts(...args),
  fetchWatchlistJobs: (...args: unknown[]) => mocks.fetchJobs(...args),
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchSources(...args),
  subscribeJobToCluster: (...args: unknown[]) => mocks.subscribeCluster(...args),
  unsubscribeJobFromCluster: (...args: unknown[]) => mocks.unsubscribeCluster(...args),
  updateWatchlistContentAlert: (...args: unknown[]) => mocks.updateAlert(...args),
  updateWatchlistContentAlertRule: (...args: unknown[]) => mocks.updateRule(...args)
}))

import { AlertsTab, testRulePatternMatch } from "../AlertsTab"

const rule = {
  id: 7,
  watchlist_id: 42,
  name: "Active exploitation",
  enabled: true,
  rule_kind: "descriptor",
  match_mode: "contains",
  pattern: "active exploitation",
  severity: "critical",
  source_constraints: { source_tags: ["advisory"] },
  metadata: null,
  created_at: "2026-05-15T00:00:00Z",
  updated_at: "2026-05-15T00:00:00Z"
}

const alert = {
  id: 99,
  watchlist_id: 42,
  rule_id: 7,
  item_id: 501,
  run_id: 33,
  job_id: 22,
  source_id: 11,
  severity: "critical",
  status: "unread",
  title: "CVE-2026-9999 active exploitation observed",
  snippet: "Active exploitation is affecting healthcare providers.",
  matched_text: "Active exploitation",
  evidence: {
    source_name: "Advisory feed",
    source_url: "https://example.com/advisories.xml",
    url: "https://example.com/advisory/cve-2026-9999"
  },
  dedupe_key: "watchlist_content_alert:42:7:501",
  created_at: "2026-05-15T12:00:00Z",
  read_at: null,
  dismissed_at: null
}

const openRulesSubView = () => {
  const toggle = screen.getByTestId("watchlists-alerts-subview-toggle")
  const rulesRadio = within(toggle).getByRole("radio", { name: /Alert rules/i })
  fireEvent.click(rulesRadio)
}

const openInboxSubView = () => {
  const toggle = screen.getByTestId("watchlists-alerts-subview-toggle")
  const inboxRadio = within(toggle).getByRole("radio", { name: /Alert inbox/i })
  fireEvent.click(inboxRadio)
}

const openTopicsSubView = () => {
  const toggle = screen.getByTestId("watchlists-alerts-subview-toggle")
  const topicsRadio = within(toggle).getByRole("radio", { name: /Tracked topics/i })
  fireEvent.click(topicsRadio)
}

describe("AlertsTab", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.alertSeed = null
    mocks.setAlertSeed.mockImplementation(seed => { mocks.alertSeed = seed })
    mocks.selectedWatchlistId = 42
    mocks.accountGeneration = 1
    mocks.alertsItemFilter = null
    mocks.alertsRuleFilter = null
    mocks.fetchSources.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchRules.mockResolvedValue({ items: [rule], total: 1 })
    mocks.fetchAlerts.mockResolvedValue({ items: [alert], total: 1 })
    mocks.fetchJobs.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchClaimClusters.mockResolvedValue([])
    mocks.fetchJobClaimClusters.mockResolvedValue([])
    mocks.subscribeCluster.mockResolvedValue(undefined)
    mocks.unsubscribeCluster.mockResolvedValue(undefined)
    mocks.updateAlert.mockResolvedValue({ ...alert, status: "read" })
    mocks.createRule.mockResolvedValue(rule)
  })

  afterEach(() => {
    cleanup()
  })

  const rulesCatalog = Array.from({ length: 101 }, (_, i) => ({
    ...rule,
    id: i + 1,
    name: `Rule ${i + 1}`
  }))

  it("shows calm inbox-zero copy and clears filters for an empty filtered inbox", async () => {
    mocks.fetchAlerts.mockResolvedValue({ items: [], total: 0 })
    render(<AlertsTab />)
    expect(await screen.findByText(/all clear — rules check new updates automatically/i)).toBeVisible()
    mocks.fetchAlerts.mockResolvedValue({ items: [{ ...alert, status: "read" }], total: 1 })
    fireEvent.click(screen.getByRole("button", { name: "Show all alerts" }))
    await waitFor(() => expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(
      42, expect.objectContaining({ status: undefined, page: 1 }), expect.any(AbortSignal)
    ))
    await waitFor(() => expect(screen.queryByText(/all clear — rules check new updates automatically/i)).toBeNull())
  })

  it("opens Alert Inbox first by default and switches between Inbox, Alert Rules, and Tracked Topics", async () => {
    mocks.fetchJobs.mockResolvedValue({
      items: [{ id: 22, watchlist_id: 42, name: "CVE Monitor" }],
      total: 1
    })
    mocks.fetchClaimClusters.mockResolvedValue([
      { id: 88, summary: "Zero-day exploit chatter", member_count: 4, updated_at: "2026-05-15T12:00:00Z" }
    ])

    render(<AlertsTab />)

    expect(await screen.findByTestId("watchlists-alerts-inbox-section")).toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-alerts-rules-section")).not.toBeInTheDocument()

    openRulesSubView()
    expect(await screen.findByTestId("watchlists-alerts-rules-section")).toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-alerts-inbox-section")).not.toBeInTheDocument()

    openTopicsSubView()
    expect(await screen.findByTestId("watchlists-alerts-topics-section")).toBeInTheDocument()
    expect(await screen.findByText("Zero-day exploit chatter")).toBeInTheDocument()
    expect(screen.getByTestId("alerts-topics-notifications-link")).toHaveAttribute(
      "href",
      "#/notifications"
    )
  })

  it("browses, filters and edits rule 101 while keeping its selected label on another rules page", async () => {
    const catalog = rulesCatalog.map((r) => ({ ...r }))
    mocks.fetchRules.mockImplementation(async (_id, { page, size }) => ({
      items: catalog.slice((page - 1) * size, page * size),
      total: 101
    }))
    mocks.updateRule.mockImplementationOnce(async (_id, ruleId, changes) => {
      catalog[100] = { ...catalog[100], ...changes, id: ruleId }
      return catalog[100]
    })
    render(<AlertsTab />)
    openRulesSubView()

    const pages = await screen.findByRole("navigation", { name: "Rule pages" })
    expect(mocks.fetchRules).toHaveBeenCalledTimes(1)
    fireEvent.click(within(pages).getByRole("button", { name: "Next" }))

    await screen.findByText("Rule 101")
    fireEvent.click(screen.getByRole("button", { name: "Edit rule Rule 101" }))
    const name = screen.getByRole("textbox", { name: "Rule name" })
    expect(name).toHaveValue("Rule 101")
    fireEvent.change(name, { target: { value: "Renamed rule 101" } })
    fireEvent.change(screen.getByRole("textbox", { name: "Pattern" }), {
      target: { value: "new match" }
    })
    fireEvent.change(screen.getByRole("textbox", { name: "Source tags" }), {
      target: { value: "alpha, beta" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    await waitFor(() =>
      expect(mocks.updateRule).toHaveBeenCalledWith(
        42,
        101,
        expect.objectContaining({
          name: "Renamed rule 101",
          pattern: "new match",
          source_constraints: { source_tags: ["alpha", "beta"] }
        })
      )
    )

    openInboxSubView()
    fireEvent.click(screen.getByTestId("watchlists-alerts-more-filters-toggle"))
    const ruleFilter = screen.getByRole("combobox", { name: "Rule" })
    await waitFor(() =>
      expect(within(ruleFilter).getByRole("option", { name: "Renamed rule 101" })).toBeInTheDocument()
    )
    expect(within(screen.getByTestId("watchlists-alert-99")).getByText("Rule 7")).toBeInTheDocument()
    fireEvent.change(ruleFilter, { target: { value: "101" } })
    await waitFor(() =>
      expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(
        42,
        expect.objectContaining({ rule_id: 101, page: 1 }),
        expect.any(AbortSignal)
      )
    )

    const callsBeforeTyping = mocks.fetchRules.mock.calls.length
    fireEvent.change(screen.getByPlaceholderText("Search alerts"), { target: { value: "reading" } })
    await waitFor(() =>
      expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(
        42,
        expect.objectContaining({ q: "reading", rule_id: 101 }),
        expect.any(AbortSignal)
      )
    )
    expect(mocks.fetchRules).toHaveBeenCalledTimes(callsBeforeTyping)
    expect(mocks.fetchRules.mock.calls.map(([, p]) => p)).toContainEqual({ page: 2, size: 100 })
  })

  it("retries the failed second rules page within the current workspace", async () => {
    mocks.fetchRules
      .mockResolvedValueOnce({ items: rulesCatalog.slice(0, 100), total: 101 })
      .mockRejectedValueOnce(new Error("Page two unavailable"))
      .mockResolvedValue({ items: rulesCatalog.slice(100), total: 101 })
    render(<AlertsTab />)
    openRulesSubView()
    const pages = await screen.findByRole("navigation", { name: "Rule pages" })
    fireEvent.click(within(pages).getByRole("button", { name: "Next" }))
    const alertBanner = await screen.findByRole("alert")
    expect(alertBanner).toHaveTextContent("Failed to load content alert rules")
    fireEvent.click(within(alertBanner).getByRole("button", { name: "Refresh" }))
    await screen.findByText("Rule 101")
    expect(mocks.fetchRules.mock.calls.map(([id, p]) => [id, p.page, p.size])).toEqual([
      [42, 1, 100],
      [42, 2, 100],
      [42, 2, 100]
    ])
  })

  it("uses the latest rule total when later pages grow and then shrink", async () => {
    const growing = Array.from({ length: 201 }, (_, i) => ({
      ...rule,
      id: i + 1,
      name: `Rule ${i + 1}`
    }))
    let total = 101
    mocks.fetchRules.mockImplementation(async (_id, { page }) => {
      if (page === 2) total = 201
      if (page === 3) total = 100
      return { items: growing.slice((page - 1) * 100, Math.min(page * 100, total)), total }
    })
    render(<AlertsTab />)
    openRulesSubView()
    const nav = await screen.findByRole("navigation", { name: "Rule pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await waitFor(() => expect(nav).toHaveTextContent("Page 2 of 3"))
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await screen.findByText("Rule 1")
    await waitFor(() =>
      expect(screen.queryByRole("navigation", { name: "Rule pages" })).not.toBeInTheDocument()
    )
    expect(mocks.fetchRules.mock.calls.map(([, params]) => params.page)).toEqual([1, 2, 3, 1])
  })

  it.each([0, 100])(
    "does not offer another page when the rule catalog contains %s items",
    async (count) => {
      mocks.fetchRules.mockResolvedValue({ items: rulesCatalog.slice(0, count), total: count })
      render(<AlertsTab />)
      fireEvent.click(screen.getByTestId("watchlists-alerts-more-filters-toggle"))
      await waitFor(() =>
        expect(within(screen.getByRole("combobox", { name: "Rule" })).getAllByRole("option")).toHaveLength(
          count + 1
        )
      )
      openRulesSubView()
      expect(screen.queryByRole("navigation", { name: "Rule pages" })).not.toBeInTheDocument()
      expect(mocks.fetchRules).toHaveBeenCalledTimes(1)
    }
  )

  it("does not carry an open rule edit or rule filter into a different Watchlist", async () => {
    mocks.fetchRules.mockImplementation(async (id) => ({
      items: [{ ...rule, id, watchlist_id: id, name: `Rule for ${id}` }],
      total: 1
    }))
    const view = render(<AlertsTab />)
    fireEvent.click(screen.getByTestId("watchlists-alerts-more-filters-toggle"))
    const filter = screen.getByRole("combobox", { name: "Rule" })
    await within(filter).findByRole("option", { name: "Rule for 42" })
    fireEvent.change(filter, { target: { value: "42" } })
    openRulesSubView()
    fireEvent.click(screen.getByRole("button", { name: "Edit rule Rule for 42" }))
    expect(screen.getByRole("textbox", { name: "Rule name" })).toHaveValue("Rule for 42")
    mocks.selectedWatchlistId = 43
    view.rerender(<AlertsTab />)
    await screen.findByText("Rule for 43")
    expect(screen.queryByRole("button", { name: "Save rule" })).not.toBeInTheDocument()
    expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(
      43,
      expect.objectContaining({ rule_id: undefined }),
      expect.any(AbortSignal)
    )
    expect(mocks.updateRule).not.toHaveBeenCalled()
  })

  it.each(["success", "error"])(
    "keeps a new workspace editor open after the old save settles with %s",
    async (outcome) => {
      let complete!: (value: unknown) => void
      let fail!: (reason: Error) => void
      mocks.updateRule.mockImplementationOnce(
        () =>
          new Promise((resolve, reject) => {
            complete = resolve
            fail = reject
          })
      )
      mocks.fetchRules.mockImplementation(async (id) => ({
        items: [{ ...rule, id, watchlist_id: id, name: `Rule for ${id}` }],
        total: 1
      }))
      const view = render(<AlertsTab />)
      openRulesSubView()
      fireEvent.click(await screen.findByRole("button", { name: "Edit rule Rule for 42" }))
      fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
      expect(mocks.updateRule).toHaveBeenCalledWith(
        42,
        42,
        expect.objectContaining({ name: "Rule for 42" })
      )
      mocks.selectedWatchlistId = 43
      view.rerender(<AlertsTab />)
      await screen.findByText("Rule for 43")
      fireEvent.click(screen.getByRole("button", { name: "Edit rule Rule for 43" }))
      await act(async () => {
        if (outcome === "success") complete({ ...rule, id: 42 })
        else fail(new Error("Old rule save failed"))
      })
      expect(screen.getByRole("textbox", { name: "Rule name" })).toHaveValue("Rule for 43")
      expect(screen.queryByText("Failed to save content alert rule")).not.toBeInTheDocument()
    }
  )

  it("trials the actual scope and preserves all other constraints when changing tags", async () => {
    const scope = { source_ids: [101], source_types: ["rss"], url_contains: ["blog"], other: ["abc"] }
    mocks.fetchRules.mockResolvedValue({ items: [{ ...rule, source_constraints: { ...scope, source_tags: ["news"] } }], total: 1 })
    mocks.preview.mockResolvedValue({ checked: 5, eligible: 3, matched: 1, examples: [{ item_id: 1, title: "Article", snippet: "Trial evidence" }] })
    render(<AlertsTab />)
    openRulesSubView()
    fireEvent.click(await screen.findByRole("button", { name: /Edit rule Active/ }))
    fireEvent.click(screen.getByRole("button", { name: "Test on recent items" }))
    expect(await screen.findByText("Trial evidence")).toBeInTheDocument()
    expect(mocks.preview).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/watchlists/42/content-alert-rules/preview",
      body: expect.objectContaining({ source_constraints: { ...scope, source_tags: ["news"] } })
    }))
    expect(mocks.updateRule).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText("Source tags"), { target: { value: "blog" } })
    expect(screen.queryByText("Trial evidence")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.updateRule).toHaveBeenCalledWith(42, 7, expect.objectContaining({
      source_constraints: { ...scope, source_tags: ["blog"] }
    }))
  })

  it("omits untouched constraints when renaming and snoozing", async () => {
    render(<AlertsTab />)
    openRulesSubView()
    fireEvent.click(await screen.findByRole("button", { name: /Edit rule Active/ }))
    fireEvent.change(screen.getByLabelText("Rule name"), { target: { value: "Changed" } })
    fireEvent.click(screen.getByRole("button", { name: "Snooze for 24 hours" }))
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    const patch = mocks.updateRule.mock.calls[0][2]
    expect(patch).not.toHaveProperty("source_constraints")
    expect(patch.metadata.notification_snooze_until).toBeTruthy()
  })

  it("opens an editable draft for an article and keeps its feed when saved", async () => {
    mocks.alertSeed = { sourceId: 101, title: "Cedar release notes" }
    render(<AlertsTab />)
    expect(await screen.findByLabelText("Pattern")).toHaveValue("Cedar release notes")
    expect(screen.getByLabelText("Rule name")).toHaveFocus()
    expect(mocks.setAlertSeed).toHaveBeenCalledWith(null)
    expect(mocks.createRule).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText("Pattern"), { target: { value: "Cedar" } })
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.createRule).toHaveBeenCalledWith(42, expect.objectContaining({
      pattern: "Cedar", source_constraints: { source_ids: [101] }
    }))
    expect(await screen.findByText("Rule saved · Cedar release notes")).toHaveFocus()
  })

  it("saves local-time expiry, snooze and unrelated metadata together", async () => {
    mocks.fetchRules.mockResolvedValue({ items: [{ ...rule, metadata: { retained: 1 } }], total: 1 })
    render(<AlertsTab />)
    openRulesSubView()
    fireEvent.click(await screen.findByRole("button", { name: /Edit rule Active/ }))
    fireEvent.change(screen.getByLabelText("Stop matching (local time)"), { target: { value: "2099-03-12T06:30" } })
    fireEvent.click(screen.getByRole("button", { name: "Snooze for 24 hours" }))
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.updateRule.mock.calls[0][2].metadata).toEqual({
      retained: 1,
      notification_snooze_until: expect.any(String),
      alert_expires_at: new Date("2099-03-12T06:30").toISOString()
    })
  })

  it("displays an expired rule in local time and allows clearing the limit", async () => {
    const expiredIso = "2000-01-01T12:00:00-08:00"
    const expiredDate = new Date(expiredIso)
    const pad = (n: number) => String(n).padStart(2, "0")
    const expectedLocal = `${expiredDate.getFullYear()}-${pad(expiredDate.getMonth() + 1)}-${pad(expiredDate.getDate())}T${pad(expiredDate.getHours())}:${pad(expiredDate.getMinutes())}`
    mocks.fetchRules.mockResolvedValue({
      items: [{ ...rule, metadata: { alert_expires_at: expiredIso } }], total: 1
    })
    render(<AlertsTab />)
    openRulesSubView()
    expect(await screen.findByText(/Expired ·/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: /Edit rule Active/ }))
    const expiry = screen.getByLabelText("Stop matching (local time)")
    expect(expiry).toHaveValue(expectedLocal)
    fireEvent.change(expiry, { target: { value: "" } })
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.updateRule.mock.calls[0][2].metadata.alert_expires_at).toBeNull()
  })

  it.each([
    ["logged", "Logged locally"],
    ["batched", "Queued for digest"],
    ["failed", "Local logging failed"],
    ["skipped", "Skipped by severity threshold"],
    ["error", "Notification service error"],
    ["snoozed", "Snoozed at match time"],
    ["private error details", "Outcome unknown"]
  ])("explains notifier result %s without claiming delivery", async (outcome, label) => {
    mocks.fetchAlerts.mockResolvedValue({
      items: [{ ...alert, evidence: { notification: { outcome, recorded_at: alert.created_at } } }], total: 1
    })
    render(<AlertsTab />)
    expect(await screen.findByText(label)).toBeInTheDocument()
    expect(screen.queryByText(/private error details/)).toBeNull()
    expect(screen.queryByText(/delivered/i)).toBeNull()
  })

  it("prioritizes creation, collapses creation kinds to honest matchers, and keeps exact whole-word qualifier visible", async () => {
    render(<AlertsTab />)
    const create = await screen.findByRole("button", { name: "Create rule" })
    expect(screen.getAllByRole("button")[0]).toBe(create)
    fireEvent.click(create)
    const kindSelect = screen.getByLabelText("Rule kind")
    const kindValues = Array.from(kindSelect.querySelectorAll("option")).map((o) => o.getAttribute("value"))
    expect(kindValues).toEqual(["keyword", "phrase", "regex", "cve", "ioc"])
    const mode = screen.getByLabelText("Match mode")
    fireEvent.change(mode, { target: { value: "exact" } })
    expect(mode).toHaveAccessibleDescription(/whole word/i)
    expect(screen.getByTestId("watchlists-alert-rule-form")).toHaveClass("text-text")
  })

  it("uses whole-word boundary matching for exact, cve, and ioc matchers", () => {
    expect(testRulePatternMatch("keyword", "exact", "Cedar", "cedar").matched).toBe(true)
    expect(testRulePatternMatch("keyword", "exact", "Cedar", "Cedar\nURL").matched).toBe(true)
    expect(testRulePatternMatch("keyword", "exact", "Cedar", "Cedars").matched).toBe(false)
    expect(testRulePatternMatch("cve", "contains", "CVE-2026-1234", "CVE-2026-12345").matched).toBe(false)
    expect(testRulePatternMatch("cve", "contains", "CVE-2026-1234", "Patched CVE-2026-1234 today").matched).toBe(true)
    expect(testRulePatternMatch("ioc", "contains", "10.0.0.1", "10.0.0.10").matched).toBe(false)
    expect(testRulePatternMatch("ioc", "contains", "10.0.0.1", "Beacon to 10.0.0.1 detected").matched).toBe(true)
  })

  it("suppresses Notification · Outcome unknown when alert has no notification metadata and allows removing scoped feed chips", async () => {
    mocks.fetchSources.mockResolvedValue({ items: [{ id: 101, name: "CISA Advisory" }], total: 1 })
    mocks.fetchAlerts.mockResolvedValue({ items: [{ ...alert, evidence: { source_name: "CISA Advisory" } }], total: 1 })
    mocks.alertSeed = { sourceId: 101, title: "CISA notice" }
    render(<AlertsTab />)
    expect(screen.queryByText(/Outcome unknown/i)).not.toBeInTheDocument()
    expect(await screen.findByText("CISA Advisory")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("watchlists-alert-remove-source-scope-101"))
    expect(screen.queryByTestId("watchlists-alert-rule-source-chips")).not.toBeInTheDocument()
  })

  it("opens rule history in the inbox with all statuses", async () => {
    render(<AlertsTab />)
    openRulesSubView()
    fireEvent.click(await screen.findByRole("button", { name: "Match history" }))
    expect(screen.getByTestId("watchlists-alerts-inbox-section")).toBeInTheDocument()
    expect(mocks.setAlertsItemFilter).toHaveBeenCalledWith(null)
    expect(mocks.setAlertsRuleFilter).toHaveBeenCalledWith(null)
    await waitFor(() => expect(mocks.fetchAlerts).toHaveBeenCalledWith(
      42, expect.objectContaining({ rule_id: 7, status: undefined }), expect.any(AbortSignal)
    ))
  })

  it("filters by feed name", async () => {
    mocks.fetchSources.mockResolvedValue({ items: [{ id: 11, name: "Advisory feed" }], total: 1 })
    render(<AlertsTab />)

    fireEvent.click(screen.getByTestId("watchlists-alerts-more-filters-toggle"))
    const feed = await screen.findByLabelText("Feed")
    await waitFor(() => expect(within(feed).getByText("Advisory feed")).toBeInTheDocument())
    expect(screen.queryByLabelText("Source ID")).not.toBeInTheDocument()
    fireEvent.change(feed, { target: { value: "11" } })
    await waitFor(() =>
      expect(mocks.fetchAlerts).toHaveBeenCalledWith(
        42,
        expect.objectContaining({ source_id: 11 }),
        expect.any(AbortSignal)
      )
    )
  })

  it("supports bulk mark read, dismiss selected, and in-app navigation from Alert Inbox", async () => {
    const secondAlert = {
      ...alert,
      id: 100,
      item_id: 502,
      title: "Second critical alert"
    }
    mocks.fetchScrapedItem.mockResolvedValue({ id: 501, source_id: 11, title: alert.title })
    mocks.fetchAlerts.mockResolvedValue({ items: [alert, secondAlert], total: 2 })

    render(<AlertsTab />)

    expect(await screen.findByText("CVE-2026-9999 active exploitation observed")).toBeInTheDocument()
    expect(screen.getByText("Second critical alert")).toBeInTheDocument()

    // In-app navigation buttons for Source, Item, Run, Monitor
    fireEvent.click(screen.getByTestId("watchlists-alert-nav-source-99"))
    expect(mocks.setSourcesSearch).toHaveBeenCalledWith("Advisory feed")
    expect(mocks.setActiveTab).toHaveBeenCalledWith("sources")

    fireEvent.click(screen.getByTestId("watchlists-alert-nav-item-99"))
    await waitFor(() => {
      expect(mocks.fetchScrapedItem).toHaveBeenCalledWith(501)
      expect(mocks.setItemsSelectedSourceId).toHaveBeenCalledWith(11)
      expect(mocks.setItemsSearchQuery).toHaveBeenCalledWith(alert.title)
      expect(mocks.setActiveTab).toHaveBeenCalledWith("items")
    })

    fireEvent.click(screen.getByTestId("watchlists-alert-nav-run-99"))
    expect(mocks.setRunsJobFilter).toHaveBeenCalledWith(22)
    expect(mocks.openRunDetail).toHaveBeenCalledWith(33)
    expect(mocks.setActiveTab).toHaveBeenCalledWith("runs")

    fireEvent.click(screen.getByTestId("watchlists-alert-nav-job-99"))
    expect(mocks.openJobForm).toHaveBeenCalledWith(22)
    expect(mocks.setActiveTab).toHaveBeenCalledWith("jobs")

    // Bulk mark selected read
    fireEvent.click(screen.getByTestId("watchlists-alert-select-99"))
    fireEvent.click(screen.getByTestId("watchlists-alert-select-100"))
    fireEvent.click(screen.getByTestId("watchlists-alerts-bulk-mark-read"))

    await waitFor(() => {
      expect(mocks.updateAlert).toHaveBeenCalledWith(42, 99, { status: "read" })
      expect(mocks.updateAlert).toHaveBeenCalledWith(42, 100, { status: "read" })
    })
  })

  it("shows an info message without crashing or navigating when an alert item was deleted (404 / item_not_found)", async () => {
    mocks.fetchAlerts.mockResolvedValue({ items: [alert], total: 1 })
    mocks.fetchScrapedItem.mockRejectedValueOnce(
      Object.assign(new Error("item_not_found"), { status: 404, detail: "item_not_found" })
    )

    render(<AlertsTab />)
    expect(await screen.findByText(alert.title)).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-alert-nav-item-99"))
    await waitFor(() => {
      expect(mocks.messageInfo).toHaveBeenCalledWith("This update was deleted")
    })
    expect(mocks.setActiveTab).not.toHaveBeenCalledWith("items")
  })

  it("aborts item navigation and deleted-item toast if the active account changes mid-request", async () => {
    mocks.fetchAlerts.mockResolvedValue({ items: [alert], total: 1 })
    let resolveItem!: (value: unknown) => void
    mocks.fetchScrapedItem.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveItem = resolve
      })
    )

    render(<AlertsTab />)
    expect(await screen.findByText(alert.title)).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-alert-nav-item-99"))
    await waitFor(() => {
      expect(mocks.fetchScrapedItem).toHaveBeenCalledWith(501)
    })

    mocks.accountGeneration += 1
    resolveItem({ id: 501, title: alert.title })
    await act(async () => {
      await Promise.resolve()
    })

    expect(mocks.setActiveTab).not.toHaveBeenCalledWith("items")
    expect(mocks.setItemsSearchQuery).not.toHaveBeenCalled()
    expect(mocks.messageInfo).not.toHaveBeenCalled()
  })

  it("passes alertsItemFilter as server item_id param, preserves server pagination, and provides a clearable chip", async () => {
    mocks.alertsItemFilter = 501
    mocks.fetchAlerts.mockResolvedValue({ items: [alert], total: 65 })

    render(<AlertsTab />)

    expect(await screen.findByText("Filtered by Item #501")).toBeInTheDocument()
    expect(await screen.findByText("CVE-2026-9999 active exploitation observed")).toBeInTheDocument()
    await waitFor(() => {
      expect(mocks.fetchAlerts).toHaveBeenCalledWith(
        42,
        expect.objectContaining({ item_id: 501, page: 1 }),
        expect.any(AbortSignal)
      )
    })
    // Pagination remains visible and reflects true server total even when filtering by item_id.
    expect(screen.getByText("65 alerts")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-alerts-clear-item-filter"))
    expect(mocks.setAlertsItemFilter).toHaveBeenCalledWith(null)
  })

  it("validates regex syntax live, locks match_mode to regex, and tests patterns against sample text", async () => {
    render(<AlertsTab />)

    fireEvent.click(await screen.findByTestId("watchlists-alerts-create-rule-button"))

    // Empty name & pattern blocked
    screen.getByRole("button", { name: "Save rule" }).focus()
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(screen.getByLabelText("Rule name")).toHaveFocus()
    expect(screen.getByText("Name and pattern are required")).toBeInTheDocument()
    expect(screen.getByLabelText("Pattern")).toHaveAttribute("aria-invalid", "true")
    expect(mocks.createRule).not.toHaveBeenCalled()

    // Switch kind to regex -> auto-sets match_mode to regex and disables non-regex modes
    fireEvent.change(screen.getByRole("combobox", { name: "Rule kind" }), {
      target: { value: "regex" }
    })
    expect(screen.getByRole("combobox", { name: "Match mode" })).toHaveValue("regex")
    expect(screen.getByRole("combobox", { name: "Match mode" })).toBeDisabled()

    // Enter invalid regex -> live validation error & disabled save button
    fireEvent.change(screen.getByRole("textbox", { name: "Rule name" }), {
      target: { value: "CVE Regex" }
    })
    fireEvent.change(screen.getByRole("textbox", { name: "Pattern" }), {
      target: { value: "[unclosed(" }
    })
    expect(await screen.findByTestId("watchlists-alert-rule-regex-error")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save rule" })).toBeDisabled()

    // Enter valid regex and test against sample text
    fireEvent.change(screen.getByRole("textbox", { name: "Pattern" }), {
      target: { value: "CVE-2026-\\d+" }
    })
    expect(screen.queryByTestId("watchlists-alert-rule-regex-error")).not.toBeInTheDocument()
    fireEvent.change(screen.getByTestId("watchlists-alert-rule-test-input"), {
      target: { value: "Patch released for CVE-2026-4242 today" }
    })
    expect(screen.getByTestId("watchlists-alert-rule-test-result")).toHaveTextContent(
      "Matches: CVE-2026-4242"
    )
  })


  it("keeps the current Watchlist inbox when an earlier Watchlist request resolves last", async () => {
    let resolvePrevious!: (value: { items: Array<typeof alert>; total: number }) => void
    const previousAlerts = new Promise<{ items: Array<typeof alert>; total: number }>((resolve) => {
      resolvePrevious = resolve
    })
    const currentAlert = { ...alert, id: 100, watchlist_id: 43, title: "Current Watchlist alert" }
    mocks.fetchAlerts.mockImplementation((watchlistId) =>
      watchlistId === 42 ? previousAlerts : Promise.resolve({ items: [currentAlert], total: 1 })
    )

    const { rerender } = render(<AlertsTab />)
    await waitFor(() =>
      expect(mocks.fetchAlerts).toHaveBeenCalledWith(42, expect.anything(), expect.any(AbortSignal))
    )
    mocks.selectedWatchlistId = 43
    rerender(<AlertsTab />)
    await screen.findByText(currentAlert.title)

    await act(async () => resolvePrevious({ items: [alert], total: 1 }))

    expect(screen.getByText(currentAlert.title)).toBeInTheDocument()
    expect(screen.queryByText(alert.title)).toBeNull()
  })

  it("renders load errors with the design-system Alert primitive", async () => {
    mocks.fetchAlerts.mockRejectedValue(new Error("offline"))

    render(<AlertsTab />)

    const errorTitle = await screen.findByText("Failed to load content alerts")
    const errorAlert = errorTitle.closest('[data-ds-component="Alert"]')

    expect(errorAlert).toBeInTheDocument()
    expect(
      within(errorAlert as HTMLElement).getByRole("button", { name: "Refresh" })
    ).toBeInTheDocument()
  })

  it("marks the load-error refresh action busy while retrying", async () => {
    mocks.fetchAlerts.mockRejectedValue(new Error("offline"))

    render(<AlertsTab />)

    const errorTitle = await screen.findByText("Failed to load content alerts")
    const errorAlert = errorTitle.closest('[data-ds-component="Alert"]') as HTMLElement
    const refreshButton = within(errorAlert).getByRole("button", { name: "Refresh" })
    const pendingRules = new Promise(() => {})
    const pendingAlerts = new Promise(() => {})

    mocks.fetchRules.mockImplementation(() => pendingRules)
    mocks.fetchAlerts.mockImplementation(() => pendingAlerts)

    fireEvent.click(refreshButton)

    await waitFor(() => {
      const retryingAlert = screen
        .getByText("Failed to load content alerts")
        .closest('[data-ds-component="Alert"]') as HTMLElement
      const retryingButton = within(retryingAlert).getByRole("button", { name: "Refresh" })

      expect(retryingButton).toHaveAttribute("aria-busy", "true")
      expect(retryingButton).toBeDisabled()
    })
  })
})

vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: async () => ({ ownerId: "alert-draft-test" })
}))

it("resumes a rule only by request and clears it after saving", async () => {
  mocks.selectedWatchlistId = 42
  mocks.alertSeed = null
  mocks.createRule.mockResolvedValue(rule)
  render(<AlertsTab />)
  fireEvent.click(await screen.findByText("Create rule"))
  fireEvent.change(screen.getByLabelText("Rule name"), { target: { value: "Saved topic" } })
  fireEvent.change(screen.getByLabelText("Pattern"), { target: { value: "Orchard" } })
  fireEvent.click(await screen.findByText("Save draft in this tab"))
  fireEvent.click(screen.getByText("Cancel"))
  fireEvent.click(screen.getByText("Create rule"))
  expect(screen.getByLabelText("Pattern")).toHaveValue("")
  fireEvent.click(await screen.findByText("Resume draft"))
  expect(screen.getByLabelText("Pattern")).toHaveValue("Orchard")
  fireEvent.click(screen.getByText("Save rule"))
  await screen.findByText("Rule saved · Saved topic")
  expect(JSON.stringify(sessionStorage)).not.toContain("Orchard")
  cleanup()
})
