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
  fetchSources: vi.fn(),
  fetchRules: vi.fn(),
  updateAlert: vi.fn(),
  updateRule: vi.fn(),
  selectedWatchlistId: 42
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
  const Empty = ({ description }: any) => <div>{description}</div>
  const Input = ({ value, onChange, ...rest }: any) => (
    <input value={value ?? ""} onChange={(event) => onChange?.(event)} {...rest} />
  )
  const Select = ({ value, options = [], onChange, "aria-label": ariaLabel, optionRender: _render, virtual: _virtual, ...rest }: any) => (
    <select
      aria-label={ariaLabel}
      value={value == null ? "" : String(value)}
      onChange={(event) => onChange?.(event.currentTarget.value)}
      {...rest}
    >
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)}>
          {option.label}
        </option>
      ))}
    </select>
  )
  const Switch = ({ checked, onChange, ...rest }: any) => (
    <button type="button" aria-pressed={Boolean(checked)} onClick={() => onChange?.(!checked)} {...rest} />
  )
  const Tag = ({ children }: any) => <span>{children}</span>
  const Tooltip = ({ children }: any) => <>{children}</>
  return { ...actual, Alert, Button, Empty, Input, Select, Switch, Tag, Tooltip }
})

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector(mocks)
}))

vi.mock("@/services/background-proxy", () => ({ bgRequest: mocks.preview }))

vi.mock("@/services/watchlists", () => ({
  createWatchlistContentAlertRule: (...args: unknown[]) => mocks.createRule(...args),
  deleteWatchlistContentAlertRule: (...args: unknown[]) => mocks.deleteRule(...args),
  fetchWatchlistContentAlertRules: (...args: unknown[]) => mocks.fetchRules(...args),
  fetchWatchlistContentAlerts: (...args: unknown[]) => mocks.fetchAlerts(...args),
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchSources(...args),
  updateWatchlistContentAlert: (...args: unknown[]) => mocks.updateAlert(...args),
  updateWatchlistContentAlertRule: (...args: unknown[]) => mocks.updateRule(...args)
}))

import { AlertsTab } from "../AlertsTab"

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

describe("AlertsTab", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.alertSeed = null
    mocks.selectedWatchlistId = 42
    mocks.fetchSources.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchRules.mockResolvedValue({ items: [rule], total: 1 })
    mocks.fetchAlerts.mockResolvedValue({ items: [alert], total: 1 })
    mocks.updateAlert.mockResolvedValue({ ...alert, status: "read" })
    mocks.createRule.mockResolvedValue(rule)
  })

  afterEach(() => {
    cleanup()
  })

  const rulesCatalog = Array.from({ length: 101 }, (_, i) => ({ ...rule, id: i + 1, name: `Rule ${i + 1}` }))

  it("browses, filters and edits rule 101 while keeping its selected label on another rules page", async () => {
    const catalog = rulesCatalog.map(rule => ({ ...rule }))
    mocks.fetchRules.mockImplementation(async (_id, { page, size }) => ({
      items: catalog.slice((page - 1) * size, page * size), total: 101
    }))
    mocks.updateRule.mockImplementationOnce(async (_id, ruleId, changes) => {
      catalog[100] = { ...catalog[100], ...changes, id: ruleId }
      return catalog[100]
    })
    render(<AlertsTab />)
    const pages = await screen.findByRole("navigation", { name: "Rule pages" })
    expect(mocks.fetchRules).toHaveBeenCalledTimes(1)
    fireEvent.click(within(pages).getByRole("button", { name: "Next" }))
    const ruleFilter = screen.getByRole("combobox", { name: "Rule" })
    await waitFor(() => expect(within(ruleFilter).getByRole("option", { name: "Rule 101" })).toBeInTheDocument())
    expect(within(ruleFilter).queryByRole("option", { name: "Rule 1" })).not.toBeInTheDocument()
    expect(within(screen.getByTestId("watchlists-alert-99")).getByText("Rule 7")).toBeInTheDocument()
    fireEvent.change(ruleFilter, { target: { value: "101" } })
    await waitFor(() => expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(42, expect.objectContaining({ rule_id: 101, page: 1 }), expect.any(AbortSignal)))
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    const name = screen.getByRole("textbox", { name: "Rule name" })
    expect(name).toHaveValue("Rule 101")
    fireEvent.change(name, { target: { value: "Renamed rule 101" } })
    fireEvent.change(screen.getByRole("textbox", { name: "Pattern" }), { target: { value: "new match" } })
    fireEvent.change(screen.getByRole("textbox", { name: "Source tags" }), { target: { value: "alpha, beta" } })
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    await waitFor(() => expect(mocks.updateRule).toHaveBeenCalledWith(42, 101, expect.objectContaining({
      name: "Renamed rule 101", pattern: "new match", source_constraints: { source_tags: ["alpha", "beta"] }
    })))

    fireEvent.click(within(pages).getByRole("button", { name: "Previous" }))
    await within(ruleFilter).findByRole("option", { name: "Rule 1" })
    expect(ruleFilter).toHaveValue("101")
    expect(within(ruleFilter).getByRole("option", { name: "Renamed rule 101" })).toBeInTheDocument()
    const callsBeforeTyping = mocks.fetchRules.mock.calls.length
    fireEvent.change(screen.getByPlaceholderText("Search alerts"), { target: { value: "reading" } })
    await waitFor(() => expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(42, expect.objectContaining({ q: "reading", rule_id: 101 }), expect.any(AbortSignal)))
    expect(mocks.fetchRules).toHaveBeenCalledTimes(callsBeforeTyping)
    expect(mocks.fetchRules.mock.calls.map(([, p]) => p)).toContainEqual({ page: 2, size: 100 })
  })

  it("retries the failed second rules page within the current workspace", async () => {
    mocks.fetchRules.mockResolvedValueOnce({ items: rulesCatalog.slice(0, 100), total: 101 })
      .mockRejectedValueOnce(new Error("Page two unavailable"))
      .mockResolvedValue({ items: rulesCatalog.slice(100), total: 101 })
    render(<AlertsTab />)
    const pages = await screen.findByRole("navigation", { name: "Rule pages" })
    fireEvent.click(within(pages).getByRole("button", { name: "Next" }))
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Failed to load content alert rules")
    fireEvent.click(within(alert).getByRole("button", { name: "Refresh" }))
    await within(screen.getByRole("combobox", { name: "Rule" })).findByRole("option", { name: "Rule 101" })
    expect(mocks.fetchRules.mock.calls.map(([id, p]) => [id, p.page, p.size])).toEqual([[42, 1, 100], [42, 2, 100], [42, 2, 100]])
  })

  it("uses the latest rule total when later pages grow and then shrink", async () => {
    const growing = Array.from({ length: 201 }, (_, i) => ({ ...rule, id: i + 1, name: `Rule ${i + 1}` }))
    let total = 101
    mocks.fetchRules.mockImplementation(async (_id, { page }) => {
      if (page === 2) total = 201
      if (page === 3) total = 100
      return { items: growing.slice((page - 1) * 100, Math.min(page * 100, total)), total }
    })
    render(<AlertsTab />)
    const nav = await screen.findByRole("navigation", { name: "Rule pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await waitFor(() => expect(nav).toHaveTextContent("Page 2 of 3"))
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await within(screen.getByRole("combobox", { name: "Rule" })).findByRole("option", { name: "Rule 1" })
    await waitFor(() => expect(screen.queryByRole("navigation", { name: "Rule pages" })).not.toBeInTheDocument())
    expect(mocks.fetchRules.mock.calls.map(([, params]) => params.page)).toEqual([1, 2, 3, 1])
  })

  it.each([0, 100])("does not offer another page when the rule catalog contains %s items", async count => {
    mocks.fetchRules.mockResolvedValue({ items: rulesCatalog.slice(0, count), total: count })
    render(<AlertsTab />)
    await waitFor(() => expect(within(screen.getByRole("combobox", { name: "Rule" })).getAllByRole("option")).toHaveLength(count + 1))
    expect(screen.queryByRole("navigation", { name: "Rule pages" })).not.toBeInTheDocument()
    expect(mocks.fetchRules).toHaveBeenCalledTimes(1)
  })

  it("does not carry an open rule edit or rule filter into a different Watchlist", async () => {
    mocks.fetchRules.mockImplementation(async id => ({
      items: [{ ...rule, id, watchlist_id: id, name: `Rule for ${id}` }], total: 1
    }))
    const view = render(<AlertsTab />)
    const filter = screen.getByRole("combobox", { name: "Rule" })
    await within(filter).findByRole("option", { name: "Rule for 42" })
    fireEvent.change(filter, { target: { value: "42" } })
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    expect(screen.getByRole("textbox", { name: "Rule name" })).toHaveValue("Rule for 42")
    mocks.selectedWatchlistId = 43
    view.rerender(<AlertsTab />)
    await within(screen.getByRole("combobox", { name: "Rule" })).findByRole("option", { name: "Rule for 43" })
    expect(screen.queryByRole("button", { name: "Save rule" })).not.toBeInTheDocument()
    expect(mocks.fetchAlerts).toHaveBeenLastCalledWith(43, expect.objectContaining({ rule_id: undefined }), expect.any(AbortSignal))
    expect(mocks.updateRule).not.toHaveBeenCalled()
  })

  it.each(["success", "error"])("keeps a new workspace editor open after the old save settles with %s", async outcome => {
    let complete!: (value: unknown) => void
    let fail!: (reason: Error) => void
    mocks.updateRule.mockImplementationOnce(() => new Promise((resolve, reject) => { complete = resolve; fail = reject }))
    mocks.fetchRules.mockImplementation(async id => ({
      items: [{ ...rule, id, watchlist_id: id, name: `Rule for ${id}` }], total: 1
    }))
    const view = render(<AlertsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.updateRule).toHaveBeenCalledWith(42, 42, expect.objectContaining({ name: "Rule for 42" }))
    mocks.selectedWatchlistId = 43
    view.rerender(<AlertsTab />)
    await within(screen.getByRole("combobox", { name: "Rule" })).findByRole("option", { name: "Rule for 43" })
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    await act(async () => {
      if (outcome === "success") complete({ ...rule, id: 42 })
      else fail(new Error("Old rule save failed"))
    })
    expect(screen.getByRole("textbox", { name: "Rule name" })).toHaveValue("Rule for 43")
    expect(screen.queryByText("Failed to save content alert rule")).not.toBeInTheDocument()
  })

  it("trials the actual scope and preserves all other constraints when changing tags", async () => {
    const scope = { source_ids: [101], source_types: ["rss"], url_contains: ["blog"], other: ["abc"] }
    mocks.fetchRules.mockResolvedValue({ items: [{ ...rule, source_constraints: { ...scope, source_tags: ["news"] } }], total: 1 })
    mocks.preview.mockResolvedValue({ checked: 5, eligible: 3, matched: 1, examples: [{ item_id: 1, title: "Article", snippet: "Trial evidence" }] })
    render(<AlertsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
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
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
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

  it("saves UTC expiry, snooze and unrelated metadata together", async () => {
    mocks.fetchRules.mockResolvedValue({ items: [{ ...rule, metadata: { retained: 1 } }], total: 1 })
    render(<AlertsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
    fireEvent.change(screen.getByLabelText("Stop matching (UTC)"), { target: { value: "2099-03-12T06:30" } })
    fireEvent.click(screen.getByRole("button", { name: "Snooze for 24 hours" }))
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))
    expect(mocks.updateRule.mock.calls[0][2].metadata).toEqual({
      retained: 1, notification_snooze_until: expect.any(String), alert_expires_at: "2099-03-12T06:30:00.000Z"
    })
  })

  it("displays an expired rule in UTC and allows clearing the limit", async () => {
    mocks.fetchRules.mockResolvedValue({
      items: [{ ...rule, metadata: { alert_expires_at: "2000-01-01T12:00:00-08:00" } }], total: 1
    })
    render(<AlertsTab />)
    expect(await screen.findByText(/Expired ·/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    const expiry = screen.getByLabelText("Stop matching (UTC)")
    expect(expiry).toHaveValue("2000-01-01T20:00")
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

  it("filters by feed name", async () => {
    mocks.fetchSources.mockResolvedValue({ items: [{ id: 11, name: "Advisory feed" }], total: 1 })
    render(<AlertsTab />)

    const feed = await screen.findByLabelText("Feed")
    await waitFor(() => expect(within(feed).getByText("Advisory feed")).toBeInTheDocument())
    expect(screen.queryByLabelText("Source ID")).not.toBeInTheDocument()
    fireEvent.change(feed, { target: { value: "11" } })
    await waitFor(() =>
      expect(mocks.fetchAlerts).toHaveBeenCalledWith(42, expect.objectContaining({ source_id: 11 }), expect.any(AbortSignal))
    )
  })

  it("renders rule management, alert evidence, and review actions for the selected Watchlist", async () => {
    render(<AlertsTab />)

    expect(await screen.findByText("Content alert rules")).toBeInTheDocument()
    expect(mocks.fetchRules).toHaveBeenCalledWith(42, { page: 1, size: 100 }, expect.any(AbortSignal))
    expect(mocks.fetchAlerts).toHaveBeenCalledWith(42, {
      status: "unread",
      severity: undefined,
      rule_id: undefined,
      source_id: undefined,
      page: 1,
      size: 50
    }, expect.any(AbortSignal))
    expect(screen.getByText("Alert inbox")).toBeInTheDocument()
    expect((await screen.findAllByText("Active exploitation")).length).toBeGreaterThan(0)
    expect(screen.getByText("CVE-2026-9999 active exploitation observed")).toBeInTheDocument()
    expect(screen.getByText("Active exploitation is affecting healthcare providers.")).toBeInTheDocument()
    expect(screen.getByText("Advisory feed")).toBeInTheDocument()
    // One short explanation, without a banner repeating it.
    expect(screen.queryByText(/health issues, not content alerts/)).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Mark read" }))

    await waitFor(() =>
      expect(mocks.updateAlert).toHaveBeenCalledWith(42, 99, { status: "read" })
    )
  })

  it("prioritizes creation and keeps the exact matching qualifier visible", async () => {
    render(<AlertsTab />)
    const create = await screen.findByRole("button", { name: "Create rule" })
    expect(screen.getAllByRole("button")[0]).toBe(create)
    fireEvent.click(create)
    const mode = screen.getByLabelText("Match mode")
    fireEvent.change(mode, { target: { value: "exact" } })
    expect(mode).toHaveAccessibleDescription(/case-sensitive/)
    expect(screen.getByTestId("watchlists-alert-rule-form")).toHaveClass("text-text")
  })

  it("prevents empty content alert rules before save", async () => {
    render(<AlertsTab />)

    fireEvent.click(await screen.findByRole("button", { name: "Create rule" }))
    fireEvent.click(screen.getByRole("button", { name: "Save rule" }))

    expect(screen.getByRole("alert")).toHaveTextContent("Name and pattern are required")
    expect(screen.getByLabelText("Pattern")).toHaveAttribute("aria-invalid", "true")
    expect(mocks.createRule).not.toHaveBeenCalled()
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
    await waitFor(() => expect(mocks.fetchAlerts).toHaveBeenCalledWith(42, expect.anything(), expect.any(AbortSignal)))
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
