// @vitest-environment jsdom

import React from "react"
import { render, screen, act, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  useCanonicalConnectionConfig: vi.fn(),
  getBillingOverview: vi.fn(),
  getStorageQuotaSummary: vi.fn(),
  listAllSubscriptions: vi.fn(),
  listBillingEvents: vi.fn(),
  getOpenAPISpec: vi.fn(),
  overrideUserPlan: vi.fn(),
  grantCredits: vi.fn()
}))

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: (...args: unknown[]) =>
    mocks.useCanonicalConnectionConfig(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getBillingOverview: (...args: unknown[]) => mocks.getBillingOverview(...args),
    getStorageQuotaSummary: (...args: unknown[]) =>
      mocks.getStorageQuotaSummary(...args),
    listAllSubscriptions: (...args: unknown[]) =>
      mocks.listAllSubscriptions(...args),
    listBillingEvents: (...args: unknown[]) => mocks.listBillingEvents(...args),
    getOpenAPISpec: (...args: unknown[]) => mocks.getOpenAPISpec(...args),
    overrideUserPlan: (...args: unknown[]) => mocks.overrideUserPlan(...args),
    grantCredits: (...args: unknown[]) => mocks.grantCredits(...args)
  }
}))

import { clearCapabilityProbeCacheForTests } from "@/services/tldw/capability-probe"
import BillingDashboardPage, { aggregateStorageSummary } from "../BillingDashboardPage"

const fetchMock = vi.fn()
vi.stubGlobal("fetch", fetchMock)

const overridePath = "/api/v1/admin/billing/subscriptions/{user_id}/override"
const creditsPath = "/api/v1/admin/billing/subscriptions/{user_id}/credits"

async function openSubscriptions(
  items: Record<string, unknown>[],
  paths: Record<string, unknown> = {}
) {
  const spec = { paths: { "/api/v1/admin/billing/overview": { get: {} }, ...paths } }
  fetchMock.mockResolvedValue({ ok: true, json: async () => spec })
  mocks.getOpenAPISpec.mockResolvedValue(spec)
  mocks.getBillingOverview.mockResolvedValue({ mrr: 33.25, active_subscriptions: 1 })
  mocks.getStorageQuotaSummary.mockResolvedValue({ total_quotas: 0, items: [] })
  mocks.listAllSubscriptions.mockResolvedValue({ items, total: items.length })
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: {} })
  render(<I18nextProvider i18n={i18n}><BillingDashboardPage /></I18nextProvider>)
  const user = userEvent.setup()
  await user.click(screen.getByRole("tab", { name: "Subscriptions" }))
  return user
}

const expectDesignSystemAlertForTitle = async (titleText: string) => {
  const title = await screen.findByText(titleText)
  const alert = title.closest('[data-ds-component="Alert"]')

  expect(alert).not.toBeNull()
  const alertEl = alert as HTMLElement
  expect(alertEl).toHaveAttribute("role", "alert")
  return alertEl
}

describe("BillingDashboardPage", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    // The capability probe caches the openapi spec per server URL at module
    // scope; reset it so each test's fetch mock owns its own spec answer.
    clearCapabilityProbeCacheForTests()
    mocks.getOpenAPISpec.mockResolvedValue(null)

    mocks.useCanonicalConnectionConfig.mockReturnValue({
      config: {
        serverUrl: "http://127.0.0.1:8000",
        authMode: "single-user",
        apiKey: "test-key"
      },
      loading: false
    })
  })

  it("downgrades the billing content in place when the route is absent, without reaching the lazy tabs", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {}
      })
    })

    render(<BillingDashboardPage />)

    const alert = await expectDesignSystemAlertForTitle(
      "Not available on this server"
    )
    expect(alert).toHaveTextContent("Billing endpoints are not enabled here.")
    // The page chrome (tabs) survives the downgrade - only the tab content
    // is swapped for the notice.
    expect(screen.getAllByRole("tab")).toHaveLength(3)
    // Tabs render immediately, so the Overview tab fires exactly one
    // speculative load before the probe downgrades it...
    expect(mocks.getBillingOverview).toHaveBeenCalledTimes(1)
    // ...while the lazy Subscriptions/Events tabs never mount at all.
    expect(mocks.listAllSubscriptions).not.toHaveBeenCalled()
    expect(mocks.listBillingEvents).not.toHaveBeenCalled()
  })

  it("keeps the in-place downgrade when the speculative overview 404 lands after the probe rules the routes absent", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {}
      })
    })
    // Sequence the race deterministically: the probe downgrades first, the
    // speculative overview rejects 404 afterwards.
    let rejectOverview!: (reason: unknown) => void
    mocks.getBillingOverview.mockImplementation(
      () => new Promise((_, reject) => { rejectOverview = reject })
    )
    mocks.getStorageQuotaSummary.mockResolvedValue({})

    render(<BillingDashboardPage />)

    // Probe outcome: tabs + inline unavailable notice.
    expect(await screen.findAllByRole("tab")).toHaveLength(3)
    await expectDesignSystemAlertForTitle("Not available on this server")

    // The late 404 must not flip the page into the full-page notFound guard:
    // the inline downgrade is the durable end state.
    await act(async () => {
      rejectOverview({ status: 404 })
    })

    expect(screen.getAllByRole("tab")).toHaveLength(3)
    await expectDesignSystemAlertForTitle("Not available on this server")
  })

  it("recovers the in-place downgrade when the speculative 404 lands before the probe rules the routes absent", async () => {
    let resolveProbe!: (spec: { ok: boolean; json: () => Promise<unknown> }) => void
    fetchMock.mockImplementation(() => new Promise((resolve) => { resolveProbe = resolve }))
    mocks.getBillingOverview.mockRejectedValue({ status: 404 })
    mocks.getStorageQuotaSummary.mockResolvedValue({})

    render(<BillingDashboardPage />)

    // The 404 trips the page-level notFound guard while the probe is pending
    // (no tabs in that state)...
    await expectDesignSystemAlertForTitle("Not available on this server")
    expect(screen.queryAllByRole("tab")).toHaveLength(0)

    // ...then the probe definitively rules billing absent: the guard must
    // give way to the in-place downgrade (tabs + inline notice).
    await act(async () => {
      resolveProbe({ ok: true, json: async () => ({ paths: {} }) })
    })

    expect(await screen.findAllByRole("tab")).toHaveLength(3)
    await expectDesignSystemAlertForTitle("Not available on this server")
  })

  it("renders the tabs before the capability probe resolves", async () => {
    let resolveProbe!: (spec: { ok: boolean; json: () => Promise<unknown> }) => void
    fetchMock.mockImplementation(() => new Promise((resolve) => { resolveProbe = resolve }))
    mocks.getBillingOverview.mockResolvedValue({
      mrr: 0,
      active_subscriptions: 0,
      canceled_subscriptions: 0,
      past_due_subscriptions: 0
    })
    mocks.getStorageQuotaSummary.mockResolvedValue({
      total_quotas: 0,
      items: []
    })

    render(<BillingDashboardPage />)

    // Tabs (and their data surface) render immediately - the openapi.json
    // probe must never hold the first render in a full-page skeleton.
    // Skeletons inside the tab content (Statistic loading) are fine; a
    // page-level skeleton outside .ant-tabs is the old render gate.
    expect(screen.getAllByRole("tab")).toHaveLength(3)
    expect(screen.getByRole("tab", { name: "Overview" })).toBeInTheDocument()
    const skeletonsOutsideTabs = Array.from(
      document.querySelectorAll(".ant-skeleton")
    ).filter((el) => !el.closest(".ant-tabs"))
    expect(skeletonsOutsideTabs).toHaveLength(0)

    resolveProbe({
      ok: true,
      json: async () => ({
        paths: {
          "/api/v1/admin/billing/overview": {}
        }
      })
    })
    expect(await screen.findByText("Quota Records")).toBeInTheDocument()
  })

  it("reads the {items, total} envelope for subscriptions and events (legacy fallbacks kept)", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {
          "/api/v1/admin/billing/overview": {}
        }
      })
    })
    mocks.getBillingOverview.mockResolvedValue({
      mrr: 0,
      active_subscriptions: 0,
      canceled_subscriptions: 0,
      past_due_subscriptions: 0
    })
    mocks.getStorageQuotaSummary.mockResolvedValue({ total_quotas: 0, items: [] })
    mocks.listAllSubscriptions.mockResolvedValue({
      items: [{ user_id: 7, username: "ada", plan_id: "pro", status: "active", created_at: "2026-01-01T00:00:00Z" }],
      total: 1
    })
    mocks.listBillingEvents.mockResolvedValue({
      items: [{ id: 42, event_type: "subscription.created", user_id: 7, amount: 5, description: "pro plan", created_at: "2026-01-01T00:00:00Z" }],
      total: 1
    })

    render(<BillingDashboardPage />)

    // Overview tab is default-active; switch to Subscriptions.
    await screen.findByText("Quota Records")
    const user = userEvent.setup()
    await user.click(screen.getByRole("tab", { name: "Subscriptions" }))
    expect(await screen.findByText("ada")).toBeInTheDocument()

    await user.click(screen.getByRole("tab", { name: "Billing Events" }))
    expect(await screen.findByText("subscription.created")).toBeInTheDocument()
  })

  it("shows hosted organization IDs, names and read-only status even when user mutations exist", async () => {
    await openSubscriptions([
      { id: 19, org_id: 70123, org_name: "Billing Browser Fixture", plan_id: 92, status: "active" },
      { id: 20, org_id: 88, org_name: null, plan_id: 92, status: "trialing" }
    ], { [overridePath]: { post: {} }, [creditsPath]: { post: {} } })

    const org = await screen.findByRole("row", { name: /Billing Browser Fixture/ })
    expect(within(org).getByRole("cell", { name: "Organization 70123" })).toBeVisible()
    expect(within(org).getByRole("cell", { name: "92" })).toBeVisible()
    expect(within(org).getByRole("cell", { name: "active" })).toBeVisible()
    expect(within(org).getByRole("cell", { name: "Read only" })).toBeVisible()
    expect(await screen.findByRole("cell", { name: "Organization 88" })).toBeVisible()
    expect(screen.queryByRole("button", { name: /Override Plan|Grant Credits/ })).toBeNull()
    expect(mocks.getOpenAPISpec).not.toHaveBeenCalled()
  })

  it("submits each supported user action for its row's explicit user ID", async () => {
    const user = await openSubscriptions([
      { id: 44, org_id: 7, org_name: "Research", user_id: 19, plan_id: 92, status: "active" },
      { id: 19, user_id: "7", username: "ada", plan_id: "pro", status: "active" },
      { id: 32, username: "missing-target", plan_id: "free" },
      { id: 33, user_id: 0, username: "invalid-target", plan_id: "free" }
    ], { [overridePath]: { post: {} }, [creditsPath]: { post: {} } })

    const ada = await screen.findByRole("row", { name: /ada/ })
    expect(within(ada).getByRole("cell", { name: "User 7" })).toBeVisible()
    for (const name of ["Research", "missing-target", "invalid-target"]) {
      const row = screen.getByRole("row", { name: new RegExp(name) })
      expect(within(row).getByRole("cell", { name: "Read only" })).toBeVisible()
      expect(within(row).queryByRole("button")).toBeNull()
    }

    await user.click(await within(ada).findByRole("button", { name: "Override Plan" }))
    const override = within((await screen.findByText("Override Plan - User 7")).closest<HTMLElement>('[role="dialog"]')!)
    await user.clear(override.getByRole("textbox", { name: "Plan ID" }))
    await user.type(override.getByRole("textbox", { name: "Plan ID" }), "enterprise")
    await user.click(override.getByRole("button", { name: "OK" }))
    await waitFor(() => expect(mocks.overrideUserPlan).toHaveBeenCalledWith(7, { plan_id: "enterprise", reason: undefined }))

    await user.click(within(ada).getByRole("button", { name: "Grant Credits" }))
    const credits = within((await screen.findByText("Grant Credits - User 7")).closest<HTMLElement>('[role="dialog"]')!)
    await user.type(credits.getByRole("spinbutton", { name: "Amount" }), "25")
    await user.click(credits.getByRole("button", { name: "OK" }))
    await waitFor(() => expect(mocks.grantCredits).toHaveBeenCalledWith(7, { amount: 25, reason: undefined }))
  })

  it("offers only the user mutation the connected server advertises as a POST", async () => {
    await openSubscriptions([{ user_id: 8, username: "Grace" }], {
      [overridePath]: { get: {} }, [creditsPath]: { post: {} }
    })
    const row = within(await screen.findByRole("row", { name: /Grace/ }))
    expect(await row.findByRole("button", { name: "Grant Credits" })).toBeVisible()
    expect(row.queryByRole("button", { name: "Override Plan" })).toBeNull()
  })

  it("keeps a user subscription read-only when the server exposes only billing reads", async () => {
    await openSubscriptions([{ user_id: 8, username: "Grace" }])
    const row = within(await screen.findByRole("row", { name: /Grace/ }))
    await waitFor(() => expect(mocks.getOpenAPISpec).toHaveBeenCalledTimes(1))
    expect(row.getByRole("cell", { name: "Read only" })).toBeVisible()
    expect(row.queryByRole("button")).toBeNull()
  })

  it("aggregates the storage summary from the real {total_quotas, items} envelope", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {
          "/api/v1/admin/billing/overview": {}
        }
      })
    })
    mocks.getBillingOverview.mockResolvedValueOnce({
      mrr: 0,
      active_subscriptions: 0,
      canceled_subscriptions: 0,
      past_due_subscriptions: 0
    })
    // Actual StorageQuotaSummaryResponse shape: no flat total_used_mb /
    // avg_utilization_pct fields exist - the page must aggregate items.
    mocks.getStorageQuotaSummary.mockResolvedValueOnce({
      total_quotas: 2,
      items: [
        { id: 1, org_id: 1, quota_mb: 1000, used_mb: 250 },
        { id: 2, org_id: 2, quota_mb: 1000, used_mb: 250 }
      ]
    })

    render(<BillingDashboardPage />)

    expect(await screen.findByText("Quota Records")).toBeInTheDocument()
    expect(screen.getByText("Total Used (MB)")).toBeInTheDocument()
    // 500 used of 2000 total -> 25.0% (antd splits digits across spans, so
    // assert on the statistic container's text)
    const utilizationStat = screen.getByText("Utilization").closest(".ant-statistic")
    expect(utilizationStat?.textContent).toContain("25.0")
  })

  it("flags truncated storage summaries so paginated servers aren't understated silently", () => {
    const truncated = aggregateStorageSummary({
      total_quotas: 200,
      items: [{ quota_mb: 100, used_mb: 50 }],
      pagination: { has_more: true }
    })
    expect(truncated.hasMore).toBe(true)
    expect(truncated.utilizationPct).toBe(50)

    const complete = aggregateStorageSummary({ total_quotas: 1, items: [], has_more: false })
    expect(complete.hasMore).toBe(false)
    expect(complete.utilizationPct).toBe(0)
  })

  it("renders forbidden guard feedback through the design-system Alert primitive", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {
          "/api/v1/admin/billing/overview": {}
        }
      })
    })
    mocks.getBillingOverview.mockRejectedValueOnce({ status: 403 })
    mocks.getStorageQuotaSummary.mockResolvedValueOnce({})

    render(<BillingDashboardPage />)

    const alert = await expectDesignSystemAlertForTitle("Access Denied")
    expect(alert).toHaveTextContent(
      "You do not have permission to view the billing dashboard."
    )
  })

  describe("connection lifecycle", () => {
    const selectServer = (server: string, { apiKey = "test-key", authorityLoading = false } = {}) => {
      mocks.useCanonicalConnectionConfig.mockReturnValue({
        config: { serverUrl: `https://${server}.example.test`, authMode: "single-user", apiKey },
        loading: authorityLoading,
        authorityLoading
      })
    }
    const spec = (supported: boolean) => ({
      ok: true,
      json: async () => ({ paths: supported ? { "/api/v1/admin/billing/overview": {} } : {} })
    })
    const plan = (name: string) => ({ plan_distribution: { [name]: 1 } })

    beforeEach(() => {
      selectServer("a")
      fetchMock.mockReset().mockResolvedValue(spec(true))
      mocks.getBillingOverview.mockReset().mockResolvedValue(plan("Current plan"))
      mocks.getStorageQuotaSummary.mockReset().mockResolvedValue({})
    })

    it.each([
      ["supported", "Current plan", 3],
      ["absent", "Not available on this server", 3],
      ["forbidden", "Access Denied", 0]
    ] as const)("settles %s billing after StrictMode replays the pending probe", async (outcome, title, tabs) => {
      let finish!: (result: ReturnType<typeof spec>) => void
      fetchMock.mockReturnValue(new Promise(resolve => { finish = resolve }))
      if (outcome === "forbidden") mocks.getBillingOverview.mockRejectedValue({ status: 403 })
      render(<React.StrictMode><BillingDashboardPage /></React.StrictMode>)
      await act(async () => finish(spec(outcome !== "absent")))

      expect(await screen.findByText(title)).toBeVisible()
      expect(screen.queryAllByRole("tab")).toHaveLength(tabs)
      expect(fetchMock).toHaveBeenCalledTimes(1)
    })

    it.each(["supported", "unknown"])("shows the next overview during discovery and after the probe reports %s", async (outcome) => {
      let finish!: (value: { ok: boolean }) => void
      fetchMock.mockResolvedValueOnce(spec(false)).mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
      const view = render(<BillingDashboardPage />)
      expect(await screen.findByText("Not available on this server")).toBeVisible()

      selectServer("b")
      mocks.getBillingOverview.mockResolvedValue(plan("B plan"))
      view.rerender(<BillingDashboardPage />)
      expect(screen.queryByText("Not available on this server")).not.toBeInTheDocument()
      await screen.findByText("B plan")
      await act(async () => finish(outcome === "supported" ? spec(true) : { ok: false }))
      expect(screen.getByText("B plan")).toBeVisible()
    })

    it("keeps the new server's dashboard when the previous OpenAPI probe finishes late", async () => {
      let finish!: (result: ReturnType<typeof spec>) => void
      fetchMock.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
      const view = render(<BillingDashboardPage />)
      await screen.findByText("Current plan")
      selectServer("b")
      view.rerender(<BillingDashboardPage />)
      await act(async () => finish(spec(false)))
      expect(fetchMock).toHaveBeenCalledWith("https://b.example.test/openapi.json")
      expect(screen.getByText("Current plan")).toBeVisible()
      expect(screen.queryByText("Not available on this server")).not.toBeInTheDocument()
    })

    it.each([403, 404])("ignores a late %i from an old subscription read and keeps the new server's overview", async (status) => {
      let fail!: (error: unknown) => void
      mocks.listAllSubscriptions.mockReturnValue(new Promise((_, reject) => { fail = reject }))
      const view = render(<BillingDashboardPage />)
      await userEvent.setup().click(await screen.findByRole("tab", { name: "Subscriptions" }))
      expect(mocks.listAllSubscriptions).toHaveBeenCalledOnce()

      selectServer("b")
      mocks.getBillingOverview.mockResolvedValue(plan("B plan"))
      view.rerender(<BillingDashboardPage />)
      await screen.findByText("B plan")
      await act(async () => fail({ status }))
      expect(screen.queryByRole("alert")).not.toBeInTheDocument()
      expect(screen.getByText("B plan")).toBeVisible()
    })

    it.each([
      ["server", "b", "test-key"],
      ["API key on the same server", "a", "second-test-key"]
    ])("clears a settled denial when switching to a new %s", async (_change, server, apiKey) => {
      mocks.getBillingOverview.mockRejectedValueOnce({ status: 403 })
      const view = render(<BillingDashboardPage />)
      await screen.findByText("Access Denied")
      selectServer(server, { apiKey })
      view.rerender(<BillingDashboardPage />)
      expect(await screen.findByText("Current plan")).toBeVisible()
    })

    it("retires a pending overview across A to B to A, including B's own denial", async () => {
      let finish!: (value: ReturnType<typeof plan>) => void
      mocks.getBillingOverview.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
        .mockRejectedValueOnce({ status: 403 }).mockResolvedValueOnce(plan("New A plan"))
      const view = render(<BillingDashboardPage />)
      selectServer("b")
      view.rerender(<BillingDashboardPage />)
      await screen.findByText("Access Denied")
      selectServer("a")
      view.rerender(<BillingDashboardPage />)
      await screen.findByText("New A plan")
      await act(async () => finish(plan("Retired A plan")))
      expect(screen.queryByText("Retired A plan")).not.toBeInTheDocument()
      expect(screen.getByText("New A plan")).toBeVisible()
    })

    it("clears the old dashboard while the replacement connection is being resolved", async () => {
      const view = render(<BillingDashboardPage />)
      await screen.findByText("Current plan")
      selectServer("a", { authorityLoading: true })
      view.rerender(<BillingDashboardPage />)
      expect(screen.queryByText("Current plan")).not.toBeInTheDocument()
      expect(screen.getByRole("status")).toHaveTextContent("Resolving admin connection")
      expect(mocks.getBillingOverview).toHaveBeenCalledOnce()
    })
  })
})
