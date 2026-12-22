// @vitest-environment jsdom
//
// Stage B-S3: the org members/teams sub-tables must page on the server
// (limit/offset) instead of assuming the full list arrives in one response.

import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import OrgsTeamsPage from "../OrgsTeamsPage"
import { adminMethods } from "@/services/tldw/domains/admin"

const apiMock = vi.hoisted(() => ({
  listOrgs: vi.fn(),
  listOrgMembers: vi.fn(),
  listTeams: vi.fn(),
  listTeamMembers: vi.fn(),
  request: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({ bgRequest: apiMock.request }))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: apiMock
}))

// No i18n instance exists in tests; hand back a STABLE t that honors default
// values and interpolates {{vars}} (the oversight-page test does the same).
const stableT = vi.hoisted(
  () =>
    (
      key: string,
      fallbackOrOptions?: string | Record<string, unknown>,
      maybeOptions?: Record<string, unknown>
    ) => {
      let text =
        typeof fallbackOrOptions === "string" ? fallbackOrOptions : key
      const options =
        typeof fallbackOrOptions === "string" ? maybeOptions : fallbackOrOptions
      if (options && typeof options === "object") {
        for (const [name, value] of Object.entries(options)) {
          text = text.replace(new RegExp(`{{\\s*${name}\\s*}}`, "g"), String(value))
        }
      }
      return text
    }
)

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: stableT })
}))

const TOTAL_MEMBERS = 250

describe("OrgsTeamsPage server-side pagination (admin perf B-S3)", () => {
  beforeEach(() => {
    for (const method of Object.values(apiMock)) method.mockReset()

    if (!window.matchMedia) {
      Object.defineProperty(window, "matchMedia", {
        writable: true,
        value: vi.fn().mockImplementation((query: string) => ({
          matches: false,
          media: query,
          onchange: null,
          addListener: vi.fn(),
          removeListener: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          dispatchEvent: vi.fn()
        }))
      })
    }

    if (!(window as any).ResizeObserver) {
      ;(window as any).ResizeObserver = class {
        observe() {}
        unobserve() {}
        disconnect() {}
      }
    }

    apiMock.listOrgs.mockResolvedValue({
      items: [{ id: 1, name: "Alpha Org", slug: "alpha", member_count: TOTAL_MEMBERS, created_at: "2026-01-01T00:00:00Z" }],
      total: 1,
      limit: 100,
      offset: 0
    })

    // Server-side slice of a 250-member roster; mirrors the {items, total}
    // envelope the backend repo layer produces.
    apiMock.listOrgMembers.mockImplementation(
      async (_orgId: number, params?: { limit?: number; offset?: number }) => {
        const limit = params?.limit ?? 100
        const offset = params?.offset ?? 0
        const all = Array.from({ length: TOTAL_MEMBERS }, (_, i) => ({
          user_id: i + 1,
          username: `user_${i + 1}`,
          role: "member",
          joined_at: "2026-01-01T00:00:00Z"
        }))
        return { items: all.slice(offset, offset + limit), total: TOTAL_MEMBERS }
      }
    )

    apiMock.listTeams.mockResolvedValue({ items: [], total: 0 })
    apiMock.listTeamMembers.mockResolvedValue([])
  })

  const expandFirstOrg = async (container: HTMLElement) => {
    const expandButton = await waitFor(() => {
      const button = container.querySelector(
        "button.ant-table-row-expand-icon"
      ) as HTMLElement | null
      expect(button).not.toBeNull()
      return button as HTMLElement
    })
    fireEvent.click(expandButton)
    await screen.findByText("Organization Members")
  }

  it("requests only the selected organization page and resets to the first page for a search", async () => {
    const user = userEvent.setup()
    const records = Array.from({ length: 101 }, (_, i) => ({ id: i + 1, name: `Directory org ${i + 1}` }))
    const requests: URLSearchParams[] = []
    apiMock.listOrgs.mockImplementation(adminMethods.listOrgs)
    apiMock.request.mockImplementation(async ({ path }: { path: string }) => {
      const params = new URL(path, "https://admin-fixture.example.test").searchParams
      requests.push(params)
      const matches = records.filter(record => record.name.includes(params.get("q") ?? ""))
      const offset = Number(params.get("offset"))
      const limit = Number(params.get("limit"))
      return { items: matches.slice(offset, offset + limit), total: matches.length, offset, limit }
    })

    render(<OrgsTeamsPage />)
    await screen.findByText("Directory org 1", { exact: true })
    expect(requests.map(params => [params.get("limit"), params.get("offset")])).toEqual([["20", "0"]])
    await user.click(screen.getByRole("button", { name: "Page 6" }))
    expect(await screen.findByText("Directory org 101")).toBeVisible()
    expect(requests.map(params => params.get("offset"))).toEqual(["0", "100"])

    const search = screen.getByPlaceholderText("Search orgs...")
    await user.type(search, "org 37{Enter}")
    expect(await screen.findByText("Directory org 37")).toBeVisible()
    expect(Object.fromEntries(requests.at(-1)!)).toEqual({ q: "org 37", limit: "20", offset: "0" })
    expect(screen.queryByText("Directory org 101")).toBeNull()
    expect(screen.queryByTitle("6")).toBeNull()
  })

  it("keeps the latest submitted search when an older result finishes and when Refresh is used", async () => {
    const user = userEvent.setup()
    let finishOld!: (result: unknown) => void
    apiMock.listOrgs.mockResolvedValueOnce({ items: [{ id: 1, name: "Starting row" }], total: 1 })
      .mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve }))
      .mockResolvedValue({ items: [{ id: 3, name: "New result" }], total: 1 })
    render(<OrgsTeamsPage />)
    await screen.findByText("Starting row")
    const input = screen.getByPlaceholderText("Search orgs...")
    await user.type(input, "old{Enter}")
    await user.clear(input)
    await user.type(input, "new{Enter}")
    await screen.findByText("New result")
    await act(async () => finishOld({ items: [{ id: 2, name: "Obsolete result" }], total: 1 }))
    expect(screen.queryByText("Obsolete result")).toBeNull()
    await user.type(input, " unsent")
    await user.click(screen.getByRole("button", { name: /Refresh$/ }))
    expect(apiMock.listOrgs).toHaveBeenLastCalledWith({ q: "new", limit: 20, offset: 0 }, capturedAdminScope)
  })

  it("retries a failed directory page even with an unsubmitted search draft", async () => {
    const user = userEvent.setup()
    apiMock.listOrgs.mockResolvedValueOnce({ items: [{ id: 1, name: "Starting row" }], total: 101 })
      .mockRejectedValueOnce(new Error("directory temporarily unavailable"))
      .mockResolvedValue({ items: [{ id: 101, name: "Last org" }], total: 101 })
    render(<OrgsTeamsPage />)
    await screen.findByText("Starting row")
    await user.click(screen.getByRole("button", { name: "Page 6" }))
    await screen.findByText("Organizations unavailable")
    await user.type(screen.getByPlaceholderText("Search orgs..."), "unsubmitted")
    await user.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByText("Last org")).toBeVisible()
    expect(apiMock.listOrgs).toHaveBeenLastCalledWith(expect.objectContaining({ limit: 20, offset: 100 }), capturedAdminScope)
    expect(apiMock.listOrgs.mock.lastCall?.[0].q).toBeUndefined()
  })

  it("returns to the surviving page when the server reports a smaller total", async () => {
    apiMock.listOrgs.mockResolvedValueOnce({ items: [{ id: 1, name: "Starting row" }], total: 101 })
      .mockResolvedValueOnce({ items: [], total: 2 })
      .mockResolvedValue({ items: [{ id: 1, name: "Remaining org" }], total: 2 })
    render(<OrgsTeamsPage />)
    await screen.findByText("Starting row")
    fireEvent.click(screen.getByRole("button", { name: "Page 6" }))
    expect(await screen.findByText("Remaining org")).toBeVisible()
    expect(apiMock.listOrgs.mock.calls.map(([params]) => params.offset)).toEqual([0, 100, 0])
  })

  it("recovers from the end of a full legacy page without offering the same empty page again", async () => {
    const rows = Array.from({ length: 20 }, (_, i) => ({ id: i + 1, name: `Legacy org ${i + 1}` }))
    apiMock.listOrgs.mockResolvedValueOnce(rows).mockResolvedValueOnce([]).mockResolvedValue(rows)
    render(<OrgsTeamsPage />)
    await screen.findByText("Legacy org 1", { exact: true })
    fireEvent.click(screen.getByRole("button", { name: "Page 2" }))
    await waitFor(() => expect(apiMock.listOrgs).toHaveBeenCalledTimes(3))
    expect(await screen.findByText("Legacy org 20")).toBeVisible()
    expect(screen.queryByTitle("2")).toBeNull()
  })

  it("keeps an unpaged legacy array browsable", async () => {
    const rows = Array.from({ length: 53 }, (_, i) => ({ id: i + 1, name: `Legacy org ${i + 1}` }))
    apiMock.listOrgs.mockResolvedValue(rows)
    render(<OrgsTeamsPage />)
    await screen.findByText("Legacy org 1", { exact: true })
    fireEvent.click(screen.getByRole("button", { name: "Page 3" }))
    expect(await screen.findByText("Legacy org 53")).toBeVisible()
    expect(screen.queryByText("Legacy org 1", { exact: true })).toBeNull()
  })

  it("sends the existing client search option as a single encoded q parameter", async () => {
    await adminMethods.listOrgs({ search: "R&D + Design", offset: 20, limit: 20 })
    const params = new URL(apiMock.request.mock.lastCall?.[0].path, "https://admin-fixture.example.test").searchParams
    expect(params.getAll("q")).toEqual(["R&D + Design"])
    expect(params.has("search")).toBe(false)
  })

  it("restores the expanded organization on the same search and page after directory access returns", async () => {
    const user = userEvent.setup()
    const first = { items: [{ id: 1, name: "Starting org" }], total: 101 }
    const last = { items: [{ id: 101, name: "Last org" }], total: 101 }
    apiMock.listOrgs.mockResolvedValueOnce(first).mockResolvedValueOnce(first).mockResolvedValueOnce(last)
      .mockRejectedValueOnce({ status: 403 }).mockResolvedValue(last)
    apiMock.listOrgMembers.mockRejectedValueOnce({ status: 403 })
      .mockResolvedValue([{ user_id: 117, username: "Fresh member", role: "member" }])
    render(<OrgsTeamsPage />)
    await screen.findByText("Starting org")
    const input = screen.getByPlaceholderText("Search orgs...")
    await user.type(input, "current{Enter}")
    await waitFor(() => expect(apiMock.listOrgs).toHaveBeenCalledTimes(2))
    await user.click(screen.getByRole("button", { name: "Page 6" }))
    await screen.findByText("Last org")
    await user.click(screen.getByRole("button", { name: "Expand row" }))
    await screen.findByText("Access Denied")
    const retry = screen.getByRole("button", { name: "Retry" })
    expect(retry).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(await screen.findByText("Fresh member")).toBeVisible()
    expect(apiMock.listOrgs.mock.calls.slice(2).map(([params]) => [params.q, params.offset])).toEqual(
      Array(3).fill(["current", 100])
    )
    expect(apiMock.listOrgMembers.mock.calls.map(([id]) => id)).toEqual([101, 101])
  })

  it.each([
    { title: "Organization Members", method: "listOrgMembers", path: "members", count: 20 },
    { title: "Organization Members", method: "listOrgMembers", path: "members", count: 40 },
    { title: "Teams", method: "listTeams", path: "teams", count: 20 },
    { title: "Teams", method: "listTeams", path: "teams", count: 40 },
  ] as const)("restores a complete final legacy page of $title after an empty lookahead at $count", async ({ title, method, path, count }) => {
    const fixture = Array.from({ length: count }, (_, n) => ({
      id: n + 1, user_id: n + 1, name: `Roster item ${n + 1}`, username: `Roster item ${n + 1}`, role: "member"
    }))
    const requests: number[] = []
    apiMock[method].mockImplementation(adminMethods[method])
    apiMock.request.mockImplementation(async ({ path: request }: { path: string }) => {
      const url = new URL(request, "https://admin-fixture.example.test")
      expect(url.pathname).toBe(`/api/v1/admin/orgs/1/${path}`)
      expect(url.searchParams.get("limit")).toBe("20")
      const offset = Number(url.searchParams.get("offset"))
      requests.push(offset)
      return fixture.slice(offset, offset + 20)
    })
    const { container } = render(<OrgsTeamsPage />)
    await screen.findByText("Alpha Org")
    expect(requests).toEqual([])
    await expandFirstOrg(container)
    const section = within(screen.getByText(title).parentElement!.parentElement!)
    await section.findByText("Roster item 1")
    expect(requests).toEqual([0])
    if (count === 40) fireEvent.click(section.getByRole("button", { name: "Next Page" }))
    await section.findByText(`Roster item ${count}`)
    section.getByRole("button", { name: "Next Page" }).focus()
    await userEvent.setup().keyboard("{Enter}")
    const expected = count === 40 ? [0, 20, 40, 20] : [0, 20, 0]
    await waitFor(() => expect(requests).toEqual(expected))
    expect(await section.findByText(`Roster item ${count}`)).toBeVisible()
    expect(section.queryByTitle(String(count / 20 + 1))).toBeNull()
    if (count === 20) expect(section.getByRole("button", { name: /Refresh$/ })).toHaveFocus()
    if (count === 40) fireEvent.click(section.getByRole("button", { name: "Page 1" }))
    expect(await section.findByText("Roster item 1")).toBeVisible()
    expect(requests).toEqual(count === 40 ? [...expected, 0] : expected)
  })

  it("test_org_members_server_pagination: page 2 fetches offset=20 and the footer reports the server total", async () => {
    const { container } = render(<OrgsTeamsPage />)

    await screen.findByText("Alpha Org")
    await expandFirstOrg(container)

    // Initial page: first 20 rows, offset 0.
    await waitFor(() => {
      expect(apiMock.listOrgMembers).toHaveBeenCalledWith(1, {
        limit: 20,
        offset: 0
      }, capturedAdminScope)
    })

    // The table footer surfaces the server-reported total (250 members).
    expect(await screen.findByText("Total 250 items")).toBeInTheDocument()

    // Jump to page 2: the next fetch must carry offset=20, not refetch page 1.
    fireEvent.click(screen.getByRole("button", { name: "Page 2" }))

    await waitFor(() => {
      expect(apiMock.listOrgMembers).toHaveBeenLastCalledWith(1, {
        limit: 20,
        offset: 20
      }, capturedAdminScope)
    })
    // Page 2 rows render (users 21..40), not a re-slice of page 1.
    expect(await screen.findByText("user_21")).toBeInTheDocument()
    expect(screen.queryByText("user_1")).not.toBeInTheDocument()
  })
})

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({ config: { serverUrl: "https://admin-fixture.example.test", authMode: "single-user", apiKey: "fixture-only" }, authorityLoading: false, loading: false })
}))

const capturedAdminScope = expect.objectContaining({ configSnapshot: expect.objectContaining({ serverUrl: "https://admin-fixture.example.test", authMode: "single-user" }), abortSignal: expect.any(AbortSignal) })
