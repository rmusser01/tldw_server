// @vitest-environment jsdom
import React from "react"
import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import OrgsTeamsPage from "../OrgsTeamsPage"

const api = vi.hoisted(() => ({
  listOrgs: vi.fn(), listTeams: vi.fn(), listOrgMembers: vi.fn(), listTeamMembers: vi.fn(),
  addOrgMember: vi.fn(), addTeamMember: vi.fn(), updateOrgMemberRole: vi.fn(), updateTeamMemberRole: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({ config: { serverUrl: "https://roster.example.test", authMode: "single-user" }, authorityLoading: false })
}))

const directory = { items: [{ id: 10, name: "Research org" }], total: 1 }
const oldRow = { user_id: 55, role: "member" }
const newRow = { user_id: 97, role: "lead" }
const panels = [
  { name: "Organization Members", api: api.listOrgMembers, add: api.addOrgMember, update: api.updateOrgMemberRole, id: 10 },
  { name: "Team Members", api: api.listTeamMembers, add: api.addTeamMember, update: api.updateTeamMemberRole, id: 20 }
] as const

type Panel = (typeof panels)[number]

async function openPanel(panel: Panel) {
  render(
    <ConfigProvider virtual={false} theme={{ zeroRuntime: true, token: { motion: false } }}>
      <OrgsTeamsPage />
    </ConfigProvider>
  )
  const org = (await screen.findByText("Research org", { exact: true })).closest("tr")!
  fireEvent.click(within(org).getByLabelText("Expand row"))
  if (panel.id === 20) {
    const team = (await screen.findByText("Library team", { exact: true })).closest("tr")!
    fireEvent.click(within(team).getByLabelText("Expand row"))
  }
  return within((await screen.findByText(panel.name)).parentElement!.parentElement!)
}

beforeEach(() => {
  vi.resetAllMocks()
  api.listOrgs.mockResolvedValue(directory)
  api.listTeams.mockResolvedValue([{ id: 20, name: "Library team", org_id: 10 }])
  api.listOrgMembers.mockResolvedValue([oldRow])
  api.listTeamMembers.mockResolvedValue([oldRow])
})

describe.each(panels)("$name", { timeout: 20_000 }, (panel) => {
  it.each(["success", "denial"])("retires a closed read's %s and reopens the selected roster page", async outcome => {
    const user = userEvent.setup()
    const secondPage = { user_id: 76, role: "owner" }
    let finishClosed!: (rows: unknown) => void
    let denyClosed!: (error: unknown) => void
    let finishReopened!: (rows: unknown) => void
    panel.api.mockResolvedValueOnce({ items: [oldRow], total: 40 })
      .mockResolvedValueOnce({ items: [secondPage], total: 40 })
      .mockImplementationOnce(() => new Promise((resolve, reject) => { finishClosed = resolve; denyClosed = reject }))
      .mockImplementationOnce(() => new Promise(resolve => { finishReopened = resolve }))
    const section = await openPanel(panel)
    await section.findByText("55", { selector: "td" })
    fireEvent.click(section.getByRole("button", { name: "Page 2" }))
    await section.findByText("76", { selector: "td" })
    section.getByRole("button", { name: /Refresh$/ }).focus()
    await user.keyboard("{Enter}")
    const host = screen.getByText(panel.id === 10 ? "Research org" : "Library team").closest("tr")!
    within(host).getByLabelText("Collapse row").focus()
    await user.keyboard("{Enter}")
    const expand = within(host).getByLabelText("Expand row")
    expect(expand).toHaveFocus()
    await user.keyboard("{Enter}")
    const reopened = within((await screen.findByText(panel.name)).parentElement!.parentElement!)
    expect(reopened.queryByText("76", { selector: "td" })).toBeNull()
    expect(reopened.getByRole("button", { name: /Add Member$/ })).toBeDisabled()
    await act(async () => {
      if (outcome === "denial") denyClosed({ status: 403 })
      else finishClosed([oldRow])
    })
    expect(api.listOrgs).toHaveBeenCalledTimes(1)
    expect(reopened.queryByRole("alert")).toBeNull()
    expect(reopened.queryByText("55", { selector: "td" })).toBeNull()
    expect(reopened.getByRole("button", { name: /Add Member$/ })).toBeDisabled()
    await act(async () => finishReopened({ items: [newRow], total: 40 }))
    expect(await reopened.findByText("97", { selector: "td" })).toBeVisible()
    expect(reopened.getByText("Lead")).toBeVisible()
    expect(expand).toHaveFocus()
    expect(panel.api.mock.calls.map(([id, params]) => [id, params.limit, params.offset])).toEqual(
      [0, 20, 20, 20].map(offset => [panel.id, 20, offset])
    )
  })

  it("distinguishes an initial denied read from an authorized empty roster", async () => {
    panel.api.mockRejectedValueOnce({ status: 403 }).mockResolvedValue([])
    const section = await openPanel(panel)
    const retry = await section.findByRole("button", { name: "Retry" })
    const add = section.getByRole("button", { name: /Add Member$/ })
    expect(add).toBeDisabled()
    expect(section.queryByRole("combobox")).toBeNull()
    fireEvent.click(retry)
    await waitFor(() => expect(add).toBeEnabled())
    expect(section.queryByRole("alert")).toBeNull()
    expect(panel.api).toHaveBeenCalledTimes(2)
  })

  it.each([401, 403])("clears denied members and recovers keyboard focus when the directory is accessible (HTTP %i)", async (status) => {
    const user = userEvent.setup()
    panel.api.mockResolvedValueOnce([oldRow]).mockRejectedValueOnce({ status }).mockResolvedValue([newRow])
    const section = await openPanel(panel)
    await section.findByText("55", { selector: "td" })
    const refresh = section.getByRole("button", { name: /Refresh$/ })
    refresh.focus()
    await user.keyboard("{Enter}")
    const retry = await section.findByRole("button", { name: "Retry" })
    expect(section.queryByText("55", { selector: "td" })).toBeNull()
    await user.tab()
    expect(retry).toHaveFocus()
    await user.keyboard("{Enter}")
    await section.findByText("97", { selector: "td" })
    expect(refresh).toHaveFocus()
    expect(panel.api.mock.calls.map(([id, page]) => [id, page])).toEqual(
      Array(3).fill([panel.id, { limit: 20, offset: 0 }])
    )
  })

  it("rechecks a denied directory and returns to the authorized roster without a page reload", async () => {
    const user = userEvent.setup()
    api.listOrgs.mockResolvedValueOnce(directory).mockRejectedValueOnce({ status: 403 }).mockRejectedValueOnce({ status: 403 }).mockResolvedValue(directory)
    panel.api.mockResolvedValueOnce([oldRow]).mockRejectedValueOnce({ status: 403 }).mockResolvedValue([newRow])
    const section = await openPanel(panel)
    await section.findByText("55", { selector: "td" })
    section.getByRole("button", { name: /Refresh$/ }).focus()
    await user.keyboard("{Enter}")
    await screen.findByText("Access Denied")
    const retry = screen.getByRole("button", { name: "Retry" })
    expect(retry).toHaveFocus()
    expect(screen.queryByText("Research org")).toBeNull()
    await user.keyboard("{Enter}")
    await waitFor(() => expect(api.listOrgs).toHaveBeenCalledTimes(3))
    expect(screen.queryByText("Research org")).toBeNull()
    expect(retry).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(await screen.findByText("97", { selector: "td" })).toBeVisible()
    expect(panel.api).toHaveBeenCalledTimes(3)
    expect(document.activeElement).toHaveAccessibleName(/Refresh$/)
  })

  it("uses the four API roles in the inline editor and Add Member form", async () => {
    const user = userEvent.setup()
    panel.api.mockResolvedValueOnce([oldRow]).mockResolvedValue([{ ...oldRow, role: "lead" }])
    const section = await openPanel(panel)
    await section.findByText("55", { selector: "td" })
    const expected = ["Admin", "Lead", "Member", "Owner"]
    const selectRole = async (combo: HTMLElement, name: string) => {
      await user.click(combo)
      const listbox = document.getElementById(combo.getAttribute("aria-controls")!)
      expect(listbox).toHaveAttribute("role", "listbox")
      const options = within(listbox!).getAllByRole("option")
      expect(options.map(option => option.textContent).sort()).toEqual(expected)
      await user.click(within(listbox!).getByRole("option", { name }))
    }
    await selectRole(section.getByRole("combobox"), "Lead")
    expect(panel.update).toHaveBeenCalledWith(panel.id, oldRow.user_id, { role: "lead" }, expect.anything())
    await waitFor(() => expect(panel.api).toHaveBeenCalledTimes(2))
    fireEvent.click(section.getByRole("button", { name: /Add Member$/ }))
    const form = within(await screen.findByRole("dialog"))
    await user.type(form.getByRole("spinbutton"), "77")
    await selectRole(form.getByRole("combobox"), "Admin")
    await user.click(form.getByRole("button", { name: "OK" }))
    await waitFor(() => expect(panel.add).toHaveBeenCalledWith(panel.id, { user_id: 77, role: "admin" }, expect.anything()))
    await waitFor(() => expect(panel.api).toHaveBeenCalledTimes(3))
  })

  it("reads the canonical member ID without an unpopulated username column", async () => {
    panel.api.mockResolvedValue([{ ...oldRow, status: "active", added_at: "2025-03-12T12:00:00Z" }, { ...newRow, added_at: null }])
    const section = await openPanel(panel)
    const row = (await section.findByText("55", { selector: "td" })).closest("tr")!
    expect(section.queryByRole("columnheader", { name: "Username" })).toBeNull()
    if (panel.id === 10) {
      expect(within(row).getByText(new Date("2025-03-12T12:00:00Z").toLocaleDateString())).toBeVisible()
      expect(within(section.getByText("97", { selector: "td" }).closest("tr")!).getByText("—")).toBeVisible()
    }
    expect(panel.api).toHaveBeenCalledTimes(1)
  })
})

it("rechecks the selected team member page when its organization reopens", async () => {
  api.listTeamMembers.mockResolvedValueOnce({ items: [oldRow], total: 40 })
    .mockResolvedValueOnce({ items: [newRow], total: 40 })
    .mockRejectedValueOnce({ status: 403 })
    .mockResolvedValueOnce({ items: [{ user_id: 101, role: "owner" }], total: 40 })
  const section = await openPanel(panels[1])
  await section.findByText("55", { selector: "td" })
  fireEvent.click(section.getByRole("button", { name: "Page 2" }))
  await section.findByText("97", { selector: "td" })
  const org = screen.getByText("Research org").closest("tr")!
  fireEvent.click(within(org).getByLabelText("Collapse row"))
  fireEvent.click(within(org).getByLabelText("Expand row"))
  const reopened = within((await screen.findByText("Team Members")).parentElement!.parentElement!)
  const retry = await reopened.findByRole("button", { name: "Retry" })
  expect(reopened.queryByText("97", { selector: "td" })).toBeNull()
  expect(reopened.getByRole("button", { name: /Add Member$/ })).toBeDisabled()
  fireEvent.click(retry)
  expect(await reopened.findByText("101", { selector: "td" })).toBeVisible()
  expect(reopened.getByText("Owner")).toBeVisible()
  expect(api.listTeamMembers.mock.calls.map(([id, page]) => [id, page.offset])).toEqual(
    [0, 20, 20, 20].map(offset => [20, offset])
  )
})

it("shows legacy usernames and join dates while preferring a canonical timestamp", async () => {
  const canonical = "2025-09-08T12:00:00Z"
  const legacy = "2024-04-02T12:00:00Z"
  api.listOrgMembers.mockResolvedValue([
    { ...oldRow, username: "Ada", added_at: canonical, joined_at: legacy },
    { ...newRow, username: "Mina", joined_at: legacy }
  ])
  const section = await openPanel(panels[0])
  const ada = (await section.findByText("Ada")).closest("tr")!
  const mina = section.getByText("Mina").closest("tr")!
  expect(section.getByText("Username", { selector: "th" })).toBeVisible()
  expect(within(ada).getByText(new Date(canonical).toLocaleDateString())).toBeVisible()
  expect(within(mina).getByText(new Date(legacy).toLocaleDateString())).toBeVisible()
})
