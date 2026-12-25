// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"

const mocks = vi.hoisted(() => ({
  listWorkspaceSetObjects: vi.fn(),
  createWorkspaceSetObject: vi.fn(),
  updateWorkspaceSetObject: vi.fn(),
  deleteWorkspaceSetObject: vi.fn(),
  listSharedWorkspaces: vi.fn(),
  listWorkspaceSetMembers: vi.fn(),
  addWorkspaceSetMember: vi.fn(),
  deleteWorkspaceSetMember: vi.fn()
}))

vi.mock("@/services/tldw/mcp-hub", () => ({
  listWorkspaceSetObjects: (...args: unknown[]) => mocks.listWorkspaceSetObjects(...args),
  createWorkspaceSetObject: (...args: unknown[]) => mocks.createWorkspaceSetObject(...args),
  updateWorkspaceSetObject: (...args: unknown[]) => mocks.updateWorkspaceSetObject(...args),
  deleteWorkspaceSetObject: (...args: unknown[]) => mocks.deleteWorkspaceSetObject(...args),
  listSharedWorkspaces: (...args: unknown[]) => mocks.listSharedWorkspaces(...args),
  listWorkspaceSetMembers: (...args: unknown[]) => mocks.listWorkspaceSetMembers(...args),
  addWorkspaceSetMember: (...args: unknown[]) => mocks.addWorkspaceSetMember(...args),
  deleteWorkspaceSetMember: (...args: unknown[]) => mocks.deleteWorkspaceSetMember(...args)
}))

import { WorkspaceSetsTab } from "../WorkspaceSetsTab"

describe("WorkspaceSetsTab", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    mocks.listWorkspaceSetObjects.mockResolvedValue([
      {
        id: 51,
        name: "Primary Workspace Set",
        member_workspace_ids: ["workspace-alpha"],
        description: "User-scoped reusable workspaces",
        owner_scope_type: "user",
        owner_scope_id: 7,
        is_active: true,
        readiness_summary: {
          is_multi_root_ready: false,
          warning_codes: ["multi_root_overlap_warning"],
          warning_message: "May overlap with another trusted root in multi-root assignments.",
          conflicting_workspace_ids: ["workspace-alpha", "workspace-beta"],
          conflicting_workspace_roots: ["/repo", "/repo/docs"],
          unresolved_workspace_ids: []
        }
      }
    ])
    mocks.listSharedWorkspaces.mockResolvedValue([])
    mocks.listWorkspaceSetMembers.mockResolvedValue([
      {
        workspace_set_object_id: 51,
        workspace_id: "workspace-alpha"
      }
    ])
    mocks.createWorkspaceSetObject.mockResolvedValue({
      id: 52,
      name: "Docs Workspaces",
      owner_scope_type: "user",
      owner_scope_id: 7,
      is_active: true
    })
    mocks.addWorkspaceSetMember.mockResolvedValue({
      workspace_set_object_id: 52,
      workspace_id: "workspace-docs"
    })
    vi.stubGlobal("confirm", vi.fn(() => true))
  })

  it("renders existing workspace sets and creates a new one with members", async () => {
    const user = userEvent.setup()
    render(<WorkspaceSetsTab />)

    expect(await screen.findByText("Primary Workspace Set")).toBeTruthy()
    expect(screen.getAllByText(/workspace-alpha/i).length).toBeGreaterThan(0)
    expect(await screen.findByText(/may overlap with another trusted root/i)).toBeTruthy()

    await user.click(screen.getByRole("button", { name: /new workspace set/i }))
    await user.type(screen.getByLabelText(/workspace set name/i), "Docs Workspaces")
    await user.type(screen.getByLabelText(/workspace ids/i), "workspace-docs")
    await user.click(screen.getByRole("button", { name: /save workspace set/i }))

    expect(mocks.createWorkspaceSetObject).toHaveBeenCalledWith({
      name: "Docs Workspaces",
      description: null,
      owner_scope_type: "user",
      owner_scope_id: null,
      is_active: true
    })
    expect(mocks.addWorkspaceSetMember).toHaveBeenCalledWith(52, "workspace-docs")
  })

  it("opens the existing workspace-set editor from a drill target", async () => {
    const onDrillHandled = vi.fn()
    render(
      <WorkspaceSetsTab
        drillTarget={{
          tab: "workspace-sets",
          object_kind: "workspace_set_object",
          object_id: "51",
          action: "edit",
          request_id: 7
        }}
        onDrillHandled={onDrillHandled}
      />
    )

    expect(await screen.findByDisplayValue("Primary Workspace Set")).toBeTruthy()
    expect(screen.getByDisplayValue("User-scoped reusable workspaces")).toBeTruthy()
    expect(onDrillHandled).toHaveBeenCalledWith(7)
  })

  it("shows when the focused research workspace is already in a workspace set", async () => {
    render(<WorkspaceSetsTab focusWorkspaceId="workspace-alpha" />)

    expect(await screen.findByText("Primary Workspace Set")).toBeTruthy()
    expect(
      await screen.findByText(
        /workspace-alpha is included in 1 MCP workspace set/i
      )
    ).toBeTruthy()
    expect(screen.getByText(/Primary Workspace Set/)).toBeTruthy()
  })

  it("shows an MCP-owned no-binding state for the focused research workspace", async () => {
    render(<WorkspaceSetsTab focusWorkspaceId="workspace-gamma" />)

    expect(await screen.findByText("Primary Workspace Set")).toBeTruthy()
    expect(
      screen.getByText(/No MCP workspace set includes workspace-gamma yet/i)
    ).toBeTruthy()
    expect(
      screen.getByText(
        /Create or edit a workspace set here to make this workspace available to MCP policy assignments/i
      )
    ).toBeTruthy()
  })

  it.each([12, 100])("loads all %i sets and focused membership in two requests", async (size) => {
    const rows = Array.from({ length: size }, (_, i) => ({
      id: i + 1,
      name: `Set ${i + 1}`,
      owner_scope_type: "user",
      is_active: true,
      member_workspace_ids: i === size - 1 ? ["last-workspace"] : []
    }))
    mocks.listWorkspaceSetObjects.mockResolvedValue(rows)
    render(<WorkspaceSetsTab focusWorkspaceId="last-workspace" />)
    expect(await screen.findByText(`Set ${size}`)).toBeTruthy()
    await waitFor(() => expect(mocks.listWorkspaceSetMembers).toHaveBeenCalledTimes(0))
    expect(screen.getByText(/last-workspace is included in 1 MCP workspace set/i)).toBeTruthy()
    expect(mocks.listWorkspaceSetObjects.mock.calls).toEqual([[{ include_members: true }]])
    expect(mocks.listSharedWorkspaces).toHaveBeenCalledTimes(1)
  })

  it.each(["user", "team"])(
    "keeps the created %s object and retries only missing members",
    async (scope) => {
      const user = userEvent.setup()
      const saved = new Set<string>()
      let rejectSecond = true
      mocks.listWorkspaceSetObjects.mockResolvedValue([])
      mocks.listSharedWorkspaces.mockResolvedValue(
        ["first", "second"].map((id, i) => ({
          id: i + 1,
          display_name: id,
          workspace_id: id
        }))
      )
      mocks.listWorkspaceSetMembers.mockImplementation(async () =>
        Array.from(saved, (workspace_id) => ({ workspace_set_object_id: 52, workspace_id }))
      )
      mocks.addWorkspaceSetMember.mockImplementation(async (_id, member) => {
        if (member === "second" && rejectSecond) {
          rejectSecond = false
          throw new Error("unavailable")
        }
        saved.add(member)
      })
      render(<WorkspaceSetsTab />)
      await user.click(screen.getByRole("button", { name: /new workspace set/i }))
      await user.type(screen.getByLabelText("Workspace Set Name"), "Two members")
      if (scope === "team") {
        await user.selectOptions(screen.getByLabelText("Workspace Set Owner Scope"), "team")
        await user.type(screen.getByLabelText("Workspace Set Owner Scope Id"), "21")
        await user.selectOptions(screen.getByLabelText("Shared workspace ids"), ["first", "second"])
      } else {
        await user.type(screen.getByLabelText("Workspace ids"), "first\nsecond")
      }
      await user.click(screen.getByRole("button", { name: /save workspace set/i }))
      expect(await screen.findByText(/workspace set (?:was )?saved.*membership/i)).toBeTruthy()
      expect(screen.getByDisplayValue("Two members")).toBeTruthy()
      await user.click(screen.getByRole("button", { name: /retry membership/i }))
      await waitFor(() => expect(screen.queryByDisplayValue("Two members")).toBeNull())
      expect(mocks.createWorkspaceSetObject).toHaveBeenCalledTimes(1)
      expect(mocks.updateWorkspaceSetObject).not.toHaveBeenCalled()
      expect(mocks.addWorkspaceSetMember.mock.calls).toEqual([
        [52, "first"],
        [52, "second"],
        [52, "second"]
      ])
      expect(saved).toEqual(new Set(["first", "second"]))
    }
  )

  it("isolates an unavailable legacy membership, retries the row, and opens the correct editor", async () => {
    const user = userEvent.setup()
    mocks.listWorkspaceSetObjects.mockResolvedValue([
      { id: 51, name: "Unknown set", owner_scope_type: "user", is_active: true },
      {
        id: 52,
        name: "Known set",
        owner_scope_type: "user",
        is_active: true,
        member_workspace_ids: ["known"]
      }
    ])
    mocks.listWorkspaceSetMembers
      .mockRejectedValueOnce(new Error("unavailable"))
      .mockResolvedValueOnce([{ workspace_set_object_id: 51, workspace_id: "focus" }])
    render(<WorkspaceSetsTab focusWorkspaceId="focus" />)
    const row = (await screen.findByText("Unknown set")).closest("li")!
    await user.click(within(row).getByRole("button", { name: /load workspace ids/i }))
    expect(await within(row).findByText(/could not load workspace ids/i)).toBeTruthy()
    expect(screen.getByText("Known set")).toBeTruthy()
    expect(screen.queryByText(/no MCP workspace set includes focus/i)).toBeNull()
    const retry = within(row).getByRole("button", { name: /retry/i })
    retry.focus()
    await user.keyboard("{Enter}")
    expect(await screen.findByText(/focus is included in 1 MCP workspace set/i)).toBeTruthy()
    await user.click(within(row).getByRole("button", { name: "Edit" }))
    expect(screen.getByLabelText<HTMLTextAreaElement>("Workspace ids").value).toBe("focus")
    expect(mocks.listWorkspaceSetMembers.mock.calls).toEqual([[51], [51]])
  })

  it("keeps personal sets visible when the shared registry fails and retries only that registry", async () => {
    const user = userEvent.setup()
    mocks.listSharedWorkspaces.mockRejectedValueOnce(new Error("registry offline")).mockResolvedValue([])
    render(<WorkspaceSetsTab focusWorkspaceId="workspace-alpha" />)
    expect(await screen.findByText("Primary Workspace Set")).toBeTruthy()
    expect(screen.getByText(/workspace-alpha is included in 1 MCP workspace set/i)).toBeTruthy()
    const retry = await screen.findByRole("button", { name: /retry shared workspace registry/i })
    await user.click(retry)
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /retry shared workspace registry/i })).toBeNull()
    )
    expect(mocks.listWorkspaceSetObjects).toHaveBeenCalledTimes(1)
    expect(mocks.listSharedWorkspaces).toHaveBeenCalledTimes(2)
  })

  it("retries an interrupted drill-through before acknowledging the requested editor", async () => {
    const user = userEvent.setup()
    const handled = vi.fn()
    mocks.listWorkspaceSetObjects.mockResolvedValue([
      { id: 51, name: "Audited set", owner_scope_type: "user", is_active: true }
    ])
    mocks.listWorkspaceSetMembers
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce([{ workspace_set_object_id: 51, workspace_id: "restored" }])
    render(
      <WorkspaceSetsTab
        drillTarget={{
          tab: "workspace-sets",
          object_kind: "workspace_set_object",
          object_id: "51",
          action: "edit",
          request_id: 9
        }}
        onDrillHandled={handled}
      />
    )
    const retry = await screen.findByRole("button", { name: /retry workspace ids/i })
    expect(handled).not.toHaveBeenCalled()
    await user.click(retry)
    expect(await screen.findByDisplayValue("Audited set")).toBeTruthy()
    expect(screen.getByLabelText<HTMLTextAreaElement>("Workspace ids").value).toBe("restored")
    expect(handled.mock.calls).toEqual([[9]])
  })

  it("keeps a newer editor when an earlier membership read finishes last", async () => {
    const user = userEvent.setup()
    let complete!: (members: unknown[]) => void
    mocks.listWorkspaceSetObjects.mockResolvedValue([
      { id: 51, name: "Delayed set", owner_scope_type: "user", is_active: true },
      {
        id: 52,
        name: "Newer set",
        owner_scope_type: "user",
        is_active: true,
        member_workspace_ids: ["newer"]
      }
    ])
    mocks.listWorkspaceSetMembers.mockImplementation(
      () =>
        new Promise((resolve) => {
          complete = resolve
        })
    )
    render(<WorkspaceSetsTab />)
    const first = (await screen.findByText("Delayed set")).closest("li")!
    const second = screen.getByText("Newer set").closest("li")!
    await user.click(within(first).getByRole("button", { name: "Edit" }))
    await user.click(within(second).getByRole("button", { name: "Edit" }))
    await act(async () => complete([{ workspace_set_object_id: 51, workspace_id: "late" }]))
    expect(screen.getByLabelText<HTMLInputElement>("Workspace Set Name").value).toBe("Newer set")
    expect(screen.getByLabelText<HTMLTextAreaElement>("Workspace ids").value).toBe("newer")
  })

  it("rereads actual members after all outstanding writes settle and skips an acknowledged-lost removal", async () => {
    const user = userEvent.setup()
    const stored = new Set(["old", "keep"])
    mocks.listWorkspaceSetObjects.mockResolvedValue([
      {
        id: 51,
        name: "Existing",
        owner_scope_type: "user",
        owner_scope_id: 7,
        is_active: true,
        member_workspace_ids: ["old", "keep"]
      }
    ])
    mocks.listWorkspaceSetMembers.mockImplementation(async () =>
      Array.from(stored, (workspace_id) => ({ workspace_set_object_id: 51, workspace_id }))
    )
    mocks.updateWorkspaceSetObject.mockResolvedValue({ id: 51 })
    let settleAdd!: () => void
    mocks.addWorkspaceSetMember.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          settleAdd = () => {
            stored.add("new")
            resolve()
          }
        })
    )
    mocks.deleteWorkspaceSetMember.mockImplementation(async () => {
      stored.delete("old")
      throw new Error("response lost")
    })
    render(<WorkspaceSetsTab />)
    await user.click(await screen.findByRole("button", { name: "Edit" }))
    const input = screen.getByLabelText("Workspace ids")
    await user.clear(input)
    await user.type(input, "keep\nnew")
    await user.click(screen.getByRole("button", { name: /update workspace set/i }))
    await waitFor(() => expect(mocks.deleteWorkspaceSetMember).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole("button", { name: /retry membership/i })).toBeNull()
    await act(async () => settleAdd())
    const retry = await screen.findByRole("button", { name: /retry membership/i })
    mocks.listWorkspaceSetMembers.mockRejectedValueOnce(new Error("offline"))
    await user.click(retry)
    expect(screen.getByLabelText<HTMLTextAreaElement>("Workspace ids").value).toBe("keep\nnew")
    await user.click(await screen.findByRole("button", { name: /retry membership/i }))
    await waitFor(() => expect(screen.queryByDisplayValue("Existing")).toBeNull())
    expect(mocks.deleteWorkspaceSetMember.mock.calls).toEqual([[51, "old"]])
    expect(mocks.addWorkspaceSetMember.mock.calls).toEqual([[51, "new"]])
    expect(mocks.updateWorkspaceSetObject.mock.calls.length).toBeLessThanOrEqual(1)
    expect(stored).toEqual(new Set(["keep", "new"]))
  })
})
