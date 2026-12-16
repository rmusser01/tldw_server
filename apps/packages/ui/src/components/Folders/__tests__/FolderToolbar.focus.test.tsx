import React from "react"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { FolderToolbar } from "../FolderToolbar"
import { FolderPicker } from "../FolderPicker"

const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }))
const folderActions = vi.hoisted(() => ({
  setViewMode: vi.fn(),
  expandAllFolders: vi.fn(),
  collapseAllFolders: vi.fn(),
  refreshFromServer: vi.fn(),
  createFolder: vi.fn(),
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue: string }) =>
      typeof fallback === "object" ? fallback.defaultValue : fallback || key,
  }),
}))

vi.mock("antd", () => ({
  Button: ({ children, icon, className, loading: _loading, ...props }: any) => (
    <button className={className} {...props}>
      {icon}
      {children}
    </button>
  ),
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Dropdown: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Input: ({ onPressEnter: _enter, ...props }: any) => <input {...props} />,
  Empty: () => null,
  Divider: () => null,
  Modal: ({ open, children, title, footer }: any) =>
    open ? (
      <div role="dialog" aria-label={title}>
        {children}
        {footer}
      </div>
    ) : null,
}))

vi.mock("@/store/folder", () => ({
  buildFolderTree: () => [],
  useFolderStore: () => folderActions,
  useFolderActions: () => folderActions,
  useFolderViewMode: () => "folders",
  useFolderIsLoading: () => false,
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => toast,
}))

describe("FolderToolbar focus-visible contract", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("applies focus-visible classes to compact toolbar controls", () => {
    render(<FolderToolbar compact />)

    const controls = [
      screen.getByRole("button", { name: "common:dateView" }),
      screen.getByRole("button", { name: "common:newFolder" }),
      screen.getByRole("button", { name: "option:moreActions" }),
    ]

    for (const control of controls) {
      expect(control.className).toContain("focus-visible:ring-2")
      expect(control.className).toContain("focus-visible:ring-focus")
      expect(control.className).toContain("focus-visible:ring-offset-2")
      expect(control.className).toContain("focus-visible:ring-offset-bg")
    }
  })

  it("applies focus-visible classes to expanded toolbar controls", () => {
    render(<FolderToolbar />)

    const controls = [
      screen.getByRole("button", { name: "common:folders" }),
      screen.getByRole("button", { name: "common:dateView" }),
      screen.getByRole("button", { name: "common:newFolder" }),
      screen.getByRole("button", { name: "common:expandAll" }),
      screen.getByRole("button", { name: "common:collapseAll" }),
      screen.getByRole("button", { name: "common:refresh" }),
    ]

    for (const control of controls) {
      expect(control.className).toContain("focus-visible:ring-2")
      expect(control.className).toContain("focus-visible:ring-focus")
      expect(control.className).toContain("focus-visible:ring-offset-2")
      expect(control.className).toContain("focus-visible:ring-offset-bg")
    }
  })
})

describe.each(["compact", "expanded", "picker"])("Chat folder creation in the %s", (surface) => {
  it.each([
    ["null result", null, "Check the folder list before trying again."],
    ["scope change", new Error("request_config_scope_changed"), "The active server or account changed. Reopen the page and try again."],
    ["unexpected failure", new Error("internal detail"), "Check the folder list before trying again."]
  ] as const)("keeps the name and explains %s, then accepts a confirmed result", async (_, failure, recovery) => {
    vi.clearAllMocks()
    folderActions.createFolder.mockReset()
    if (failure) folderActions.createFolder.mockRejectedValueOnce(failure)
    else folderActions.createFolder.mockResolvedValueOnce(null)
    folderActions.createFolder.mockResolvedValueOnce({ id: 42 })
    const select = vi.fn()
    render(surface !== "picker"
      ? <FolderToolbar compact={surface === "compact"} />
      : <FolderPicker open onClose={vi.fn()} onSelect={select} />)
    fireEvent.click(screen.getByRole("button", { name: "common:newFolder" }))
    fireEvent.change(screen.getByRole("textbox", { name: "common:folderName" }), { target: { value: " Research " } })
    const create = screen.getByRole("button", { name: "common:create" })
    fireEvent.click(create)
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(
      "Could not confirm that the folder was created. " + recovery
    ))
    expect(screen.getByRole("textbox", { name: "common:folderName" })).toHaveValue(" Research ")
    expect(toast.success).not.toHaveBeenCalled()
    expect(select).not.toHaveBeenCalled()
    fireEvent.click(create)
    await waitFor(() => expect(screen.queryByRole("textbox")).toBeNull())
    expect(folderActions.createFolder).toHaveBeenLastCalledWith("Research")
    if (surface === "picker") {
      expect(toast.success).toHaveBeenCalledWith("Created folder")
      fireEvent.click(screen.getByRole("button", { name: "common:confirm" }))
      expect(select).toHaveBeenCalledWith([42])
    }
  })
})
