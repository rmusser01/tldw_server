// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { MentionsDropdown } from "../MentionsDropdown"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { count: number; defaultValue: string }) =>
      typeof fallback === "string"
        ? fallback
        : (fallback?.defaultValue ?? key).replace("{{count}}", String(fallback?.count))
  })
}))

const groupedTabs = [
  {
    category: "docs.example.com",
    items: [
      { id: 1, title: "Design doc", url: "https://docs.example.com/design" },
      { id: 3, title: "Release notes", url: "https://docs.example.com/release" }
    ]
  },
  {
    category: "api.example.com",
    items: [
      { id: 2, title: "API reference", url: "https://api.example.com/reference" }
    ]
  }
]

const renderDropdown = (
  overrides: Partial<React.ComponentProps<typeof MentionsDropdown>> = {}
) => {
  const props: React.ComponentProps<typeof MentionsDropdown> = {
    show: true,
    groupedTabs,
    activeIndex: 0,
    listboxId: "tab-options",
    mentionPosition: { start: 0, end: 3, query: "doc" },
    onSelectTab: vi.fn(),
    onActiveIndexChange: vi.fn(),
    onClose: vi.fn(),
    refetchTabs: vi.fn().mockResolvedValue(undefined),
    ...overrides
  }
  const view = render(<MentionsDropdown {...props} />)
  return { ...view, props }
}

describe("MentionsDropdown integration", () => {
  it("renders named hostname groups without controls inside the listbox", () => {
    renderDropdown()

    const listbox = screen.getByRole("listbox", { name: "Tab mention suggestions" })
    expect(listbox).toHaveAttribute("id", "tab-options")
    expect(screen.getByTestId("mentions-category-docs.example.com")).toHaveClass("text-label", "uppercase")
    const docs = within(listbox).getByRole("group", { name: "docs.example.com" })
    expect(within(docs).getAllByRole("option")).toHaveLength(2)
    const api = within(listbox).getByRole("group", { name: "api.example.com" })
    expect(within(api).getByRole("option", { name: "API reference" })).toHaveAttribute(
      "id", "tab-options-option-2"
    )
    expect(within(listbox).queryByRole("button")).toBeNull()
  })

  it("keeps tab options out of the tab order and handles pointer selection", () => {
    const { props } = renderDropdown()
    const option = screen.getByRole("option", { name: "Release notes" })
    expect(option).not.toHaveAttribute("tabindex")
    expect(fireEvent.mouseDown(option)).toBe(false)
    fireEvent.mouseEnter(option)
    expect(props.onActiveIndexChange).toHaveBeenCalledWith(1)
    fireEvent.click(option)
    expect(props.onSelectTab).toHaveBeenCalledWith(groupedTabs[0].items[1])
  })
})

it("keeps the refresh button focused while loading and announces a failed tab query", async () => {
  const { props, rerender } = renderDropdown({ groupedTabs: [] })
  const refresh = screen.getByRole("button", { name: "Refresh tabs" })
  refresh.focus()
  rerender(<MentionsDropdown {...props} tabNotice={{ loading: true, text: "Loading browser tabs…" }} />)
  expect(refresh).toHaveFocus()
  expect(refresh).toHaveAttribute("aria-disabled", "true")
  fireEvent.click(refresh)
  expect(props.refetchTabs).not.toHaveBeenCalled()
  const text = "Could not load browser tabs. Try again."
  rerender(<MentionsDropdown {...props} tabNotice={{ loading: false, text }} />)
  expect(refresh).toHaveFocus()
  expect(screen.getByText(text)).toBeVisible()
  expect(await screen.findByTestId("suggestion-count-status")).toHaveAttribute("aria-live", "polite")
  await waitFor(() => expect(screen.getByTestId("suggestion-count-status")).toHaveTextContent(text))
  fireEvent.click(refresh)
  expect(props.refetchTabs).toHaveBeenCalledOnce()
})
