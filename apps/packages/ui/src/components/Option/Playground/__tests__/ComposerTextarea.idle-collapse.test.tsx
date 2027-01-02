import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ComposerTextarea } from "../ComposerTextarea"
import userEvent from "@testing-library/user-event"
import { useActionBarVisibility } from "@/hooks/playground/useActionBarVisibility"
import useDynamicTextareaSize from "@/hooks/useDynamicTextareaSize"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string | { defaultValue?: string; count?: number }) =>
      typeof fallback === "string"
        ? fallback
        : (fallback?.defaultValue ?? _key).replace("{{count}}", String(fallback?.count ?? ""))
  })
}))

const createProps = (overrides: Record<string, unknown> = {}) => ({
  textareaRef: { current: null } as React.RefObject<HTMLTextAreaElement | null>,
  value: "",
  displayValue: "",
  onChange: vi.fn(),
  onKeyDown: vi.fn(),
  onPaste: vi.fn(),
  onFocus: vi.fn(),
  onSelect: vi.fn(),
  onCompositionStart: vi.fn(),
  onCompositionEnd: vi.fn(),
  onMouseDown: vi.fn(),
  onMouseUp: vi.fn(),
  placeholder: "Type a message...",
  isProMode: true,
  isMobile: false,
  isConnectionReady: true,
  isCollapsed: false,
  ariaExpanded: true,
  formInputProps: {},
  showSlashMenu: false,
  slashCommands: [],
  slashActiveIndex: 0,
  onSlashSelect: vi.fn(),
  onSlashDismiss: vi.fn(),
  onSlashActiveIndexChange: vi.fn(),
  slashEmptyLabel: "No results found",
  showMentions: false,
  filteredTabs: [],
  mentionPosition: null,
  onMentionSelect: vi.fn(),
  onMentionsClose: vi.fn(),
  onMentionRefetch: vi.fn(async () => undefined),
  draftSaved: false,
  ...overrides
})

describe("ComposerTextarea idle collapse", () => {
  it("uses a compact min-height when idle-collapsed", () => {
    render(<ComposerTextarea {...(createProps({ compactWhenInactive: true }) as any)} />)

    const textarea = screen.getByTestId("chat-input")
    expect(textarea).toHaveStyle({ minHeight: "40px" })
  })
})


describe("ComposerTextarea native semantics", () => {
  it("keeps multiline input and composition handlers without claiming an expandable textbox", () => {
    const draft = "  Exact opening\nKeep trailing spaces  "
    const props = createProps({ value: draft, displayValue: draft, ariaExpanded: true })
    render(<ComposerTextarea {...props} />)
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    expect(textarea.tagName).toBe("TEXTAREA")
    expect(textarea).not.toHaveAttribute("aria-expanded")
    expect(textarea).toHaveValue(draft)
    fireEvent.compositionStart(textarea)
    fireEvent.compositionEnd(textarea)
    expect(props.onCompositionStart).toHaveBeenCalledTimes(1)
    expect(props.onCompositionEnd).toHaveBeenCalledTimes(1)
  })
})


it("forwards the sizing callback to the native textarea and retains the focus object", () => {
  const objectRef = React.createRef<HTMLTextAreaElement>()
  const frames: FrameRequestCallback[] = []
  const frame = vi
    .spyOn(window, "requestAnimationFrame")
    .mockImplementation((callback) => {
      frames.push(callback)
      return frames.length
    })
  const cancel = vi
    .spyOn(window, "cancelAnimationFrame")
    .mockImplementation(() => {})
  function SizedTextarea() {
    const attachTextarea = useDynamicTextareaSize(
      objectRef,
      "visible draft",
      120
    )
    return (
      <ComposerTextarea
        {...createProps({
          textareaRef: objectRef,
          attachTextarea,
          value: "visible draft",
          displayValue: "visible draft"
        })}
      />
    )
  }
  const view = render(<SizedTextarea />)
  const node = screen.getByRole("textbox", {
    name: "Message input"
  }) as HTMLTextAreaElement
  Object.defineProperty(node, "scrollHeight", {
    configurable: true,
    get: () => 64
  })
  act(() => frames.splice(0).forEach((callback) => callback(0)))
  expect(node.style.height).toBe("64px")
  expect(objectRef.current).toBe(node)
  objectRef.current!.focus()
  expect(document.activeElement).toBe(node)
  view.unmount()
  expect(objectRef.current).toBeNull()
  frame.mockRestore()
  cancel.mockRestore()
})

function FocusGeometryComposer() {
  const visibility = useActionBarVisibility({ externalPinSources: false })
  return <><div onFocusCapture={visibility.handlers.onFocusCapture} onBlurCapture={visibility.handlers.onBlurCapture}>
    <ComposerTextarea {...createProps({ compactWhenInactive: !visibility.composerTextareaExpanded })} />
    <button type="button">Tools geometry control</button>
  </div><button type="button">Outside composer</button></>
}

describe("composer action focus preserves input geometry", () => {
  it("keeps an idle input compact when a toolbar action takes focus", async () => {
    const user = userEvent.setup()
    const view = render(<FocusGeometryComposer />)
    try {
      await user.click(screen.getByRole("button", { name: "Tools geometry control" }))
      expect(screen.getByTestId("chat-input")).toHaveStyle({ minHeight: "40px" })
    } finally { view.unmount() }
  })
  it("expands on input entry and keeps that height through internal action focus", async () => {
    const user = userEvent.setup()
    const view = render(<FocusGeometryComposer />)
    try {
      await user.click(screen.getByTestId("chat-input"))
      expect(screen.getByTestId("chat-input")).toHaveStyle({ minHeight: "44px" })
      await user.click(screen.getByRole("button", { name: "Tools geometry control" }))
      expect(screen.getByTestId("chat-input")).toHaveStyle({ minHeight: "44px" })
      await user.click(screen.getByRole("button", { name: "Outside composer" }))
      expect(screen.getByTestId("chat-input")).toHaveStyle({ minHeight: "40px" })
    } finally { view.unmount() }
  })
})

// AX-12: the slash menu is a listbox the textarea (a textbox, not a
// combobox) controls, so a screen reader hears each command while arrowing
// and how many there are.
describe("ComposerTextarea slash suggestions", () => {
  const commands = [
    { id: "slash-search", command: "search", label: "Search", description: "Search your knowledge" },
    { id: "slash-web", command: "web", label: "Web search" }
  ]

  it("points the textbox into the slash menu's listbox of options", async () => {
    const view = render(
      <ComposerTextarea {...(createProps({ showSlashMenu: true, slashCommands: commands, slashActiveIndex: 0 }) as any)} />
    )
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    expect(textarea).not.toHaveAttribute("role")
    expect(textarea).not.toHaveAttribute("aria-expanded")
    expect(textarea).toHaveAttribute("aria-autocomplete", "list")
    const listbox = screen.getByRole("listbox")
    expect(textarea).toHaveAttribute("aria-controls", listbox.id)
    const options = within(listbox).getAllByRole("option")
    expect(options).toHaveLength(2)
    expect(options.map((option) => option.id).every(Boolean)).toBe(true)
    expect(textarea).toHaveAttribute("aria-activedescendant", options[0].id)
    expect(options[0]).toHaveAttribute("aria-selected", "true")
    await waitFor(() => expect(screen.getByTestId("suggestion-count-status")).toHaveTextContent("2 commands"))

    view.rerender(
      <ComposerTextarea {...(createProps({ showSlashMenu: true, slashCommands: commands, slashActiveIndex: 1 }) as any)} />
    )
    expect(textarea).toHaveAttribute("aria-activedescendant", within(screen.getByRole("listbox")).getAllByRole("option")[1].id)
  })

  it("controls nothing while the menu is closed", () => {
    render(<ComposerTextarea {...(createProps() as any)} />)
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    expect(textarea).toHaveAttribute("aria-autocomplete", "list")
    expect(textarea).not.toHaveAttribute("aria-controls")
    expect(textarea).not.toHaveAttribute("aria-activedescendant")
  })

  it("picks a command without taking focus from the textarea", () => {
    const onSlashSelect = vi.fn()
    render(
      <ComposerTextarea {...(createProps({ showSlashMenu: true, slashCommands: commands, onSlashSelect }) as any)} />
    )
    const option = screen.getAllByRole("option")[1]
    expect(option).not.toHaveAttribute("tabindex")
    expect(fireEvent.mouseDown(option)).toBe(false)
    fireEvent.click(option)
    expect(onSlashSelect).toHaveBeenCalledWith(commands[1])
  })

  it("announces when no command matches", async () => {
    render(<ComposerTextarea {...(createProps({ showSlashMenu: true, slashCommands: [] }) as any)} />)
    expect(screen.getByRole("textbox", { name: "Message input" })).not.toHaveAttribute("aria-controls")
    expect(screen.queryByRole("listbox")).toBeNull()
    await waitFor(() => expect(screen.getByTestId("suggestion-count-status")).toHaveTextContent("No results found"))
  })
})

describe("ComposerTextarea browser-tab suggestions", () => {
  const tabs = [
    { id: 1, title: "Design doc", url: "https://docs.example.com/design" },
    { id: 2, title: "API reference", url: "https://api.example.com/reference" },
    { id: 3, title: "Release notes", url: "https://docs.example.com/release" }
  ]
  const tabProps = () => ({
    ...createProps(),
    showMentions: true,
    filteredTabs: tabs,
    mentionPosition: { start: 0, end: 1, query: "" }
  })

  it("announces the active tab in displayed host order while focus stays in the textarea", () => {
    const props = tabProps()
    const view = render(<ComposerTextarea {...props} />)
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    textarea.focus()

    const listbox = screen.getByRole("listbox", { name: "Tab mention suggestions" })
    const options = within(listbox).getAllByRole("option")
    expect(options.map((option) => option.textContent)).toEqual([
      "Design doc", "Release notes", "API reference"
    ])
    expect(listbox.id).toBeTruthy()
    expect(textarea).toHaveAttribute("aria-controls", listbox.id)
    expect(textarea).toHaveAttribute("aria-activedescendant", options[0].id)

    fireEvent.keyDown(textarea, { key: "ArrowUp" })
    expect(textarea).toHaveAttribute("aria-activedescendant", options[2].id)
    fireEvent.keyDown(textarea, { key: "ArrowDown" })
    fireEvent.keyDown(textarea, { key: "ArrowDown" })
    expect(textarea).toHaveAttribute("aria-activedescendant", options[1].id)
    expect(options[1]).toHaveAttribute("aria-selected", "true")
    expect(textarea).toHaveFocus()

    fireEvent.keyDown(textarea, { key: "Enter" })
    expect(props.onMentionSelect).toHaveBeenCalledExactlyOnceWith(tabs[2])
    expect(props.onKeyDown).not.toHaveBeenCalled()
    fireEvent.keyDown(textarea, { key: "Escape" })
    expect(props.onMentionsClose).toHaveBeenCalledTimes(1)
    view.rerender(<ComposerTextarea {...props} showMentions={false} />)
    expect(textarea).not.toHaveAttribute("aria-controls")
    expect(textarea).not.toHaveAttribute("aria-activedescendant")
    view.rerender(<ComposerTextarea {...props} />)
    expect(textarea).toHaveAttribute("aria-activedescendant", options[0].id)

    view.rerender(
      <ComposerTextarea
        {...props}
        showSlashMenu
        slashCommands={[{ id: "slash-search", command: "search", label: "Search" }]}
      />
    )
    const commands = screen.getByRole("listbox", { name: "Commands" })
    expect(textarea).toHaveAttribute("aria-controls", commands.id)
    expect(screen.queryByRole("listbox", { name: "Tab mention suggestions" })).toBeNull()
  })

  it("retains a highlighted tab through loading and reordering only for the same mention", () => {
    const props = tabProps()
    const view = render(<ComposerTextarea {...props} />)
    const input = screen.getByRole("textbox", { name: "Message input" })
    input.focus()
    fireEvent.keyDown(input, { key: "ArrowDown" })
    const updated = { ...tabs[2], title: "Updated release notes" }
    const refreshed = [tabs[1], tabs[0], updated]
    view.rerender(<ComposerTextarea {...props} filteredTabs={[]} tabNotice={{ loading: true, text: "Loading" }} />)
    expect(input).not.toHaveAttribute("aria-activedescendant")
    fireEvent.keyDown(input, { key: "Enter" })
    expect(props.onMentionSelect).not.toHaveBeenCalled()
    view.rerender(<ComposerTextarea {...props} filteredTabs={refreshed} />)
    const last = screen.getAllByRole("option")[2]
    expect(last).toHaveTextContent(updated.title)
    expect(input).toHaveAttribute("aria-activedescendant", last.id)
    fireEvent.keyDown(input, { key: "Enter" })
    expect(props.onMentionSelect).toHaveBeenCalledExactlyOnceWith(updated)
    view.rerender(<ComposerTextarea {...props} filteredTabs={refreshed}
      mentionPosition={{ start: 4, end: 5, query: "" }} />)
    expect(input).toHaveAttribute("aria-activedescendant", screen.getAllByRole("option")[0].id)
  })

  it("keeps pointer selection in the editor and still forwards an outside blur", async () => {
    const user = userEvent.setup()
    const onBlur = vi.fn()
    const command = { id: "slash-search", command: "search", label: "Search" }
    const props = createProps()
    render(<>
      <ComposerTextarea {...props} showSlashMenu slashCommands={[command]} formInputProps={{ onBlur }} />
      <button>Outside</button>
    </>)
    const input = screen.getByRole("textbox", { name: "Message input" })
    input.focus()
    await user.click(screen.getByRole("option"))
    expect(input).toHaveFocus()
    expect(props.onSlashSelect).toHaveBeenCalledExactlyOnceWith(command)
    expect(props.onSlashDismiss).not.toHaveBeenCalled()
    await user.click(screen.getByRole("button", { name: "Outside" }))
    expect(props.onSlashDismiss).toHaveBeenCalledOnce()
    expect(onBlur).toHaveBeenCalledOnce()
  })

  it("dismisses tab suggestions only after leaving the editor and picker controls", async () => {
    const user = userEvent.setup()
    const props = tabProps()
    render(<><ComposerTextarea {...props} /><button>Outside</button></>)
    const input = screen.getByRole("textbox", { name: "Message input" })
    input.focus()
    await user.tab()
    expect(screen.getByRole("button", { name: "Refresh tabs" })).toHaveFocus()
    await user.tab()
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus()
    expect(props.onMentionsClose).not.toHaveBeenCalled()
    await user.tab()
    expect(screen.getByRole("button", { name: "Outside" })).toHaveFocus()
    expect(props.onMentionsClose).toHaveBeenCalledOnce()
    expect(props.onMentionSelect).not.toHaveBeenCalled()
  })

  it("activates Refresh and Close from their buttons without selecting a tab", async () => {
    const user = userEvent.setup()
    const props = tabProps()
    render(<ComposerTextarea {...props} />)
    const listbox = screen.getByRole("listbox", { name: "Tab mention suggestions" })
    expect(within(listbox).queryByRole("button")).toBeNull()

    const refresh = screen.getByRole("button", { name: "Refresh tabs" })
    refresh.focus()
    await user.keyboard("{Enter}")
    expect(props.onMentionRefetch).toHaveBeenCalledTimes(1)
    const close = screen.getByRole("button", { name: "Close" })
    close.focus()
    await user.keyboard("{Enter}")
    expect(props.onMentionsClose).toHaveBeenCalledTimes(1)
    expect(props.onMentionSelect).not.toHaveBeenCalled()
    expect(screen.getByRole("textbox", { name: "Message input" })).toHaveFocus()
  })

  it("ignores unmarked tab suggestion keys during composition", () => {
    const props = tabProps()
    render(<ComposerTextarea {...props} />)
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    const first = textarea.getAttribute("aria-activedescendant")
    fireEvent.compositionStart(textarea)
    for (const key of ["ArrowDown", "Enter", "Escape"]) {
      expect(fireEvent.keyDown(textarea, { key })).toBe(true)
    }
    expect(textarea).toHaveAttribute("aria-activedescendant", first)
    expect(props.onMentionSelect).not.toHaveBeenCalled()
    expect(props.onMentionsClose).not.toHaveBeenCalled()
    expect(props.onKeyDown).not.toHaveBeenCalled()
    fireEvent.compositionEnd(textarea)
    fireEvent.keyDown(textarea, { key: "Enter" })
    expect(props.onMentionSelect).toHaveBeenCalledExactlyOnceWith(tabs[0])
  })

  it("omits the empty listbox and only consumes plain Enter", () => {
    const props = { ...tabProps(), filteredTabs: [] }
    render(<ComposerTextarea {...props} />)
    const textarea = screen.getByRole("textbox", { name: "Message input" })
    expect(screen.queryByRole("listbox")).toBeNull()
    expect(textarea).not.toHaveAttribute("aria-controls")
    expect(textarea).not.toHaveAttribute("aria-activedescendant")

    expect(fireEvent.keyDown(textarea, { key: "Enter" })).toBe(false)
    expect(props.onKeyDown).not.toHaveBeenCalled()
    expect(fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true })).toBe(true)
    expect(fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229 })).toBe(true)
    expect(props.onKeyDown).toHaveBeenCalledTimes(2)
    expect(props.onMentionSelect).not.toHaveBeenCalled()
  })
})
