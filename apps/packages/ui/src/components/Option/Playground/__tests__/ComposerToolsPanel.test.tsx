import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { Globe, LayoutTemplate, Search } from "lucide-react"
import { describe, expect, it, vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, vars?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(vars?.[name]))
  })
}))

import { ComposerToolsPanel, focusToolsRow } from "../ComposerToolsPanel"
import { ToolsRow } from "../ToolsRow"
import { ToolsStyleRow } from "../ToolsStyleRow"
import type { ChatStyle } from "@/hooks/playground/useChatStyle"

const style = (ready = true): ChatStyle => ({
  preset: null,
  isSet: false,
  valueLine: "Model default · temperature 0.7 · top-p 1",
  ready,
  choose: vi.fn(),
  reset: vi.fn()
})

const renderPanel = (overrides: Partial<React.ComponentProps<typeof ComposerToolsPanel>> = {}, styleReady = true) => {
  const props = {
    thisChat: (
      <>
        <ToolsRow id="sources" icon={Search} name="Sources" value="Nothing pinned" control={<button type="button">Open</button>} />
        <ToolsRow id="webSearch" icon={Globe} name="Web search" value="Off" control={<button type="button">Switch</button>} />
        <ToolsStyleRow style={style(styleReady)} />
      </>
    ),
    nextMessage: (
      <ToolsRow id="interactive" icon={LayoutTemplate} name="Interactive response" value="Answer with an interactive view" control={<button type="button">Turn on</button>} />
    ),
    temporary: false,
    onOpenAdvancedSettings: vi.fn(),
    onOpenNewChatDefaults: vi.fn(),
    ...overrides
  }
  render(<ComposerToolsPanel {...props} />)
  return props
}

describe("ComposerToolsPanel", () => {
  it("groups the rows under This chat and Next message only", () => {
    renderPanel()
    const thisChat = screen.getByRole("group", { name: "This chat" })
    const names = Array.from(thisChat.querySelectorAll("[data-tools-row]")).map((row) => row.getAttribute("data-tools-row"))
    expect(names).toEqual(["sources", "webSearch", "style"])
    const next = screen.getByRole("group", { name: "Next message only" })
    expect(within(next).getByText("Interactive response")).toBeInTheDocument()
    expect(within(thisChat).queryByText("Interactive response")).toBeNull()
  })

  it("says each group's lifetime", () => {
    renderPanel()
    expect(screen.getByText("Saved with this conversation")).toBeInTheDocument()
    expect(screen.getByText("Turns off after you send")).toBeInTheDocument()
  })

  it("says a temporary chat's values last while it is open", () => {
    renderPanel({ temporary: true })
    expect(screen.getByText("Kept while this temporary chat is open")).toBeInTheDocument()
  })

  it("opens Advanced model settings and Defaults for new chats from the footer", () => {
    const props = renderPanel()
    fireEvent.click(screen.getByRole("button", { name: /Advanced model settings/ }))
    expect(props.onOpenAdvancedSettings).toHaveBeenCalledOnce()
    fireEvent.click(screen.getByRole("button", { name: /Defaults for new chats/ }))
    expect(props.onOpenNewChatDefaults).toHaveBeenCalledOnce()
  })

  // primaryStrong text is 3.6:1 on the dark surface, so axe failed the footer links
  // (composer-calm, desktop dark); primary-text is 6.8:1 dark and 7.2:1 light.
  it("gives the footer links the readable primary text colour", () => {
    renderPanel()
    for (const name of [/Advanced model settings/, /Defaults for new chats/]) {
      const link = screen.getByRole("button", { name })
      expect(link).toHaveClass("text-primary-text")
      expect(link).not.toHaveClass("text-primaryStrong")
    }
  })

  it("focuses a row's control", () => {
    renderPanel()
    focusToolsRow("style")
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Creative" }))
  })

  it("focuses the row itself when every control is disabled", () => {
    renderPanel({}, false)
    focusToolsRow("style")
    expect(document.activeElement).toBe(document.querySelector('[data-tools-row="style"]'))
  })
})
