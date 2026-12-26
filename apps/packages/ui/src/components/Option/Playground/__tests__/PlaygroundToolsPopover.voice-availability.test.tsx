// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { PlaygroundToolsPopover } from "../PlaygroundToolsPopover"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback || key
  })
}))

vi.mock("react-router-dom", () => ({
  Link: ({
    children,
    ...props
  }: {
    children: React.ReactNode
    [key: string]: unknown
  }) => <a {...props}>{children}</a>
}))

vi.mock("antd", () => ({
  Popover: ({
    content,
    children
  }: {
    content: React.ReactNode
    children: React.ReactNode
  }) => (
    <div data-testid="popover">
      {children}
      {content}
    </div>
  ),
  Tooltip: ({
    title,
    children
  }: {
    title: React.ReactNode
    children: React.ReactNode
  }) => (
    <div data-testid="voice-tooltip" data-title={String(title)}>
      {children}
    </div>
  ),
  Switch: ({
    checked,
    onChange
  }: {
    checked?: boolean
    onChange?: (checked: boolean) => void
  }) => (
    <button type="button" aria-pressed={checked} onClick={() => onChange?.(!checked)}>
      switch
    </button>
  ),
  Radio: {
    Button: ({ children }: { children: React.ReactNode }) => <button type="button">{children}</button>
  }
}))

vi.mock("@/components/Common/Button", () => ({
  Button: ({
    children,
    ariaLabel,
    title,
    className,
    iconOnly: _iconOnly,
    ...buttonProps
  }: {
    children: React.ReactNode
    ariaLabel?: string
    title?: string
    className?: string
    iconOnly?: boolean
    [key: string]: unknown
  }) => (
    <button
      type="button"
      aria-label={ariaLabel}
      title={title}
      className={className}
      {...buttonProps}
    >
      {children}
    </button>
  )
}))

const baseProps = (): React.ComponentProps<typeof PlaygroundToolsPopover> => ({
  toolsPopoverOpen: true,
  onToolsPopoverChange: vi.fn(),
  isProMode: false,
  onOpenImageGenerate: vi.fn(),
  useOCR: false,
  onUseOCRChange: vi.fn(),
  hasWebSearch: true,
  onNavigateWebSearchSettings: vi.fn(),
  advancedToolsExpanded: false,
  onAdvancedToolsExpandedChange: vi.fn(),
  allowExternalImages: false,
  onAllowExternalImagesChange: vi.fn(),
  showMoodBadge: false,
  onShowMoodBadgeChange: vi.fn(),
  showMoodConfidence: false,
  onShowMoodConfidenceChange: vi.fn(),
  onOpenRawRequest: vi.fn(),
  voiceChatAvailable: true,
  voiceChatEnabled: false,
  voiceChatState: "idle",
  voiceChatStatusLabel: "Voice chat",
  onVoiceChatToggle: vi.fn(),
  isSending: false,
  voiceChatSettingsFields: null,
  imageProviderControl: null,
  historyLength: 0,
  onClearContext: vi.fn(),
  t: (key: string, fallback?: string) => fallback || key
})

it("lets an expanded picker handle Escape before closing More tools", async () => {
  const props = baseProps()
  render(
    <PlaygroundToolsPopover
      {...props}
      advancedToolsExpanded
      imageProviderControl={<input role="combobox" aria-expanded="true" aria-label="Provider" />}
    />
  )
  const trigger = screen.getByTestId("tools-button")
  const dialog = screen.getByRole("dialog", { name: "More tools" })
  expect(trigger).toHaveAttribute("aria-controls", dialog.id)
  await waitFor(() => expect(dialog).toHaveFocus())
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" })
  for (const flags of [{ isComposing: true }, { keyCode: 229 }]) {
    expect(fireEvent.keyDown(dialog, { key: "Escape", ...flags })).toBe(true)
  }
  expect(props.onToolsPopoverChange).not.toHaveBeenCalled()
  fireEvent.keyDown(dialog, { key: "Escape" })
  expect(props.onToolsPopoverChange).toHaveBeenCalledWith(false)
  expect(trigger).toHaveFocus()
})

describe("PlaygroundToolsPopover web search", () => {
  it("keeps only the web search settings link in More tools", () => {
    const props = baseProps()
    render(<PlaygroundToolsPopover {...props} />)
    expect(screen.queryByText("Simple search mode")).toBeNull()
    expect(screen.queryByText("Default on for new chats")).toBeNull()
    screen.getByRole("button", { name: /Open web search settings/ }).click()
    expect(props.onNavigateWebSearchSettings).toHaveBeenCalledOnce()
  })
})

describe("PlaygroundToolsPopover voice availability", () => {
  it("keeps the voice control visible but uses the shared unavailable reason", () => {
    const reason = "This server does not advertise voice conversation streaming."
    const props = {
      toolsPopoverOpen: true,
      onToolsPopoverChange: vi.fn(),
      isProMode: false,
      onOpenImageGenerate: vi.fn(),
      useOCR: false,
      onUseOCRChange: vi.fn(),
      hasWebSearch: false,
      onNavigateWebSearchSettings: vi.fn(),
      advancedToolsExpanded: true,
      onAdvancedToolsExpandedChange: vi.fn(),
      allowExternalImages: false,
      onAllowExternalImagesChange: vi.fn(),
      showMoodBadge: false,
      onShowMoodBadgeChange: vi.fn(),
      showMoodConfidence: false,
      onShowMoodConfidenceChange: vi.fn(),
      onOpenRawRequest: vi.fn(),
      voiceChatAvailable: false,
      voiceChatEnabled: false,
      voiceChatState: "idle",
      voiceChatStatusLabel: "Voice chat",
      onVoiceChatToggle: vi.fn(),
      isSending: false,
      voiceChatSettingsFields: <div data-testid="voice-settings-fields" />,
      imageProviderControl: <div data-testid="image-provider-control" />,
      historyLength: 0,
      onClearContext: vi.fn(),
      t: (key: string, fallback?: string) => fallback || key,
      voiceChatUnavailableReason: reason
    } satisfies React.ComponentProps<typeof PlaygroundToolsPopover> & {
      voiceChatUnavailableReason: string
    }

    render(
      <PlaygroundToolsPopover {...props} />
    )

    const voiceSettingsButton = screen.getByRole("button", {
      name: "Voice settings"
    })

    expect(screen.getByText("Images")).toHaveClass("text-label")
    expect(screen.getByText("Web search")).toHaveClass("text-label")
    expect(screen.getByRole("button", { name: "Advanced" })).toHaveClass("text-label")
    expect(voiceSettingsButton.closest(".text-body")).toBeInTheDocument()
    expect(
      screen.getByText("Web search is unavailable on this server.")
    ).toHaveClass("text-caption")
    expect(
      screen.getByTestId("voice-settings-fields").closest(".text-caption")
    ).toBeInTheDocument()
    expect(voiceSettingsButton).toBeDisabled()
    expect(screen.getByTestId("voice-tooltip")).toHaveAttribute(
      "data-title",
      reason
    )
  })
})
