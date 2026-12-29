import React from "react"
import { StyleProvider } from "@ant-design/cssinjs"
import { act, fireEvent, render as rtlRender, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesEditorHeader from "../NotesEditorHeader"

const render = (ui: React.ReactElement) =>
  rtlRender(ui, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        {children}
      </QueryClientProvider>
    )
  })

const responsiveState = vi.hoisted(() => ({
  isMobile: false
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => responsiveState.isMobile
}))

type HeaderOverrideProps = Partial<React.ComponentProps<typeof NotesEditorHeader>>

const renderHeader = (overrides: HeaderOverrideProps = {}) =>
  render(
    <StyleProvider hashPriority="high">
    <NotesEditorHeader
      title="Stage 2 note"
      selectedId="note-1"
      backlinkConversationId={null}
      backlinkConversationLabel={null}
      backlinkMessageId={null}
      sourceLinks={[]}
      editorDisabled={false}
      openingLinkedChat={false}
      editorMode="edit"
      hasContent
      canSave
      canGenerateFlashcards
      canExport
      isSaving={false}
      canDelete
      isDirty={false}
      onOpenLinkedConversation={() => undefined}
      onOpenSourceLink={() => undefined}
      onChangeEditorMode={() => undefined}
      onCopy={() => undefined}
      onGenerateFlashcards={() => undefined}
      onExport={() => undefined}
      onSave={() => undefined}
      onDelete={() => undefined}
      {...overrides}
    />
    </StyleProvider>
  )

const finishMenuAnimation = async (popup: Element) => {
  await waitFor(() => expect(popup.className).toMatch(/(?:appear|enter|leave)-active/))
  // jsdom does not run CSS animations; deliver the normal completion events.
  fireEvent(popup, new Event("webkitAnimationEnd", { bubbles: true }))
  fireEvent.animationEnd(popup)
  await waitFor(() => expect(popup.className).not.toMatch(/-active/))
}

describe("NotesEditorHeader stage 2 touch layout", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it.each([false, true])("keeps click-open Export available after the pointer leaves (mobile=%s)", async (isMobile) => {
    responsiveState.isMobile = isMobile
    const onExport = vi.fn()
    renderHeader({ onExport })
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    const exportMenu = (await screen.findByText("Export", { selector: ".ant-dropdown-menu-title-content" })).closest("[role=menuitem]")!
    await finishMenuAnimation(exportMenu.closest(".ant-dropdown")!)
    expect(exportMenu).toBeVisible()
    fireEvent.click(exportMenu)
    const printLabel = await screen.findByText("Print / Save as PDF")
    await finishMenuAnimation(printLabel.closest(".ant-dropdown-menu-submenu-popup")!)
    const print = await screen.findByRole("menuitem", { name: "Print / Save as PDF" })

    vi.useFakeTimers()
    fireEvent.mouseLeave(exportMenu)
    fireEvent.mouseLeave(print.closest("ul")!)
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(exportMenu).toHaveAttribute("aria-expanded", "true")
    expect(print).toBeVisible()
    vi.useRealTimers()

    fireEvent.click(print)
    expect(onExport).toHaveBeenCalledExactlyOnceWith("print")
    const rootPopup = exportMenu.closest(".ant-dropdown")!
    const printPopup = print.closest(".ant-dropdown-menu-submenu-popup")!
    await waitFor(() => expect(printPopup.className).toContain("leave-active"))
    await finishMenuAnimation(printPopup)
    await finishMenuAnimation(rootPopup)
    await waitFor(() => expect(print).not.toBeVisible())
  })

  it("does not open or dispatch a disabled Export submenu", async () => {
    responsiveState.isMobile = false
    const onExport = vi.fn()
    renderHeader({ canExport: false, onExport })
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    const exportMenu = (await screen.findByText("Export", { selector: ".ant-dropdown-menu-title-content" })).closest("[role=menuitem]")!
    await finishMenuAnimation(exportMenu.closest(".ant-dropdown")!)
    expect(exportMenu).toBeVisible()
    expect(exportMenu).toHaveAttribute("aria-disabled", "true")
    fireEvent.click(exportMenu)
    expect(screen.queryByRole("menuitem", { name: "Print / Save as PDF" })).not.toBeInTheDocument()
    expect(onExport).not.toHaveBeenCalled()
  })

  it.each(["Copy", "From Template"])("keeps %s submenu dispatch after click-open", async (label) => {
    responsiveState.isMobile = false
    const onCopy = vi.fn()
    const onApplyTemplate = vi.fn()
    renderHeader({ onCopy, onApplyTemplate, templateOptions: [{ id: "template-1", label: "Template one" }] })
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    const title = await screen.findByText(label, { selector: ".ant-dropdown-menu-title-content" })
    const submenu = title.closest("[role=menuitem]")!
    await finishMenuAnimation(submenu.closest(".ant-dropdown")!)
    expect(submenu).toBeVisible()
    fireEvent.click(submenu)
    const itemLabel = await screen.findByText(label === "Copy" ? "Content only" : "Template one")
    await finishMenuAnimation(itemLabel.closest(".ant-dropdown-menu-submenu-popup")!)
    const item = screen.getByRole("menuitem", { name: label === "Copy" ? "Content only" : "Template one" })
    expect(item).toBeVisible()
    fireEvent.click(item)
    if (label === "Copy") {
      expect(onCopy).toHaveBeenCalledExactlyOnceWith("content")
      expect(onApplyTemplate).not.toHaveBeenCalled()
    } else {
      expect(onApplyTemplate).toHaveBeenCalledExactlyOnceWith("template-1")
      expect(onCopy).not.toHaveBeenCalled()
    }
  })

  it("uses wrapped toolbar layout and 44px touch targets on mobile", () => {
    responsiveState.isMobile = true
    renderHeader()

    const actions = screen.getByTestId("notes-header-actions")
    expect(actions.className).toContain("w-full")
    expect(actions.className).toContain("flex-wrap")

    const saveButton = screen.getByTestId("notes-save-button")
    const overflowButton = screen.getByTestId("notes-overflow-menu-button")

    expect(saveButton.className).toContain("ant-btn-lg")
    expect(saveButton.className).toContain("min-h-[44px]")
    expect(overflowButton.className).toContain("min-h-[44px]")
    expect(overflowButton.className).toContain("min-w-[44px]")
  })

  it("keeps compact desktop controls while allowing toolbar wrapping", () => {
    responsiveState.isMobile = false
    renderHeader()

    const actions = screen.getByTestId("notes-header-actions")
    expect(actions.className).not.toContain("w-full")
    expect(actions.className).toContain("flex-wrap")

    const saveButton = screen.getByTestId("notes-save-button")
    const overflowButton = screen.getByTestId("notes-overflow-menu-button")

    expect(saveButton.className).toContain("ant-btn-sm")
    expect(saveButton.className).not.toContain("min-h-[44px]")
    expect(overflowButton.className).not.toContain("min-h-[44px]")
  })

  it("shows editor mode toggle on desktop but not on mobile", () => {
    responsiveState.isMobile = false
    renderHeader()

    // On desktop the editor mode toggle group is visible
    expect(screen.getByRole("group", { name: "Editor mode" })).toBeInTheDocument()
  })

  it("hides editor mode toggle on mobile", () => {
    responsiveState.isMobile = true
    renderHeader()

    // On mobile the editor mode toggle group is hidden
    expect(screen.queryByRole("group", { name: "Editor mode" })).not.toBeInTheDocument()
  })

  it("focuses the first available overflow action and returns focus on Escape", async () => {
    responsiveState.isMobile = true
    renderHeader()

    const trigger = screen.getByRole("button", { name: "More actions" })
    trigger.focus()
    fireEvent.click(trigger)

    const split = await screen.findByRole("menuitem", { name: "Split" })
    await waitFor(() => expect(split).toHaveFocus())
    const menu = screen.getByRole("menu")
    expect(trigger).toHaveAttribute("aria-controls", menu.id)
    expect(trigger).toHaveAttribute("aria-expanded", "true")

    fireEvent.keyDown(split, { key: "Escape" })
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("opens the desktop Study menu on the first enabled action and returns focus on Escape", async () => {
    responsiveState.isMobile = false
    renderHeader({ canOpenNotesStudio: true, onOpenNotesStudio: vi.fn() })
    const trigger = screen.getByRole("button", { name: "Study" })
    trigger.focus()
    fireEvent.click(trigger)

    const studio = await screen.findByRole("menuitem", { name: "Notes Studio" })
    await waitFor(() => expect(studio).toHaveFocus())
    expect(trigger).toHaveAttribute("aria-controls", screen.getByRole("menu").id)
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    fireEvent.keyDown(studio, { key: "Escape" })
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("disables the Save & new menu item while a save is in progress at desktop width", async () => {
    responsiveState.isMobile = false
    renderHeader({
      isSaving: true,
      onSaveAndNew: () => undefined
    })

    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    expect(await screen.findByRole("menuitem", { name: "Save & new" })).toHaveAttribute("aria-disabled", "true")
  })

  it("offers Save & new only in the ⋯ menu", async () => {
    responsiveState.isMobile = false
    renderHeader({ selectedId: "n1", isDirty: false, onSaveAndNew: () => undefined })

    expect(screen.queryByTestId("notes-save-and-new-button")).toBeNull()
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    expect(await screen.findByRole("menuitem", { name: "Save & new" })).not.toHaveClass("min-[1440px]:!hidden")
  })

  it("keeps Save visible and clickable on a clean saved note", () => {
    responsiveState.isMobile = false
    const onSave = vi.fn()
    renderHeader({ selectedId: "n1", isDirty: false, canSave: true, onSave })

    const save = screen.getByRole("button", { name: "Save note" })
    expect(save).toBeEnabled()
    expect(save.className).not.toMatch(/(^|\s)(max-|min-)[^\s]*:!?hidden/)
    fireEvent.click(save)
    expect(onSave).toHaveBeenCalled()
  })

  it("disables the Save & new menu item while a save is in progress at mobile width", async () => {
    responsiveState.isMobile = true
    renderHeader({
      isSaving: true,
      onSaveAndNew: () => undefined
    })

    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))

    const menuItem = (await screen.findByText("Save & new")).closest(".ant-dropdown-menu-item")
    expect(menuItem).toHaveClass("ant-dropdown-menu-item-disabled")
  })

  it("keeps the Study menu a secondary button so Save stays the one primary action (NE-08)", () => {
    responsiveState.isMobile = false
    renderHeader({
      isDirty: true,
      canCreateStudyPack: true,
      onCreateStudyPack: () => undefined
    })

    expect(screen.getByTestId("notes-save-button")).toHaveClass("ant-btn-primary")
    expect(screen.getByTestId("notes-study-menu-button")).not.toHaveClass(
      "ant-btn-primary"
    )
  })

  it("gathers the study actions in one desktop Study menu and keeps them in the mobile overflow menu (R2-TSK-06)", async () => {
    const studyProps = {
      canCreateStudyPack: true,
      canOpenNotesStudio: true,
      onCreateStudyPack: vi.fn(),
      onGenerateQuiz: vi.fn(),
      onOpenNotesStudio: vi.fn()
    }
    const studyActions = ["Notes Studio", "Generate flashcards", "Generate quiz", "Create study pack"]

    responsiveState.isMobile = false
    const { unmount } = renderHeader(studyProps)
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    await screen.findAllByText("Export")
    for (const name of studyActions) expect(screen.queryByRole("menuitem", { name })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Study" }))
    for (const name of studyActions) expect(await screen.findByRole("menuitem", { name })).toBeInTheDocument()

    unmount()
    responsiveState.isMobile = true
    renderHeader(studyProps)
    expect(screen.queryByRole("button", { name: "Study" })).not.toBeInTheDocument()
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    for (const name of studyActions) expect(await screen.findByRole("menuitem", { name })).toBeInTheDocument()
  })
})
