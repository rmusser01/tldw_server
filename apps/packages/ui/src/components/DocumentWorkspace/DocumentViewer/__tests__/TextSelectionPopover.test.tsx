import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createPortal } from "react-dom"
import { MemoryRouter, useLocation } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { TextSelectionPopover } from "../TextSelectionPopover"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"

const { rafState, messageApi, tooltip, translate, touch, transferFlashcards, createNote, appendToNote, searchNotesByTitle } = vi.hoisted(() => ({
  createNote: vi.fn(),
  appendToNote: vi.fn(),
  searchNotesByTitle: vi.fn(),
  rafState: {
    callbacks: new Map<number, FrameRequestCallback>(),
    nextId: 1
  },
  messageApi: {
    success: vi.fn(),
    error: vi.fn()
  },
  tooltip: vi.fn(),
  translate: vi.fn(),
  touch: { coarse: false },
  transferFlashcards: vi.fn(async (_build: unknown, target: { navigate?: (route: string) => void }) => {
    target.navigate?.("/flashcards?generate=1")
  })
}))

vi.mock("@/services/tldw/flashcards-generate-transfer", () => ({
  transferFlashcardsSource: transferFlashcards,
  transferStudyPackSource: vi.fn()
}))

vi.mock("@/services/tldw", () => ({ tldwClient: { createNote } }))
vi.mock("@/services/notes-workspace", () => ({ appendToNote, searchNotesByTitle }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, options?: string | { defaultValue?: string; [k: string]: unknown }) =>
      typeof options === "object"
        ? String(options.defaultValue ?? _key).replace(/{{(\w+)}}/g, (_m, k) => String(options[k]))
        : options || _key
  })
}))

vi.mock("@/hooks/document-workspace/useTranslate", () => ({
  useTranslate: () => ({
    mutateAsync: translate,
    isPending: false
  })
}))

vi.mock("@/hooks/document-workspace/useDocumentTTS", () => ({
  useDocumentTTS: () => ({
    speak: vi.fn(),
    stop: vi.fn(),
    state: {
      isPlaying: false,
      currentText: "",
      isLoading: false
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => false,
  useMediaQuery: () => touch.coarse
}))

vi.mock("antd", () => ({
  Button: ({ children, icon, className, loading: _loading, ...props }: any) => (
    <button className={className} {...props}>
      {icon}
      {children}
    </button>
  ),
  Dropdown: ({ children, menu, classNames, open: controlled, onOpenChange }: any) => {
    const [uncontrolled, setOpen] = React.useState(false)
    const open = controlled ?? uncontrolled
    const options = <div className={classNames?.root}>{menu.items.map((item: any) => (
      <button key={item.key} onClick={item.onClick}>{item.label}</button>
    ))}</div>
    return <>
      {React.cloneElement(children, { onClick: () => {
        setOpen(!open)
        onOpenChange?.(!open)
      } })}
      {open && createPortal(options, document.body)}
    </>
  },
  Tooltip: ({ children, title, trigger }: any) => {
    tooltip(title, trigger)
    return children
  },
  Modal: ({ open, title, children, footer }: any) => (
    open ? <div role="dialog" aria-label={title}>{children}{footer}</div> : null
  ),
  Spin: () => <div>Loading</div>,
  Select: ({ value, onChange, options = [] }: any) => (
    <select value={value} onChange={(event) => onChange?.(event.target.value)}>
      {options.map((option: any) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  ),
  message: messageApi
}))

function flushAnimationFrames() {
  const callbacks = [...rafState.callbacks.values()]
  rafState.callbacks.clear()
  callbacks.forEach((callback) => callback(performance.now()))
}

describe("TextSelectionPopover", () => {
  beforeEach(() => {
    rafState.callbacks.clear()
    rafState.nextId = 1
    messageApi.success.mockReset()
    messageApi.error.mockReset()
    tooltip.mockReset()
    translate.mockReset()
    touch.coarse = false
    useDocumentWorkspaceStore.getState().reset()

    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      const id = rafState.nextId++
      rafState.callbacks.set(id, callback)
      return id
    })
    vi.stubGlobal("cancelAnimationFrame", (id: number) => {
      rafState.callbacks.delete(id)
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("hides the desktop popover again until the next position calculation is ready", () => {
    const onClose = vi.fn()
    const { container, rerender } = render(
      <TextSelectionPopover
        documentId={81}
        text="Selected text"
        position={{ x: 120, y: 80 }}
        onClose={onClose}
      />
    )

    const popover = container.querySelector("[data-selection-popover]") as HTMLDivElement

    act(() => {
      flushAnimationFrames()
    })

    expect(popover.style.opacity).toBe("1")
    expect(popover.style.pointerEvents).toBe("auto")

    rerender(
      <TextSelectionPopover
        documentId={81}
        text="Selected text"
        position={{ x: 260, y: 140 }}
        onClose={onClose}
      />
    )

    expect(popover.style.opacity).toBe("0")
    expect(popover.style.pointerEvents).toBe("none")

    act(() => {
      flushAnimationFrames()
    })

    expect(popover.style.opacity).toBe("1")
    expect(popover.style.pointerEvents).toBe("auto")
    expect(popover.style.left).toBe("260px")
    expect(popover.style.top).toBe("140px")
  })

  it("preserves the source in the portal and queues Ask AI for the document before Chat mounts", () => {
    const onClose = vi.fn()
    useDocumentWorkspaceStore.setState({
      workspaceAuthority: "fixture-owner", activeDocumentId: 81, activeRightTab: "annotations"
    })
    render(<TextSelectionPopover documentId={81} text="Selected passage" position={{ x: 100, y: 50 }} onClose={onClose} />)
    fireEvent.click(screen.getByRole("button", { name: "Ask AI" }))
    const explain = screen.getByRole("button", { name: "Explain" })
    expect(explain.closest(".document-selection-menu")).toBeTruthy()
    fireEvent.pointerDown(explain)
    expect(onClose).not.toHaveBeenCalled()
    fireEvent.click(explain)
    expect(useDocumentWorkspaceStore.getState()).toMatchObject({
      activeRightTab: "chat",
      pendingSelectionPrompt: { documentId: 81, prompt: 'Explain this passage: "Selected passage"' }
    })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("labels all five controls on both mouse hover and keyboard focus", () => {
    render(<TextSelectionPopover documentId={81} text="Selected text" position={{ x: 120, y: 80 }} onClose={vi.fn()} />)
    act(flushAnimationFrames)
    for (const label of ["Copy", "Highlight", "Translate", "Ask AI", "Listen"]) {
      expect(screen.getByRole("button", { name: label })).toBeVisible()
      expect(tooltip).toHaveBeenCalledWith(label, ["hover", "focus"])
    }
  })

  it("keeps action labels visible on a coarse pointer device", () => {
    touch.coarse = true
    render(<TextSelectionPopover documentId={81} text="Selected text" position={{ x: 120, y: 80 }} onClose={vi.fn()} />)
    act(flushAnimationFrames)
    expect(screen.getByText("Highlight", { exact: true })).toBeVisible()
    expect(screen.getByText("Ask AI", { exact: true })).toBeVisible()
  })

  it.each([
    { location: 4, source: { pdfPage: 4 } },
    { location: "epubcfi(/6/2!/4/1:0)", source: { epubCfi: "epubcfi(/6/2!/4/1:0)" } },
  ])("saves the selected location $location from the highlight menu", ({ location, source }) => {
    useDocumentWorkspaceStore.setState({ workspaceAuthority: "fixture-owner", activeDocumentId: 81, currentPage: 1 })
    render(<TextSelectionPopover documentId={81} text="Selected passage" position={{ x: 120, y: 80 }} onClose={vi.fn()} {...source} />)
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }))
    fireEvent.click(screen.getByRole("button", { name: "Yellow" }))
    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual([
      expect.objectContaining({ documentId: 81, location, text: "Selected passage", color: "yellow" })
    ])
  })

  it("closes the menu before dismissing the toolbar and restores keyboard focus", () => {
    const onClose = vi.fn()
    render(<TextSelectionPopover documentId={81} text="Selected text" position={{ x: 120, y: 80 }} onClose={onClose} />)
    const ask = screen.getByRole("button", { name: "Ask AI" })
    fireEvent.click(ask)
    fireEvent.keyDown(screen.getByRole("button", { name: "Explain" }), { key: "Escape" })
    expect(ask).toHaveFocus()
    expect(onClose).not.toHaveBeenCalled()
    fireEvent.keyDown(ask, { key: "Escape" })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("keeps the most recent translation and preserves the selected passage", async () => {
    useDocumentWorkspaceStore.setState({ workspaceAuthority: "fixture-owner", activeDocumentId: 81 })
    let finishEnglish!: (value: { translated_text: string }) => void
    translate.mockImplementationOnce(() => new Promise(resolve => { finishEnglish = resolve }))
      .mockResolvedValueOnce({ translated_text: "Dernière traduction" })
    const onClose = vi.fn()
    render(<TextSelectionPopover documentId={81} text="Selected passage" position={{ x: 120, y: 80 }} onClose={onClose} />)
    fireEvent.click(screen.getByRole("button", { name: "Translate" }))
    const dialog = screen.getByRole("dialog", { name: "Translation" })
    fireEvent.pointerDown(dialog)
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "French" } })
    expect(translate.mock.calls[0]?.[0].signal.aborted).toBe(true)
    expect(await screen.findByText("Dernière traduction")).toBeVisible()
    await act(async () => finishEnglish({ translated_text: "Stale English answer" }))
    expect(screen.queryByText("Stale English answer")).not.toBeInTheDocument()
    expect(screen.getByText("Selected passage")).toBeVisible()
    expect(onClose).not.toHaveBeenCalled()
  })

  it("drops a selection action if its captured account changed", () => {
    useDocumentWorkspaceStore.setState({ workspaceAuthority: "alice", activeDocumentId: 81, activeRightTab: "annotations" })
    render(<TextSelectionPopover documentId={81} text="Selected text" position={{ x: 120, y: 80 }} onClose={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: "Ask AI" }))
    act(() => useDocumentWorkspaceStore.setState({ workspaceAuthority: "bob" }))
    fireEvent.click(screen.getByRole("button", { name: "Explain" }))
    expect(useDocumentWorkspaceStore.getState().pendingSelectionPrompt).toBeNull()
  })

  it("navigates via React Router useNavigate when inside a Router context", async () => {
    useDocumentWorkspaceStore.setState({ workspaceAuthority: "fixture-owner", activeDocumentId: 81 })
    const onClose = vi.fn()
    const LocationProbe = () => {
      const loc = useLocation()
      return <div data-testid="router-location">{loc.pathname}{loc.search}</div>
    }
    render(
      <MemoryRouter initialEntries={["/document-workspace"]}>
        <LocationProbe />
        <TextSelectionPopover documentId={81} text="Mitochondria produce ATP" position={{ x: 120, y: 80 }} onClose={onClose} />
      </MemoryRouter>
    )
    fireEvent.click(screen.getByRole("button", { name: "Flashcard" }))
    await waitFor(() => {
      expect(screen.getByTestId("router-location").textContent).toBe("/flashcards?generate=1")
    })
    expect(transferFlashcards).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  describe("saving an excerpt to Notes", () => {
    const open = () => {
      useDocumentWorkspaceStore.setState({ workspaceAuthority: "fixture-owner", activeDocumentId: 81, currentPage: 2 })
      const onClose = vi.fn()
      render(<TextSelectionPopover documentId={81} text="Selected passage" position={{ x: 120, y: 80 }} onClose={onClose} pdfPage={2} />)
      fireEvent.click(screen.getByRole("button", { name: "Ask AI" }))
      return onClose
    }

    beforeEach(() => {
      createNote.mockReset().mockResolvedValue({})
      appendToNote.mockReset().mockResolvedValue({ id: "n1", title: "Reading" })
      searchNotesByTitle.mockReset().mockResolvedValue([{ id: "n1", title: "Reading" }])
    })

    it("still creates a new note by default", async () => {
      open()
      fireEvent.click(screen.getByRole("button", { name: "Save excerpt to Notes" }))
      await waitFor(() => expect(createNote).toHaveBeenCalledTimes(1))
      expect(appendToNote).not.toHaveBeenCalled()
    })

    it("adds the same excerpt to a note the user picks", async () => {
      const onClose = open()
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      const dialog = await screen.findByRole("dialog", { name: "Add excerpt to a note" })
      expect(screen.getByRole("button", { name: "Add" })).toBeDisabled()
      await waitFor(() => expect(screen.getByRole("option", { name: "Reading" })).toBeInTheDocument())
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "n1" } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      await waitFor(() => expect(appendToNote).toHaveBeenCalledTimes(1))
      expect(appendToNote).toHaveBeenCalledWith("n1", expect.stringContaining("/document-workspace?open="))
      expect(createNote).not.toHaveBeenCalled()
      await waitFor(() => expect(messageApi.success).toHaveBeenCalledWith("Added to Reading"))
      expect(onClose).toHaveBeenCalledTimes(1)
      expect(dialog).not.toBeInTheDocument()
    })

    it("names an untitled note in the toast", async () => {
      appendToNote.mockResolvedValueOnce({ id: "n1", title: "" })
      open()
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      await waitFor(() => expect(screen.getByRole("option", { name: "Reading" })).toBeInTheDocument())
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "n1" } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      await waitFor(() => expect(messageApi.success).toHaveBeenCalledWith("Added to Untitled note"))
    })

    it("explains a failed note search instead of showing an empty list", async () => {
      searchNotesByTitle.mockRejectedValueOnce(new Error("offline"))
      open()
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      expect(await screen.findByRole("alert")).toHaveTextContent("Could not search notes.")
    })

    it("shows translated copy, not the request text, when adding fails", async () => {
      appendToNote
        .mockRejectedValueOnce(Object.assign(new Error("Request failed (PUT /api/v1/notes/n1)"), { status: 500 }))
        .mockRejectedValueOnce(Object.assign(new Error("raw"), { code: "note_without_version" }))
      open()
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      await waitFor(() => expect(screen.getByRole("option", { name: "Reading" })).toBeInTheDocument())
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "n1" } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      const alert = await screen.findByRole("alert")
      expect(alert).toHaveTextContent("Could not add the excerpt to that note. Try again.")
      expect(alert).not.toHaveTextContent("/api/v1/")
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      await waitFor(() =>
        expect(screen.getByRole("alert")).toHaveTextContent("This note has no version, so it was not changed.")
      )
    })

    it("opens fresh after Cancel, with no earlier error or choice", async () => {
      appendToNote.mockRejectedValueOnce(new Error("Version mismatch"))
      open()
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      await waitFor(() => expect(screen.getByRole("option", { name: "Reading" })).toBeInTheDocument())
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "n1" } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      await screen.findByRole("alert")
      fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
      expect(screen.queryByRole("dialog", { name: "Add excerpt to a note" })).not.toBeInTheDocument()

      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      await screen.findByRole("dialog", { name: "Add excerpt to a note" })
      expect(screen.queryByRole("alert")).not.toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Add" })).toBeDisabled()
    })

    it("keeps the modal open with the note selected and shows the error when adding fails", async () => {
      const onClose = open()
      appendToNote.mockRejectedValueOnce(new Error("Version mismatch"))
      fireEvent.click(screen.getByRole("button", { name: "Add excerpt to existing note…" }))
      await waitFor(() => expect(screen.getByRole("option", { name: "Reading" })).toBeInTheDocument())
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "n1" } })
      fireEvent.click(screen.getByRole("button", { name: "Add" }))
      const alert = await screen.findByRole("alert")
      expect(alert).toHaveTextContent("Could not add the excerpt to that note.")
      expect(alert).not.toHaveTextContent("Version mismatch")
      expect(screen.getByRole("dialog", { name: "Add excerpt to a note" })).toBeInTheDocument()
      expect(screen.getByRole("combobox")).toHaveValue("n1")
      expect(messageApi.success).not.toHaveBeenCalled()
      expect(onClose).not.toHaveBeenCalled()
    })
  })
})
