import { App } from "antd"
import { act, fireEvent, renderHook, screen, waitFor, within } from "@testing-library/react"
import type { PropsWithChildren } from "react"
import { describe, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { showNoteRestoredToast } from "@/components/Notes/notes-restore-toast"
import { useAntdMessage } from "../useAntdMessage"

const Providers = ({ children }: PropsWithChildren) => (
  <LiveAnnouncer><App>{children}</App></LiveAnnouncer>
)

describe("useAntdMessage", () => {
  it("announces toast outcomes at the appropriate priority while loading stays visual", () => {
    const { result } = renderHook(useAntdMessage, { wrapper: Providers })
    const polite = screen.getByTestId("live-announcer-polite")
    const assertive = screen.getByTestId("live-announcer-assertive")

    act(() => {
      result.current.loading({ key: "export", content: "Preparing export", duration: 0 })
      result.current.success({ key: "export", content: "Exported notes", duration: 0 })
      result.current.info("Notes are synchronized", 0)
      result.current.open({ type: "loading", content: "Scanning for changes", duration: 0 })
      result.current.open({ type: "warning", content: "Some notes were skipped", duration: 0 })
      result.current.error("Could not copy the note", 0)
    })

    expect(Array.from(polite.children, child => child.textContent)).toEqual([
      "Exported notes", "Notes are synchronized", "Some notes were skipped"
    ])
    expect(Array.from(assertive.children, child => child.textContent)).toEqual(["Could not copy the note"])
  })

  it("announces a restored note and keeps its Open note action available", async () => {
    const { result } = renderHook(useAntdMessage, { wrapper: Providers })
    const onOpen = vi.fn()

    act(() => {
      showNoteRestoredToast(result.current, {
        noteId: "note-a",
        label: "Note restored",
        openLabel: "Open note",
        onOpen
      })
    })

    const open = await screen.findByRole("button", { name: "Open note" })
    expect(within(screen.getByTestId("live-announcer-polite")).getByText("Note restored. Open note")).toBeInTheDocument()
    fireEvent.click(open)
    expect(onOpen).toHaveBeenCalledOnce()
  })

  it("preserves positional arguments and the close handle when inline status owns the announcement", async () => {
    const { result } = renderHook(useAntdMessage, { wrapper: Providers })
    const onClose = vi.fn()
    const closed = vi.fn()
    const options = { key: "undo-result", content: "Note restored", announcement: "" }
    let toast!: ReturnType<typeof result.current.success>

    act(() => {
      toast = result.current.success(options, 0.05, onClose)
      toast.then(closed)
    })

    expect(await screen.findByText("Note restored")).toBeInTheDocument()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()

    await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
    await waitFor(() => expect(closed).toHaveBeenCalledOnce())

    // Closing from code no longer reports onClose, so check that the notice itself leaves.
    act(() => { toast = result.current.success({ content: "Second result", announcement: "" }, 0) })
    const notice = (await screen.findByText("Second result")).closest(".ant-message-notice")!
    act(() => toast())
    await waitFor(() => expect(notice.className).toContain("-leave"))
  })
})
