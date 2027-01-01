import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, expect, it, vi } from "vitest"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { ViewerToolbar } from "../ViewerToolbar"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("../TTSPanel", () => ({ TTSPanel: () => null }))

const originalWidth = window.innerWidth

afterEach(() => {
  window.innerWidth = originalWidth
  useDocumentWorkspaceStore.getState().reset()
})

it.each([390, 767, 768])("operates EPUB settings and returns focus to the trigger at %ipx", async width => {
  window.innerWidth = width
  const user = userEvent.setup()
  render(<ViewerToolbar
    documentType="epub" currentPage={1} totalPages={8} zoomLevel={100} viewMode="single"
    onPageChange={vi.fn()} onZoomChange={vi.fn()} onViewModeChange={vi.fn()}
    onPreviousPage={vi.fn()} onNextPage={vi.fn()}
  />)
  const trigger = screen.getByRole("button", { name: "Reader Settings" })
  trigger.focus()
  await user.keyboard("{Enter}")
  const panel = await screen.findByRole("dialog", { name: "Reader Settings" })
  await waitFor(() => expect(document.activeElement?.closest('[role="dialog"]')).toBe(panel))

  await user.click(within(panel).getByText("Dark"))
  const increase = within(panel).getByRole("button", { name: "Increase font size" })
  increase.focus()
  await user.keyboard(" ")
  expect(panel).toHaveTextContent("110%")
  expect(useDocumentWorkspaceStore.getState()).toMatchObject({ epubFontSize: 110, epubTheme: "dark" })

  await user.keyboard("{Escape}")
  await waitFor(() => expect(trigger).toHaveAttribute("aria-expanded", "false"))
  expect(trigger).toHaveFocus()
})
