import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"
import { KnowledgeNoteHistory } from "../KnowledgeNoteHistory"

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))

it("lets keyboard users focus the named history scroll region while references remain inert", async () => {
  const user = userEvent.setup()
  render(<MemoryRouter><KnowledgeNoteHistory note={{
    knowledge_provenance_state: "active",
    knowledge_provenance: {
      origin: "knowledge_qa",
      question: "Original question",
      sources: [{ originalId: "source-1", mediaId: null, title: "Original source", type: "text", sourceType: "notes", excerpt: "Retained evidence. ".repeat(100), url: "https://example.com/inert" }],
    },
  }} /></MemoryRouter>)
  await user.click(screen.getByText("Original source history"))
  const region = screen.getByRole("region", { name: "Original source history" })
  await user.tab()
  expect(region).toHaveFocus()
  expect(within(region).getByText("https://example.com/inert")).toBeInTheDocument()
  expect(within(region).queryByRole("link")).not.toBeInTheDocument()
})

const renderSource = async (source: Record<string, unknown>) => {
  const user = userEvent.setup()
  render(<MemoryRouter><KnowledgeNoteHistory note={{
    knowledge_provenance_state: "active",
    knowledge_provenance: {
      origin: "knowledge_qa",
      question: "Q",
      sources: [{ originalId: "s", mediaId: null, title: "Paper", type: "text", sourceType: "media_db", excerpt: "E", url: null, ...source }],
    },
  }} /></MemoryRouter>)
  await user.click(screen.getByText("Original source history"))
  return screen.getByRole("region", { name: "Original source history" })
}

it("shows the page and opens a page-specific source in the document workspace", async () => {
  const region = await renderSource({ mediaId: 12, pageNumber: 4, url: "https://example.com/x" })
  expect(within(region).getByText(/p\. 4/)).toBeInTheDocument()
  const links = within(region).getAllByRole("link")
  expect(links).toHaveLength(1)
  expect(links[0]).toHaveAccessibleName("Open source: Paper")
  expect(links[0]).toHaveAttribute("href", "/document-workspace?open=12&page=4")
})

it("opens a source without a page in the media view", async () => {
  const region = await renderSource({ mediaId: 12 })
  expect(within(region).getByRole("link")).toHaveAttribute("href", "/media?id=12")
  expect(within(region).queryByText(/p\. /)).not.toBeInTheDocument()
})

it("keeps url-only sources link-free", async () => {
  const region = await renderSource({ url: "https://example.com/x" })
  expect(within(region).queryByRole("link")).not.toBeInTheDocument()
})
