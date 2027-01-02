import { act, render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { KnowledgeNoteHistory } from "../KnowledgeNoteHistory"

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))

it("explains recorded libraries and warnings without reading out internal identifiers", async () => {
  const user = userEvent.setup()
  render(<KnowledgeNoteHistory note={{
    knowledge_provenance_state: "active",
    knowledge_provenance: {
      origin: "knowledge_qa",
      scope: { sources: ["media_db", "notes", "world_books", "future_collection"] },
      trust_reason_codes: ["missing_citations", "future_warning", "another_warning"]
    }
  }} />)
  await user.click(screen.getByText("Original source history"))
  const region = screen.getByRole("region", { name: "Original source history" })
  expect(region).toHaveTextContent("Library sources: Documents & Media, Notes, World Books, Other library")
  expect(region).toHaveTextContent("Generated answer is missing citations that map to returned sources.")
  expect(within(region).getAllByText("Notes could not interpret all the recorded warnings.")).toHaveLength(1)
  expect(region).not.toHaveTextContent(/media_db|world_books|future_|another_warning/)
})

it("lets keyboard users focus the named history scroll region while references remain inert", async () => {
  const user = userEvent.setup()
  render(<KnowledgeNoteHistory note={{
    knowledge_provenance_state: "active",
    knowledge_provenance: {
      origin: "knowledge_qa",
      question: "Original question",
      sources: [{ originalId: "source-1", mediaId: null, title: "Original source", type: "text", sourceType: "notes", excerpt: "Retained evidence. ".repeat(100), url: "https://example.com/inert" }],
    },
  }} />)
  await user.click(screen.getByText("Original source history"))
  const region = screen.getByRole("region", { name: "Original source history" })
  await user.tab()
  expect(region).toHaveFocus()
  expect(within(region).getByText("https://example.com/inert")).toHaveClass("font-mono", "text-caption")
  expect(within(region).getByRole("button", { name: "Copy URL" })).toHaveClass("text-control")
  expect(within(region).queryByRole("link")).not.toBeInTheDocument()
})

const history = (...urls: string[]) => (
  <KnowledgeNoteHistory note={{
    knowledge_provenance_state: "active",
    knowledge_provenance: {
      origin: "knowledge_qa",
      sources: urls.map((url, index) => ({
        originalId: String(index), mediaId: null, title: "Source " + index,
        type: "text", sourceType: "notes", excerpt: "Evidence", url
      }))
    }
  }} />
)

it.each(["missing", "denied"])("reports %s clipboard access and supports keyboard retry", async (mode) => {
  const user = userEvent.setup()
  const url = "https://example.com/one"
  render(history(url, url))
  await user.click(screen.getByText("Original source history"))
  const [first, second] = screen.getAllByRole("button", { name: "Copy URL" })
  const original = Object.getOwnPropertyDescriptor(navigator, "clipboard")!
  const writeText = vi.fn().mockRejectedValue(new Error("Denied"))
  try {
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: mode === "missing" ? undefined : { writeText } })
    first.focus()
    await user.keyboard("{Enter}")
    expect(screen.getByText("Couldn't copy")).toBeVisible()
    expect(screen.getByText(/Select the text/)).toBeVisible()
    expect(first).toHaveFocus()
    writeText.mockResolvedValue(undefined)
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
    await user.keyboard(" ")
    expect(writeText).toHaveBeenLastCalledWith(url)
    const statuses = screen.getAllByRole("status")
    expect(statuses[0]).toHaveTextContent(/^Copied$/)
    expect(statuses[1]).toBeEmptyDOMElement()
    expect(first).toHaveFocus()
    expect(second).toHaveAccessibleName("Copy URL")
  } finally {
    Object.defineProperty(navigator, "clipboard", original)
  }
})

it("ignores a pending write after a reference changes", async () => {
  const user = userEvent.setup()
  let finish!: () => void
  const write = vi.spyOn(navigator.clipboard, "writeText").mockReturnValue(new Promise<void>(resolve => { finish = resolve }))
  try {
    const { rerender } = render(history("https://example.com/one"))
    await user.click(screen.getByText("Original source history"))
    await user.click(screen.getByRole("button", { name: "Copy URL" }))
    rerender(history("https://example.com/two"))
    await act(async () => finish())
    expect(screen.getByRole("status")).toBeEmptyDOMElement()
    expect(screen.getByRole("button", { name: "Copy URL" })).toHaveFocus()
  } finally {
    write.mockRestore()
  }
})
