import { act, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import {
  afterAll,
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi
} from "vitest"
import type { PdfDocumentProxy } from "@/hooks/document-workspace/usePdfSearch"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { PdfSearch } from "../PdfSearch"

vi.mock("@/design-system", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/design-system")>()),
  UNAVAILABLE_STATE_LABEL: "Registry unavailable"
}))

const originalStore = useDocumentWorkspaceStore.getState()
const originalScroll = Object.getOwnPropertyDescriptor(
  HTMLElement.prototype,
  "scrollIntoView"
)
const scrolled = vi.fn()
let textLayers: HTMLDivElement

async function renderFind(pages: string[][]) {
  const documentProxy = {
    numPages: pages.length,
    getPage: async (page: number) => ({
      getTextContent: async () => ({
        items: pages[page - 1].map((str) => ({ str, transform: [] }))
      })
    })
  } as unknown as PdfDocumentProxy
  const { container } = render(
    <PdfSearch pdfDocumentRef={{ current: documentProxy }} />
  )
  await waitFor(() => expect(container.querySelector(".ant-spin")).toBeNull())
  return screen.getByRole("textbox")
}

const active = () =>
  textLayers.querySelector<HTMLElement>(".pdf-search-match-active")

function activeOffset(item: HTMLElement) {
  const target = active()!
  expect(item).toContainElement(target)
  const prefix = document.createRange()
  prefix.selectNodeContents(item)
  prefix.setEndBefore(target)
  return prefix.toString().length
}

beforeEach(() => {
  useDocumentWorkspaceStore.setState({
    searchOpen: true,
    searchQuery: "",
    searchResults: [],
    activeSearchIndex: 0,
    searchMatchCase: false,
    searchWordBoundary: true
  })
  textLayers = document.createElement("div")
  document.body.append(textLayers)
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
    configurable: true,
    value: scrolled
  })
  scrolled.mockClear()
})

afterEach(() => {
  textLayers.remove()
  act(() => useDocumentWorkspaceStore.setState(originalStore, true))
})

afterAll(() => {
  if (originalScroll)
    Object.defineProperty(
      HTMLElement.prototype,
      "scrollIntoView",
      originalScroll
    )
  else Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView")
})

describe("PDF Find occurrences", () => {
  it("uses the shared Unavailable label when indexing fails", async () => {
    const documentProxy = {
      numPages: 1,
      getPage: vi.fn().mockRejectedValue(new Error("Unreadable test PDF"))
    } as unknown as PdfDocumentProxy
    render(<PdfSearch pdfDocumentRef={{ current: documentProxy }} />)

    const label = await screen.findByText("Registry unavailable")
    expect(label).toBeVisible()
    expect(label).toHaveAttribute(
      "title",
      "Could not index this PDF. Close and reopen search to retry."
    )
  })

  it("moves the active match and scroll destination across items, characters and pages by keyboard", async () => {
    const user = userEvent.setup()
    textLayers.innerHTML = `<div data-page-number="1"><div class="react-pdf__Page__textContent">
      <span role="presentation">Cat</span><br role="presentation">
      <span class="markedContent"><span role="presentation">catalog</span><span role="presentation" id="repeated">cat and cat</span></span>
      </div></div><div data-page-number="2"><div class="react-pdf__Page__textContent"><span role="presentation">cat</span></div></div>`
    const input = await renderFind([
      ["Cat", "", "catalog", "cat and cat"],
      ["cat"]
    ])
    await user.click(input)
    await user.paste("cat")
    await screen.findByText("1 / 4")
    expect(active()?.textContent).toBe("Cat")
    const repeated = textLayers.querySelector<HTMLElement>("#repeated")!
    await user.click(screen.getByRole("textbox"))
    await user.keyboard("{Enter}")
    expect(screen.getByText("2 / 4")).toBeVisible()
    expect(activeOffset(repeated)).toBe(0)
    expect(active()?.textContent).toBe("cat")
    expect(scrolled.mock.contexts.at(-1)).toBe(active())
    await user.keyboard("{Enter}")
    expect(activeOffset(repeated)).toBe(8)
    expect(scrolled.mock.contexts.at(-1)).toBe(active())
    await user.keyboard("{Enter}")
    expect(active()?.closest("[data-page-number]")).toHaveAttribute(
      "data-page-number",
      "2"
    )
    await user.keyboard("{Shift>}{Enter}{/Shift}")
    expect(activeOffset(repeated)).toBe(8)
    await user.click(screen.getByRole("button", { name: /match case/i }))
    await screen.findByText("1 / 3")
    expect(activeOffset(repeated)).toBe(0)
    expect(repeated.textContent).toBe("cat and cat")
  })

  it("clears the visible count, highlights and navigation immediately after a search is emptied", async () => {
    const user = userEvent.setup()
    textLayers.innerHTML =
      '<div data-page-number="1"><div class="react-pdf__Page__textContent"><span>cat and cat</span></div></div>'
    const input = await renderFind([["cat and cat"]])
    await user.click(input)
    await user.paste("cat")
    await screen.findByText("1 / 2")
    await user.click(screen.getByRole("textbox"))
    await user.keyboard("{Enter}")
    await user.clear(screen.getByRole("textbox"))
    expect(screen.queryByText(/\d+ \/ \d+/)).toBeNull()
    expect(screen.getByRole("button", { name: /next/i })).toBeDisabled()
    expect(screen.getByRole("button", { name: /previous/i })).toBeDisabled()
    expect(textLayers.querySelector(".pdf-search-match")).toBeNull()
    expect(useDocumentWorkspaceStore.getState().activeSearchIndex).toBe(0)
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 350))
    })
    expect(useDocumentWorkspaceStore.getState().searchResults).toHaveLength(0)
    expect(
      textLayers.querySelector(".react-pdf__Page__textContent")?.textContent
    ).toBe("cat and cat")
  })

  it("highlights all rendered pieces of an indexed phrase that crosses text items", async () => {
    const user = userEvent.setup()
    textLayers.innerHTML =
      '<div data-page-number="1"><div class="react-pdf__Page__textContent"><span>blue</span><span>cat</span><span>blue catalog</span></div></div>'
    await user.click(await renderFind([["blue", "cat", "blue catalog"]]))
    await user.paste("blue cat")
    await screen.findByText("1 / 1")
    await waitFor(() =>
      expect(
        Array.from(
          textLayers.querySelectorAll(".pdf-search-match-active"),
          (el) => el.textContent
        )
      ).toEqual(["blue", "cat"])
    )
  })

  it("keeps keyboard focus while typing a multi-character query and clearing its count", async () => {
    const user = userEvent.setup()
    const input = await renderFind([["cat"]])
    await user.click(input)
    await user.keyboard("cat")
    expect(screen.getByRole("textbox")).toHaveValue("cat")
    expect(screen.getByRole("textbox")).toHaveFocus()
    await screen.findByText("1 / 1")
    await user.clear(screen.getByRole("textbox"))
    expect(screen.getByRole("textbox")).toHaveFocus()
  })
})
