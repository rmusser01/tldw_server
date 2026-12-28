import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { pressEnter } from "@/test-utils/pressEnter"
import { beforeEach, expect, it, vi } from "vitest"
import { HomePromptLibrary } from "../HomePromptLibrary"

const { page, detail, write } = vi.hoisted(() => ({
  page: vi.fn(),
  detail: vi.fn(),
  write: vi.fn()
}))
vi.mock("@/services/server-prompt-library", () => ({
  getServerPromptDetail: detail,
  getServerPromptPage: page
}))
vi.mock("@/services/prompts-api", () => ({ updateLibraryPromptServer: write }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_: string, options: { defaultValue: string }) => options.defaultValue
  })
}))

const uid = "a44c5020-7832-4d4c-b153-4cc564fad353"
const plain = {
  id: 5,
  uuid: uid,
  artifact_type: "prompt",
  prompt_format: "legacy",
  name: "Notebook",
  version: 7,
  author: null,
  details: null,
  system_prompt: null,
  user_prompt: "",
  keywords: ["Field"]
}
function mount(owner = "alice") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const tree = (user: string | null) => (
    <QueryClientProvider client={client}>
      <HomePromptLibrary ownerId={user} online />
    </QueryClientProvider>
  )
  const view = render(tree(owner))
  return { switchTo: (user: string | null) => view.rerender(tree(user)) }
}
beforeEach(() => {
  vi.resetAllMocks()
  page.mockResolvedValue({ items: [plain], total: 1, hasMore: false })
  detail.mockResolvedValue(plain)
  write.mockResolvedValue({ ...plain, version: 8 })
})

it("opens native UUIDs from the home list and sends only changed fields with the observed version and account", async () => {
  mount()
  fireEvent.click(await screen.findByRole("button", { name: /Notebook/ }))
  const system = await screen.findByRole("textbox", { name: "System prompt" })
  expect(detail).toHaveBeenCalledWith(uid, "alice")
  expect(system).toHaveAttribute("placeholder", "Unset")
  expect(screen.getByRole("textbox", { name: "User prompt" })).not.toHaveAttribute("placeholder")
  fireEvent.change(system, { target: { value: "New instructions" } })
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
  await waitFor(() =>
    expect(write).toHaveBeenCalledWith(
      uid,
      { system_prompt: "New instructions", expected_version: 7 },
      "alice"
    )
  )
  await screen.findByText("Saved to the home library.")
})

it("replaces keywords against the membership visible when the prompt was opened", async () => {
  mount()
  fireEvent.click(await screen.findByRole("button", { name: /Notebook/ }))
  const words = await screen.findByRole("combobox", { name: "Keywords" })
  await userEvent.type(words, "New")
  pressEnter(words)
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
  await waitFor(() =>
    expect(write).toHaveBeenCalledWith(
      uid,
      {
        keywords: ["Field", "New"],
        expected_version: 7,
        expected_keywords: ["Field"]
      },
      "alice"
    )
  )
})

it("keeps a stored v1 definition attached to a legacy-tagged prompt", async () => {
  detail.mockResolvedValue({ ...plain, prompt_schema_version: 1, prompt_definition: { blocks: [] } })
  mount()
  fireEvent.click(await screen.findByRole("button", { name: /Notebook/ }))
  expect(await screen.findByRole("textbox", { name: "User prompt" })).toHaveAttribute("readonly")
  expect(screen.getByRole("textbox", { name: "Details" })).not.toHaveAttribute("readonly")
  expect(screen.getByText("Stored definition")).toBeInTheDocument()
})

it("preserves a foreign recipe exactly, keeps both compatibility lanes read-only and retains edits after a conflict", async () => {
  detail.mockResolvedValue({
    ...plain,
    artifact_type: "recipe",
    prompt_format: "structured",
    compatibility_only: true,
    stored_definition_text: '{ "source" : "Chatbook" }',
    system_prompt: "System",
    user_prompt: "User"
  })
  write.mockRejectedValue(new Error("The prompt changed."))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: /Notebook/ }))
  expect(await screen.findByRole("textbox", { name: "System prompt" })).toHaveAttribute("readonly")
  expect(screen.getByRole("textbox", { name: "User prompt" })).toHaveAttribute("readonly")
  expect(screen.getByText('{ "source" : "Chatbook" }', { exact: false })).toBeInTheDocument()
  fireEvent.change(screen.getByRole("textbox", { name: "Author" }), {
    target: { value: "Field team" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("The prompt changed.")
  expect(screen.getByRole("textbox", { name: "Author" })).toHaveValue("Field team")
  expect(write).toHaveBeenCalledWith(
    uid,
    { author: "Field team", expected_version: 7 },
    "alice"
  )
})

it("retires the opened prompt and its pending data when the account changes", async () => {
  let finish: (row: typeof plain) => void = () => {}
  detail.mockImplementation(
    () =>
      new Promise((resolve) => {
        finish = resolve
      })
  )
  page.mockImplementation(async (_page, _count, options) => ({
    items: options.expectedOwnerId === "alice" ? [plain] : [],
    hasMore: false,
    total: 0
  }))
  const view = mount()
  fireEvent.click(await screen.findByRole("button", { name: /Notebook/ }))
  await waitFor(() => expect(detail).toHaveBeenCalledWith(uid, "alice"))
  view.switchTo("bob")
  finish(plain)
  expect(await screen.findByText("No saved prompts or recipes on this page.")).toBeInTheDocument()
  expect(screen.queryByRole("textbox", { name: "Name" })).not.toBeInTheDocument()
  view.switchTo(null)
  expect(await screen.findByText(/Connect to your server/)).toBeInTheDocument()
  expect(write).not.toHaveBeenCalled()
})
