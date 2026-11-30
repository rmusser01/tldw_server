// @vitest-environment jsdom
import { StrictMode } from "react"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { App, ConfigProvider } from "antd"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { BgRequestInit } from "@/services/background-proxy"
import type { Board } from "@/types/kanban"
import { KanbanPlayground } from "../index"
import { ArchivedItemsDrawer } from "../ArchivedItemsDrawer"
import { KanbanScopeProvider } from "../KanbanScope"

const { request, ownerConfig } = vi.hoisted(() => ({
  ownerConfig: {
    serverUrl: "https://kanban.test",
    authMode: "single-user" as const,
    apiKey: "test-fixture"
  },
  request: vi.fn<(init: BgRequestInit) => Promise<unknown>>()
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: ownerConfig,
    authorityLoading: false
  })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("@dnd-kit/react", () => ({
  DragDropProvider: ({ children }: { children: React.ReactNode }) => children,
  DragOverlay: () => null
}))
vi.mock("@dnd-kit/react/sortable", () => ({ useSortable: () => ({ ref: vi.fn() }) }))

const boards: Board[] = []
let failure: (url: URL) => number | undefined
let queryClient: QueryClient

function makeBoard(id: number, archived = false): Board {
  return {
    id,
    uuid: String(id),
    name: `Project ${id}`,
    user_id: "1",
    client_id: String(id),
    created_at: "2026-11-01",
    updated_at: "2026-11-01",
    archived,
    deleted: false,
    version: 1
  }
}

function openWorkspace(content = <KanbanPlayground />, strict = false) {
  const workspace = (
    <QueryClientProvider client={queryClient}>
      <ConfigProvider theme={{ token: { motion: false } }}>
        <App>{content}</App>
      </ConfigProvider>
    </QueryClientProvider>
  )
  render(strict ? <StrictMode>{workspace}</StrictMode> : workspace)
}

async function keyboardClick(name: string) {
  const button =
    screen.queryByLabelText<HTMLButtonElement>(name, { selector: "button" }) ??
    (await screen.findByText(name)).closest("button")!
  expect(button).toHaveRole("button")
  button.focus()
  expect(button).toHaveFocus()
  await userEvent.keyboard("{Enter}")
}

const listRequests = () =>
  request.mock.calls
    .map(([init]) => new URL(init.path, "https://kanban.test"))
    .filter((url) => url.pathname.endsWith("/boards"))

beforeEach(() => {
  boards.length = 0
  failure = () => undefined
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockReset().mockImplementation(async ({ path }) => {
    const url = new URL(path, "https://kanban.test")
    const status = failure(url)
    if (status) throw Object.assign(new Error("Board fixture failure"), { status })
    if (url.pathname.endsWith("/boards")) {
      const q = url.searchParams
      const visible = boards.filter(
        (b) =>
          (q.has("archived_only") ? b.archived : q.has("include_archived") || !b.archived) &&
          b.name.toLowerCase().includes((q.get("name") || "").toLowerCase())
      )
      const limit = Number(q.get("limit") || 50),
        offset = Number(q.get("offset") || 0)
      return {
        boards: visible.slice(offset, offset + limit),
        pagination: {
          limit,
          offset,
          total: visible.length,
          has_more: offset + limit < visible.length
        }
      }
    }
    const id = Number(url.pathname.split("/")[5])
    const board = boards.find((b) => b.id === id)
    if (board && url.pathname.endsWith("/unarchive")) {
      board.archived = false
      return board
    }
    if (board && url.pathname.endsWith("/" + id)) return { ...board, lists: [] }
    throw new Error("Unexpected Kanban fixture path " + path)
  })
})
afterEach(() => {
  cleanup()
  queryClient.clear()
})

it("publishes the current board list on a StrictMode mount with its real owned client", async () => {
  boards.push(makeBoard(1))
  openWorkspace(<KanbanPlayground />, true)
  expect(await screen.findByText("Project 1", { selector: "h3" })).toBeVisible()
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it.each([
  [401, /sign in/i],
  [403, /request access/i]
] as const)(
  "announces list status %s without inviting first-time creation",
  async (status, guidance) => {
    failure = () => status
    openWorkspace()
    expect(await screen.findByRole("alert")).toHaveTextContent(guidance)
    expect(screen.queryByRole("button", { name: "Create Board" })).not.toBeInTheDocument()
  }
)

it("removes prior board rows and totals when a same-owner refresh is denied", async () => {
  boards.push(makeBoard(1))
  openWorkspace()
  await screen.findByText("Project 1", { selector: "h3" })
  failure = () => 403
  await keyboardClick("Refresh boards")
  expect(await screen.findByRole("alert")).toHaveTextContent(/request access/i)
  expect(screen.queryByText("Project 1", { selector: "h3" })).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Create Board" })).not.toBeInTheDocument()
})

it("withdraws first-time creation if refreshing an empty workspace fails", async () => {
  openWorkspace()
  await screen.findByRole("button", { name: "Create Board" })
  failure = () => 503
  await keyboardClick("Refresh boards")
  await screen.findByRole("alert")
  expect(screen.queryByRole("button", { name: "Create Board" })).not.toBeInTheDocument()
})

it("retries a failed gallery with the keyboard and offers creation after confirmed empty", async () => {
  failure = () => 503
  openWorkspace()
  expect(await screen.findByRole("alert")).toHaveTextContent(/boards/i)
  failure = () => undefined
  await keyboardClick("Retry loading boards")
  await screen.findByRole("button", { name: "Create Board" })
  expect(listRequests()).toHaveLength(2)
})

it.each([404, 503])(
  "announces detail status %s and recovers using the keyboard",
  async (status) => {
    boards.push(makeBoard(1))
    failure = (url) => (url.pathname.endsWith("/1") ? status : undefined)
    openWorkspace()
    fireEvent.click(await screen.findByRole("button", { name: /Project 1/ }))
    const alert = await screen.findByRole("alert")
    if (status === 404) {
      expect(alert).toHaveTextContent(/board.*not found/i)
      await keyboardClick("Back to boards")
      await screen.findByRole("button", { name: /Project 1/ })
      expect(screen.getByRole("combobox", { name: "Select a board" })).toHaveFocus()
    } else {
      expect(alert).toHaveTextContent(/board/i)
      failure = () => undefined
      await keyboardClick("Retry loading board")
      await screen.findByRole("heading", { level: 2, name: "Project 1" })
    }
  }
)

it("pages gallery and selector, retains the successful page on failure and keeps an open detail while browsing", async () => {
  boards.push(...Array.from({ length: 101 }, (_, i) => makeBoard(i + 1)))
  failure = (url) => (url.searchParams.get("offset") === "100" ? 503 : undefined)
  openWorkspace()
  await screen.findByText("Project 100", { selector: "h3" })
  expect(screen.getByText("Boards 1–100 of 101")).toBeVisible()
  expect(screen.getByTitle("101")).toBeVisible()
  expect(listRequests()).toHaveLength(1)
  await keyboardClick("Next board page")
  await screen.findByRole("alert")
  expect(screen.getByText("Project 100", { selector: "h3" })).toBeVisible()
  failure = () => undefined
  await keyboardClick("Retry loading boards")
  await screen.findByText("Project 101", { selector: "h3" })
  expect(screen.queryByText("Project 100", { selector: "h3" })).not.toBeInTheDocument()
  const select = screen.getByRole("combobox", { name: "Select a board" })
  fireEvent.mouseDown(select)
  await screen.findByRole("option", { name: "Project 101" })
  fireEvent.click(screen.getByText("Project 101", { selector: ".ant-select-item-option-content" }))
  await screen.findByRole("heading", { level: 2, name: "Project 101" })
  await keyboardClick("Previous board page")
  expect(await screen.findByText("Boards 1–100 of 101")).toBeVisible()
  expect(screen.getByRole("heading", { level: 2, name: "Project 101" })).toBeVisible()
  expect(listRequests().map((url) => Number(url.searchParams.get("offset")))).toEqual([0, 100, 100])
})

it("searches across board pages on submission and distinguishes no matches from an empty workspace", async () => {
  boards.push(...Array.from({ length: 101 }, (_, i) => makeBoard(i + 1)))
  openWorkspace()
  await screen.findByText("Project 100", { selector: "h3" })
  const search = screen.getByRole("searchbox", { name: "Search boards by name" })
  fireEvent.change(search, { target: { value: "Project 101" } })
  expect(listRequests()).toHaveLength(1)
  search.focus()
  await userEvent.keyboard("{Enter}")
  await screen.findByText("Project 101", { selector: "h3" })
  expect(screen.queryByText("Project 100", { selector: "h3" })).not.toBeInTheDocument()
  fireEvent.change(search, { target: { value: "Unknown board" } })
  await userEvent.keyboard("{Enter}")
  await screen.findByText(/no boards match/i)
  expect(screen.queryByRole("button", { name: "Create Board" })).not.toBeInTheDocument()
  expect(listRequests().map((url) => url.searchParams.get("name"))).toEqual([
    null,
    "Project 101",
    "Unknown board"
  ])
})

it("pages only archived boards and restores an older record beyond 200 active boards and the first archive page", async () => {
  boards.push(...Array.from({ length: 252 }, (_, i) => makeBoard(i + 1, i >= 201)))
  openWorkspace(
    <KanbanScopeProvider config={ownerConfig}>
      <ArchivedItemsDrawer open onClose={() => {}} />
    </KanbanScopeProvider>
  )
  const drawer = (await screen.findByText("Project 202")).closest<HTMLElement>('[role="dialog"]')!
  expect(within(drawer).queryByText("Project 1")).not.toBeInTheDocument()
  failure = (url) => (url.searchParams.get("offset") === "50" ? 503 : undefined)
  await keyboardClick("Next archived board page")
  await within(drawer).findByRole("alert")
  expect(within(drawer).getByText("Project 202")).toBeVisible()
  failure = () => undefined
  await keyboardClick("Retry loading archived boards")
  await within(drawer).findByText("Project 252")
  expect(within(drawer).queryByText("Project 202")).not.toBeInTheDocument()
  fireEvent.click(within(drawer).getByRole("button", { name: "Restore" }))
  await waitFor(() => expect(boards[251].archived).toBe(false))
  await waitFor(() => expect(within(drawer).queryByText("Project 252")).not.toBeInTheDocument())
  await within(drawer).findByText("Project 202")
  expect(
    listRequests()
      .filter((url) => url.searchParams.has("archived_only"))
      .every((url) => url.searchParams.get("limit") === "50")
  ).toBe(true)
}, 15_000)
