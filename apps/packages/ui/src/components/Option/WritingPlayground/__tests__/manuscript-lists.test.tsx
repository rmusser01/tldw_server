import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { expect, it, vi } from "vitest"
import { CharacterWorldTab } from "../CharacterWorldTab"
import { ConnectionWebModal } from "../modals/ConnectionWebModal"

const { request, graph } = vi.hoisted(() => ({
  request: vi.fn(),
  graph: Object.assign(vi.fn(() => ({ fit: vi.fn(), destroy: vi.fn() })), { use: vi.fn() })
}))
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ({
    ownerKey: "test-owner", verificationState: "ready",
    requestScope: { config: { serverUrl: "https://manuscript.test", authMode: "single-user" }, userId: null }
  })
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/store/writing-playground", () => ({
  useWritingPlaygroundStore: () => ({ activeProjectId: "project-1" })
}))
vi.mock("cytoscape", () => ({ default: graph }))

it("shows manuscript records from server lists in the plot view and relationship graph", async () => {
  const rows: Record<string, unknown[]> = {
    characters: [{ id: "a", name: "Ada" }, { id: "b", name: "Bo" }],
    "world-info": [{ id: "w", name: "Harbor", kind: "location" }],
    relationships: [{ id: "r", from_character_id: "a", to_character_id: "b", relationship_type: "sibling" }],
    "plot-lines": [{ id: "p", title: "The return", status: "active" }],
    "plot-holes": [{ id: "h", title: "Missing key", severity: "high" }]
  }
  request.mockImplementation(async ({ path }) => {
    const name = path.split("/").at(-1)
    if (!Object.hasOwn(rows, name)) throw new Error(`Unexpected manuscript request: ${path}`)
    return rows[name]
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <ConfigProvider theme={{ zeroRuntime: true, token: { motion: false } }}>
      <QueryClientProvider client={client}>
        <CharacterWorldTab isOnline />
        <ConnectionWebModal open onClose={() => {}} />
      </QueryClientProvider>
    </ConfigProvider>
  )
  expect(await screen.findByText("Ada")).toBeVisible()
  fireEvent.click(screen.getByText("World"))
  expect(await screen.findByText("Harbor")).toBeVisible()
  fireEvent.click(screen.getByText("Plot"))
  expect(await screen.findByText("The return")).toBeVisible()
  expect(await screen.findByText("Missing key")).toBeVisible()
  await waitFor(() => expect(graph).toHaveBeenCalledWith(expect.objectContaining({
    elements: expect.arrayContaining([
      { data: { id: "char-a", label: "Ada", type: "character" } },
      { data: { id: "char-b", label: "Bo", type: "character" } },
      { data: { id: "world-w", label: "Harbor", type: "location" } },
      { data: { id: "rel-r", source: "char-a", target: "char-b", type: "sibling" } }
    ])
  })))
})
