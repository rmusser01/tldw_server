import type { ReactNode } from "react"
import { act, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { useWorkspaceStore } from "@/store/workspace"
import { serverWorkspaceMetadata } from "@/store/__tests__/workspace-activation.fixtures"
import { buildResearchWorkspaceServerSourceSignature, type LocalWorkspaceState, type ServerWorkspaceCache } from "@/store/workspace-api"
import OptionChat from "../option-chat"
import OptionChatWorkspace from "../option-chat-workspace"

const io = vi.hoisted(() => ({
  resolveScope: vi.fn(),
  getWorkspace: vi.fn(),
  getWorkspaceSources: vi.fn(),
  getWorkspaceArtifacts: vi.fn(),
  getWorkspaceNotes: vi.fn(),
  install: vi.fn(),
  initialize: vi.fn(),
  setRouteContext: vi.fn()
}))

vi.mock("@/store/workspace", async () => {
  const { create } = await import("zustand")
  const store = create(() => ({
    storeHydrated: true,
    workspaceId: "outgoing",
    workspaceSnapshots: {},
    serverWorkspace: null as ServerWorkspaceCache | null | undefined,
    initializeWorkspace: io.initialize,
    installServerWorkspace: io.install
  }))
  return { useWorkspaceStore: store }
})
vi.mock("@/store/chat-surface-coordinator", () => ({
  useChatSurfaceCoordinatorStore: (select: (state: typeof io) => unknown) => select(io)
}))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({ isConnected: true, phase: "connected" })
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: io }))
vi.mock("@/services/service-prompts", () => ({ resolveServicePromptScope: io.resolveScope }))
vi.mock("@/services/chat-account-boundary", () => ({ watchChatAccountChanges: () => () => {} }))
vi.mock("@/services/workspace-artifact-persistence", () => ({ rememberCanonicalArtifactWorkspace: vi.fn() }))
vi.mock("@/components/Option/ResearchWorkspace/workspace-server-restore", () => ({
  hydrateCanonicalWorkspaceCapturePins: vi.fn(),
  hydrateCanonicalWorkspaceNote: vi.fn()
}))
vi.mock("@/components/Common/RouteErrorBoundary", () => ({
  RouteErrorBoundary: ({ children }: { children: ReactNode }) => children
}))
vi.mock("@/components/Option/Playground/Playground", () => ({ Playground: () => <div data-testid="playground" /> }))
vi.mock("@/components/Option/ChatWorkspace/ChatWorkspaceConsole", () => ({
  ChatWorkspaceConsole: ({ workspaceId }: { workspaceId: string }) => <div data-testid="chat-workspace-console">{workspaceId}</div>
}))

const scope = { scopeKey: "owner-a", config: { serverUrl: "https://workspace.test", authMode: "multi-user" }, userId: 42 }
const target = serverWorkspaceMetadata.id
const alias = `/chat-workspace?workspace=${target}&chatId=chat-1&tag=a&tag=b&mode=agent`
const canonical = `/chat?workspace=${target}&chatId=chat-1&tag=a&tag=b&mode=workspace`

function LocationProbe() {
  const { pathname, search } = useLocation()
  return <output aria-label="Current route">{pathname + search}</output>
}

function open(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <LocationProbe />
      <Routes>
        <Route path="/chat-workspace" element={<OptionChatWorkspace />} />
        <Route path="/chat" element={<OptionChat />} />
      </Routes>
    </MemoryRouter>
  )
}

function deferNotes() {
  let finish!: (notes: unknown[]) => void
  const notes = new Promise<unknown[]>(resolve => { finish = resolve })
  io.getWorkspaceNotes.mockReturnValue(notes)
  return () => finish([])
}

beforeEach(() => {
  vi.resetAllMocks()
  useWorkspaceStore.setState({ workspaceId: "outgoing", serverWorkspace: null })
  io.resolveScope.mockResolvedValue(scope)
  io.getWorkspace.mockResolvedValue(serverWorkspaceMetadata)
  io.getWorkspaceSources.mockResolvedValue([])
  io.getWorkspaceArtifacts.mockResolvedValue([])
  io.getWorkspaceNotes.mockResolvedValue([])
  io.install.mockImplementation((workspace: LocalWorkspaceState, { scopeKey }: { scopeKey: string }) => {
    if (!workspace.metadata) return false
    useWorkspaceStore.setState({
      workspaceId: workspace.id,
      serverWorkspace: {
        scopeKey,
        sourceSignature: buildResearchWorkspaceServerSourceSignature(workspace.sources),
        selectedSourceSignature: workspace.selectedSourceIds.join("|"),
        metadata: workspace.metadata,
        notes: workspace.notes
      }
    })
    return true
  })
})

it("keeps the shell's single main landmark while redirecting to workspace chat", () => {
  // Keep the redirect mounted so we can inspect it before the destination replaces it.
  render(
    <MemoryRouter initialEntries={[alias]}>
      <LocationProbe />
      <main id="main-content">
        <OptionChatWorkspace />
      </main>
    </MemoryRouter>
  )

  expect(screen.getAllByRole("main")).toHaveLength(1)
  expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Opening Chat Workspace")
  expect(screen.getByLabelText("Current route")).toHaveTextContent(canonical)
})

it.each([null, undefined])("redirects to the requested workspace and waits for canonical activation (%j snapshot)", async (serverWorkspace) => {
  useWorkspaceStore.setState({ serverWorkspace })
  const finish = deferNotes()
  open(alias)

  expect(screen.getByLabelText("Current route")).toHaveTextContent(canonical)
  expect(await screen.findByTestId("research-workspace-route-pending")).toBeVisible()
  await waitFor(() => expect(io.getWorkspaceNotes).toHaveBeenCalledWith(target, expect.objectContaining({
    requestScope: { config: scope.config, userId: scope.userId }
  })))
  expect(screen.queryByTestId("playground")).not.toBeInTheDocument()
  expect(screen.queryByTestId("chat-workspace-console")).not.toBeInTheDocument()
  expect(io.install).not.toHaveBeenCalled()

  await act(async () => finish())
  expect(await screen.findByTestId("chat-workspace-console")).toHaveTextContent(target)
  expect(io.install).toHaveBeenCalledTimes(1)
  expect(io.initialize).not.toHaveBeenCalled()
})

it("does not open workspace chat if the verified account changes during activation", async () => {
  const finish = deferNotes()
  open(canonical)
  await waitFor(() => expect(io.getWorkspaceNotes).toHaveBeenCalled())
  io.resolveScope.mockResolvedValue({ ...scope, scopeKey: "owner-b", userId: 43 })

  await act(async () => finish())
  expect(await screen.findByRole("alert")).toHaveTextContent("This workspace isn't available")
  expect(screen.queryByTestId("chat-workspace-console")).not.toBeInTheDocument()
  expect(io.install).not.toHaveBeenCalled()
})

it("does not activate an ambiguous workspace address", async () => {
  open(`/chat-workspace?workspace=${target}&workspace=other`)
  expect(await screen.findByRole("alert")).toBeVisible()
  expect(screen.queryByTestId("playground")).not.toBeInTheDocument()
  expect(io.resolveScope).not.toHaveBeenCalled()
})

it.each([
  ["/chat-workspace", "/chat?mode=agent"],
  ["/chat", "/chat"],
  [`/chat?mode=agent&workspace=${target}`, `/chat?mode=agent&workspace=${target}`]
])("keeps %s on Playground without workspace activation", (entry, expected) => {
  open(entry)
  expect(screen.getByLabelText("Current route")).toHaveTextContent(expected)
  expect(screen.getByTestId("playground")).toBeVisible()
  expect(io.resolveScope).not.toHaveBeenCalled()
})
