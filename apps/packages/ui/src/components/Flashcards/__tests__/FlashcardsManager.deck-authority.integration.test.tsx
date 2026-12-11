import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useUpdateDeckMutation } from "../hooks/useFlashcardQueries"
import { FlashcardsManager } from "../FlashcardsManager"

const mocks = vi.hoisted(() => ({ request: vi.fn(), user: 1, resolveUser: vi.fn(), decks: [{ id: 7, name: "Alice private deck" }] as Array<{id: number; name: string}>, messages: { success: vi.fn(), warning: vi.fn(), error: vi.fn() } }))
vi.mock("@plasmohq/storage", async () => import("../../../../../../tldw-frontend/extension/shims/plasmo-storage"))
vi.mock("@/services/tldw/deployment-mode", () => ({ isHostedTldwDeployment: () => false }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {
  initialize: async () => {},
  ensureConfigForRequest: async () => JSON.parse(window.localStorage.getItem("tldwConfig") || "null")
} }))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: { getCurrentUser: (...args: unknown[]) => mocks.resolveUser(...args) } }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => mocks.request(...args), bgUpload: vi.fn() }))
vi.mock("@/services/prompt-studio", () => ({ getLlmProviders: async () => ({ providers: ["local"] }) }))
vi.mock("@/hooks/useAntdMessage", () => ({ useAntdMessage: () => mocks.messages }))
vi.mock("../hooks", async (original) => ({
  useDeleteDeckMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),

  ...await original<typeof import("../hooks")>(),
  useImportLimitsQuery: () => ({ data: null })
}))
vi.mock("../tabs", async () => ({
  ReviewTab: ({ reviewDeckId, onReviewDeckChange }: { reviewDeckId?: number | null; onReviewDeckChange: (id: number | undefined) => void }) => <div>
    <output data-testid="review-deck">{reviewDeckId ?? "all"}</output>
    <button onClick={() => onReviewDeckChange(12)}>Select live deck</button>
    <button onClick={() => onReviewDeckChange(undefined)}>Clear live deck</button>
  </div>,
  ManageTab: () => null,
  SchedulerTab: ({ onDirtyChange, discardSignal }: { onDirtyChange: (dirty: boolean) => void; discardSignal: number }) => <div>
    <button onClick={() => onDirtyChange(true)}>Edit scheduler</button>
    <output data-testid="scheduler-discard">{discardSignal}</output>
  </div>,
  TemplatesTab: () => null,
  ImportExportTab: (await import("../tabs/ImportExportTab")).ImportExportTab
}))
vi.mock("../components", () => ({
  DeckShareModal: () => null,
  StudyPacksLibraryPanel: () => null,
  SourceReviewPlansPanel: () => null,
 KeyboardShortcutsModal: () => null }))
vi.mock("../components/StudyPackCreateDrawer", () => ({ StudyPackCreateDrawer: () => null }))
vi.mock("../tabs/ImportExport/StudyPackPanel", () => ({ StudyPackPanel: () => null }))
vi.mock("../tabs/ImportExport/ImportPanel", () => ({ ImportPanel: () => null }))
vi.mock("../tabs/ImportExport/ExportPanel", () => ({ ExportPanel: () => null }))
vi.mock("../tabs/ImageOcclusionPanel", () => ({ ImageOcclusionPanel: () => null }))
vi.mock("@/hooks/useUndoNotification", () => ({ useUndoNotification: () => ({ showUndoNotification: vi.fn() }) }))
vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => true }))
vi.mock("@/hooks/useServerCapabilities", () => ({ useServerCapabilities: () => ({ capabilities: { hasFlashcards: true }, loading: false }) }))
vi.mock("wxt/browser", () => ({
  browser: {
    runtime: {},
    tabs: {},
    storage: {
      onChanged: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      }
    }
  }
}))
vi.mock("react-i18next", () => ({ useTranslation: () => ({
  t: (key: string, options?: string | Record<string, unknown>) => typeof options === "string" ? options : String(options?.defaultValue || key).replace(/\{\{(\w+)\}\}/g, (_match, name: string) => String(options?.[name] ?? ""))
}) }))

const tokenFor = (user: number) => `eyJhbGciOiJub25lIn0.${btoa(JSON.stringify({ sub: String(user) }))}.signature`
const setUser = (user: number, serverUrl = "https://server.test") => {
  mocks.user = user
  window.localStorage.setItem("tldwConfig", JSON.stringify({
    serverUrl, authMode: "multi-user", accessToken: tokenFor(user), refreshToken: `refresh-${user}`
  }))
  window.dispatchEvent(new Event("tldw:auth-credentials-changed"))
}

const clients: QueryClient[] = []
const Navigation = () => {
  const navigate = useNavigate()
  const update = useUpdateDeckMutation()
  return <><button onClick={() => update.mutate({ deckId: 7, update: { name: "Old Alice update", expected_version: 1 } })}>Legacy update</button><button onClick={() => navigate("/settings")}>Settings</button><button onClick={() => navigate(-1)}>Back</button>
    <button onClick={() => navigate("/flashcards?tab=review&deck_id=15")}>Open new Study link</button></>
}
const QuizLocation = () => {
  const location = useLocation()
  return <output data-testid="quiz-location">{location.pathname}{location.search}</output>
}
const mount = (initialEntry = "/flashcards?tab=create") => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  clients.push(client)
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={[initialEntry]}><Navigation /><Routes>
    <Route path="/settings" element={<div>Settings page</div>} />
    <Route path="/flashcards" element={<FlashcardsManager />} />
    <Route path="/quiz" element={<QuizLocation />} />
  </Routes></MemoryRouter></QueryClientProvider>)
  return client
}
const selectorIds = ["flashcards-generate-deck", "flashcards-occlusion-deck"]
const selectDeck = async (id: string, name = "Alice private deck") => {
  fireEvent.mouseDown((await screen.findByTestId(id)))
  await waitFor(() => {
    // AntD test mode reuses listbox IDs, and leaving popups remain mounted.
    const dropdowns = Array.from(document.querySelectorAll<HTMLElement>(".ant-select-dropdown:not(.ant-select-dropdown-hidden)"))
      .filter(element => element.style.pointerEvents !== "none")
    expect(dropdowns).toHaveLength(1)
    fireEvent.click(within(dropdowns[0]).getByText(name, { selector: ".ant-select-item-option-content" }))
  })
  await waitFor(() => expect(screen.getByTestId(id)).toHaveTextContent(name))
}

const refreshReviewCatalogue = (client: QueryClient) =>
  act(async () => { await client.invalidateQueries({ queryKey: ["flashcards:decks"] }) })

describe("Flashcards deck authority with the actual QueryClient", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    setUser(1)
    mocks.decks = [{ id: 7, name: "Alice private deck" }]
    mocks.resolveUser.mockImplementation(async () => ({ id: mocks.user, is_active: true }))
    mocks.request.mockImplementation(async ({ path, method }: { path: string; method?: string }) => {
      if (path.split("?")[0] === "/api/v1/flashcards/decks" && (!method || method === "GET")) {
        const params = new URL(path, "http://localhost").searchParams
        const offset = Number(params.get("offset") ?? 0)
        return mocks.decks.slice(offset, offset + Number(params.get("limit") ?? 100))
      }
      if (path.split("?")[0] === "/api/v1/flashcards") return { items: [], total: 0 }
      return {}
    })
  })
  afterEach(() => { clients.splice(0).forEach(client => client.clear()) })

  it("removes a confirmed missing review deck and keeps the quiz, attempt and workspace handoff", async () => {
    const survivor = { id: 12, name: "Remaining deck" }
    mocks.decks.push(survivor)
    const client = mount("/flashcards?tab=review&deck_id=7&quiz_id=21&attempt_id=88&include_workspace_items=1")
    const firstKey = ["flashcards:decks", { include_workspace_items: true }]
    await waitFor(() => expect(client.getQueryData(firstKey)).toHaveLength(2))
    expect(screen.getByTestId("review-deck")).toHaveTextContent("7")

    mocks.decks = [survivor]
    await refreshReviewCatalogue(client)
    await waitFor(() => expect(screen.getByTestId("review-deck")).toHaveTextContent("all"))
    fireEvent.click(screen.getByTestId("flashcards-to-quiz-cta"))
    expect(await screen.findByTestId("quiz-location")).toHaveTextContent(
      /^\/quiz\?tab=take&source=flashcards&start_quiz_id=21&highlight_quiz_id=21&source_attempt_id=88&include_workspace_items=1$/
    )
  })

  it("keeps an unresolved deep link through loading and failure, then lets a surviving deck replace it", async () => {
    let reject!: (error: Error) => void
    const original = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(input => input.path.startsWith("/api/v1/flashcards/decks")
      ? new Promise((_resolve, rejectRequest) => { reject = rejectRequest }) : original(input))
    const client = mount("/flashcards?tab=review&deck_id=7")
    await waitFor(() => expect(reject).toBeTypeOf("function"))
    expect(screen.getByTestId("review-deck")).toHaveTextContent("7")
    await act(async () => { reject(new Error("Catalogue temporarily unavailable")) })
    await waitFor(() => expect(client.getQueryState(["flashcards:decks", { include_workspace_items: true }])?.status).toBe("error"))
    expect(screen.getByTestId("flashcards-to-quiz-cta")).toBeEnabled()
    expect(screen.getByTestId("review-deck")).toHaveTextContent("7")

    mocks.decks = [{ id: 12, name: "Remaining deck" }]
    mocks.request.mockImplementation(original)
    await refreshReviewCatalogue(client)
    await waitFor(() => expect(screen.getByTestId("flashcards-to-quiz-cta")).toBeDisabled())
    fireEvent.click(screen.getByRole("button", { name: "Select live deck" }))
    fireEvent.click(screen.getByTestId("flashcards-to-quiz-cta"))
    expect(await screen.findByTestId("quiz-location")).toHaveTextContent(/^\/quiz\?tab=take&source=flashcards&deck_id=12(&include_workspace_items=1)?(&deck_name=Remaining\+deck)?$/)
  })

  it("checks beyond the first 100 decks before retiring a deep link from a full page", async () => {
    mocks.decks = Array.from({ length: 101 }, (_, i) => ({ id: i + 1, name: `Study deck ${i + 1}` }))
    const client = mount("/flashcards?tab=review&deck_id=101&include_workspace_items=1")
    const tailReads = () => mocks.request.mock.calls.filter(([input]) => {
      const url = new URL(input.path, "http://localhost")
      return url.pathname === "/api/v1/flashcards/decks" &&
        url.searchParams.get("offset") === "100" && url.searchParams.get("include_workspace_items") === "true"
    })
    await waitFor(() => expect(tailReads()).toHaveLength(1))
    await waitFor(() => expect(client.isFetching()).toBe(0))
    expect(screen.getByTestId("review-deck")).toHaveTextContent("101")
    expect(screen.getByTestId("flashcards-to-quiz-cta")).toBeEnabled()

    mocks.decks.pop()
    await refreshReviewCatalogue(client)
    await waitFor(() => expect(screen.getByTestId("review-deck")).toHaveTextContent("all"))
    expect(tailReads()).toHaveLength(2)
    expect(screen.getByTestId("flashcards-to-quiz-cta")).toBeDisabled()
  })

  it("keeps the Study deck cleared when the user explicitly chooses all decks", async () => {
    const client = mount("/flashcards?tab=review&deck_id=7")
    await waitFor(() => expect(client.getQueryData(["flashcards:decks", { include_workspace_items: true }])).toHaveLength(1))
    fireEvent.click(screen.getByRole("button", { name: "Clear live deck" }))
    expect(screen.getByTestId("review-deck")).toHaveTextContent("all")
    expect(screen.getByTestId("flashcards-to-quiz-cta")).toBeDisabled()
  })

  it("verifies a different incoming Study link against a new catalogue", async () => {
    const client = mount("/flashcards?tab=review&deck_id=7")
    const firstKey = ["flashcards:decks", { include_workspace_items: true }]
    await waitFor(() => expect(client.getQueryData(firstKey)).toHaveLength(1))
    mocks.decks = [...mocks.decks, { id: 15, name: "Newly available deck" }]
    fireEvent.click(screen.getByRole("button", { name: "Open new Study link" }))
    await waitFor(() => expect(client.getQueryData(firstKey)).toHaveLength(2))
    expect(screen.getByTestId("review-deck")).toHaveTextContent("15")
    fireEvent.click(screen.getByTestId("flashcards-to-quiz-cta"))
    expect(await screen.findByTestId("quiz-location")).toHaveTextContent(/^\/quiz\?tab=take&source=flashcards&deck_id=15(&include_workspace_items=1)?(&deck_name=Newly\+available\+deck)?$/)
  })

  it("retires a pending later page when the user chooses a visible deck", async () => {
    mocks.decks = Array.from({ length: 100 }, (_, i) => ({ id: i + 1, name: `Study deck ${i + 1}` }))
    const original = mocks.request.getMockImplementation()!
    let resolve!: (decks: unknown[]) => void
    let signal: AbortSignal | undefined
    mocks.request.mockImplementation(input => {
      if (new URL(input.path, "http://localhost").searchParams.get("offset") === "100") {
        signal = input.abortSignal
        return new Promise(finish => { resolve = finish })
      }
      return original(input)
    })
    mount("/flashcards?tab=review&deck_id=101")
    await waitFor(() => expect(resolve).toBeTypeOf("function"))
    fireEvent.click(screen.getByRole("button", { name: "Select live deck" }))
    await waitFor(() => expect(signal?.aborted).toBe(true))
    await act(async () => { resolve([]) })
    expect(screen.getByTestId("review-deck")).toHaveTextContent("12")
    fireEvent.click(screen.getByTestId("flashcards-to-quiz-cta"))
    expect(await screen.findByTestId("quiz-location")).toHaveTextContent(/^\/quiz\?tab=take&source=flashcards&deck_id=12(&include_workspace_items=1)?(&deck_name=Study\+deck\+12)?$/)
  })

  it("does not restore Alice's deck label after Settings logout, Bob login and Back", async () => {
    mount()
    for (const id of selectorIds) await selectDeck(id)
    fireEvent.click(screen.getByRole("button", { name: "Settings" }))
    await act(async () => { mocks.decks = []; setUser(2) })
    fireEvent.click(screen.getByRole("button", { name: "Back" }))
    fireEvent.change(screen.getByTestId("flashcards-generate-text"), { target: { value: "Bob source" } })
    await waitFor(() => expect(screen.getByTestId("flashcards-generate-button")).toBeEnabled())
    for (const id of selectorIds) expect(screen.getByTestId(id)).not.toHaveTextContent("Alice private deck")
  })

  it("waits for verified authority before either scoped panel catalogue request", async () => {
    let finish!: (user: unknown) => void
    mocks.resolveUser.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
    mount()
    await act(async () => { await Promise.resolve() })
    expect(mocks.request.mock.calls.filter(([input]) => input.path.split("?")[0] === "/api/v1/flashcards/decks" && input.servicePromptConfig)).toHaveLength(0)
    for (const id of selectorIds) expect(screen.getByTestId(id)).not.toHaveTextContent("Alice private deck")
    await act(async () => { finish({ id: 1, is_active: true }) })
    for (const id of selectorIds) await waitFor(() => expect(screen.getByTestId(id)).toHaveTextContent("Alice private deck"))
  })

  it("uses Bob's current label for a colliding numeric deck ID", async () => {
    mount()
    for (const id of selectorIds) await selectDeck(id)
    fireEvent.click(screen.getByRole("button", { name: "Settings" }))
    await act(async () => { mocks.decks = [{ id: 7, name: "Bob current deck" }]; setUser(2) })
    fireEvent.click(screen.getByRole("button", { name: "Back" }))
    for (const id of selectorIds) await waitFor(() => {
      expect(screen.getByTestId(id)).toHaveTextContent("Bob current deck")
      expect(screen.getByTestId(id)).not.toHaveTextContent("Alice private deck")
    })
  })

  it("ignores a delayed Alice list through an A-to-B-to-A authority replacement", async () => {
    let finish!: (decks: unknown) => void
    const original = mocks.request.getMockImplementation()!
    let captured = false
    mocks.request.mockImplementation(input => {
      if (!captured && input.servicePromptConfig && input.path.split("?")[0] === "/api/v1/flashcards/decks") {
        captured = true
        return new Promise(resolve => { finish = resolve })
      }
      return original(input)
    })
    mount()
    await waitFor(() => expect(finish).toBeTypeOf("function"))
    await act(async () => { mocks.decks = [{ id: 8, name: "Bob current deck" }]; setUser(2) })
    for (const id of selectorIds) await waitFor(() => expect(screen.getByTestId(id)).toHaveTextContent("Bob current deck"))
    mocks.request.mockImplementation(original)
    await act(async () => { mocks.decks = [{ id: 9, name: "Alice fresh deck" }]; setUser(1) })
    for (const id of selectorIds) await waitFor(() => expect(screen.getByTestId(id)).toHaveTextContent("Alice fresh deck"))
    await act(async () => { finish([{ id: 7, name: "Alice stale private deck" }]) })
    for (const id of selectorIds) expect(screen.getByTestId(id)).toHaveTextContent("Alice fresh deck")
  })

  it("isolates the same user ID on another server", async () => {
    mount()
    for (const id of selectorIds) await selectDeck(id)
    await act(async () => { mocks.decks = [{ id: 7, name: "Other server deck" }]; setUser(1, "https://other.test") })
    for (const id of selectorIds) await waitFor(() => {
      expect(screen.getByTestId(id)).toHaveTextContent("Other server deck")
      expect(screen.getByTestId(id)).not.toHaveTextContent("Alice private deck")
    })
    expect(mocks.request.mock.calls.some(([input]) => input.servicePromptConfig?.serverUrl === "https://other.test" && input.path.startsWith("/api/v1/flashcards/decks"))).toBe(true)
  })

  it("keeps scoped Bob data when an older unscoped deck mutation settles", async () => {
    let finish!: (deck: unknown) => void
    const original = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation((input) => input.method === "PATCH" || input.method === "PUT"
      ? new Promise(resolve => { finish = resolve }) : original(input))
    const client = mount()
    for (const id of selectorIds) await selectDeck(id)
    fireEvent.click(screen.getByRole("button", { name: "Legacy update" }))
    await waitFor(() => expect(finish).toBeTypeOf("function"))
    await act(async () => { mocks.decks = [{ id: 7, name: "Bob current deck" }]; setUser(2) })
    for (const id of selectorIds) await waitFor(() => expect(screen.getByTestId(id)).toHaveTextContent("Bob current deck"))
    mocks.request.mockImplementation(() => new Promise(() => {}))
    await act(async () => { finish({ id: 7, name: "Old Alice update" }) })
    const bobLists = client.getQueriesData<Array<{ name: string }>>({ predicate: query => String(query.queryKey[0]).startsWith("flashcards:decks") })
      .map(([, data]) => data).filter(data => data?.some(deck => deck.name === "Bob current deck"))
    expect(bobLists).toHaveLength(1)
    for (const id of selectorIds) expect(screen.getByTestId(id)).toHaveTextContent("Bob current deck")
  })

  it("preserves a selected deck and draft on a benign same-owner config rotation", async () => {
    mount()
    for (const id of selectorIds) await selectDeck(id)
    fireEvent.change(screen.getByTestId("flashcards-generate-text"), { target: { value: "Current source draft" } })
    await act(async () => { window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: false } })) })
    expect(screen.getByTestId("flashcards-generate-text")).toHaveValue("Current source draft")
    for (const id of selectorIds) expect(screen.getByTestId(id)).toHaveTextContent("Alice private deck")
  })

  it("drops a removed numeric selection after a successful same-owner empty catalogue", async () => {
    const client = mount()
    for (const id of selectorIds) await selectDeck(id)
    await act(async () => {
      mocks.decks = []
      await client.invalidateQueries({ predicate: query => String(query.queryKey[0]).startsWith("flashcards:decks") })
    })
    for (const id of selectorIds) await waitFor(() => expect(screen.getByTestId(id)).not.toHaveTextContent("Alice private deck"))
  })
  it("a fresh catalogue removes a previously acknowledged created deck", async () => {
    mocks.decks = []
    const original = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async input => {
      const path = input.path.split("?")[0]
      if (path === "/api/v1/flashcards/generate") return { flashcards: [{ front: "Question", back: "Answer", model_type: "basic" }], count: 1 }
      if (path === "/api/v1/flashcards/decks" && input.method === "POST") {
        const deck = { id: 12, name: "Generated Flashcards", version: 1 }
        mocks.decks = [deck]
        return deck
      }
      if (path === "/api/v1/flashcards" && input.method === "POST") return { uuid: "00000000-0000-0000-0000-000000000001", version: 1 }
      return original(input)
    })
    const client = mount()
    fireEvent.change(screen.getByTestId("flashcards-generate-text"), { target: { value: "Current owner source" } })
    await waitFor(() => expect(screen.getByTestId("flashcards-generate-button")).toBeEnabled())
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))
    fireEvent.click(await screen.findByTestId("flashcards-generate-save-button"))
    await waitFor(() => expect(mocks.messages.success).toHaveBeenCalled())
    expect(screen.getByTestId("flashcards-generate-deck")).toHaveTextContent("Generated Flashcards")
    await act(async () => {
      mocks.decks = []
      await client.invalidateQueries({ predicate: query => String(query.queryKey[0]).startsWith("flashcards:decks") })
    })
    await waitFor(() => expect(screen.getByTestId("flashcards-generate-deck")).not.toHaveTextContent("Generated Flashcards"))
  })

})
