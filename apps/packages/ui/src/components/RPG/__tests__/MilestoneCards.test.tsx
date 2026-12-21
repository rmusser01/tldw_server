import "@testing-library/jest-dom/vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { RpgWorkspace } from "../RpgWorkspace"
import { GenerationProvider, generationDefaults } from "../generation"
import { MilestoneCards } from "../MilestoneCards"

const api = vi.hoisted(() => ({
  request: vi.fn(),
  scope: vi.fn(),
  download: vi.fn(),
  getImageBackends: vi.fn(),
  createImageArtifact: vi.fn(),
  listChatsWithMeta: async () => ({ chats: [], total: 0 })
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: api.request }))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: api.scope
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/utils/download-blob", () => ({ downloadBlob: api.download }))

const session = {
  id: 2,
  campaign_id: 9,
  title: "Private session",
  adapter_key: "fate",
  status: "active",
  version: 4,
  last_event_sequence: 7,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const scene = {
  kind: "scene",
  text: "Castle",
  line: 1,
  index: 0,
  media_id: 2,
  revision: "abc",
  visibility: "table"
}
const milestone = {
  kind: "Milestone",
  entry_id: "b",
  source_session_id: 2,
  sequence_number: 5,
  publication: true,
  resolved: false,
  text: "Arrived at <script>port</script>"
}
const state = {
  adventure: {
    "2-0": scene,
    "2-1": { ...scene, index: 1, visibility: "hidden", text: "Private cave" }
  },
  journal: {
    b: milestone,
    c: { ...milestone, entry_id: "c", publication: false, text: "Private goal" }
  },
  scene: { title: "Private title" }
}

const button = (name: string) => screen.getByRole("button", { name })
const click = (name: string) => fireEvent.click(button(name))
const png =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
const image = {
  artifact: { export: { content_type: "image/png", content_b64: png } }
}
const requestScope = {
  userId: 8,
  config: { serverUrl: "https://example.test" }
}
let account: AbortController
beforeEach(() => {
  vi.resetAllMocks()
  api.request.mockResolvedValue(session)
  account = new AbortController()
  api.scope.mockResolvedValue({
    requestScope,
    scopeSignal: account.signal,
    release: vi.fn()
  })
  api.getImageBackends.mockResolvedValue([
    { id: "ink", name: "Ink", is_configured: true },
    { id: "unavailable", name: "Unavailable", is_configured: false },
    {
      id: "other",
      name: "Other",
      is_configured: true,
      supported_formats: ["jpg"]
    }
  ])
  api.createImageArtifact.mockResolvedValue(image)
})

it("offers cards on a current owner snapshot without asking for image services", async () => {
  const campaign = {
    id: 9,
    title: "Paper Sea",
    default_adapter_key: "fate",
    status: "active",
    version: 1
  }
  api.request.mockImplementation(async ({ path }) => {
    switch (path.split("?")[0]) {
      case "/api/v1/rpg/campaigns":
        return { items: [campaign], total_count: 1 }
      case "/api/v1/rpg/campaigns/9/sessions":
        return { items: [session], total_count: 1 }
      case "/api/v1/rpg/sessions/2":
        return session
      case "/api/v1/rpg/sessions/2/snapshot":
        return {
          snapshot: state,
          snapshot_version: 3,
          last_event_sequence: 7
        }
      case "/api/v1/rpg/sessions/2/events":
        return { items: [] }
      default:
        throw new Error("Unexpected request " + path)
    }
  })
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <RpgWorkspace />
      </QueryClientProvider>
    </MemoryRouter>
  )
  fireEvent.click(
    await screen.findByText("Milestone cards", { selector: "button" })
  )
  expect(screen.getByText("Download text card")).toBeEnabled()
  expect(api.scope).not.toHaveBeenCalled()
  expect(api.getImageBackends).not.toHaveBeenCalled()
})

function mount() {
  const view = render(<MilestoneCards state={state} session={session} />)
  click("Milestone cards")
  return view
}

const change = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })
const approve = () =>
  fireEvent.click(screen.getByRole("checkbox", { name: /approve/i }))
async function chooseBackend() {
  click("Illustrate card")
  await screen.findByLabelText("Image backend")
  change("Image backend", "ink")
}
async function generate() {
  await chooseBackend()
  approve()
  click("Generate image")
}
async function downloaded(extension: string) {
  await waitFor(() => expect(api.download).toHaveBeenCalledOnce())
  const [blob, name] = api.download.mock.calls[0]
  expect(name.endsWith(extension)).toBe(true)
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = reject
    reader.readAsText(blob)
  })
}

it("downloads one cited scene without requesting a provider or disclosing private content", async () => {
  const { container } = mount()
  expect(screen.getAllByRole("option")).toHaveLength(2)
  expect(container.textContent).not.toContain("Private")
  click("Download text card")
  const text = await downloaded(".txt")
  expect(text).toContain("Source 2 · line 1")
  expect(text).toContain("Castle")
  expect(text).not.toMatch(/Private|port/)
  expect(api.scope).not.toHaveBeenCalled()
  expect(api.getImageBackends).not.toHaveBeenCalled()
})

it("requires a configured PNG backend and one approval per exact prompt, then saves an inert illustrated milestone", async () => {
  mount()
  change("Card source", "milestone-b")
  click("Illustrate card")
  expect(await screen.findByLabelText("Image backend")).toHaveValue("")
  expect(screen.queryByText("Unavailable")).toBeNull()
  expect(screen.queryByText("Other")).toBeNull()
  expect(button("Generate image")).toBeDisabled()
  change("Image backend", "ink")
  expect(button("Generate image")).toBeDisabled()
  expect(screen.getByText(/charge/i)).toBeVisible()
  const prompt =
    screen.getByLabelText<HTMLTextAreaElement>("Image prompt").value
  expect(prompt).toContain(milestone.text)
  expect(prompt).not.toMatch(/Private|Castle/)
  approve()
  expect(api.createImageArtifact).not.toHaveBeenCalled()
  click("Generate image")
  await screen.findByRole("img")
  expect(api.createImageArtifact).toHaveBeenCalledOnce()
  expect(api.createImageArtifact).toHaveBeenCalledWith(
    { backend: "ink", prompt, persist: false, format: "png" },
    { signal: expect.any(AbortSignal), requestScope }
  )
  expect(button("Generate image")).toBeDisabled()
  click("Download illustrated card")
  const html = await downloaded(".html")
  const doc = new DOMParser().parseFromString(html, "text/html")
  expect(doc.querySelector("script")).toBeNull()
  expect(doc.body.textContent).toContain(milestone.text)
  expect(doc.body.textContent).toContain("Session 2 · event 5")
  expect(doc.body.textContent).not.toMatch(/Private|Castle/)
  expect(doc.querySelector("img")?.src).toBe("data:image/png;base64," + png)
})

it.each(["cancel", "account", "source", "unmount"])(
  "aborts and discards late artwork after %s",
  async (action) => {
    let resolve!: (result: typeof image) => void
    api.createImageArtifact.mockReturnValueOnce(
      new Promise((done) => {
        resolve = done
      })
    )
    const { unmount } = mount()
    await generate()
    await waitFor(() => expect(api.createImageArtifact).toHaveBeenCalledOnce())
    if (action === "cancel") click("Cancel generation")
    if (action === "account") act(() => account.abort())
    if (action === "source") change("Card source", "milestone-b")
    if (action === "unmount") unmount()
    expect(api.createImageArtifact.mock.calls[0][1].signal.aborted).toBe(true)
    await act(async () => resolve(image))
    expect(screen.queryByRole("img")).toBeNull()
    if (action === "cancel") {
      expect(button("Download text card")).toBeEnabled()
      expect(button("Generate image")).toBeDisabled()
    }
  }
)

it.each(["missing", "failed", "invalid"])(
  "preserves text when an image is %s",
  async (failure) => {
    mount()
    if (failure === "missing") {
      api.getImageBackends.mockResolvedValueOnce([])
      click("Illustrate card")
    } else {
      if (failure === "failed")
        api.createImageArtifact.mockRejectedValueOnce(
          new Error("Private provider error")
        )
      else
        api.createImageArtifact.mockResolvedValueOnce({
          artifact: { export: { content_b64: '" onload="run()' } }
        })
      await generate()
    }
    expect(await screen.findByRole("alert")).not.toHaveTextContent("Private")
    expect(screen.queryByRole("img")).toBeNull()
    click("Download text card")
    expect(await downloaded(".txt")).toContain("Castle")
  }
)

it("rechecks the session before sending a prompt or downloading a card", async () => {
  mount()
  api.request.mockResolvedValue({ ...session, last_event_sequence: 8 })
  await generate()
  await screen.findByRole("alert")
  expect(api.createImageArtifact).not.toHaveBeenCalled()
  click("Download text card")
  await waitFor(() => expect(api.request).toHaveBeenCalledTimes(2))
  expect(api.download).not.toHaveBeenCalled()
})

it("drops approval when a passage changes under the same source ID", async () => {
  const { rerender } = mount()
  await chooseBackend()
  approve()
  expect(button("Generate image")).toBeEnabled()
  rerender(
    <MilestoneCards
      state={{ adventure: { "2-0": { ...scene, text: "Updated passage" } } }}
      session={session}
    />
  )
  expect(screen.getByText("Updated passage")).toBeVisible()
  expect(screen.queryByRole("checkbox", { checked: true })).toBeNull()
})

it("rejects artwork if the server moves on while the provider is working", async () => {
  mount()
  api.request
    .mockResolvedValueOnce(session)
    .mockResolvedValueOnce({ ...session, version: 5 })
  await generate()
  await screen.findByRole("alert")
  expect(api.createImageArtifact).toHaveBeenCalledOnce()
  expect(screen.queryByRole("img")).toBeNull()
})

it.each(["Castle", "Castle\n  at\t dawn"])(
  "previews the final normalized prompt for %s",
  async (text) => {
    render(
      <MilestoneCards
        state={{ adventure: { "2-0": { ...scene, text } } }}
        session={session}
      />
    )
    click("Milestone cards")
    await chooseBackend()
    expect(
      screen.getByLabelText<HTMLTextAreaElement>("Image prompt").value
    ).toEqual(
      "Paint a storybook illustration of this adventure moment with natural lighting, a clear composition and no lettering. " +
        (text === "Castle" ? "Castle" : "Castle at dawn")
    )
  }
)

const cache = () => new QueryClient()
function configured(
  client: QueryClient,
  image_backend: string,
  version: number
) {
  return (
    <QueryClientProvider client={client}>
      <GenerationProvider
        campaign={{
          id: 9,
          title: "Sea",
          default_adapter_key: "fate",
          version,
          status: "active",
          generation: {
            config: { ...generationDefaults, image_backend },
            usage: {}
          }
        }}
      >
        <MilestoneCards state={state} session={session} />
      </GenerationProvider>
    </QueryClientProvider>
  )
}

it("does not transfer consent to a different default image backend", async () => {
  api.getImageBackends.mockResolvedValue([
    { id: "ink", name: "Ink", is_configured: true },
    { id: "oil", name: "Oil", is_configured: true }
  ])
  const client = cache()
  const view = render(configured(client, "ink", 1))
  click("Milestone cards")
  click("Illustrate card")
  await screen.findByLabelText("Image backend")
  approve()
  expect(button("Generate image")).toBeEnabled()
  view.rerender(configured(client, "oil", 2))
  expect(screen.getByLabelText("Image backend")).toHaveValue("oil")
  expect(screen.getByRole("checkbox", { name: /approve/i })).not.toBeChecked()
  expect(button("Generate image")).toBeDisabled()
})

it("stops before sending a card withdrawn during reservation", async () => {
  let withdrawn = false
  api.request.mockImplementation(async ({ method }) => {
    if (method === "PATCH") {
      withdrawn = true
      return {
        id: 9,
        version: 2,
        generation: { config: generationDefaults, usage: {} }
      }
    }
    return withdrawn ? { ...session, last_event_sequence: 8 } : session
  })
  render(configured(cache(), "ink", 1))
  click("Milestone cards")
  await generate()
  await screen.findByText(/Could not illustrate/)
  expect(withdrawn).toBe(true)
  expect(api.createImageArtifact).not.toHaveBeenCalled()
})
