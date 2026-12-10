// @vitest-environment jsdom
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { ConfigProvider } from "antd"
import type { Core, CytoscapeOptions } from "cytoscape"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest"
import commonEn from "@/assets/locale/en/common.json"
import commonFr from "@/assets/locale/fr/common.json"
import optionEn from "@/assets/locale/en/option.json"
import { useWritingPlaygroundStore } from "@/store/writing-playground"
import type { BgRequestInit } from "@/services/background-proxy"
import { WritingAnalysisModalHost } from "../WritingAnalysisModalHost"
import { LoadingState } from "@/components/ui/feedback/LoadingState"

const { request, graphs, account } = vi.hoisted(() => ({
  request: vi.fn<(init: BgRequestInit) => Promise<unknown>>(),
  graphs: [] as Core[],
  account: { id: "alice", pending: false, failed: false, retry: vi.fn() },
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ({
    ownerKey: account.pending || account.failed ? null : account.id,
    requestScope:
      account.pending || account.failed
        ? null
        : {
            config: { serverUrl: "https://manuscript.test", authMode: "multi-user" },
            userId: account.id,
          },
    verificationState: account.pending ? "pending" : account.failed ? "error" : "ready",
    retryVerification: account.retry,
  }),
}))
// Use the installed Cytoscape/Dagre model and layout; jsdom has no native canvas renderer.
vi.mock("cytoscape", async (load) => {
  const actual = (await load<{ default: typeof import("cytoscape") }>()).default
  const create = (options: CytoscapeOptions) => {
    const graph = actual({ ...options, container: undefined, headless: true })
    graphs.push(graph)
    return graph
  }
  return { default: Object.assign(create, { use: actual.use }) }
})

const i18n = createInstance()
const t = (key: string) => i18n.t(key) as string
let client: QueryClient
const stores = useWritingPlaygroundStore
const leaf = (path: string) => path.split("/").at(-1)!
const status = (code: number) =>
  Object.assign(new Error("Synthetic manuscript failure"), { status: code })
const rows = (source: string, name = "Alice") =>
  ({
    characters: [
      { id: "a", name },
      { id: "b", name: "Bo" },
    ],
    relationships: [
      { id: "r", from_character_id: "a", to_character_id: "b", relationship_type: "sibling" },
    ],
    "world-info": [{ id: "w", name: "Harbor", kind: "location" }],
  })[source]
function deferred<T>() {
  let resolve!: (result: T) => void
  const promise = new Promise<T>((r) => {
    resolve = r
  })
  return { promise, resolve }
}
const tree = () => (
  <I18nextProvider i18n={i18n}>
    <QueryClientProvider client={client}>
      <ConfigProvider theme={{ zeroRuntime: true, token: { motion: false } }}>
        <WritingAnalysisModalHost />
      </ConfigProvider>
    </QueryClientProvider>
  </I18nextProvider>
)
const liveGraph = () => graphs.filter((g) => !g.destroyed()).at(-1)
const calls = () => request.mock.calls.map(([init]) => leaf(init.path))
async function retry() {
  const button = await screen.findByRole("button", { name: t("common:retry") })
  button.focus()
  expect(button).toHaveFocus()
  await userEvent.keyboard("{Enter}")
}

beforeAll(async () => {
  // Load the canvas library before the first timed assertion; the real modal host still mounts it lazily.
  await import("../modals/ConnectionWebModal")
})

beforeEach(async () => {
  await i18n.init({
    lng: "en",
    fallbackLng: "en",
    resources: {
      en: { common: commonEn, option: optionEn },
      fr: { common: commonFr, option: optionEn },
    },
    interpolation: { escapeValue: false },
  })
  account.id = "alice"
  account.pending = false
  account.failed = false
  account.retry.mockReset()
  graphs.length = 0
  request.mockReset().mockImplementation(async ({ path }) => rows(leaf(path)))
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  stores.setState({ activeProjectId: "project-a", analysisModalOpen: "web" })
})
afterEach(() => {
  cleanup()
  client.clear()
  onlineManager.setOnline(true)
})

it("announces the pending graph once in the current language and removes the announcement on success", async () => {
  await i18n.changeLanguage("fr")
  const pending = deferred<void>()
  request.mockImplementation(async ({ path }) => {
    await pending.promise
    return rows(leaf(path))
  })
  render(tree())
  const dialog = await screen.findByRole("dialog", { name: "Connection Web" })
  await waitFor(() => expect(request).toHaveBeenCalledTimes(3))
  const loading = within(dialog).getByRole("status")
  expect(loading).toHaveAttribute("data-ds-component", "LoadingState")
  expect(loading).toHaveClass("h-[520px]", "justify-center")
  expect(loading).toHaveTextContent(t("common:loading.content"))
  await act(async () => pending.resolve())
  await waitFor(() =>
    expect(
      liveGraph()
        ?.edges()
        .map((e) => e.id()),
    ).toEqual(["rel-r"]),
  )
  expect(within(dialog).queryByRole("status")).not.toBeInTheDocument()
})

it("recovers the real graph after all three source requests fail", async () => {
  request.mockRejectedValue(status(503))
  render(tree())
  const alert = await screen.findByRole("alert")
  expect(alert).toHaveTextContent(/could not load/i)
  expect(screen.queryByText(/add characters or world info/i)).not.toBeInTheDocument()
  expect(screen.queryByRole("status")).not.toBeInTheDocument()
  request.mockImplementation(async ({ path }) => rows(leaf(path)))
  await retry()
  await waitFor(() => expect(liveGraph()?.nodes().length).toBe(3))
  expect(liveGraph()?.edges().length).toBe(1)
  expect(calls().sort()).toEqual([
    "characters",
    "characters",
    "relationships",
    "relationships",
    "world-info",
    "world-info",
  ])
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("keeps healthy nodes while the user retries only the missing relationship source", async () => {
  let broken = true
  const held = deferred<void>()
  request.mockImplementation(async ({ path }) => {
    const source = leaf(path)
    if (source === "relationships") {
      if (broken) throw status(503)
      await held.promise
    }
    return rows(source)
  })
  render(tree())
  expect(await screen.findByRole("alert")).toHaveTextContent(/relationships/i)
  await waitFor(() => expect(liveGraph()?.nodes().length).toBe(3))
  const original = liveGraph()!
  expect(original.edges().length).toBe(0)
  broken = false
  await retry()
  await waitFor(() => expect(calls().filter((s) => s === "relationships")).toHaveLength(2))
  expect(original.destroyed()).toBe(false)
  const loading = screen.getByRole("status")
  expect(loading).toHaveAttribute("data-ds-component", "LoadingState")
  expect(loading).toHaveClass("inline-flex", "w-full", "py-2")
  expect(loading).toHaveTextContent(t("common:loading.content"))
  await act(async () => held.resolve())
  await waitFor(() =>
    expect(
      liveGraph()
        ?.edges()
        .map((e) => e.id()),
    ).toEqual(["rel-r"]),
  )
  expect(
    calls()
      .filter((s) => s !== "relationships")
      .sort(),
  ).toEqual(["characters", "world-info"])
  expect(screen.queryByRole("status")).not.toBeInTheDocument()
})

it("retains permitted world items when characters are denied and omits edges with inaccessible endpoints", async () => {
  request.mockImplementation(async ({ path }) => {
    if (leaf(path) === "characters") throw status(403)
    return rows(leaf(path))
  })
  render(tree())
  const alert = await screen.findByRole("alert")
  expect(alert).toHaveTextContent(/access/i)
  expect(alert).toHaveTextContent(/characters/i)
  expect(within(alert).queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
  await waitFor(() =>
    expect(
      liveGraph()
        ?.nodes()
        .map((n) => n.id()),
    ).toEqual(["world-w"]),
  )
  expect(liveGraph()?.edges().length).toBe(0)
})

it("retries a throttled source without repeating denied or invalid requests", async () => {
  request.mockImplementation(async ({ path }) => {
    const codes: Record<string, number> = { characters: 429, relationships: 401, "world-info": 422 }
    throw status(codes[leaf(path)])
  })
  render(tree())
  expect(await screen.findByRole("alert")).toHaveTextContent(/sign in/i)
  request.mockImplementation(async ({ path }) => rows(leaf(path)))
  await retry()
  await waitFor(() => expect(liveGraph()?.nodes().length).toBe(2))
  expect(calls().slice(3)).toEqual(["characters"])
  expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
})

it("announces a pending revalidation without removing the already displayed graph", async () => {
  render(tree())
  await waitFor(() => expect(liveGraph()?.edges().length).toBe(1))
  const original = liveGraph()
  const held = deferred<void>()
  request.mockImplementation(async ({ path }) => {
    await held.promise
    return rows(leaf(path))
  })
  act(() => {
    void client.invalidateQueries({ queryKey: ["manuscript-relationships", "project-a"] })
  })
  await screen.findByRole("status")
  expect(liveGraph()).toBe(original)
  await act(async () => held.resolve())
  await waitFor(() => expect(screen.queryByRole("status")).not.toBeInTheDocument())
})

it("offers add-data guidance only for authenticated, successfully empty lists", async () => {
  request.mockResolvedValue([])
  render(tree())
  expect(
    await screen.findByText("Add characters or world info to visualize connections"),
  ).toBeVisible()
  expect(screen.queryByRole("status")).not.toBeInTheDocument()
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  expect(graphs).toHaveLength(0)
})

it("waits for paused source reads before showing the graph's empty result", async () => {
  onlineManager.setOnline(false)
  request.mockResolvedValue([])
  render(tree())
  const dialog = await screen.findByRole("dialog", { name: "Connection Web" })
  expect(within(dialog).getByRole("status")).toHaveTextContent(t("common:loading.content"))
  expect(within(dialog).queryByText(/add characters or world info/i)).not.toBeInTheDocument()
  expect(request).not.toHaveBeenCalled()
  await act(async () => onlineManager.setOnline(true))
  expect(await within(dialog).findByText(/add characters or world info/i)).toBeVisible()
  expect(within(dialog).queryByRole("status")).not.toBeInTheDocument()
  expect(request).toHaveBeenCalledTimes(3)
})

it("distinguishes an unavailable manuscript and offers account verification recovery", async () => {
  account.failed = true
  const view = render(tree())
  expect(await screen.findByRole("alert")).toHaveTextContent(/verify the manuscript account/i)
  expect(request).not.toHaveBeenCalled()
  await retry()
  expect(account.retry).toHaveBeenCalledOnce()
  request.mockRejectedValue(status(404))
  account.failed = false
  view.rerender(tree())
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/no longer available/i))
  expect(screen.queryByText(/add characters or world info/i)).not.toBeInTheDocument()
  expect(screen.queryByRole("status")).not.toBeInTheDocument()
})

it.each(["inline", "fullscreen"] as const)(
  "keeps an existing %s caller's label and single live region",
  (layout) => {
    render(
      <div role="status">
        <LoadingState
          mode={layout === "inline" ? "inline" : "spinner"}
          fullscreen={layout === "fullscreen"}
          label="Preparing the preview"
        />
      </div>,
    )
    expect(screen.getAllByRole("status")).toHaveLength(1)
    expect(screen.getByRole("status")).toHaveTextContent("Preparing the preview")
  },
)

it.each(["project", "account", "close"])(
  "retires all pending reads on a %s change and rejects their late graph",
  async (change) => {
    const held = deferred<void>()
    let generation = "Alice"
    request.mockImplementation(async ({ path }) => {
      const atStart = generation
      if (atStart === "Alice") await held.promise
      return rows(leaf(path), atStart)
    })
    const view = render(tree())
    await waitFor(() => expect(request).toHaveBeenCalledTimes(3))
    const old = request.mock.calls.map(([init]) => init)
    generation = "Bob"
    if (change === "project") {
      act(() => stores.getState().setActiveProjectId("project-b"))
    } else if (change === "account") {
      account.pending = true
      view.rerender(tree())
      account.id = "bob"
      account.pending = false
      view.rerender(tree())
    } else {
      act(() => stores.getState().setAnalysisModalOpen(null))
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
      act(() => stores.getState().setAnalysisModalOpen("web"))
    }
    await waitFor(() => expect(liveGraph()?.getElementById("char-a").data("label")).toBe("Bob"))
    expect(old.every((init) => init.abortSignal?.aborted)).toBe(true)
    if (change === "account")
      expect(
        request.mock.calls.slice(3).map(([i]) => i.servicePromptConfig?.expectedUserId),
      ).toEqual(["bob", "bob", "bob"])
    await act(async () => held.resolve())
    expect(liveGraph()?.getElementById("char-a").data("label")).toBe("Bob")
    expect(calls()).toHaveLength(6)
  },
)
