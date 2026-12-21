import { act, fireEvent, render, screen } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { expect, it, vi } from "vitest"
import {
  GenerationProvider,
  useGeneration,
  useCampaignModel,
  type Reserve
} from "../generation"
import { useRpgList } from "../workspace-data"
import { rpg, type GenerationConfig } from "@/services/tldw/rpg"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))

it("applies saved defaults and debits the next chapter from the updated campaign version", async () => {
  const selected = vi.fn<(action: Reserve) => void>()
  function Controls() {
    const generation = useGeneration()
    const [model] = useCampaignModel("speech_model")
    return (
      <>
        {generation.controls}
        <button type="button" onClick={() => selected(generation.reserve!)}>
          {model}
        </button>
      </>
    )
  }
  function Table() {
    const campaign = useRpgList(["campaigns"], rpg.campaigns).items[0]
    return campaign ? (
      <GenerationProvider campaign={campaign}>
        <Controls />
      </GenerationProvider>
    ) : null
  }
  const campaign = { version: 5, id: 7, status: "active" }
  let config: GenerationConfig
  request.mockImplementation(async ({ method, body }) => {
    if (method === "GET") return { items: [campaign], total_count: 1 }
    if (body.generation_config) config = body.generation_config
    const requests = body.expected_version - 5
    return {
      ...campaign,
      version: body.expected_version + 1,
      generation: {
        config,
        usage: requests
          ? {
              voice: {
                requests,
                estimated_cents: requests * 3,
                last_model: "local"
              }
            }
          : {}
      }
    }
  })
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Table />
    </QueryClientProvider>
  )
  fireEvent.click(await screen.findByText("Generation settings"))
  for (const [name, value] of [
    ["Default speech model", "local"],
    ["Voice (cents per request)", "3"],
    ["Campaign budget (USD cents)", "6"]
  ]) {
    fireEvent.change(screen.getByLabelText(name), { target: { value } })
  }
  fireEvent.click(screen.getByText("Save generation settings"))
  fireEvent.click(await screen.findByText("local"))
  const reserve = selected.mock.calls[0][0]
  const { signal } = new AbortController()
  await act(async () => {
    await reserve("voice", "local", signal)
    await reserve("voice", "local", signal)
    await expect(reserve("voice", "local", signal)).rejects.toThrow("budget")
  })
  await screen.findByText(/2 requests.*Last used local/)
  const writes = request.mock.calls
    .map(([r]) => r)
    .filter((r) => r.method === "PATCH")
  expect(writes.map((r) => r.body.expected_version)).toEqual([5, 6, 7])
  expect(new Set(writes.map((r) => r.headers["Idempotency-Key"])).size).toBe(3)
  expect(writes[2]).toMatchObject({
    path: "/api/v1/rpg/campaigns/7",
    body: { generation_request: { kind: "voice", model: "local" } }
  })
})

it.each([false, true])(
  "keeps saved defaults across late reads, including a campaign still using its creation receipt (%s)",
  async (newCampaign) => {
    const cache = new QueryClient()
    function Controls() {
      const [model] = useCampaignModel("speech_model")
      return (
        <>
          {useGeneration().controls}
          <output>{model}</output>
        </>
      )
    }
    function Workspace() {
      const listQuery = useRpgList(["campaigns"], rpg.campaigns)
      const campaign =
        listQuery.items[0] ?? (listQuery.isSuccess ? original : undefined)
      return campaign ? (
        <GenerationProvider campaign={campaign}>
          <Controls />
        </GenerationProvider>
      ) : null
    }
    const original = {
      id: 7,
      version: 1,
      status: "active",
      default_adapter_key: "fate",
      title: "New campaign"
    }
    const list = newCampaign
      ? { items: [], total_count: 0 }
      : { items: [original], total_count: 1 }
    let finish!: () => void
    request.mockReset()
    request
      .mockResolvedValueOnce(list)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finish = () => resolve(list)
          })
      )
      .mockImplementation(async ({ body }) => ({
        ...original,
        version: 2,
        generation: { config: body.generation_config, usage: {} }
      }))
    render(
      <QueryClientProvider client={cache}>
        <Workspace />
      </QueryClientProvider>
    )
    fireEvent.click(await screen.findByText("Generation settings"))
    const reading = cache.refetchQueries({ queryKey: ["rpg"] })
    fireEvent.change(screen.getByLabelText("Default speech model"), {
      target: { value: "speaking" }
    })
    fireEvent.click(screen.getByText("Save generation settings"))
    await screen.findByText("speaking")
    await act(async () => {
      finish()
      await reading
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(screen.getByText("speaking")).toBeTruthy()
  }
)

it("advances the next offset when a creation receipt joins multiple loaded pages", async () => {
  const cache = new QueryClient()
  const created = {
    id: 7,
    title: "New",
    version: 1,
    default_adapter_key: "fate",
    status: "active"
  }
  function Controls() {
    return <>{useGeneration().controls}</>
  }
  function Workspace() {
    const { items, more } = useRpgList(["campaigns"], rpg.campaigns)
    return (
      <>
        {more}
        <output>{items.map((item) => item.id).join(",")}</output>
        <GenerationProvider
          campaign={items.find((item) => item.id === 7) ?? created}
        >
          <Controls />
        </GenerationProvider>
      </>
    )
  }
  const offsets: number[] = []
  let saved = false
  request.mockReset()
  request.mockImplementation(async ({ method, path, body }) => {
    if (method === "PATCH") {
      saved = true
      return {
        ...created,
        version: 2,
        generation: { config: body.generation_config, usage: {} }
      }
    }
    const offset = Number(
      new URL(path, "https://example.org").searchParams.get("offset")
    )
    offsets.push(offset)
    const ids = saved ? [7, 1, 2, 3] : [1, 2, 3]
    return { items: [{ ...created, id: ids[offset] }], total_count: ids.length }
  })
  render(
    <QueryClientProvider client={cache}>
      <Workspace />
    </QueryClientProvider>
  )
  fireEvent.click(await screen.findByText("Load more"))
  await screen.findByText("1,2")
  fireEvent.click(screen.getByText("Generation settings"))
  fireEvent.click(screen.getByText("Save generation settings"))
  await screen.findByText("7,1,2")
  fireEvent.click(screen.getByText("Load more"))
  await screen.findByText(/7,1,2,\d/)
  expect(offsets).toEqual([0, 1, 3])
  expect(screen.getByText("7,1,2,3")).toBeTruthy()
})
