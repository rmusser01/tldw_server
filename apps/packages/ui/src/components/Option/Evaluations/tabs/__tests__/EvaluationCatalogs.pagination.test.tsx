// @vitest-environment jsdom
import React from "react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useEvaluationsStore } from "@/store/evaluations"
import { EvaluationsTab } from "../EvaluationsTab"
import { DatasetsTab } from "../DatasetsTab"

const transport = vi.hoisted(() => vi.fn())
vi.mock("@/services/api-send", () => ({
  apiSend: (request: { path: string }) => transport(request)
}))
vi.mock("@/services/evaluations-settings", () => ({
  getEvaluationDefaults: () => Promise.resolve({})
}))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ success: vi.fn(), error: vi.fn() })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: string | Record<string, unknown>) =>
      typeof options === "string"
        ? options
        : String(options?.defaultValue ?? key).replace(/\{\{(\w+)\}\}/g, (_, token: string) =>
            String(options?.[token] ?? "")
          )
  })
}))

const ok = (data: unknown) => ({ ok: true, status: 200, data })
const failure = { ok: false, status: 503, error: "Temporary catalog outage" }
const definitions = Array.from({ length: 21 }, (_, i) => ({
  id: `ev-${i + 1}`,
  name: `Definition ${i + 1}`,
  eval_type: "response_quality",
  criteria: {}
}))
const datasets = Array.from({ length: 51 }, (_, i) => ({
  id: `ds-${i + 1}`,
  name: `Dataset ${i + 1}`,
  sample_count: 21,
  created: 1,
  created_by: "fixture"
}))
const paths = () => transport.mock.calls.map(([request]) => request.path as string)
const defPath = "/api/v1/evaluations/"
const dsPath = "/api/v1/evaluations/datasets"

function serve(intercept?: (url: URL) => unknown) {
  transport.mockImplementation(async ({ path }: { path: string }) => {
    const url = new URL(path, "https://fixture.invalid")
    const override = intercept?.(url)
    if (override !== undefined) return override
    if (url.pathname === defPath) {
      const next = url.searchParams.get("after") === "ev-20"
      return ok({
        data: next ? definitions.slice(20) : definitions.slice(0, 20),
        has_more: !next,
        last_id: next ? "ev-21" : "ev-20"
      })
    }
    if (url.pathname === dsPath) {
      const offset = Number(url.searchParams.get("offset") ?? 0)
      return ok({ data: datasets.slice(offset, offset + 50), total: 51, has_more: offset === 0 })
    }
    if (url.pathname === defPath + "ev-21") return ok(definitions[20])
    if (url.pathname === dsPath + "/ds-51") {
      const offset = Number(url.searchParams.get("offset") ?? 0)
      return ok({ ...datasets[50], samples: [{ input: `Sample ${offset + 1}` }] })
    }
    throw new Error("Unexpected fixture request " + path)
  })
}
function mount(element: React.ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } }
  })
  return render(<QueryClientProvider client={client}>{element}</QueryClientProvider>)
}

describe("Evaluation definition and dataset catalogs", () => {
  beforeEach(() => {
    transport.mockReset()
    useEvaluationsStore.setState(useEvaluationsStore.getInitialState())
  })
  afterEach(() => cleanup())

  it("selects definition 21 using the response cursor and keeps its details when returning", async () => {
    serve()
    mount(<EvaluationsTab />)
    const list = screen.getByTestId("evaluations-list-card")
    await within(list).findByText("Definition 20")
    const nav = within(list).getByRole("navigation", { name: "Evaluation pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    const definition = await within(list).findByRole("button", { name: "Definition 21" })
    definition.focus()
    await userEvent.keyboard("{Enter}")
    const detail = screen.getByTestId("evaluations-detail-card")
    await waitFor(() => expect(detail).toHaveTextContent("ev-21"))
    expect(paths()).toContain(defPath + "?limit=20&after=ev-20")
    expect(within(nav).getByRole("button", { name: "Next" })).toBeDisabled()
    fireEvent.click(within(nav).getByRole("button", { name: "Previous" }))
    await within(list).findByText("Definition 1")
    expect(detail).toHaveTextContent("ev-21")
    expect(within(list).queryByText("Definition 21")).not.toBeInTheDocument()
    expect(within(nav).getByRole("button", { name: "Previous" })).toBeDisabled()
  })

  it("opens dataset 51 and pages its samples independently of the outer offset", async () => {
    serve()
    mount(<DatasetsTab />)
    await screen.findByText("Dataset 50")
    const nav = screen.getByRole("navigation", { name: "Dataset pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await screen.findByText("Dataset 51")
    fireEvent.click(screen.getByRole("button", { name: "View" }))
    const detail = await screen.findByRole("dialog")
    await waitFor(() => expect(detail).toHaveTextContent("Sample 1"))
    fireEvent.click(within(detail).getByRole("button", { name: "Page 2" }))
    await waitFor(() => expect(detail).toHaveTextContent("Sample 6"))
    expect(paths().filter((path) => path.startsWith(dsPath + "?"))).toEqual([
      dsPath + "?limit=50&offset=0",
      dsPath + "?limit=50&offset=50"
    ])
    expect(
      paths().some((path) => path.startsWith(dsPath + "/ds-51?") && path.includes("offset=5"))
    ).toBe(true)
    fireEvent.click(within(detail).getByText("Close", { selector: "button span" }))
    fireEvent.click(within(nav).getByRole("button", { name: "Previous" }))
    await screen.findByText("Dataset 1")
    expect(useEvaluationsStore.getState().viewingDataset).toBeNull()
    expect(screen.getAllByRole("button", { name: "View" })).toHaveLength(50)
  })

  it.each(["definitions", "datasets"])("retries the same failed later %s page", async (kind) => {
    let attempts = 0
    const later = (url: URL) =>
      kind === "definitions"
        ? url.pathname === defPath && url.searchParams.has("after")
        : url.pathname === dsPath && url.searchParams.get("offset") === "50"
    serve((url) => {
      if (later(url) && ++attempts === 1) return failure
    })
    mount(kind === "definitions" ? <EvaluationsTab /> : <DatasetsTab />)
    const nav = await screen.findByRole("navigation", {
      name: kind === "definitions" ? "Evaluation pages" : "Dataset pages"
    })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await screen.findByText("Temporary catalog outage", { exact: false })
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    await screen.findByText(kind === "definitions" ? "Definition 21" : "Dataset 51")
    expect(attempts).toBe(2)
  })

  it.each(["definitions", "datasets"])(
    "does not offer later %s when its catalog is empty",
    async (kind) => {
      serve((url) =>
        (kind === "definitions" ? url.pathname === defPath : url.pathname === dsPath)
          ? ok({ data: [], has_more: false, total: 0 })
          : undefined
      )
      mount(kind === "definitions" ? <EvaluationsTab /> : <DatasetsTab />)
      await screen.findByText(kind === "definitions" ? /No evaluations yet/ : /No datasets yet/)
      expect(
        screen.queryByRole("navigation", {
          name: kind === "definitions" ? "Evaluation pages" : "Dataset pages"
        })
      ).not.toBeInTheDocument()
    }
  )

  it("returns from an empty later definition page and follows the canonical next cursor", async () => {
    serve(
      (url) =>
        (url.pathname === defPath &&
          (url.searchParams.has("after")
            ? ok({ data: [], has_more: false })
            : ok({
                data: definitions.slice(0, 20),
                has_more: true,
                last_id: "ev-20",
                next_cursor: "opaque resume"
              }))) ||
        undefined
    )
    mount(<EvaluationsTab />)
    const nav = await screen.findByRole("navigation", { name: "Evaluation pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await screen.findByText("No evaluations on this page.")
    expect(paths()).toContain(defPath + "?limit=20&after=opaque+resume")
    expect(within(nav).getByRole("button", { name: "Next" })).toBeDisabled()
    fireEvent.click(within(nav).getByRole("button", { name: "Previous" }))
    await screen.findByText("Definition 1")
    expect(within(nav).getByText("Page 1")).toHaveFocus()
  })

  it("keeps page one visible after returning before a dataset page resolves", async () => {
    let complete!: (value: unknown) => void
    serve((url) =>
      url.pathname === dsPath && url.searchParams.get("offset") === "50"
        ? new Promise((resolve) => {
            complete = resolve
          })
        : undefined
    )
    mount(<DatasetsTab />)
    const nav = await screen.findByRole("navigation", { name: "Dataset pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    await waitFor(() => expect(paths()).toContain(dsPath + "?limit=50&offset=50"))
    fireEvent.click(within(nav).getByRole("button", { name: "Previous" }))
    await screen.findByText("Dataset 1")
    await act(async () => complete(ok({ data: datasets.slice(50), total: 51, has_more: false })))
    expect(screen.queryByText("Dataset 51")).not.toBeInTheDocument()
    expect(screen.getByText("Dataset 1")).toBeInTheDocument()
  })
})
