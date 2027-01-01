// @vitest-environment jsdom
import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { ConfigProvider } from "antd"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useEvaluationsStore } from "@/store/evaluations"
import { EvaluationsTab } from "../EvaluationsTab"

type Request = { path: string; method: string; body?: Record<string, unknown> }
const transport = vi.hoisted(() => vi.fn<(req: Request) => unknown>())
vi.mock("@/services/api-send", () => ({ apiSend: (req: Request) => transport(req) }))
vi.mock("@/services/evaluations-settings", () => ({ getEvaluationDefaults: async () => ({}) }))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ success: vi.fn(), error: vi.fn() })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, opt?: string | { defaultValue?: string }) =>
      typeof opt === "string" ? opt : (opt?.defaultValue ?? key)
  })
}))

const root = "/api/v1/evaluations/"
const datasets = Array.from({ length: 51 }, (_, i) => ({
  id: "ds-" + (i + 1),
  name: "Dataset " + (i + 1)
}))
const definition = {
  id: "eval-owned",
  name: "owned",
  description: "Keep me",
  eval_type: "exact_match",
  eval_spec: {},
  dataset_id: "ds-1"
}
const ok = (data: unknown) => ({ ok: true, status: 200, data })
const unavailable = { ok: false, status: 503, error: "Choices unavailable" }
const offsets = () =>
  transport.mock.calls
    .map(([r]) => new URL(r.path, "https://fixture.invalid"))
    .filter((u) => u.pathname === root + "datasets")
    .map((u) => Number(u.searchParams.get("offset")))

function serve(page: (offset: number) => unknown, existing = definition) {
  transport.mockImplementation((req) => {
    const url = new URL(req.path, "https://fixture.invalid")
    if (url.pathname === root + "datasets") {
      expect(url.searchParams.get("limit")).toBe("50")
      return page(Number(url.searchParams.get("offset")))
    }
    if (url.pathname === root && req.method === "GET")
      return ok({ data: [existing], has_more: false })
    if (url.pathname === root || url.pathname === root + existing.id) return ok(existing)
    throw new Error("Unexpected request " + req.path)
  })
}
function mount() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } }
  })
  return render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <QueryClientProvider client={queryClient}>
        <EvaluationsTab />
      </QueryClientProvider>
    </ConfigProvider>
  )
}
async function wizard(editing = false) {
  if (editing) useEvaluationsStore.setState({ selectedEvalId: definition.id })
  mount()
  if (editing)
    await waitFor(() =>
      expect(screen.getByTestId("evaluations-detail-card")).toHaveTextContent(definition.id)
    )
  fireEvent.click(
    within(screen.getByTestId("evaluations-list-card")).getByText(
      editing ? "Edit" : "New evaluation",
      { selector: "button span", exact: true }
    )
  )
  const form = within(
    await screen.findByRole("dialog", { name: editing ? "Edit evaluation" : "New evaluation" })
  )
  if (!editing)
    fireEvent.change(form.getByLabelText(/Name/, { selector: "input" }), {
      target: { value: "new_wizard" }
    })
  fireEvent.click(form.getByText("Next", { selector: "button span", exact: true }))
  await form.findByText("Advanced options", { exact: true })
  fireEvent.click(form.getByText("Next", { selector: "button span", exact: true }))
  await form.findByRole("combobox", { name: /Dataset/ })
  return form
}
async function choose(form: ReturnType<typeof within>, label: string) {
  const select = form.getByRole("combobox", { name: /Dataset/ })
  fireEvent.mouseDown(select)
  fireEvent.change(select, { target: { value: label } })
  fireEvent.click(await screen.findByTitle(label))
}
function clickAction(form: ReturnType<typeof within>, name: string) {
  fireEvent.click(form.getByText(name, { selector: "button span", exact: true }))
}
describe("evaluation wizard dataset choices", () => {
  beforeEach(() => {
    transport.mockReset()
    useEvaluationsStore.getState().resetStore()
  })
  afterEach(cleanup)

  it.each([false, true])(
    "submits dataset 51 from the create/edit form (edit=%s)",
    async (editing) => {
      serve((offset) =>
        ok({ data: datasets.slice(offset, offset + 50), total: 51, has_more: offset === 0 })
      )
      const form = await wizard(editing)
      await waitFor(() => expect(offsets()).toEqual([0]))
      clickAction(form, "Load more datasets")
      await choose(form, "Dataset 51")
      expect(form.queryByRole("button", { name: "Load more datasets" })).toBeNull()
      clickAction(form, editing ? "Save" : "Create")
      const method = editing ? "PATCH" : "POST"
      await waitFor(() =>
        expect(
          transport.mock.calls.map(([req]) => req).find((req) => req.method === method)
        ).toMatchObject({
          path: editing ? root + definition.id : root,
          body: { name: editing ? "owned" : "new_wizard", dataset_id: "ds-51" }
        })
      )
      expect(offsets()).toEqual([0, 50])
    }
  )

  it("retains the selected dataset and draft while retrying a later page", async () => {
    let attempts = 0
    serve((offset) =>
      offset === 0
        ? ok({ data: datasets.slice(0, 50), total: 51, has_more: true })
        : ++attempts === 1
          ? unavailable
          : ok({ data: [datasets[50]], total: 51, has_more: false })
    )
    const form = await wizard(true)
    await form.findByText("Dataset 1", { exact: true })
    clickAction(form, "Load more datasets")
    await form.findByRole("alert")
    expect(form.getByText("Dataset 1", { exact: true })).toBeVisible()
    clickAction(form, "Retry")
    await waitFor(() => expect(form.queryByRole("alert")).toBeNull())
    clickAction(form, "Save")
    await waitFor(() =>
      expect(
        transport.mock.calls.map(([req]) => req).find((req) => req.method === "PATCH")
      ).toMatchObject({ body: { description: "Keep me" } })
    )
    expect(
      transport.mock.calls.map(([req]) => req).find((req) => req.method === "PATCH")?.body
        ?.dataset_id
    ).toBeUndefined()
    expect(offsets()).toEqual([0, 50, 50])
  })

  it("clears an existing selection explicitly while leaving an untouched dataset unchanged", async () => {
    serve(() => ok({ data: datasets.slice(0, 2), total: 2, has_more: false }))
    const form = await wizard(true)
    await form.findByText("Dataset 1", { exact: true })
    const field = form.getByRole("combobox", { name: /Dataset/ }).closest(".ant-select")
    const clear = field?.querySelector(".ant-select-clear")
    expect(clear).toBeTruthy()
    fireEvent.mouseDown(clear!)
    fireEvent.click(clear!)
    fireEvent.click(form.getByText("Save", { selector: "button span", exact: true }))
    await waitFor(() =>
      expect(
        transport.mock.calls.map(([req]) => req).find((req) => req.method === "PATCH")
      ).toMatchObject({ body: { dataset_id: null } })
    )
  })

  it("offers no further page for a complete catalog", async () => {
    serve(() => ok({ data: datasets.slice(0, 2), total: 2, has_more: false }))
    const form = await wizard()
    await choose(form, "Dataset 2")
    expect(form.queryByRole("button", { name: "Load more datasets" })).toBeNull()
    expect(offsets()).toEqual([0])
  })

  it("retries a rejected first page at offset zero and exposes later choices only when requested", async () => {
    let attempts = 0
    serve(() =>
      ++attempts === 1
        ? unavailable
        : ok({ data: datasets.slice(0, 50), total: 51, has_more: true })
    )
    const form = await wizard()
    await form.findByRole("alert")
    clickAction(form, "Retry")
    await form.findByRole("button", { name: "Load more datasets" })
    expect(offsets()).toEqual([0, 0])
  })

  it("keeps one option per ID across overlapping pages and coalesces repeated activation", async () => {
    let finish!: (value: unknown) => void
    serve((o) =>
      o === 0
        ? ok({ data: datasets.slice(0, 50), total: 52, has_more: true })
        : new Promise((resolve) => {
            finish = resolve
          })
    )
    const form = await wizard()
    const more = await form.findByRole("button", { name: "Load more datasets" })
    fireEvent.click(more)
    fireEvent.click(more)
    await waitFor(() => expect(offsets()).toEqual([0, 50]))
    await act(async () => finish(ok({ data: datasets.slice(49), total: 52, has_more: false })))
    const select = form.getByRole("combobox", { name: /Dataset/ })
    fireEvent.mouseDown(select)
    fireEvent.change(select, { target: { value: "Dataset 50" } })
    expect(await screen.findAllByTitle("Dataset 50")).toHaveLength(1)
  })
})
