import React from "react"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { CompanionHomeShell } from "../CompanionHomeShell"

const fetchModels = vi.hoisted(() => vi.fn())
const connection = vi.hoisted(() => ({ connected: true, demo: false }))
vi.mock("@/hooks/useConnectionState", () => ({ useIsConnected: () => connection.connected }))
vi.mock("@/context/demo-mode", () => ({
  useSafeDemoMode: () => ({ demoEnabled: connection.demo })
}))
vi.mock("@/services/tldw-server", () => ({ fetchChatModels: fetchModels }))
vi.mock("../CompanionHomePage", () => ({ CompanionHomePage: () => null }))
vi.mock("@/components/Common/StorageQuotaBanner", () => ({
  StorageQuotaBanner: () => null
}))

function renderHome() {
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <MemoryRouter>
        <CompanionHomeShell surface="options" />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

beforeEach(() => {
  fetchModels.mockReset()
  connection.connected = true
  connection.demo = false
})

it("does not claim providers are missing while discovery is pending", async () => {
  let resolve!: (models: unknown[]) => void
  fetchModels.mockReturnValue(
    new Promise((done) => {
      resolve = done
    })
  )
  renderHome()
  try {
    expect(
      screen.queryByRole("link", { name: "Review model setup" })
    ).not.toBeInTheDocument()
  } finally {
    resolve([{ id: "local-model" }])
  }
})

it("does not claim providers are missing when discovery fails", async () => {
  fetchModels.mockRejectedValue(new Error("Offline"))
  renderHome()
  await waitFor(() => expect(fetchModels).toHaveBeenCalled())
  expect(
    screen.queryByRole("link", { name: "Review model setup" })
  ).not.toBeInTheDocument()
})

it("links empty discovery to readiness and setup guidance without promising a provider editor", async () => {
  fetchModels.mockResolvedValue([])
  renderHome()
  expect(
    await screen.findByRole("link", { name: "Review model setup" })
  ).toHaveAttribute("href", "/settings/model")
  expect(
    screen.getByText(/readiness and server setup guidance/i)
  ).toBeInTheDocument()
  expect(screen.queryByText(/Connect a local model server or a hosted provider in Model Settings/)).not.toBeInTheDocument()
})

it.each([
  { name: "configured", models: [{ id: "recovered-model" }] },
  { name: "empty", models: [] }
])("retries a failed lookup and renders a $name catalog", async ({ models }) => {
  const user = userEvent.setup()
  let resolve!: (value: unknown[]) => void
  fetchModels.mockRejectedValueOnce(new Error("Service unavailable"))
    .mockImplementationOnce(() => new Promise(done => { resolve = done }))
  renderHome()
  const error = await screen.findByRole("alert")
  const retry = within(error).getByRole("button", { name: "Retry" })
  expect(error).toHaveTextContent("Unable to load models from server")
  expect(screen.queryByRole("link", { name: "Review model setup" })).toBeNull()
  retry.focus()
  await user.keyboard("{Enter}")
  await waitFor(() => expect(fetchModels).toHaveBeenCalledTimes(2))
  expect(screen.queryByRole("link", { name: "Review model setup" })).toBeNull()
  await act(async () => resolve(models))
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
  if (models.length === 0) expect(await screen.findByRole("link", { name: "Review model setup" })).toHaveAttribute("href", "/settings/model")
  else expect(screen.queryByRole("link", { name: "Review model setup" })).toBeNull()
})

it.each([
  { connected: false, demo: false },
  { connected: true, demo: true }
])("preserves the disconnected and demo states ($connected, $demo)", async (state) => {
  Object.assign(connection, state)
  renderHome()
  expect(fetchModels).not.toHaveBeenCalled()
  expect(screen.queryByRole("alert")).toBeNull()
  expect(screen.queryByRole("link", { name: "Review model setup" })).toBeNull()
  if (state.demo) expect(screen.getByRole("link", { name: "Connect a server" })).toBeVisible()
})
