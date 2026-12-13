import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"
import { RecipientSharedLibrary } from "@/routes/option-shared-with-me"

const transport = vi.hoisted(() => ({ fetch: vi.fn() }))
vi.mock("@/services/tldw/auth-fetch", () => ({ fetchWithTldwAuth: transport.fetch }))
vi.mock("@/services/tldw-server", () => ({ getTldwServerURL: async () => "http://fixture" }))
vi.mock("~/components/Layouts/Layout", () => ({ default: ({ children }: { children: React.ReactNode }) => children }))

const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status })
const link = { link_id: 7, owner_user_id: 42, name: "Reading selections" }

function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  client.setQueryData(["sharing", "shared-with-me"], { items: [{
    share_id: 99, workspace_id: "old", workspace_name: "Previous recipient's workspace", owner_user_id: 42,
    access_level: "view_chat", allow_clone: false
  }], total: 1 })
  render(<QueryClientProvider client={client}><MemoryRouter><RecipientSharedLibrary /></MemoryRouter></QueryClientProvider>)
  expect(screen.queryByText("Previous recipient's workspace")).toBeNull()
}

describe("recipient Chatbook library", () => {
  beforeEach(() => { transport.fetch.mockReset() })

  it("uses the shared alert when the linked Chatbook list fails to load", async () => {
    transport.fetch.mockImplementation(async (url: string) =>
      url.endsWith("/linked-chatbooks")
        ? reply({ detail: "Could not load shared Chatbooks" }, 503)
        : reply({ items: [], total: 0 })
    )
    mount()

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveAttribute("data-ds-component", "Alert")
    expect(alert).toHaveTextContent("Could not load shared Chatbooks")
  })

  it("activates the authenticated owner preview and rechecks it after closing", async () => {
    let revoked = false
    transport.fetch.mockImplementation(async (url: string) => {
      if (url.endsWith("/shared-with-me")) return reply({ items: [], total: 0 })
      if (url.endsWith("/linked-chatbooks")) return reply({ items: [link] })
      return revoked ? reply({ detail: "Shared Chatbook unavailable" }, 404) : reply({
        name: "Owner preview", description: "Current owner description", content_counts: { note: 3 }
      })
    })
    mount()
    const open = await screen.findByRole("button", { name: "Preview Reading selections" })
    open.focus()
    await userEvent.setup().keyboard("{Enter}")
    expect(await screen.findByText("Current owner description")).toBeInTheDocument()
    expect(transport.fetch.mock.calls.some(([url]) => url.endsWith("/linked-chatbooks/7/preview"))).toBe(true)
    fireEvent.click(screen.getByRole("button", { name: "Close preview" }))
    revoked = true
    fireEvent.click(open)
    const dialog = await screen.findByRole("dialog", { name: link.name })
    const alert = await within(dialog).findByRole("alert")
    expect(alert).toHaveAttribute("data-ds-component", "Alert")
    expect(alert).toHaveTextContent("Shared Chatbook unavailable")
    expect(screen.queryByText("Current owner description")).not.toBeInTheDocument()
  })

  it("drops the old recipient's selection when their account changes during a preview", async () => {
    let owner = true
    let finish: (response: Response) => void = () => {}
    transport.fetch.mockImplementation(async (url: string) => {
      if (url.endsWith("/shared-with-me")) return reply({ items: owner ? [{
        share_id: 8, workspace_id: "active", workspace_name: "First recipient workspace", owner_user_id: 42,
        access_level: "view_chat", allow_clone: false
      }] : [], total: owner ? 1 : 0 })
      if (url.endsWith("/linked-chatbooks")) return reply({ items: owner ? [link] : [] })
      return new Promise<Response>((resolve) => { finish = resolve })
    })
    mount()
    fireEvent.click(await screen.findByRole("button", { name: "Preview Reading selections" }))
    expect(await screen.findByText("First recipient workspace")).toBeInTheDocument()
    await waitFor(() => expect(transport.fetch.mock.calls.some(([url]) => url.endsWith("7/preview"))).toBe(true))
    act(() => { owner = false; window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(screen.queryByRole("button", { name: "Preview Reading selections" })).toBeNull())
    expect(screen.queryByText("First recipient workspace")).toBeNull()
    await act(async () => { finish(reply({ name: "Prior account", description: "Prior secret", content_counts: {} })) })
    expect(screen.queryByText("Prior secret")).not.toBeInTheDocument()
  })
})
