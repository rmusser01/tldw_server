import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fetchWithTldwAuth } from "@/services/tldw/auth-fetch"
import { sharingKeys } from "@/hooks/useSharing"
import { PublicShare } from "../PublicShare"

const connection = vi.hoisted(() => ({ base: "http://localhost" }))
vi.mock("@/services/tldw-server", () => ({
  getTldwServerURL: async () => connection.base
}))
vi.mock("@/services/tldw/auth-fetch", () => ({ fetchWithTldwAuth: vi.fn() }))

const preview = (protectedLink: boolean) => ({
  resource_type: "workspace",
  resource_name: "Shared notes",
  access_level: "view_chat",
  allow_clone: false,
  is_password_protected: protectedLink
})

const mount = (
  token: string,
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
) => {
  const route = (value: string) => (
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <PublicShare token={value} />
      </MemoryRouter>
    </QueryClientProvider>
  )
  const view = render(route(token))
  return (value: string) => view.rerender(route(value))
}

describe("ordinary public share import", () => {
  beforeEach(() => {
    connection.base = "http://localhost"
    vi.clearAllMocks()
  })

  it.each([true, false])(
    "submits the expected body once for password protection %s",
    async (protectedLink) => {
      const imported: unknown[] = []
      let finish!: (response: Response) => void
      const result = new Promise<Response>((resolve) => {
        finish = resolve
      })
      vi.mocked(fetchWithTldwAuth).mockImplementation(async (input, init) => {
        const url = String(input)
        if (url.endsWith("/verify")) {
          const body = JSON.parse(String(init?.body))
          return Response.json({
            verified: body.password === "accepted-fixture"
          })
        }
        if (url.endsWith("/import")) {
          imported.push(JSON.parse(String(init?.body)))
          return result
        }
        return Response.json(preview(protectedLink))
      })
      mount("token-a")
      if (protectedLink) {
        const field = await screen.findByPlaceholderText("Enter password")
        fireEvent.change(field, { target: { value: "wrong-fixture" } })
        fireEvent.click(screen.getByRole("button", { name: "Verify Password" }))
        await waitFor(() =>
          expect(
            screen.getByRole("button", { name: "Verify Password" })
          ).toBeEnabled()
        )
        expect(
          screen.queryByRole("button", { name: "Import to My Account" })
        ).toBeNull()
        fireEvent.change(field, { target: { value: "accepted-fixture" } })
        fireEvent.click(screen.getByRole("button", { name: "Verify Password" }))
      }
      const button = await screen.findByRole("button", {
        name: "Import to My Account"
      })
      act(() => {
        button.click()
        button.click()
      })
      await waitFor(() => expect(imported.length).toBeGreaterThan(0))
      expect(imported).toEqual([
        protectedLink ? { password: "accepted-fixture" } : {}
      ])
      await act(async () =>
        finish(Response.json({ message: "Access granted" }))
      )
      await waitFor(() => expect(button).toBeDisabled())
      fireEvent.click(button)
      expect(imported).toHaveLength(1)
    }
  )

  it("keeps a late verification for the previous token out of the replacement route", async () => {
    let finish!: (response: Response) => void
    const result = new Promise<Response>((resolve) => {
      finish = resolve
    })
    vi.mocked(fetchWithTldwAuth).mockImplementation(async (input) =>
      String(input).endsWith("/verify") ? result : Response.json(preview(true))
    )
    const changeToken = mount("first")
    fireEvent.change(await screen.findByPlaceholderText("Enter password"), {
      target: { value: "first-proof" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Verify Password" }))
    await waitFor(() =>
      expect(
        vi
          .mocked(fetchWithTldwAuth)
          .mock.calls.some(([url]) => String(url).includes("/first/verify"))
      ).toBe(true)
    )
    changeToken("second")
    await screen.findByPlaceholderText("Enter password")
    await act(async () => finish(Response.json({ verified: true })))
    expect(
      screen.queryByRole("button", { name: "Import to My Account" })
    ).toBeNull()
    expect(screen.getByPlaceholderText("Enter password")).toHaveValue("")
  })

  it("requires verification on the replacement server before sending a protected import", async () => {
    const imports: string[] = []
    vi.mocked(fetchWithTldwAuth).mockImplementation(async (url) => {
      if (String(url).endsWith("/verify"))
        return Response.json({ verified: true })
      if (String(url).endsWith("/import")) {
        imports.push(String(url))
        return Response.json({ message: "Added to library" })
      }
      return Response.json(preview(true))
    })
    mount("shared-token")
    const verify = async (value: string) => {
      fireEvent.change(await screen.findByPlaceholderText("Enter password"), {
        target: { value }
      })
      fireEvent.click(screen.getByRole("button", { name: "Verify Password" }))
      return screen.findByRole("button", { name: "Import to My Account" })
    }
    const first = await verify("first-server-fixture")
    connection.base = "http://second-server"
    fireEvent.click(first)
    expect(await screen.findByPlaceholderText("Enter password")).toHaveValue("")
    expect(imports).toEqual([])
    fireEvent.click(await verify("second-server-fixture"))
    await waitFor(() =>
      expect(imports).toEqual([
        "http://second-server/api/v1/sharing/public/shared-token/import"
      ])
    )
  })

  it("can retry a transient import and refreshes the recipient library after success", async () => {
    const client = new QueryClient()
    const library = sharingKeys.sharedWithMe()
    client.setQueryData(library, { items: [] })
    let attempts = 0
    const submitted: unknown[] = []
    vi.mocked(fetchWithTldwAuth).mockImplementation(async (url, init) => {
      if (String(url).endsWith("/verify"))
        return Response.json({ verified: true })
      if (String(url).endsWith("/import")) {
        submitted.push(JSON.parse(String(init?.body)))
        attempts += 1
        if (attempts === 1)
          return Response.json({ detail: "Try again" }, { status: 503 })
        return Response.json({ message: "Added to library" })
      }
      return Response.json(preview(true))
    })
    mount("retry-token", client)
    fireEvent.change(await screen.findByPlaceholderText("Enter password"), {
      target: { value: "accepted" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Verify Password" }))
    const button = await screen.findByRole("button", {
      name: "Import to My Account"
    })
    fireEvent.click(button)
    await screen.findByText("Try again")
    expect(client.getQueryState(library)?.isInvalidated).toBe(false)
    fireEvent.click(button)
    await waitFor(() => expect(button).toBeDisabled())
    expect(submitted).toEqual([
      { password: "accepted" },
      { password: "accepted" }
    ])
    expect(client.getQueryState(library)?.isInvalidated).toBe(true)
  })
})
