import React, { Suspense } from "react"
import { render, screen, within } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { describe, expect, it, vi } from "vitest"
import FlashcardsPage from "@web/pages/flashcards"
import { DeferredOptionsRoute } from "@/routes/deferred-options-route"
import { ROUTE_ERROR_FIXTURE_QUERY_KEY } from "@/components/Common/RouteErrorBoundary"

vi.mock("~/components/Layouts/Layout", () => ({
  default: ({ children }: { children: React.ReactNode }) => <main>{children}</main>
}))
vi.mock("@/components/Flashcards/FlashcardsWorkspace", () => ({
  FlashcardsWorkspace: () => <h1>Flashcards workspace</h1>
}))
// The options registry also imports its home page eagerly.
vi.mock("@/routes/option-index", () => ({ default: () => null }))

const routes = [
  { name: "Next /flashcards page", element: <FlashcardsPage /> },
  {
    name: "extension options /flashcards route",
    // OptionsRouteShell dispatches /flashcards through the shared extension registry.
    element: (
      <DeferredOptionsRoute
        attemptedRoute="/flashcards"
        capabilities={null}
        capabilitiesLoading={false}
        label="Loading"
        description="Loading Flashcards"
      />
    )
  }
]

describe.each(routes)("$name", ({ element }) => {
  const renderRoute = (path: string) =>
    render(
      <MemoryRouter initialEntries={[path]}>
        <Suspense fallback={null}>{element}</Suspense>
      </MemoryRouter>
    )

  it("renders the Flashcards workspace inside the shared layout", async () => {
    renderRoute("/flashcards")
    const layout = await screen.findByRole("main")
    expect(within(layout).getByRole("heading", { name: "Flashcards workspace" })).toBeVisible()
  })

  it("identifies Flashcards when its route boundary handles a failure", async () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {})
    try {
      renderRoute(`/flashcards?${ROUTE_ERROR_FIXTURE_QUERY_KEY}=flashcards`)
      expect(await screen.findByTestId("route-error-route-label")).toHaveTextContent("Flashcards")
    } finally {
      consoleError.mockRestore()
    }
  })
})
