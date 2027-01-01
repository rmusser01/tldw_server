import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { ChatProviderEndpoint } from "../ChatProviderEndpoint"
import { invalidateChatModels } from "@/services/chat-models-invalidation"

const { getProviders } = vi.hoisted(() => ({ getProviders: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { initialize: vi.fn(async () => {}), getProviders }
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))

it("shows only the matching local provider origin from the current catalog", async () => {
  getProviders.mockResolvedValueOnce({ providers: [
    { name: "llama", type: "local", endpoint: "http://user:password@llama.test:8030/private/route?key=secret" },
    { name: "ollama", type: "local", endpoint: "http://other.test:11434" }
  ] }).mockResolvedValueOnce({ providers: [
    { name: "llama", type: "commercial", endpoint: "https://unrelated.test" }
  ] })
  const client = new QueryClient()
  const view = render(<QueryClientProvider client={client}><ChatProviderEndpoint provider="llama.cpp" /></QueryClientProvider>)
  try {
    expect(await screen.findByText("http://llama.test:8030")).toBeVisible()
    expect(view.container.textContent).not.toMatch(/other\.test|password|private|secret/)
    act(invalidateChatModels)
    await waitFor(() => expect(getProviders).toHaveBeenCalledTimes(2))
    expect(view.container.textContent).toBe("")
  } finally {
    view.unmount()
    client.clear()
  }
})
