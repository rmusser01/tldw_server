import { expect, it, vi } from "vitest"

// A static import of the API client here would put the client and every domain mixin into the
// bundle that every page downloads (ADR-160). The mock factory only runs if something loads
// the client while this store is loading.
vi.mock("@/services/tldw/TldwApiClient", () => {
  throw new Error(
    "store/connection must not load the API client: reach connection config through @/services/tldw/config-service"
  )
})

it("loads the connection store without loading the API client", async () => {
  const store = await import("@/store/connection")

  expect(store.useConnectionStore).toBeDefined()
})
