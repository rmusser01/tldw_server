import { describe, expect, it, vi } from "vitest"

vi.mock("@/services/background-proxy", () => ({
  bgRequest: vi.fn(),
  bgUpload: vi.fn(),
  bgStream: vi.fn()
}))

vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: vi.fn(async () => null),
    set: vi.fn(async () => undefined),
    remove: vi.fn(async () => undefined)
  }),
  safeStorageSerde: {
    serialize: (value: unknown) => value,
    deserialize: (value: unknown) => value
  }
}))

import { TRANSITIONAL_DOMAIN_OVERLAPS } from "@/services/tldw/client-ownership"
import { TldwApiClient, TldwApiClientBase } from "@/services/tldw/TldwApiClient"
import {
  adminMethods,
  characterMethods,
  chatRagMethods,
  collectionsMethods,
  mediaMethods,
  modelsAudioMethods,
  presentationsMethods,
  prototypeWorkspaceMethods,
  servicePromptMethods,
  setupOnboardingMethods,
  visualIdentityMethods,
  webClipperMethods,
  workspaceApiMethods
} from "@/services/tldw/domains"
import { personalContextMethods } from "@/services/tldw/domains/personal-context"

// One row per mixin the composition root applies. The key is the inventory's domain.
const domainMethodSources = {
  admin: adminMethods,
  "workspace-api": workspaceApiMethods,
  presentations: presentationsMethods,
  "models-audio": modelsAudioMethods,
  characters: characterMethods,
  collections: collectionsMethods,
  media: mediaMethods,
  "chat-rag": chatRagMethods,
  "prototype-workspace": prototypeWorkspaceMethods,
  "setup-onboarding": setupOnboardingMethods,
  "web-clipper": webClipperMethods,
  "visual-identity": visualIdentityMethods,
  "service-prompt": servicePromptMethods,
  "personal-context": personalContextMethods
} as const

describe("TldwApiClient ownership guard", () => {
  it("matches the recorded transitional overlap inventory", () => {
    const baseMethodNames = new Set(
      Object.getOwnPropertyNames(TldwApiClientBase.prototype).filter(
        (name) => name !== "constructor"
      )
    )

    const actualOverlaps = Object.fromEntries(
      Object.entries(domainMethodSources).map(([domain, methods]) => [
        domain,
        Object.getOwnPropertyNames(methods)
          .filter((name) => baseMethodNames.has(name))
          .sort()
      ])
    ) as unknown as typeof TRANSITIONAL_DOMAIN_OVERLAPS

    const expectedOverlaps = Object.fromEntries(
      Object.entries(TRANSITIONAL_DOMAIN_OVERLAPS).map(([domain, methods]) => [domain, [...methods].sort()])
    )
    expect(actualOverlaps).toEqual(expectedOverlaps)
  })

  it("watches every mixin the composition root applies", () => {
    const watched = new Set(
      Object.values(domainMethodSources).flatMap((methods) => Object.getOwnPropertyNames(methods))
    )
    // The composed prototype holds what the mixins put there, and nothing else.
    const applied = Object.getOwnPropertyNames(TldwApiClient.prototype).filter((name) => name !== "constructor")
    expect(applied.filter((name) => !watched.has(name))).toEqual([])
  })
})
