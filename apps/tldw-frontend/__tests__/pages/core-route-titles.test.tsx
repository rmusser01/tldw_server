import React from "react"
import { cleanup, render, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import Head from "next/head"
import initHeadManager from "next/dist/client/head-manager"
import { HeadManagerContext } from "next/dist/shared/lib/head-manager-context.shared-runtime"

vi.mock("next/router", () => ({
  useRouter: () => ({ asPath: "/media-multi", replace: vi.fn().mockResolvedValue(true) })
}))
vi.mock("@/utils/route-alias-telemetry", () => ({ trackRouteAliasRedirect: vi.fn() }))

vi.mock("next/dynamic", () => ({
  default: (_load: unknown, options: { ssr?: boolean }) => {
    if (options.ssr !== false) throw new Error("Shared routes require browser-only loading")
    return ({ to, documentTitle }: { to?: string; documentTitle?: string }) => (
      <main data-redirect-to={to} data-document-title={documentTitle}>
        Shared route
      </main>
    )
  }
}))

import { RouteRedirect } from "@web/components/navigation/RouteRedirect"
import { withPageTitle } from "@web/components/navigation/withPageTitle"

import Home from "@web/pages/index"
import Setup from "@web/pages/setup"
import Media from "@web/pages/media"
import MediaTrash from "@web/pages/media-trash"
import MediaCompareRedirect from "@web/pages/media-multi"
import Knowledge from "@web/pages/knowledge"
import Flashcards from "@web/pages/flashcards"
import ServerSettings from "@web/pages/settings/tldw"
import ProviderKeys from "@web/pages/settings/provider-keys"
import ActiveSessions from "@web/pages/settings/sessions"
import Notes from "@web/pages/notes"
import Prompts from "@web/pages/prompts"
import Characters from "@web/pages/characters"

afterEach(() => {
  cleanup()
  document.head.innerHTML = ""
})

describe("core route title ownership", () => {
  it("redirects the legacy comparison route to the Media comparison view", () => {
    const { getByRole } = render(<MediaCompareRedirect />)
    const main = getByRole("main")
    expect(main.getAttribute("data-redirect-to")).toBe("/media?view=compare")
    expect(main.getAttribute("data-document-title")).toBe("Compare & Batch Review | tldw")
  })

  it("preserves the registered document title once RouteRedirect mounts", async () => {
    const manager = initHeadManager()
    const MountedMediaCompare = withPageTitle("Compare & Batch Review", () => (
      <RouteRedirect
        to="/media?view=compare"
        documentTitle="Compare & Batch Review | tldw"
      />
    ))
    render(
      <HeadManagerContext.Provider value={manager}>
        <MountedMediaCompare />
      </HeadManagerContext.Provider>
    )
    await waitFor(() =>
      expect(document.title).toBe("Compare & Batch Review | tldw")
    )
  })

  it.each([
    [Home, "Home | tldw"],
    [Setup, "Setup | tldw"],
    [Media, "Media | tldw"],
    [MediaTrash, "Trash | tldw"],
    [MediaCompareRedirect, "Compare & Batch Review | tldw"],
    [Knowledge, "Knowledge | tldw"],
    [Flashcards, "Flashcards | tldw"],
    [ServerSettings, "Server Settings | tldw"],
    [ProviderKeys, "Provider Keys | tldw"],
    [ActiveSessions, "Active sessions | tldw"],
    [Notes, "Notes | tldw"],
    [Prompts, "Prompts | tldw"],
    [Characters, "Characters | tldw"]
  ] as const)("replaces previous private metadata with %s", async (Page, title) => {
    const manager = initHeadManager()
    const { rerender } = render(
      <HeadManagerContext.Provider value={manager}>
        <Head><title>Private Chat</title><meta name="description" content="Private topic" /></Head>
      </HeadManagerContext.Provider>
    )
    await waitFor(() => expect(document.title).toBe("Private Chat"))
    rerender(<HeadManagerContext.Provider value={manager}><Page /></HeadManagerContext.Provider>)
    await waitFor(() => expect(document.title).toBe(title))
    expect(document.querySelector('meta[name="description"]')).toBeNull()
    rerender(
      <HeadManagerContext.Provider value={manager}>
        <Head><title>Signed out | tldw</title></Head>
      </HeadManagerContext.Provider>
    )
    await waitFor(() => expect(document.title).toBe("Signed out | tldw"))
  })
})
