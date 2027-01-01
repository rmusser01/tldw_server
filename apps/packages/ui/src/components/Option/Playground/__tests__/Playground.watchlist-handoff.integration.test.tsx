// @vitest-environment jsdom
import React from "react"
import { useLocation } from "react-router-dom"
import { beforeEach, describe, expect, it } from "vitest"
import {
  createFakeTldwServer,
  HARNESS_WAIT,
  renderPlayground,
  resetPlaygroundHarness,
  screen,
  waitFor
} from "./harness/playground-harness"
import { clearSetting, getSetting, setSetting } from "@/services/settings"
import { DISCUSS_WATCHLIST_PROMPT_SETTING } from "@/services/settings/ui-settings"
import { useStoreMessageOption } from "@/store/option"

const AddressProbe = () => {
  const location = useLocation()
  return (
    <output data-testid="watchlist-handoff-address">
      {`${location.pathname}${location.search}`}
    </output>
  )
}

describe("PlaygroundForm Watchlists chat handoff (Batch 1B)", { timeout: 60_000 }, () => {
  beforeEach(async () => {
    await resetPlaygroundHarness()
    await clearSetting(DISCUSS_WATCHLIST_PROMPT_SETTING)
  })

  it("consumes stored Watchlists handoff once, clears setting, does not re-fire on typing, attaches mediaId to RAG, and renders a dismissible provenance chip", async () => {
    await setSetting(DISCUSS_WATCHLIST_PROMPT_SETTING, {
      handoffId: "handoff-rag-1",
      returnPath: "/watchlists?watchlist=7&tab=updates",
      articles: [
        {
          title: "Critical CVE Advisory",
          url: "https://security.example/cve-1",
          content: "<p>Patch <b>immediately</b></p>",
          sourceType: "item",
          mediaId: 42
        }
      ]
    })

    const view = await renderPlayground({
      server: createFakeTldwServer(),
      extras: <AddressProbe />,
      initialPath: "/chat"
    })

    // Provenance chip appears with title & Return to Watchlists link
    await waitFor(() => {
      expect(
        screen.getByTestId("playground-watchlist-handoff-banner")
      ).toHaveTextContent("From Watchlists:")
      expect(
        screen.getByTestId("playground-watchlist-handoff-banner")
      ).toHaveTextContent("Critical CVE Advisory")
    }, HARNESS_WAIT)
    expect(screen.getByTestId("playground-watchlist-handoff-banner")).toHaveClass("text-caption")

    // Setting was cleared immediately after consumption
    await waitFor(async () => {
      expect(await getSetting(DISCUSS_WATCHLIST_PROMPT_SETTING)).toBeUndefined()
    }, HARNESS_WAIT)

    // RAG mode + mediaId attached
    expect(useStoreMessageOption.getState().chatMode).toBe("rag")
    expect(useStoreMessageOption.getState().ragMediaIds).toEqual([42])

    // Dispatching the exact same handoffId again does NOT double-inject
    window.dispatchEvent(
      new CustomEvent("tldw:discuss-watchlist", {
        detail: {
          handoffId: "handoff-rag-1",
          articles: [
            {
              title: "Critical CVE Advisory",
              content: "Patch immediately",
              sourceType: "item",
              mediaId: 42
            }
          ]
        }
      })
    )

    // Typing additional keystrokes does NOT re-trigger handoff injection
    const composer = screen.getByRole("textbox") as HTMLTextAreaElement
    await view.user.type(composer, " Follow-up question")
    const occurrences = (composer.value.match(/Critical CVE Advisory/g) || []).length
    expect(occurrences).toBeLessThanOrEqual(1)

    const returnButton = screen.getByRole("button", { name: "Return to Watchlists" })
    returnButton.focus()
    await view.user.keyboard("{Enter}")
    await waitFor(() => {
      expect(screen.getByTestId("watchlist-handoff-address").textContent).toBe(
        "/watchlists?watchlist=7&tab=updates"
      )
    }, HARNESS_WAIT)
  })

  it("does not clobber unrelated RAG state when handoff has no mediaId, and dismisses the provenance chip", async () => {
    const view = await renderPlayground({
      server: createFakeTldwServer(),
      extras: <AddressProbe />,
      initialPath: "/chat"
    })

    // Pre-existing RAG selection on /chat
    useStoreMessageOption.getState().setChatMode("rag")
    useStoreMessageOption.getState().setRagMediaIds([999])

    window.dispatchEvent(
      new CustomEvent("tldw:discuss-watchlist", {
        detail: {
          handoffId: "handoff-no-media-2",
          articles: [
            {
              title: "Morning Briefing",
              content: "Headline summary",
              sourceType: "output"
            }
          ]
        }
      })
    )

    await waitFor(() => {
      expect(
        screen.getByTestId("playground-watchlist-handoff-banner")
      ).toHaveTextContent("Morning Briefing")
    }, HARNESS_WAIT)

    // Unrelated RAG state was NOT wiped out
    expect(useStoreMessageOption.getState().chatMode).toBe("rag")
    expect(useStoreMessageOption.getState().ragMediaIds).toEqual([999])

    const composer = screen.getByRole("textbox") as HTMLTextAreaElement
    const draft = composer.value
    const dismiss = screen.getByRole("button", { name: "Dismiss Watchlists context" })
    dismiss.focus()
    await view.user.keyboard("{Enter}")
    expect(
      screen.queryByTestId("playground-watchlist-handoff-banner")
    ).not.toBeInTheDocument()
    expect(composer).toHaveValue(draft)
    expect(useStoreMessageOption.getState().ragMediaIds).toEqual([999])
  })
})
