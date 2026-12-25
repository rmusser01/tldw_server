import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { Link, MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useTutorialStore } from "@/store/tutorials"
import { PageHelpModal, type PageHelpModalProps } from "../PageHelpModal"
import { PageHelpModalHost } from "../PageHelpModalHost"

const route = vi.hoisted(() => ({ tutorials: [] as unknown[] }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: unknown) =>
      typeof fallback === "string" ? fallback : key
  })
}))

vi.mock("@/tutorials", () => ({
  getTutorialsForRoute: () => route.tutorials
}))

const tab = (name: string) => screen.getByRole("button", { name })

beforeEach(() => {
  route.tutorials = []
  useTutorialStore.setState({ completedTutorials: [], isHelpModalOpen: false })
})

describe("Page Help tab selection", () => {
  it("keeps a tab clicked as soon as the lazy dialog is committed", async () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <PageHelpModalHost />
      </MemoryRouter>
    )
    // Runs in the microtask after the commit, before React's passive effects.
    // Uses a native click because fireEvent's act() would flush them first.
    let clicked = false
    const observer = new MutationObserver(() => {
      const glossary = Array.from(document.querySelectorAll("button")).find(
        (button) => button.textContent === "Glossary"
      )
      if (!glossary || clicked) return
      clicked = true
      glossary.click()
    })
    observer.observe(document.body, { childList: true, subtree: true })
    try {
      act(() => window.dispatchEvent(new CustomEvent("tldw:open-shortcuts-modal")))
      await screen.findByRole("dialog", { name: "Page Help" })
      await act(async () => {})
    } finally {
      observer.disconnect()
    }

    expect(clicked).toBe(true)
    expect(tab("Glossary")).toHaveAttribute("aria-pressed", "true")
  })

  describe("after the user picked a tab", () => {
    const ui = (props: PageHelpModalProps = {}) => (
      <MemoryRouter initialEntries={["/chat"]}>
        <Link to="/notes">Notes page</Link>
        <PageHelpModal {...props} />
      </MemoryRouter>
    )
    const openAndPickGlossary = () => {
      useTutorialStore.getState().openHelpModal()
      const view = render(ui())
      expect(tab("Shortcuts")).toHaveAttribute("aria-pressed", "true")
      fireEvent.click(tab("Glossary"))
      expect(tab("Glossary")).toHaveAttribute("aria-pressed", "true")
      return view
    }

    it("resets when the requested initial tab changes", () => {
      const { rerender } = openAndPickGlossary()
      rerender(ui({ initialTab: "tutorials" }))
      expect(tab("Tutorials")).toHaveAttribute("aria-pressed", "true")
    })

    it("resets when the default tab changes", () => {
      openAndPickGlossary()
      route.tutorials = [
        { id: "a", labelKey: "a", labelFallback: "A", descriptionKey: "a", descriptionFallback: "A", steps: [] }
      ]
      act(() => useTutorialStore.setState({ completedTutorials: ["other"] }))
      expect(screen.getByRole("button", { name: /^Tutorials/ })).toHaveAttribute("aria-pressed", "true")
    })

    it("resets when the pathname changes", () => {
      openAndPickGlossary()
      fireEvent.click(screen.getByRole("link", { name: "Notes page" }))
      expect(tab("Shortcuts")).toHaveAttribute("aria-pressed", "true")
    })
  })
})
