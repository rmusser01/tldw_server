import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterAll, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("@/hooks/useTheme", () => ({
  useTheme: () => ({ antdTheme: {} })
}))

vi.mock("@/components/Common/PageAssistProvider", () => ({
  PageAssistProvider: ({ children }: { children: React.ReactNode }) => (
    <>{children}</>
  )
}))

vi.mock("@/context/FontSizeProvider", () => ({
  FontSizeProvider: ({ children }: { children: React.ReactNode }) => (
    <>{children}</>
  )
}))

vi.mock("@/components/Common/LocaleJsonDiagnostics", () => ({
  LocaleJsonDiagnostics: () => null
}))

const visualLoads = vi.hoisted(() => ({ barrel: 0, leaf: 0 }))
vi.mock("@/components/Common/SplashScreen", () => {
  visualLoads.barrel++
  return {
    SplashOverlay: ({ message }: { message: string }) => (
      <div data-testid="splash-overlay">{message}</div>
    )
  }
})
vi.mock("@/components/Common/SplashScreen/SplashOverlay", () => {
  visualLoads.leaf++
  return {
    default: ({ message }: { message: string }) => (
      <div data-testid="splash-overlay">{message}</div>
    )
  }
})

import { emitSplashAfterLoginSuccess, SPLASH_TRIGGER_EVENT } from "@/services/splash-events"
import { AppShell } from "../AppShell"
import { useAnnounce } from "@/components/a11y/LiveAnnouncer"
import { useSetting } from "@/hooks/useSetting"
import { clearSetting, setSetting } from "@/services/settings/registry"
import {
  SPLASH_DISABLED_SETTING,
  SPLASH_ENABLED_CARD_NAMES_SETTING,
  SPLASH_DURATION_SECONDS_SETTING
} from "@/services/settings/ui-settings"

const SplashPreference = () => {
  const [disabled, , meta] = useSetting(SPLASH_DISABLED_SETTING)
  return <output aria-label="Splash preference">{meta.isLoading ? "Loading" : String(disabled)}</output>
}

const Router: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <>{children}</>
)

const FeedbackActions = () => {
  const announce = useAnnounce()
  return (
    <>
      <button type="button" onClick={() => announce("Saved")}>Show success</button>
      <button type="button" onClick={() => announce("Could not save", "assertive")}>Show error</button>
      <button type="button" onClick={() => {
        announce("First export completed")
        announce("Second export completed")
      }}>Show both exports</button>
    </>
  )
}

const originalVisibilityStateDescriptor = Object.getOwnPropertyDescriptor(
  Document.prototype,
  "visibilityState"
)

const setDocumentVisibility = (state: DocumentVisibilityState) => {
  Object.defineProperty(Document.prototype, "visibilityState", {
    configurable: true,
    get: () => state
  })
  document.dispatchEvent(new Event("visibilitychange"))
}

describe("AppShell splash integration", () => {
  beforeEach(async () => {
    await clearSetting(SPLASH_DISABLED_SETTING)
    await clearSetting(SPLASH_ENABLED_CARD_NAMES_SETTING)
    await clearSetting(SPLASH_DURATION_SECONDS_SETTING)
    localStorage.clear()
    setDocumentVisibility("visible")
  })

  afterAll(() => {
    if (originalVisibilityStateDescriptor) {
      Object.defineProperty(
        Document.prototype,
        "visibilityState",
        originalVisibilityStateDescriptor
      )
    }
  })

  it.each([true, false])("hosts stable live regions with the Ant Design app enabled=%s", (includeAntdApp) => {
    render(
      <AppShell router={Router} direction="ltr" emptyDescription="No data" includeAntdApp={includeAntdApp}>
        <FeedbackActions />
      </AppShell>
    )
    const polite = screen.getByTestId("live-announcer-polite")
    const assertive = screen.getByTestId("live-announcer-assertive")
    expect(polite).toHaveAttribute("aria-live", "polite")
    expect(assertive).toHaveAttribute("aria-live", "assertive")
    expect(polite).toBeEmptyDOMElement()
    expect(assertive).toBeEmptyDOMElement()

    const success = screen.getByRole("button", { name: "Show success" })
    success.focus()
    fireEvent.click(success)
    expect(polite).toHaveTextContent("Saved")
    expect(success).toHaveFocus()
    const previous = polite.firstElementChild
    fireEvent.click(success)
    expect(polite.children).toHaveLength(2)
    expect(polite.firstElementChild).toBe(previous)
    expect(polite.lastElementChild).not.toBe(previous)
    expect(polite).toHaveTextContent("Saved")

    fireEvent.click(screen.getByRole("button", { name: "Show both exports" }))
    expect(Array.from(polite.children, node => node.textContent).slice(-2)).toEqual([
      "First export completed", "Second export completed"
    ])

    fireEvent.click(screen.getByRole("button", { name: "Show error" }))
    expect(assertive).toHaveTextContent("Could not save")
    expect(polite).toHaveTextContent("Saved")
  })

  it("does not import optional visuals for hidden application content", () => {
    render(
      <AppShell router={Router} direction="ltr" emptyDescription="No data">
        <button>Usable chat</button>
      </AppShell>
    )
    expect(screen.getByRole("button", { name: "Usable chat" })).toBeEnabled()
    expect(visualLoads.barrel + visualLoads.leaf).toBe(0)
  })

  it("shows splash overlay when splash trigger event fires", async () => {
    render(
      <AppShell router={Router} direction="ltr" emptyDescription="No data">
        <div>App content</div>
      </AppShell>
    )

    expect(screen.queryByTestId("splash-overlay")).not.toBeInTheDocument()

    window.dispatchEvent(new CustomEvent(SPLASH_TRIGGER_EVENT))

    await waitFor(() => {
      expect(screen.getByTestId("splash-overlay")).toBeInTheDocument()
    })
  })

  it.each([
    { disabled: true, cards: ["minimal_fade"] },
    { disabled: false, cards: [] }
  ])("suppresses login splashes for the saved selection %o", async ({ disabled, cards }) => {
    await setSetting(SPLASH_DISABLED_SETTING, disabled)
    await setSetting(SPLASH_ENABLED_CARD_NAMES_SETTING, cards)
    render(
      <AppShell router={Router} direction="ltr" emptyDescription="No data">
        <SplashPreference />
      </AppShell>
    )
    await waitFor(() => expect(screen.getByLabelText("Splash preference")).toHaveTextContent(String(disabled)))
    await act(async () => {
      emitSplashAfterLoginSuccess()
      await vi.dynamicImportSettled()
    })
    expect(screen.queryByTestId("splash-overlay")).not.toBeInTheDocument()
  })

  it("suspends child rendering when hidden and quick ingest is not open", async () => {
    render(
      <AppShell
        router={Router}
        direction="ltr"
        emptyDescription="No data"
        suspendWhenHidden>
        <div data-testid="app-content">App content</div>
      </AppShell>
    )

    expect(screen.getByTestId("app-content")).toBeInTheDocument()

    setDocumentVisibility("hidden")
    await waitFor(() => {
      expect(screen.queryByTestId("app-content")).not.toBeInTheDocument()
    })

    setDocumentVisibility("visible")
    await waitFor(() => {
      expect(screen.getByTestId("app-content")).toBeInTheDocument()
    })
  })

  it("keeps child rendering when hidden if quick ingest modal is open", async () => {
    render(
      <AppShell
        router={Router}
        direction="ltr"
        emptyDescription="No data"
        suspendWhenHidden>
        <div data-testid="app-content">App content</div>
        <div className="quick-ingest-modal">
          <div className="ant-modal-content">Quick ingest modal</div>
        </div>
      </AppShell>
    )

    expect(screen.getByTestId("app-content")).toBeInTheDocument()

    setDocumentVisibility("hidden")
    await waitFor(() => {
      expect(screen.getByTestId("app-content")).toBeInTheDocument()
    })
  })
})
