import React from "react"
import { act, render, screen, waitFor } from "@testing-library/react"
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
