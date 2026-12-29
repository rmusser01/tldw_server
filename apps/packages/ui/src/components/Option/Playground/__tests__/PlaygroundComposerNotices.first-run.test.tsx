import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"

import type { PlaygroundComposerNoticesProps } from "../PlaygroundComposerNotices"

const navigate = vi.fn()
const useFirstRunCheckMock = vi.fn()

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => navigate
  }
})

vi.mock("@/hooks/useFirstRunCheck", () => ({
  useFirstRunCheck: () => useFirstRunCheckMock()
}))

vi.mock("@/components/PersonaGarden/FirstRunBanner", () => ({
  FirstRunBanner: ({
    variant,
    onResume,
    onDismiss
  }: {
    variant: "resume" | "nudge"
    onResume?: () => void
    onDismiss: () => void
  }) => (
    <div data-testid={`first-run-banner-${variant}`}>
      <button type="button" onClick={onResume}>
        Resume setup
      </button>
      <button type="button" onClick={onDismiss}>
        Dismiss banner
      </button>
    </div>
  )
}))

vi.mock("../ModelRecommendationsPanel", () => ({
  ModelRecommendationsPanel: () => null
}))

import { PlaygroundComposerNotices } from "../PlaygroundComposerNotices"

const buildProps = (): PlaygroundComposerNoticesProps => ({
  modeAnnouncement: null,
  characterPendingApply: false,
  selectedCharacterGreeting: null,
  selectedCharacterName: null,
  compareModeActive: false,
  compareSelectedModels: [],
  compareSelectedModelLabels: [],
  compareNeedsMoreModels: false,
  compareSharedContextLabels: [],
  compareInteroperabilityNotices: [],
  noticesExpanded: false,
  setNoticesExpanded: vi.fn(),
  contextDeltaLabels: [],
  contextConflictWarnings: [],
  visibleModelRecommendations: [],
  sessionInsightsTotalTokens: 0,
  jsonMode: false,
  isConnectionReady: true,
  connectionUxState: "connected",
  isProMode: false,
  selectedModel: null,
  systemPrompt: null,
  selectedCharacter: null,
  ragPinnedResultsLength: 0,
  startupTemplateDraftName: "",
  setStartupTemplateDraftName: vi.fn(),
  startupTemplates: [],
  handleSaveStartupTemplate: vi.fn(),
  handleOpenStartupTemplatePreview: vi.fn(),
  setOpenModelSettings: vi.fn(),
  setOpenActorSettings: vi.fn(),
  setMessageValue: vi.fn(),
  textAreaFocus: vi.fn(),
  openModelApiSelector: vi.fn(),
  openSessionInsightsModal: vi.fn(),
  handleModelRecommendationAction: vi.fn(),
  dismissModelRecommendation: vi.fn(),
  getModelRecommendationActionLabel: vi.fn(() => "Do it"),
  wrapComposerProfile: (_id, element) => element,
  t: ((_key: string, fallback?: string | { defaultValue?: string }) => {
    if (typeof fallback === "string") return fallback
    return fallback?.defaultValue ?? _key
  }) as PlaygroundComposerNoticesProps["t"]
})

const mockNoFirstRunBanner = () => {
  useFirstRunCheckMock.mockReturnValue({
    shouldShowSetup: false,
    resumeStep: null,
    loading: false
  })
}

const renderNotices = (props: Partial<PlaygroundComposerNoticesProps> = {}) =>
  render(
    <MemoryRouter>
      <PlaygroundComposerNotices {...buildProps()} {...props} />
    </MemoryRouter>
  )

describe("PlaygroundComposerNotices first-run banner", () => {
  it("omits the duplicate offline action when empty Chat owns connection setup", () => {
    mockNoFirstRunBanner();
    renderNotices({ isConnectionReady: false, showDisconnectedNotice: false });
    expect(screen.queryByTestId("playground-composer-disconnected-notice")).not.toBeInTheDocument();
  });

  it("retains offline recovery for configured or populated conversations", () => {
    mockNoFirstRunBanner();
    renderNotices({ isConnectionReady: false });
    expect(screen.getByTestId("playground-composer-disconnected-notice")).toBeVisible();
    expect(screen.getByRole("link", { name: "Open settings" })).toHaveAttribute("href", "/settings/tldw");
  });

  // CC-03 (#3101): no false "offline" while the first server check runs.
  it("announces Connecting… instead of the offline notice while the first check runs", () => {
    mockNoFirstRunBanner();
    renderNotices({ isConnectionReady: false, connectionPending: true });
    expect(screen.queryByTestId("playground-composer-disconnected-notice")).not.toBeInTheDocument();
    expect(screen.getByTestId("playground-composer-connecting-status")).toHaveTextContent(
      "Connecting to your tldw server\u2026"
    );
  });

  it("names the startup template launcher for assistive technology", () => {
    mockNoFirstRunBanner()
    renderNotices({ isProMode: true })
    expect(screen.getByRole("combobox", { name: "Launch saved template" })).toBeVisible()
  })

  it("uses shared type tokens for Compare notices and context updates", () => {
    mockNoFirstRunBanner()
    renderNotices({
      compareModeActive: true,
      compareSelectedModels: ["research", "fast"],
      compareSelectedModelLabels: ["Research model", "Fast model"],
      contextDeltaLabels: ["Files added"]
    })

    const compare = within(screen.getByTestId("compare-activation-contract"))
    expect(compare.getByText("Compare contract")).toHaveClass("text-label")
    expect(compare.getByText("Research model")).toHaveClass("text-caption")
    expect(compare.getByRole("button", { name: "Review models" })).toHaveClass("text-caption")
    expect(screen.getByText("Files added")).toHaveClass("text-caption")
  })

  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("shows the resume banner when setup is in progress even if first-run gating is false", () => {
    useFirstRunCheckMock.mockReturnValue({
      shouldShowSetup: false,
      resumeStep: "commands",
      loading: false
    })

    render(<PlaygroundComposerNotices {...buildProps()} />)

    expect(screen.getByTestId("first-run-banner-resume")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Resume setup" }))

    expect(navigate).toHaveBeenCalledWith("/persona")
  })

  it("keeps the inline assistant setup nudge available inside chat", () => {
    useFirstRunCheckMock.mockReturnValue({
      shouldShowSetup: true,
      resumeStep: null,
      loading: false
    })

    render(<PlaygroundComposerNotices {...buildProps()} />)

    expect(screen.getByTestId("first-run-banner-nudge")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Resume setup" }))

    expect(navigate).toHaveBeenCalledWith("/persona")
  })

  it("warns when banner dismissal cannot be persisted but still hides the banner", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {})
    const setItemSpy = vi.fn(() => {
      throw new Error("storage unavailable")
    })
    vi.stubGlobal("localStorage", {
      clear: vi.fn(),
      getItem: vi.fn(() => null),
      setItem: setItemSpy
    })

    useFirstRunCheckMock.mockReturnValue({
      shouldShowSetup: true,
      resumeStep: null,
      loading: false
    })

    render(<PlaygroundComposerNotices {...buildProps()} />)

    fireEvent.click(screen.getByRole("button", { name: "Dismiss banner" }))

    expect(warnSpy).toHaveBeenCalledWith(
      "Failed to persist assistant chat nudge dismissal state",
      expect.any(Error)
    )
    expect(setItemSpy).toHaveBeenCalledWith(
      "assistant_nudge_dismissed_chat",
      "true"
    )
    expect(screen.queryByTestId("first-run-banner-nudge")).not.toBeInTheDocument()
  })

  it("renders disconnected composer recovery through the shared alert primitive", () => {
    useFirstRunCheckMock.mockReturnValue({
      shouldShowSetup: false,
      resumeStep: null,
      loading: false
    })

    render(
      <MemoryRouter>
        <PlaygroundComposerNotices
          {...buildProps()}
          isConnectionReady={false}
        />
      </MemoryRouter>
    )

    const notice = screen.getByTestId("playground-composer-disconnected-notice")

    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveAttribute("role", "status")
    expect(screen.getByRole("link", { name: "Open settings" })).toHaveAttribute(
      "href",
      "/settings/tldw"
    )
  })

  it("renders degraded composer recovery through the shared alert primitive", () => {
    const openModelApiSelector = vi.fn()

    useFirstRunCheckMock.mockReturnValue({
      shouldShowSetup: false,
      resumeStep: null,
      loading: false
    })

    render(
      <MemoryRouter>
        <PlaygroundComposerNotices
          {...buildProps()}
          isConnectionReady
          connectionUxState="connected_degraded"
          openModelApiSelector={openModelApiSelector}
        />
      </MemoryRouter>
    )

    const notice = screen.getByTestId("playground-composer-degraded-notice")

    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveAttribute("role", "status")
    fireEvent.click(screen.getByRole("button", { name: "Switch model" }))
    expect(openModelApiSelector).toHaveBeenCalled()
    expect(screen.getByRole("link", { name: "Health & diagnostics" })).toHaveAttribute(
      "href",
      "/settings/health"
    )
  })

  it("shows the expression nudge for a selected character with no expression images", () => {
    mockNoFirstRunBanner()

    renderNotices({
      selectedCharacter: { id: 42, name: "Ada", extensions: {} },
      selectedCharacterName: "Ada"
    })

    expect(screen.getByText(/add expression images/i)).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Edit expressions" })).toHaveAttribute(
      "href",
      "/characters?from=chat-emote-nudge&focus=expressions&characterId=42"
    )
  })

  it("defers expression setup while the character opening is pending", () => {
    mockNoFirstRunBanner()
    renderNotices({
      selectedCharacter: { id: 42, name: "Ada", extensions: {} },
      selectedCharacterName: "Ada",
      deferCharacterAppearanceSetup: true
    })
    expect(screen.queryByRole("link", { name: "Edit expressions" })).not.toBeInTheDocument()
  })

  it("does not show the expression nudge when mood images are configured", () => {
    mockNoFirstRunBanner()

    renderNotices({
      selectedCharacter: {
        id: 42,
        name: "Ada",
        extensions: {
          tldw: {
            mood_images: {
              happy: "https://example.test/happy.png"
            }
          }
        }
      },
      selectedCharacterName: "Ada"
    })

    expect(screen.queryByText(/add expression images/i)).not.toBeInTheDocument()
  })

  it("dismisses the expression nudge with the full scoped storage key", () => {
    mockNoFirstRunBanner()

    renderNotices({
      selectedCharacter: {
        id: 42,
        name: "Ada",
        server_url: "http://localhost:8000",
        user_id: 7,
        extensions: {}
      },
      selectedCharacterName: "Ada"
    })

    fireEvent.click(
      screen.getByRole("button", { name: /dismiss expression image setup/i })
    )

    expect(
      localStorage.getItem(
        "character-expression-nudge:server:http://localhost:8000:user:7:character:42"
      )
    ).toBe("true")
    expect(screen.queryByText(/add expression images/i)).not.toBeInTheDocument()
  })

  it("includes prop-provided expression nudge user scope in the storage key", () => {
    mockNoFirstRunBanner()

    renderNotices({
      selectedCharacter: {
        id: 42,
        name: "Ada",
        extensions: {}
      },
      selectedCharacterName: "Ada",
      serverScope: "http://localhost:8000",
      userScope: "auth:multi-user:org:7:user:user-42"
    })

    fireEvent.click(
      screen.getByRole("button", { name: /dismiss expression image setup/i })
    )

    const scopedKey =
      "character-expression-nudge:server:http://localhost:8000:user:auth:multi-user:org:7:user:user-42:character:42"
    expect(localStorage.getItem(scopedKey)).toBe("true")
    expect(scopedKey).not.toContain("raw-access-token")
    expect(scopedKey).not.toContain("raw-api-key")
  })

  it("keeps expression nudge dismissal scoped by server", () => {
    mockNoFirstRunBanner()

    const { unmount } = renderNotices({
      selectedCharacter: {
        id: 42,
        name: "Ada",
        server_url: "http://localhost:8000",
        extensions: {}
      },
      selectedCharacterName: "Ada"
    })

    fireEvent.click(
      screen.getByRole("button", { name: /dismiss expression image setup/i })
    )
    unmount()

    renderNotices({
      selectedCharacter: {
        id: 42,
        name: "Ada",
        server_url: "http://127.0.0.1:8000",
        extensions: {}
      },
      selectedCharacterName: "Ada"
    })

    expect(screen.getByText(/add expression images/i)).toBeInTheDocument()
  })

  it("keeps session-only expression nudge dismissal scoped by id-less character", () => {
    mockNoFirstRunBanner()

    const { rerender } = render(
      <MemoryRouter>
        <PlaygroundComposerNotices
          {...buildProps()}
          selectedCharacter={{ name: "Nameless", extensions: {} }}
          selectedCharacterName="Nameless"
        />
      </MemoryRouter>
    )

    fireEvent.click(
      screen.getByRole("button", { name: /dismiss expression image setup/i })
    )
    expect(screen.queryByText(/add expression images/i)).not.toBeInTheDocument()

    rerender(
      <MemoryRouter>
        <PlaygroundComposerNotices
          {...buildProps()}
          selectedCharacter={{ name: "Other", extensions: {} }}
          selectedCharacterName="Other"
        />
      </MemoryRouter>
    )

    expect(screen.getByText(/add expression images/i)).toBeInTheDocument()
  })

  it("dismisses the expression nudge without broad storage when no stable character id exists", () => {
    mockNoFirstRunBanner()

    renderNotices({
      selectedCharacter: { name: "Nameless", extensions: {} },
      selectedCharacterName: "Nameless"
    })

    fireEvent.click(
      screen.getByRole("button", { name: /dismiss expression image setup/i })
    )

    expect(screen.queryByText(/add expression images/i)).not.toBeInTheDocument()
    expect(
      Object.keys(localStorage).some((key) =>
        key.startsWith("character-expression-nudge")
      )
    ).toBe(false)
  })
})
