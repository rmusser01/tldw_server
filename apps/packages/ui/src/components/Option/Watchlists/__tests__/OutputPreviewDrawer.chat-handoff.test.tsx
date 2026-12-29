// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import userEvent from "@testing-library/user-event"
import { OutputPreviewDrawer } from "../OutputsTab/OutputPreviewDrawer"
import { WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD } from "@/services/tldw/watchlist-chat-handoff"
import type { WatchlistOutput } from "@/types/watchlists"

/* ------------------------------------------------------------------ */
/*  Hoisted mocks                                                      */
/* ------------------------------------------------------------------ */

const serviceMocks = vi.hoisted(() => ({
  downloadWatchlistOutput: vi.fn(),
  downloadWatchlistOutputBinary: vi.fn()
}))

const artifactMocks = vi.hoisted(() => ({
  fetchWatchlistArtifactBlob: vi.fn(),
  fetchWatchlistArtifactText: vi.fn(),
  createWatchlistArtifactObjectUrl: vi.fn(),
  revokeWatchlistArtifactObjectUrl: vi.fn()
}))

const settingsMocks = vi.hoisted(() => ({
  setSetting: vi.fn()
}))

const navigationMocks = vi.hoisted(() => ({
  navigate: vi.fn()
}))

const routerBehavior = vi.hoisted(() => ({
  throwMissingContext: false
}))

/* ------------------------------------------------------------------ */
/*  Module mocks                                                       */
/* ------------------------------------------------------------------ */

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      values?: Record<string, unknown>
    ) => {
      if (typeof fallbackOrOptions === "string") {
        if (!values) return fallbackOrOptions
        return fallbackOrOptions.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
          const value = values[token]
          return value == null ? "" : String(value)
        })
      }
      if (
        fallbackOrOptions &&
        typeof fallbackOrOptions === "object" &&
        typeof fallbackOrOptions.defaultValue === "string"
      ) {
        return fallbackOrOptions.defaultValue
      }
      return key
    }
  })
}))

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => {
      if (routerBehavior.throwMissingContext) {
        throw new Error("useNavigate() may be used only in the context of a <Router> component.")
      }
      return navigationMocks.navigate
    }
  }
})

vi.mock("@/services/watchlists", () => ({
  downloadWatchlistOutput: (...args: unknown[]) =>
    serviceMocks.downloadWatchlistOutput(...args),
  downloadWatchlistOutputBinary: (...args: unknown[]) =>
    serviceMocks.downloadWatchlistOutputBinary(...args),
  getWatchlistRunAudio: vi.fn().mockResolvedValue(null),
  getWatchlistRunBriefing: vi.fn().mockResolvedValue(null),
  retryWatchlistBriefingStage: vi.fn().mockResolvedValue({})
}))

vi.mock("@/services/watchlists-artifacts", () => ({
  fetchWatchlistArtifactBlob: (...args: unknown[]) =>
    artifactMocks.fetchWatchlistArtifactBlob(...args),
  fetchWatchlistArtifactText: (...args: unknown[]) =>
    artifactMocks.fetchWatchlistArtifactText(...args),
  createWatchlistArtifactObjectUrl: (...args: unknown[]) =>
    artifactMocks.createWatchlistArtifactObjectUrl(...args),
  revokeWatchlistArtifactObjectUrl: (...args: unknown[]) =>
    artifactMocks.revokeWatchlistArtifactObjectUrl(...args)
}))

vi.mock("@/services/settings", () => ({
  setSetting: (...args: unknown[]) => settingsMocks.setSetting(...args)
}))

/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
/* ------------------------------------------------------------------ */

const buildOutput = (overrides: Partial<WatchlistOutput> = {}): WatchlistOutput => ({
  id: 42,
  run_id: 9,
  job_id: 7,
  type: "briefing",
  format: "md",
  title: "Daily Brief",
  content: null,
  storage_path: "watchlists/brief-42.md",
  metadata: {},
  media_item_id: null,
  chatbook_path: null,
  version: 1,
  expires_at: null,
  expired: false,
  created_at: "2026-02-20T00:00:00Z",
  ...overrides
})

/* ------------------------------------------------------------------ */
/*  Tests                                                              */
/* ------------------------------------------------------------------ */

describe("OutputPreviewDrawer chat handoff & markdown rendering", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    serviceMocks.downloadWatchlistOutput.mockResolvedValue("# Briefing content\n\n- Key finding")
    serviceMocks.downloadWatchlistOutputBinary.mockResolvedValue(new ArrayBuffer(0))
    artifactMocks.fetchWatchlistArtifactBlob.mockResolvedValue(
      new Blob([new Uint8Array([1, 2, 3])], { type: "audio/mpeg" })
    )
    artifactMocks.fetchWatchlistArtifactText.mockResolvedValue("Host: Welcome to the daily audio briefing.")
    artifactMocks.createWatchlistArtifactObjectUrl.mockReturnValue("blob:audio-preview")
    artifactMocks.revokeWatchlistArtifactObjectUrl.mockImplementation(() => undefined)
    settingsMocks.setSetting.mockResolvedValue(undefined)
    routerBehavior.throwMissingContext = false
    window.location.hash = ""
  })

  it("shows Chat button in drawer header when content is loaded", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput()}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    expect(chatBtn).toBeInTheDocument()
    expect(chatBtn).not.toBeDisabled()
  })

  it("disables Chat button when content is not loaded", async () => {
    // Make download hang so content never loads
    serviceMocks.downloadWatchlistOutput.mockReturnValue(new Promise(() => {}))

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput()}
      />
    )

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    expect(chatBtn).toBeDisabled()
  })

  it("stores handoff payload with returnPath and navigates to /chat on click", async () => {
    const output = buildOutput({ title: "My Report", media_item_id: 55 })

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={output}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    expect(chatBtn).not.toBeDisabled()

    await userEvent.click(chatBtn)

    await waitFor(() => {
      expect(settingsMocks.setSetting).toHaveBeenCalledTimes(1)
    })
    const [settingKey, payload] = settingsMocks.setSetting.mock.calls[0]
    expect(settingKey).toBeDefined()
    expect(payload).toMatchObject({
      returnPath: "/watchlists?tab=reports&output_id=42&open_output=1",
      mediaId: 55,
      articles: [
        {
          title: "My Report",
          content: "# Briefing content\n\n- Key finding",
          sourceType: "output",
          mediaId: 55
        }
      ]
    })

    expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
  })

  it("falls back to #/chat hash navigation when rendered without a router", async () => {
    routerBehavior.throwMissingContext = true

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput()}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    expect(chatBtn).not.toBeDisabled()

    await userEvent.click(chatBtn)

    await waitFor(() => {
      expect(window.location.hash).toBe("#/chat")
    })
    expect(navigationMocks.navigate).not.toHaveBeenCalled()
  })

  it("enables Chat about this for audio outputs when a script artifact or media_item_id exists", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "tts_audio",
          format: "mp3",
          title: "Audio Brief",
          media_item_id: 77,
          metadata: {
            audio: {
              status: "completed",
              script_artifact: {
                title: "Briefing script",
                download_url: "/api/v1/watchlists/runs/9/audio/script/download"
              }
            }
          }
        })}
      />
    )

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    await waitFor(() => expect(chatBtn).not.toBeDisabled())

    await userEvent.click(chatBtn)

    await waitFor(() => {
      expect(artifactMocks.fetchWatchlistArtifactText).toHaveBeenCalledWith(
        "/api/v1/watchlists/runs/9/audio/script/download"
      )
      expect(settingsMocks.setSetting).toHaveBeenCalledTimes(1)
    })

    const [, payload] = settingsMocks.setSetting.mock.calls[0]
    expect(payload).toMatchObject({
      returnPath: "/watchlists?tab=reports&output_id=42&open_output=1",
      mediaId: 77,
      articles: [
        {
          title: "Audio Brief",
          content: "Host: Welcome to the daily audio briefing.",
          sourceType: "output",
          mediaId: 77
        }
      ]
    })
    expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
  })

  it("warns and confirms before handing off oversized report content", async () => {
    const hugeContent = "A".repeat(WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD + 500)
    serviceMocks.downloadWatchlistOutput.mockResolvedValue(hugeContent)

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({ title: "Huge Report" })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    const chatBtn = await screen.findByTestId("watchlists-output-chat-about")
    await userEvent.click(chatBtn)

    // Confirmation dialog appears before dispatching
    expect((await screen.findAllByText("Large report context")).length).toBeGreaterThan(0)
    expect(settingsMocks.setSetting).not.toHaveBeenCalled()

    await userEvent.click(screen.getByRole("button", { name: "Continue to Chat" }))

    await waitFor(() => {
      expect(settingsMocks.setSetting).toHaveBeenCalledTimes(1)
      expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
    })
  })

  it("renders Markdown reports cleanly with max-w-[68ch] and toggles to Source mode", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({ format: "md" })}
      />
    )

    const renderedContainer = await screen.findByTestId("output-preview-markdown-rendered")
    expect(renderedContainer.querySelector(".max-w-\\[68ch\\]")).not.toBeNull()
    expect(screen.getByRole("heading", { name: "Briefing content" })).toBeInTheDocument()
    expect(screen.getByText("Key finding")).toBeInTheDocument()

    // Toggle to Source mode
    fireEvent.click(screen.getByText("Source"))
    const sourceBlock = await screen.findByTestId("output-preview-source")
    expect(sourceBlock).toHaveTextContent("# Briefing content")
  })
})
