// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { OutputPreviewDrawer } from "../OutputPreviewDrawer"
import type { WatchlistOutput } from "@/types/watchlists"

const serviceMocks = vi.hoisted(() => ({
  downloadWatchlistOutput: vi.fn(),
  downloadWatchlistOutputBinary: vi.fn(),
  getWatchlistRunAudio: vi.fn()
}))

const artifactMocks = vi.hoisted(() => ({
  fetchBlob: vi.fn(),
  createUrl: vi.fn(),
  revokeUrl: vi.fn()
}))

vi.mock("@/services/watchlists-artifacts", () => ({
  fetchWatchlistArtifactBlob: (...args: unknown[]) => artifactMocks.fetchBlob(...args),
  fetchWatchlistArtifactText: vi.fn().mockResolvedValue(""),
  createWatchlistArtifactObjectUrl: (...args: unknown[]) => artifactMocks.createUrl(...args),
  revokeWatchlistArtifactObjectUrl: (...args: unknown[]) => artifactMocks.revokeUrl(...args)
}))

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

vi.mock("@/services/watchlists", () => ({
  downloadWatchlistOutput: (...args: unknown[]) =>
    serviceMocks.downloadWatchlistOutput(...args),
  downloadWatchlistOutputBinary: (...args: unknown[]) =>
    serviceMocks.downloadWatchlistOutputBinary(...args),
  getWatchlistRunAudio: (...args: unknown[]) =>
    serviceMocks.getWatchlistRunAudio(...args),
  getWatchlistRunBriefing: vi.fn().mockResolvedValue(null),
  retryWatchlistBriefingStage: vi.fn().mockResolvedValue({})
}))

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

describe("OutputPreviewDrawer audio support", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    serviceMocks.downloadWatchlistOutput.mockResolvedValue("# Briefing")
    serviceMocks.downloadWatchlistOutputBinary.mockResolvedValue(new Uint8Array([1, 2, 3]).buffer)
    serviceMocks.getWatchlistRunAudio.mockResolvedValue({
      run_id: 9,
      task_id: "task_audio_pending",
      queue_name: "workflows",
      status: "queued",
      audio_uri: null,
      download_url: null
    })
    artifactMocks.fetchBlob.mockResolvedValue(new Blob([new Uint8Array([1, 2, 3])], { type: "audio/mpeg" }))
    artifactMocks.createUrl.mockReturnValue("blob:audio-output")
    artifactMocks.revokeUrl.mockImplementation(() => undefined)
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:audio-output")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
  })

  it("uses binary download and renders audio player for audio outputs", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "tts_audio",
          format: "mp3",
          storage_path: "watchlists/audio-42.mp3"
        })}
      />
    )

    await waitFor(() => {
      expect(artifactMocks.fetchBlob).toHaveBeenCalledWith(
        "/api/v1/watchlists/outputs/42/download",
        expect.objectContaining({ mimeType: "audio/mpeg" })
      )
    })

    expect(serviceMocks.downloadWatchlistOutput).not.toHaveBeenCalled()
    expect(await screen.findByText("Audio playback")).toBeInTheDocument()
    expect(screen.getByTestId("output-preview-audio-skip-back")).toBeInTheDocument()
    expect(screen.getByTestId("output-preview-audio-skip-forward")).toBeInTheDocument()
    expect(screen.getByTestId("output-preview-audio-speed-1.5")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("output-preview-audio-speed-1.5"))
    expect(screen.getByTestId("output-preview-provenance")).toHaveTextContent(
      "Monitor #7 • Run #9 • Artifact: Audio briefing"
    )
    const audioElement = document.querySelector("audio")
    expect(audioElement).not.toBeNull()
    expect(audioElement?.getAttribute("src")).toBe("blob:audio-output")
    expect(audioElement?.playbackRate).toBe(1.5)
    // Download reuses already-fetched audioBlob instead of double-fetching binary
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined)
    fireEvent.click(screen.getByRole("button", { name: "Download Daily Brief" }))
    await waitFor(() => expect(clickSpy).toHaveBeenCalled())
    expect(artifactMocks.fetchBlob).toHaveBeenCalledTimes(1)
    clickSpy.mockRestore()
    const drawer = document.querySelector(".ant-drawer-content-wrapper")
    expect(drawer).not.toHaveStyle({ width: "700px" })
    expect(audioElement).toHaveClass("w-full")
    expect(screen.getByRole("button", { name: "Download Daily Brief" })).toHaveClass(
      "min-h-11",
      "min-w-11"
    )
  })

  it("surfaces audio artifact graph and fallback metadata", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "tts_audio",
          format: "mp3",
          storage_path: "watchlists/audio-42.mp3",
          metadata: {
            audio: {
              status: "completed",
              stale: true,
              superseded_by: "wla_new",
              fallback_reason: "Speaker B voice failed; used fallback single voice.",
              script_artifact: {
                title: "Briefing script",
                uri: "file:///srv/tldw/watchlists/runs/9/script.md",
                download_url: "/api/v1/watchlists/runs/9/audio/script/download"
              },
              speaker_artifacts: [
                {
                  speaker_id: "host",
                  label: "Host",
                  uri: "file:///srv/tldw/watchlists/runs/9/host.mp3"
                },
                {
                  speaker_id: "analyst",
                  label: "Analyst",
                  uri: "file:///srv/tldw/watchlists/runs/9/analyst.mp3",
                  download_url: "/api/v1/watchlists/runs/9/audio/speakers/analyst/download"
                }
              ],
              final_artifact: {
                title: "Final mix",
                uri: "file:///srv/tldw/watchlists/runs/9/final.mp3",
                download_url: "/api/v1/watchlists/runs/9/audio/final/download"
              }
            }
          }
        })}
      />
    )

    await waitFor(() => {
      expect(artifactMocks.fetchBlob).toHaveBeenCalledWith(
        "/api/v1/watchlists/outputs/42/download",
        expect.objectContaining({ mimeType: "audio/mpeg" })
      )
    })

    // Audio tab shows a single deduplicated Review script button
    expect(await screen.findAllByRole("button", { name: "Review script" })).toHaveLength(1)
    // Switch to Delivery & Stages tab for audio artifacts graph & fallback metadata
    fireEvent.click(screen.getByTestId("output-preview-tab-delivery"))

    expect(await screen.findByText("Audio artifacts")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Review script" })).not.toBeInTheDocument()
    expect(screen.getByText("Completed")).toBeInTheDocument()
    expect(screen.getByText("Stale")).toBeInTheDocument()
    expect(screen.getByText("Superseded by wla_new")).toBeInTheDocument()
    expect(screen.getByText("Briefing script")).toBeInTheDocument()
    expect(screen.getByText("Host")).toBeInTheDocument()
    expect(screen.getByText("Analyst")).toBeInTheDocument()
    expect(screen.getByText("Final mix")).toBeInTheDocument()
    expect(screen.getByText("script.md")).toBeInTheDocument()
    expect(screen.getByText("host.mp3")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Download Briefing script" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Download Analyst" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Download Final mix" })).toBeEnabled()
    expect(screen.queryByRole("link", { name: /Download (Briefing script|Analyst|Final mix)/ })).not.toBeInTheDocument()
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined)
    artifactMocks.createUrl.mockReturnValueOnce("blob:script-artifact")
    fireEvent.click(screen.getByRole("button", { name: "Download Briefing script" }))
    await waitFor(() => {
      expect(artifactMocks.fetchBlob).toHaveBeenCalledWith(
        "/api/v1/watchlists/runs/9/audio/script/download",
        expect.any(Object)
      )
    })
    expect(click).toHaveBeenCalled()
    expect(artifactMocks.revokeUrl).toHaveBeenCalledWith("blob:script-artifact")
    expect(screen.queryByText(/file:\/\//)).not.toBeInTheDocument()
    expect(screen.queryByText(/srv\/tldw/)).not.toBeInTheDocument()
    expect(screen.getByText(/Speaker B voice failed/)).toBeInTheDocument()
  })

  it("keeps text-preview flow for non-audio outputs", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "brief",
          format: "md",
          metadata: {
            audio_briefing_requested: true,
            audio_briefing_status: "pending",
            audio_briefing_task_id: "task_audio_pending"
          }
        })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })
    await waitFor(() => {
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledWith(9, expect.any(AbortSignal))
    })

    expect(serviceMocks.downloadWatchlistOutputBinary).not.toHaveBeenCalled()
    expect(await screen.findByTestId("output-preview-provenance")).toHaveTextContent(
      "Monitor #7 • Run #9 • Artifact: Markdown"
    )
    // Report narrative renders first on the default Report tab
    expect(await screen.findByRole("heading", { name: "Briefing" })).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("output-preview-tab-delivery"))
    expect(screen.getByText("Audio artifacts")).toBeInTheDocument()
    expect(screen.getByText("Queued")).toBeInTheDocument()
    expect(screen.getByText("Queue: workflows")).toBeInTheDocument()
    expect(screen.getByText(/task_audio_pending/)).toBeInTheDocument()
  })

  it("merges completed live audio status into text output preview", async () => {
    serviceMocks.getWatchlistRunAudio.mockResolvedValue({
      run_id: 9,
      task_id: "task_audio_done",
      queue_name: "workflows",
      status: "completed",
      audio_uri: "file:///srv/tldw/watchlists/runs/9/final.mp3",
      download_url: "/api/v1/workflows/artifacts/art_final/download",
      final_artifact: {
        title: "Final mix",
        uri: "file:///srv/tldw/watchlists/runs/9/final.mp3",
        download_url: "/api/v1/workflows/artifacts/art_final/download"
      }
    })

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "brief",
          format: "md",
          metadata: {
            audio_briefing_requested: true,
            audio_briefing_status: "pending",
            audio_briefing_task_id: "task_audio_pending"
          }
        })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledWith(9, expect.any(AbortSignal))
    })

    fireEvent.click(await screen.findByTestId("output-preview-tab-delivery"))
    expect(await screen.findByText("Completed")).toBeInTheDocument()
    expect(screen.getByText("Final mix")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Download Final mix" })).toBeEnabled()
  })

  it("adds an extension when a sub-artifact download has no display filename", async () => {
    let downloadedName = ""
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function () {
      downloadedName = this.download
    })
    serviceMocks.getWatchlistRunAudio.mockResolvedValue({
      run_id: 9,
      status: "completed",
      final_artifact: {
        title: "Final mix",
        download_url: "/api/v1/workflows/artifacts/art_final/download"
      }
    })

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          metadata: {
            audio_briefing_requested: true,
            audio_briefing_status: "pending",
            audio_briefing_task_id: "task_audio_pending"
          }
        })}
      />
    )

    fireEvent.click(await screen.findByTestId("output-preview-tab-delivery"))
    fireEvent.click(await screen.findByRole("button", { name: "Download Final mix" }))
    await waitFor(() => expect(downloadedName).toBe("Final mix.mp3"))
  })

  it("aborts a protected audio fetch when the selected output changes", async () => {
    let resolveFirst!: (blob: Blob) => void
    artifactMocks.fetchBlob
      .mockImplementationOnce((_path: string, options: { signal?: AbortSignal }) =>
        new Promise<Blob>((resolve) => {
          resolveFirst = resolve
          expect(options.signal?.aborted).toBe(false)
        })
      )
      .mockResolvedValueOnce(new Blob(["second"], { type: "audio/mpeg" }))
    artifactMocks.createUrl.mockReturnValueOnce("blob:second-output")

    const { rerender } = render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({ id: 42, type: "tts_audio", format: "mp3" })}
      />
    )
    await waitFor(() => expect(artifactMocks.fetchBlob).toHaveBeenCalledTimes(1))
    const firstSignal = artifactMocks.fetchBlob.mock.calls[0][1].signal as AbortSignal

    rerender(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({ id: 43, type: "tts_audio", format: "mp3" })}
      />
    )

    expect(firstSignal.aborted).toBe(true)
    resolveFirst(new Blob(["stale"], { type: "audio/mpeg" }))
    await waitFor(() => {
      expect(document.querySelector("audio")).toHaveAttribute("src", "blob:second-output")
    })
    expect(artifactMocks.createUrl).toHaveBeenCalledTimes(1)
  })

  it("preserves metadata artifacts when live status only updates queue state", async () => {
    serviceMocks.getWatchlistRunAudio.mockResolvedValue({
      run_id: 9,
      task_id: "task_audio_running",
      queue_name: "workflows",
      status: "running",
      audio_uri: null,
      download_url: null
    })

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "brief",
          format: "md",
          metadata: {
            audio: {
              status: "pending",
              fallback_reason: "Speaker B voice is still pending.",
              task_id: "task_audio_pending",
              script_artifact: {
                title: "Briefing script",
                uri: "file:///srv/tldw/watchlists/runs/9/script.md",
                download_url: "/api/v1/watchlists/runs/9/audio/script/download"
              }
            }
          }
        })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledWith(9, expect.any(AbortSignal))
    })

    fireEvent.click(await screen.findByTestId("output-preview-tab-delivery"))
    expect(await screen.findByText("Running")).toBeInTheDocument()
    expect(screen.getByText("Briefing script")).toBeInTheDocument()
    expect(screen.getByText(/Speaker B voice is still pending/)).toBeInTheDocument()
    expect(screen.getByText("Queue: workflows")).toBeInTheDocument()
  })

  it("continues polling after transient live audio status failures", async () => {
    vi.useFakeTimers()
    try {
      serviceMocks.getWatchlistRunAudio
        .mockRejectedValueOnce(new Error("network hiccup"))
        .mockResolvedValueOnce({
          run_id: 9,
          task_id: "task_audio_pending",
          queue_name: "workflows",
          status: "completed",
          audio_uri: null,
          download_url: null
        })

      render(
        <OutputPreviewDrawer
          open
          onClose={vi.fn()}
          output={buildOutput({
            type: "brief",
            format: "md",
            metadata: {
              audio_briefing_requested: true,
              audio_briefing_status: "pending",
              audio_briefing_task_id: "task_audio_pending"
            }
          })}
        />
      )

      await act(async () => { await vi.advanceTimersByTimeAsync(1) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(1)
      await act(async () => { await vi.advanceTimersByTimeAsync(3001) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(2)
      fireEvent.click(screen.getByTestId("output-preview-tab-delivery"))
      expect(screen.getByText("Queue: workflows")).toBeInTheDocument()

      await act(async () => { await vi.advanceTimersByTimeAsync(6000) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("continues polling for an unknown status with a task ID and stops when the drawer closes", async () => {
    vi.useFakeTimers()
    try {
      serviceMocks.getWatchlistRunAudio.mockResolvedValue({
        run_id: 9,
        task_id: "task_audio_pending",
        queue_name: "workflows",
        status: "unknown",
        audio_uri: null,
        download_url: null
      })

      const output = buildOutput({
        type: "brief",
        format: "md",
        metadata: {
          audio_briefing_requested: true,
          audio_briefing_status: "unknown",
          audio_briefing_task_id: "task_audio_pending"
        }
      })
      const { rerender } = render(<OutputPreviewDrawer open onClose={vi.fn()} output={output} />)
      await act(async () => { await vi.advanceTimersByTimeAsync(1) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(1)
      await act(async () => { await vi.advanceTimersByTimeAsync(3001) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(2)

      rerender(<OutputPreviewDrawer open={false} onClose={vi.fn()} output={output} />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
      expect(serviceMocks.getWatchlistRunAudio).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("renders sanitized audio status when non-audio content is empty", async () => {
    serviceMocks.downloadWatchlistOutput.mockResolvedValue("")

    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "brief",
          format: "md",
          metadata: {
            audio_briefing_requested: true,
            audio_briefing_status: "enqueue_failed",
            audio_briefing_error:
              "Authorization: Bearer value_to_redact failed at /Users/local/server.py"
          }
        })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    expect(await screen.findByText("Audio artifacts")).toBeInTheDocument()
    expect(screen.getByText("Enqueue failed")).toBeInTheDocument()
    expect(screen.getByText(/Error:/)).toBeInTheDocument()
    expect(screen.queryByText(/value_to_redact/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Users\/local/)).not.toBeInTheDocument()
    expect(screen.getByText("No content available")).toBeInTheDocument()
  })

  it("renders structured audio trigger reasons from flat output metadata", async () => {
    render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({
          type: "brief",
          format: "md",
          metadata: {
            audio_briefing_requested: true,
            audio_briefing_status: "queue_unavailable",
            audio_briefing_reason: "workflows_queue_has_no_workers"
          }
        })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    fireEvent.click(await screen.findByTestId("output-preview-tab-delivery"))
    expect(await screen.findByText("Queue unavailable")).toBeInTheDocument()
    expect(screen.getByText("Fallback: workflows_queue_has_no_workers")).toBeInTheDocument()
    expect(serviceMocks.getWatchlistRunAudio).not.toHaveBeenCalled()
  })

  it("restores focus to the launch control when the drawer closes", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Open output preview"
    document.body.appendChild(trigger)
    trigger.focus()

    const { rerender } = render(
      <OutputPreviewDrawer
        open
        onClose={vi.fn()}
        output={buildOutput({ type: "brief", format: "md" })}
      />
    )

    await waitFor(() => {
      expect(serviceMocks.downloadWatchlistOutput).toHaveBeenCalledWith(42, expect.any(AbortSignal))
    })

    const drawerButton = document.querySelector(".ant-drawer button")
    expect(drawerButton).not.toBeNull()
    ;(drawerButton as HTMLButtonElement).focus()

    rerender(
      <OutputPreviewDrawer
        open={false}
        onClose={vi.fn()}
        output={buildOutput({ type: "brief", format: "md" })}
      />
    )

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })

    trigger.remove()
  })
})
