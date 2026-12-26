import React from "react"
import { render, screen, fireEvent, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import {
  ChatVideoPlaybackCard,
  ChatVideoTombstoneCard,
  LiveVideoControlBar
} from "@/components/Common/Playground/ChatVideoCard"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  SpeculativeVoiceAttemptPromoter,
  isSpeculativeVoiceEligible
} from "@/hooks/chat/speculative-voice-promoter"
import {
  DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
  VOICE_SPECULATIVE_TURN_ROLLOUT_STORAGE_KEY
} from "@/utils/feature-rollout"

describe("H4.7 M04-M05 Video Cards/Tombstones & M10 Rollout-Gated Speculative Voice", () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it("fetches authenticated server-relative video media into a lifecycle-revoked blob URL and blocks unsafe external schemes", async () => {
    const reqSpy = vi
      .spyOn(tldwClient, "request")
      .mockResolvedValueOnce(new Uint8Array([0, 0, 0, 24]).buffer)
    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:http://localhost/video-1")
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})

    const baseGeneration = {
      generation_id: "vid-auth-1",
      prompt: "Ocean waves",
      duration_seconds: 5,
      aspect_ratio: "16:9",
      provider: "local_preview",
      mime_type: "video/mp4",
      persistence_mode: "ephemeral" as const,
      saved_copy_id: null,
      status: "ready",
      video_tombstone_v1: {
        version: 1 as const,
        asset_id: "vid-auth-1",
        reason: "ephemeral_not_saved" as const,
        mime_type: "video/mp4",
        source_origin: "local_preview",
        recoverable: false as const
      }
    }

    const { unmount } = render(
      <ChatVideoPlaybackCard
        generation={{
          ...baseGeneration,
          playback_url: "/api/v1/videos/generations/vid-auth-1/media"
        }}
      />
    )

    await waitFor(() => {
      const video = document.querySelector("video")
      expect(video?.getAttribute("src")).toBe("blob:http://localhost/video-1")
      expect(video?.getAttribute("aria-label")).toBe("Ocean waves")
    })
    expect(reqSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/videos/generations/vid-auth-1/media",
        method: "GET",
        responseType: "arrayBuffer",
        abortSignal: expect.any(AbortSignal)
      })
    )
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1)
    unmount()
    expect(revokeObjectUrlSpy).toHaveBeenCalledWith(
      "blob:http://localhost/video-1"
    )

    // Unsafe javascript: URL is rejected and never passed to <video src>
    const { rerender } = render(
      <ChatVideoPlaybackCard
        generation={{
          ...baseGeneration,
          playback_url: "javascript:alert(1)"
        }}
      />
    )
    expect(screen.getByTestId("chat-video-unsafe-url")).toBeTruthy()
    expect(document.querySelector("video")).toBeNull()

    // Safe external HTTPS URL renders <video> with aria-label
    rerender(
      <ChatVideoPlaybackCard
        generation={{
          ...baseGeneration,
          playback_url: "https://cdn.example.com/waves.mp4"
        }}
      />
    )
    const extVideo = document.querySelector("video")
    expect(extVideo?.getAttribute("src")).toBe(
      "https://cdn.example.com/waves.mp4"
    )
    expect(extVideo?.getAttribute("aria-label")).toBe("Ocean waves")
  })
  it("renders ephemeral video playback with explicit Save copy, live controls, and honest tombstone card", () => {
    const onSave = vi.fn()
    render(
      <ChatVideoPlaybackCard
        generation={{
          generation_id: "vid-1",
          prompt: "City skyline timelapse",
          duration_seconds: 6,
          aspect_ratio: "16:9",
          provider: "local_preview",
          mime_type: "video/mp4",
          persistence_mode: "ephemeral",
          saved_copy_id: null,
          status: "ready",
          video_tombstone_v1: {
            version: 1,
            asset_id: "vid-1",
            reason: "ephemeral_not_saved",
            mime_type: "video/mp4",
            source_origin: "local_preview",
            recoverable: false
          }
        }}
        onSaveCopy={onSave}
      />
    )
    expect(screen.getByText("Ephemeral preview")).toHaveClass("text-caption")
    fireEvent.click(screen.getByRole("button", { name: "Save copy" }))
    expect(onSave).toHaveBeenCalledWith("vid-1")

    const onControl = vi.fn()
    render(
      <LiveVideoControlBar
        session={{
          session_id: "live-1",
          source: "camera",
          state: "active",
          video_muted: false,
          ephemeral_only: true,
          bytes_persisted: 0,
          frames_processed: 4
        }}
        onControl={onControl}
      />
    )
    expect(screen.getByText("Live frames are never saved")).toBeTruthy()
    const pause = screen.getByRole("button", { name: "Pause" })
    expect(pause.parentElement).toHaveClass("flex-wrap")
    expect(pause).toHaveClass("min-h-8", "rounded-lg", "text-control")
    fireEvent.click(pause)
    expect(onControl).toHaveBeenCalledWith("pause")

    render(
      <ChatVideoTombstoneCard
        tombstone={{
          version: 1,
          asset_id: "vid-old",
          reason: "transfer_unsupported",
          prompt_summary: "Skyline clip",
          duration_seconds: 6,
          mime_type: "video/mp4",
          source_origin: "chat_video_generation",
          recoverable: false
        }}
      />
    )
    expect(screen.getByTestId("video-tombstone-card")).toBeTruthy()
    expect(screen.getByText("Video unavailable after transfer")).toBeTruthy()
  })

  it("gates speculative voice at 0% default, blocks RAG/citation/tool turns, and promotes only matching winner", () => {
    expect(DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT).toBe(0)
    expect(VOICE_SPECULATIVE_TURN_ROLLOUT_STORAGE_KEY).toContain(
      "voice_speculative_turn_v1"
    )

    expect(
      isSpeculativeVoiceEligible({ serverEnabled: true, subjectId: "sub-1" })
        .allowed
    ).toBe(false)
    expect(
      isSpeculativeVoiceEligible({
        serverEnabled: true,
        rolloutPercentage: 100,
        subjectId: "sub-1",
        ragEnabled: true
      }).reason
    ).toBe("retrieval_or_citation_authority_active")
    expect(
      isSpeculativeVoiceEligible({
        serverEnabled: true,
        rolloutPercentage: 100,
        subjectId: "sub-1",
        executableToolsEnabled: true
      }).reason
    ).toBe("executable_tool_authority_active")

    const promoter = new SpeculativeVoiceAttemptPromoter()
    expect(
      promoter.startAttempt({
        serverEnabled: true,
        rolloutPercentage: 100,
        subjectId: "sub-1",
        turnId: "turn-1",
        attemptId: "att-1",
        hypothesisText: "open calendar"
      }).started
    ).toBe(true)
    expect(
      promoter.startAttempt({
        serverEnabled: true,
        rolloutPercentage: 100,
        subjectId: "sub-1",
        turnId: "turn-1",
        attemptId: "att-2",
        hypothesisText: "open calendar tomorrow"
      }).started
    ).toBe(true)

    promoter.bufferProvisionalOutput("turn-1", "att-1", {
      text: "Superseded",
      audio: new Uint8Array([1, 2])
    })
    promoter.bufferProvisionalOutput("turn-1", "att-2", {
      text: "Here is tomorrow.",
      audio: new Uint8Array([3, 4])
    })

    const result = promoter.commitTranscript("turn-1", "Open calendar tomorrow")
    expect(result.promotedAttemptId).toBe("att-2")
    expect(result.canonicalText).toBe("Here is tomorrow.")
    expect(result.canonicalAudioChunks).toHaveLength(1)
    expect(result.retractedAttemptIds).toEqual(["att-1"])
  })
})
