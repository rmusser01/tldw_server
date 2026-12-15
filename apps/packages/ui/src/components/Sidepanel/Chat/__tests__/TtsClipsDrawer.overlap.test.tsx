import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { Modal } from "antd"
import { afterEach, describe, expect, it, vi } from "vitest"

import { TtsClipsDrawer } from "@/components/Sidepanel/Chat/TtsClipsDrawer"

const h = vi.hoisted(() => ({ clips: [] as any[], errorToast: vi.fn() }))

vi.mock("dexie-react-hooks", () => ({
  useLiveQuery: () => h.clips
}))

vi.mock("@/db/dexie/schema", () => ({ db: { ttsClips: {} } }))

vi.mock("@/db/dexie/tts-clips", () => ({
  clearTtsClips: vi.fn(),
  deleteTtsClip: vi.fn()
}))

vi.mock("@/utils/download-blob", () => ({ downloadBlob: vi.fn() }))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ error: h.errorToast, warning: vi.fn() })
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: unknown) =>
      typeof fallback === "string" ? fallback : (fallback as { defaultValue?: string } | undefined)?.defaultValue ?? key
  })
}))

// Leave play() pending until a test rejects it or the drawer stops the clip.
class HangingAudio {
  static rejectPlay: Array<(error: unknown) => void> = []
  static current: HangingAudio | undefined
  src: string
  playbackRate = 1
  currentTime = 0
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  error: unknown = null
  constructor(src?: string) {
    this.src = src ?? ""
    HangingAudio.current = this
  }
  play() {
    return new Promise<void>((_resolve, reject) => HangingAudio.rejectPlay.push(reject))
  }
  pause() {}
}

const makeClip = (id: string, createdAt: number) => ({
  id,
  createdAt,
  provider: "tldw",
  voice: "Bella",
  playbackSpeed: 1,
  utterance: `Clip ${id}`,
  textPreview: `Clip ${id}`,
  segments: [
    {
      id: `${id}:0`,
      index: 0,
      text: id,
      format: "mp3",
      mimeType: "audio/mpeg",
      blob: new Blob([id]),
      sizeBytes: 1
    }
  ]
})

describe("TtsClipsDrawer overlapping playback", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    h.clips = []
    h.errorToast.mockClear()
    HangingAudio.rejectPlay = []
    HangingAudio.current = undefined
  })

  it("names saved chat audio in the drawer and clear confirmation", () => {
    h.clips = [makeClip("A", 2)]
    const confirm = vi.spyOn(Modal, "confirm").mockReturnValue({
      destroy: vi.fn(),
      update: vi.fn()
    })

    render(<TtsClipsDrawer open onClose={() => {}} />)

    expect(
      screen.getByRole("dialog", { name: "Audio clips" })
    ).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }))
    expect(confirm).toHaveBeenCalledWith(
      expect.objectContaining({ content: "Clear all saved chat audio clips?" })
    )
  })

  it("stops/aborts the currently-playing clip before starting a different one", async () => {
    h.clips = [makeClip("A", 2), makeClip("B", 1)]

    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:clip")
    const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    vi.stubGlobal("Audio", HangingAudio)
    const abortSpy = vi.spyOn(AbortController.prototype, "abort")

    render(<TtsClipsDrawer open onClose={() => {}} />)

    const playA = screen.getByRole("button", { name: "Play clip Clip A" })
    const playB = screen.getByRole("button", { name: "Play clip Clip B" })

    // Start clip A. It stays "playing" because play() never settles.
    await act(async () => {
      fireEvent.click(playA)
    })
    expect(abortSpy).not.toHaveBeenCalled()

    // Start clip B. The previously playing clip A must be aborted first.
    await act(async () => {
      fireEvent.click(playB)
    })

    expect(abortSpy).toHaveBeenCalled()
    expect(screen.getByRole("button", { name: "Stop clip Clip B" })).toBeVisible()

    await act(async () => {
      HangingAudio.rejectPlay[0](new DOMException("Private playback diagnostic", "AbortError"))
    })

    expect(h.errorToast).not.toHaveBeenCalled()
    expect(revokeUrl).toHaveBeenCalledTimes(1)
    expect(screen.getByRole("button", { name: "Stop clip Clip B" })).toBeVisible()
  })

  it("shows playback recovery without exposing the browser's failure message", async () => {
    h.clips = [makeClip("A", 2)]
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:clip")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    vi.stubGlobal("Audio", HangingAudio)

    render(<TtsClipsDrawer open onClose={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Play clip Clip A" }))
    await act(async () => {
      HangingAudio.rejectPlay[0](new DOMException("Private playback diagnostic", "NotAllowedError"))
    })

    expect(h.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not play this clip. Allow audio playback in your browser, then try again."
    })
    expect(screen.getByRole("button", { name: "Play clip Clip A" })).toBeVisible()
  })

  it("offers a download when the audio element reports an unsupported clip", async () => {
    class UnsupportedMediaError {
      static MEDIA_ERR_SRC_NOT_SUPPORTED = 4
      readonly code = UnsupportedMediaError.MEDIA_ERR_SRC_NOT_SUPPORTED
      readonly message = "Private browser diagnostic"
    }
    h.clips = [makeClip("A", 2)]
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:clip")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    vi.stubGlobal("Audio", HangingAudio)
    vi.stubGlobal("MediaError", UnsupportedMediaError)

    render(<TtsClipsDrawer open onClose={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Play clip Clip A" }))
    await act(async () => {
      const audio = HangingAudio.current!
      audio.error = new UnsupportedMediaError()
      audio.onerror?.()
    })

    expect(h.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not play this clip. Download it and open it in another audio player."
    })
  })
})
