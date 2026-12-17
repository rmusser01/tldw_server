import { describe, expect, it, vi, beforeEach, afterEach } from "vitest"
import { renderHook, act } from "@testing-library/react"
import { getGlobalAudioCaptureSessionCoordinator } from "@/audio"

// ---------------------------------------------------------------------------
// Mocks
// ---------------------------------------------------------------------------

const mockTrackStop = vi.fn()
const mockGetUserMedia = vi.fn().mockResolvedValue({
  getTracks: () => [{ stop: mockTrackStop }]
})

const AUDIO_CAPTURE_COORDINATOR_KEY = Symbol.for(
  "tldw.audioCaptureSessionCoordinator"
)

// Track constructed recorders so tests can trigger lifecycle events (onerror).
const recorderInstances: MockMediaRecorder[] = []
let failNextRecorderStart = false

class MockMediaRecorder {
  ondataavailable: ((e: { data: Blob }) => void) | null = null
  onstop: (() => void) | null = null
  onerror: ((e: unknown) => void) | null = null
  mimeType = "audio/webm"
  state = "inactive" as "inactive" | "recording"

  constructor() {
    recorderInstances.push(this)
  }

  start = vi.fn(() => {
    if (failNextRecorderStart) {
      failNextRecorderStart = false
      throw new Error("MediaRecorder start failed")
    }
    this.state = "recording"
  })

  stop = vi.fn(() => {
    this.state = "inactive"
    if (this.ondataavailable) {
      this.ondataavailable({
        data: new Blob(["audio-data"], { type: "audio/webm" })
      })
    }
    if (this.onstop) {
      this.onstop()
    }
  })

  emitError() {
    this.state = "inactive"
    this.onerror?.(new Event("error"))
  }
}

vi.stubGlobal("MediaRecorder", MockMediaRecorder)
vi.stubGlobal("navigator", {
  mediaDevices: { getUserMedia: mockGetUserMedia }
})

// Import after mocks are in place
import { useAudioRecorder } from "../useAudioRecorder"

describe("useAudioRecorder", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    recorderInstances.length = 0
    failNextRecorderStart = false
    mockGetUserMedia.mockResolvedValue({
      getTracks: () => [{ stop: mockTrackStop }]
    })
    // Reset the process-global capture coordinator so an owner left claimed by
    // one test (e.g. a still-"recording" hook) cannot make the next test's
    // reserveCaptureOwner() throw a capture-busy error.
    delete (
      globalThis as typeof globalThis & {
        [AUDIO_CAPTURE_COORDINATOR_KEY]?: unknown
      }
    )[AUDIO_CAPTURE_COORDINATOR_KEY]
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("starts in idle state with no blob and zero duration", () => {
    const { result } = renderHook(() => useAudioRecorder())

    expect(result.current.status).toBe("idle")
    expect(result.current.blob).toBeNull()
    expect(result.current.durationMs).toBe(0)
  })

  it("transitions to recording state after startRecording", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })

    expect(result.current.status).toBe("recording")
    expect(mockGetUserMedia).toHaveBeenCalledWith({ audio: true })
  })

  it("passes the selected deviceId to getUserMedia when recording starts", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording({ deviceId: "usb-1" })
    })

    expect(mockGetUserMedia).toHaveBeenCalledWith({
      audio: { deviceId: { exact: "usb-1" } }
    })
  })

  it("falls back to the default microphone when no deviceId is provided", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording({})
    })

    expect(mockGetUserMedia).toHaveBeenCalledWith({ audio: true })
  })

  it("increments durationMs while recording", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })

    expect(result.current.durationMs).toBe(0)

    act(() => {
      vi.advanceTimersByTime(200)
    })
    expect(result.current.durationMs).toBe(200)

    act(() => {
      vi.advanceTimersByTime(200)
    })
    expect(result.current.durationMs).toBe(400)
  })

  it("produces a blob on stop and returns to idle", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })

    act(() => {
      vi.advanceTimersByTime(600)
    })

    act(() => {
      result.current.stopRecording()
    })

    expect(result.current.status).toBe("idle")
    expect(result.current.blob).toBeInstanceOf(Blob)
    expect(result.current.durationMs).toBe(600)
  })

  it("stops media tracks on stop", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })

    act(() => {
      result.current.stopRecording()
    })

    expect(mockTrackStop).toHaveBeenCalled()
  })

  it("stops just before the recording deadline, between progress ticks", async () => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({
        owner: "audio_studio",
        maxDurationMs: 350,
        maxBytes: 10
      })
    })
    expect(getGlobalAudioCaptureSessionCoordinator().getActiveOwner()).toBe("audio_studio")
    expect(recorderInstances[0].start).toHaveBeenCalledWith(200)

    act(() => vi.advanceTimersByTime(329))
    expect(result.current.status).toBe("recording")
    act(() => vi.advanceTimersByTime(1))

    expect(result.current.status).toBe("idle")
    expect(result.current.durationMs).toBe(330)
    expect(result.current.blob?.size).toBe(10)
    expect(result.current.error).toBeNull()
    expect(mockTrackStop).toHaveBeenCalledOnce()
    expect(getGlobalAudioCaptureSessionCoordinator().getActiveOwner()).toBeNull()
  })

  it("discards a take that would exceed the cumulative byte limit, including the final chunk", async () => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({ owner: "audio_studio", maxBytes: 10 })
    })
    const recorder = recorderInstances[0]
    act(() => recorder.ondataavailable?.({ data: new Blob(["small"]) }))
    expect(result.current.status).toBe("recording")

    act(() => result.current.stopRecording())

    expect(result.current.status).toBe("idle")
    expect(result.current.blob).toBeNull()
    expect(result.current.error).toMatch(/size limit/)
    expect(mockTrackStop).toHaveBeenCalledOnce()
    expect(getGlobalAudioCaptureSessionCoordinator().getActiveOwner()).toBeNull()
  })

  it("discards a take and stops capturing as soon as a chunk exceeds the byte limit", async () => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({ owner: "audio_studio", maxBytes: 6 })
    })
    const recorder = recorderInstances[0]
    act(() => recorder.ondataavailable?.({ data: new Blob(["1234567"]) }))

    expect(result.current.status).toBe("idle")
    expect(result.current.blob).toBeNull()
    expect(result.current.error).toMatch(/size limit/)
    expect(recorder.stop).toHaveBeenCalledOnce()
    expect(mockTrackStop).toHaveBeenCalledOnce()
  })

  it.each([0, 1_000])("discards a take when the delayed stop passes the hard limit with %i ms allowance", async (allowance) => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({
        owner: "audio_studio", maxDurationMs: 350, maxDurationOverrunMs: allowance
      })
    })

    const delayedTime = performance.now() + 1_500
    const clock = vi.spyOn(performance, "now").mockReturnValue(delayedTime)
    try {
      act(() => result.current.stopRecording())
    } finally {
      clock.mockRestore()
    }

    expect(result.current.blob).toBeNull()
    expect(result.current.error).toMatch(/duration limit/)
    expect(mockTrackStop).toHaveBeenCalledOnce()
  })

  it("keeps a size-bounded take when the automatic stop runs within its duration allowance", async () => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({
        owner: "audio_studio", maxDurationMs: 350, maxDurationOverrunMs: 1000, maxBytes: 10
      })
    })
    const clock = vi.spyOn(performance, "now").mockReturnValue(performance.now() + 500)
    try {
      act(() => vi.advanceTimersByTime(330))
    } finally {
      clock.mockRestore()
    }

    expect(result.current.blob?.size).toBe(10)
    expect(result.current.durationMs).toBe(350)
    expect(result.current.error).toBeNull()
    expect(mockTrackStop).toHaveBeenCalledOnce()
  })

  it("releases the microphone immediately and accepts the final chunk after encoder latency", async () => {
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({ owner: "audio_studio", maxDurationMs: 350 })
    })
    const recorder = recorderInstances[0]
    recorder.stop.mockImplementationOnce(() => {
      recorder.state = "inactive"
      setTimeout(() => {
        recorder.ondataavailable?.({ data: new Blob(["final chunk"]) })
        recorder.onstop?.()
      }, 1000)
    })
    act(() => vi.advanceTimersByTime(200))
    act(() => result.current.stopRecording())
    expect(mockTrackStop).toHaveBeenCalledOnce()
    act(() => vi.advanceTimersByTime(800))
    expect(result.current.durationMs).toBe(200)
    expect(result.current.blob).toBeNull()

    act(() => vi.advanceTimersByTime(200))

    expect(result.current.status).toBe("idle")
    expect(result.current.durationMs).toBe(200)
    expect(result.current.blob?.size).toBe(11)
    expect(result.current.error).toBeNull()
  })

  it("ignores a canceled permission request after a newer recording starts", async () => {
    const controller = new AbortController()
    const stopOldStream = vi.fn()
    let grant!: (stream: { getTracks: () => { stop: () => void }[] }) => void
    mockGetUserMedia.mockImplementationOnce(() => new Promise((resolve) => {
      grant = resolve
    }))
    const { result } = renderHook(() => useAudioRecorder())
    let pending!: Promise<void>
    act(() => {
      pending = result.current.startRecording({
        owner: "audio_studio",
        signal: controller.signal
      })
    })
    expect(result.current.starting).toBe(true)
    act(() => controller.abort())
    expect(result.current.starting).toBe(false)
    await act(async () => {
      await result.current.startRecording({ owner: "audio_studio" })
    })

    await act(async () => {
      grant({ getTracks: () => [{ stop: stopOldStream }] })
      await pending
    })

    expect(stopOldStream).toHaveBeenCalledOnce()
    expect(mockTrackStop).not.toHaveBeenCalled()
    expect(recorderInstances).toHaveLength(1)
    expect(result.current.status).toBe("recording")
    expect(getGlobalAudioCaptureSessionCoordinator().getActiveOwner()).toBe("audio_studio")
  })

  it("stops an aborted recording and ignores its queued events", async () => {
    const controller = new AbortController()
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({
        owner: "audio_studio",
        signal: controller.signal
      })
    })
    const { ondataavailable, onstop } = recorderInstances[0]

    act(() => {
      controller.abort()
      ondataavailable?.({ data: new Blob(["late audio"]) })
      onstop?.()
    })

    expect(result.current.status).toBe("idle")
    expect(result.current.blob).toBeNull()
    expect(result.current.error).toBeNull()
    expect(mockTrackStop).toHaveBeenCalledOnce()
    expect(getGlobalAudioCaptureSessionCoordinator().getActiveOwner()).toBeNull()
  })

  it("clears a completed take if its scope is aborted", async () => {
    const controller = new AbortController()
    const { result } = renderHook(() => useAudioRecorder())
    await act(async () => {
      await result.current.startRecording({
        owner: "audio_studio",
        signal: controller.signal
      })
    })
    act(() => vi.advanceTimersByTime(200))
    act(() => result.current.stopRecording())
    expect(result.current.blob).toBeInstanceOf(Blob)

    act(() => controller.abort())

    expect(result.current.blob).toBeNull()
    expect(result.current.durationMs).toBe(0)
    expect(mockTrackStop).toHaveBeenCalledOnce()
  })

  it("does not claim the same capture owner in two recorder instances", async () => {
    const first = renderHook(() => useAudioRecorder())
    const second = renderHook(() => useAudioRecorder())
    await act(async () => {
      await first.result.current.startRecording({ owner: "audio_studio" })
      await expect(second.result.current.startRecording({ owner: "audio_studio" }))
        .rejects.toThrow("Audio capture is already active for audio_studio")
    })

    expect(mockGetUserMedia).toHaveBeenCalledOnce()
    expect(first.result.current.status).toBe("recording")
    expect(second.result.current.status).toBe("idle")
  })

  it("clears blob and duration with clearRecording", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })
    act(() => {
      vi.advanceTimersByTime(400)
    })
    act(() => {
      result.current.stopRecording()
    })

    expect(result.current.blob).not.toBeNull()

    act(() => {
      result.current.clearRecording()
    })

    expect(result.current.blob).toBeNull()
    expect(result.current.durationMs).toBe(0)
  })

  it.each([true, false])("B05 history restore refuses audio while capture is pending or active (pending %s)", async (permissionPending) => {
    let grant!: (stream: { getTracks: () => { stop: () => void }[] }) => void
    mockGetUserMedia.mockImplementationOnce(() => new Promise((resolve) => { grant = resolve }))
    const view = renderHook(() => useAudioRecorder())
    let start!: Promise<void>
    act(() => { start = view.result.current.startRecording() })
    const stream = { getTracks: () => [{ stop: mockTrackStop }] }
    if (!permissionPending) await act(async () => { grant(stream); await start })
    try {
      let accepted: unknown
      act(() => { accepted = view.result.current.loadBlob(new Blob(["history"]), 5000) })
      expect(accepted).toBe(false)
      expect(view.result.current.blob).toBeNull()
    } finally {
      if (permissionPending) await act(async () => { grant(stream); await start })
      act(() => { view.result.current.stopRecording() })
      view.unmount()
    }
  })

  it("accepts a blob via loadBlob", () => {
    const { result } = renderHook(() => useAudioRecorder())
    const externalBlob = new Blob(["external"], { type: "audio/webm" })

    act(() => {
      result.current.loadBlob(externalBlob, 5000)
    })

    expect(result.current.blob).toBe(externalBlob)
    expect(result.current.durationMs).toBe(5000)
    expect(result.current.status).toBe("idle")
  })

  it("does nothing if stopRecording is called while idle", () => {
    const { result } = renderHook(() => useAudioRecorder())

    // Should not throw
    act(() => {
      result.current.stopRecording()
    })

    expect(result.current.status).toBe("idle")
  })

  it("B05 microphone arriving after unmount is stopped without retiring a newer owner", async () => {
    const oldStop = vi.fn()
    const newStop = vi.fn()
    let grant: (stream: { getTracks: () => { stop: () => void }[] }) => void
    mockGetUserMedia.mockImplementationOnce(() => new Promise((resolve) => {
      grant = resolve
    }))
    mockGetUserMedia.mockResolvedValueOnce({ getTracks: () => [{ stop: newStop }] })
    const old = renderHook(() => useAudioRecorder())
    let pending: Promise<void>
    act(() => { pending = old.result.current.startRecording() })
    old.unmount()
    const current = renderHook(() => useAudioRecorder())
    await act(async () => { await current.result.current.startRecording() })
    try {
      await act(async () => {
        grant!({ getTracks: () => [{ stop: oldStop }] })
        await pending!
      })
      expect(oldStop).toHaveBeenCalledOnce()
      expect(recorderInstances).toHaveLength(1)
      expect(current.result.current.status).toBe("recording")
      expect(newStop).not.toHaveBeenCalled()
      act(() => current.result.current.stopRecording())
      expect(newStop).toHaveBeenCalledOnce()
    } finally {
      act(() => {
        for (const recorder of recorderInstances) {
          if (recorder.state === "recording") recorder.stop()
        }
      })
      current.unmount()
    }
  })

  it("cleans up on unmount during recording", async () => {
    const { result, unmount } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })

    unmount()

    expect(mockTrackStop).toHaveBeenCalled()
  })

  it("stops media tracks and returns to idle when the recorder errors", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })
    expect(result.current.status).toBe("recording")

    // A MediaRecorder error that does not also fire onstop must still stop the
    // mic track (privacy: browser indicator must go off).
    act(() => {
      recorderInstances[recorderInstances.length - 1].emitError()
    })

    expect(mockTrackStop).toHaveBeenCalled()
    expect(result.current.status).toBe("idle")
    expect(result.current.error).toMatch(/recording failed/i)
  })

  it("releases the capture owner on recorder error so a new recording can start", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })
    act(() => {
      recorderInstances[recorderInstances.length - 1].emitError()
    })

    // If the owner was released, a fresh start must acquire the mic again
    // instead of throwing a capture-busy error.
    await act(async () => {
      await result.current.startRecording()
    })

    expect(result.current.status).toBe("recording")
    expect(mockGetUserMedia).toHaveBeenCalledTimes(2)
  })

  it("does not orphan a stream on a rapid double-start", async () => {
    const streams = [
      { getTracks: () => [{ stop: vi.fn() }] },
      { getTracks: () => [{ stop: vi.fn() }] }
    ]
    let call = 0
    mockGetUserMedia.mockImplementation(() =>
      Promise.resolve(streams[call++] ?? streams[0])
    )

    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      // Fire two starts before the first getUserMedia resolves.
      const first = result.current.startRecording()
      const second = result.current.startRecording()
      await Promise.all([first, second])
    })

    // The synchronous re-entry guard must short-circuit the second start, so
    // only one stream is ever acquired (no orphaned, un-stopped track).
    expect(mockGetUserMedia).toHaveBeenCalledTimes(1)
    expect(recorderInstances).toHaveLength(1)
    expect(result.current.status).toBe("recording")
  })

  it("ignores a start while already recording", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    await act(async () => {
      await result.current.startRecording()
    })
    await act(async () => {
      await result.current.startRecording()
    })

    // A start while already recording must not acquire a second stream.
    expect(mockGetUserMedia).toHaveBeenCalledTimes(1)
    expect(recorderInstances).toHaveLength(1)
  })

  it("clears recorder state when MediaRecorder.start throws synchronously", async () => {
    const { result } = renderHook(() => useAudioRecorder())

    failNextRecorderStart = true

    await act(async () => {
      await expect(result.current.startRecording()).rejects.toThrow(
        "MediaRecorder start failed"
      )
    })

    await act(async () => {
      await result.current.startRecording()
    })

    expect(mockGetUserMedia).toHaveBeenCalledTimes(2)
    expect(result.current.status).toBe("recording")
  })
})
