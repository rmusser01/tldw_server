import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { useSpeechRecognition } from "../useSpeechRecognition"

type MockRecognitionOptions = {
  startImpl?: () => void
  stopImpl?: (instance: MockSpeechRecognition) => void
}

class MockSpeechRecognition {
  lang = ""
  interimResults = false
  continuous = false
  maxAlternatives = 1
  grammars: any
  onresult: ((event: any) => void) | null = null
  onerror: ((event: Event) => void) | null = null
  onend: (() => void) | null = null
  start: ReturnType<typeof vi.fn>
  stop: ReturnType<typeof vi.fn>

  constructor(options: MockRecognitionOptions = {}) {
    this.start = vi.fn(() => {
      options.startImpl?.()
    })
    this.stop = vi.fn(() => {
      options.stopImpl?.(this)
    })
  }
}

let recognitionInstance: MockSpeechRecognition | null = null

const installSpeechRecognition = (options: MockRecognitionOptions = {}) => {
  class SpeechRecognitionCtor extends MockSpeechRecognition {
    constructor() {
      super(options)
      recognitionInstance = this
    }
  }
  ;(window as any).SpeechRecognition = SpeechRecognitionCtor
  ;(window as any).webkitSpeechRecognition = undefined
}

const makeResultEvent = (transcript: string) =>
  ({
    resultIndex: 0,
    results: [[{ transcript }]]
  }) as any

describe("useSpeechRecognition", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    recognitionInstance = null
  })

  afterEach(() => {
    vi.runOnlyPendingTimers()
    vi.useRealTimers()
    ;(window as any).SpeechRecognition = undefined
    ;(window as any).webkitSpeechRecognition = undefined
    vi.restoreAllMocks()
  })

  it("reports unsupported when no SpeechRecognition API is available", () => {
    const { result } = renderHook(() => useSpeechRecognition())

    expect(result.current.supported).toBe(false)
    act(() => {
      result.current.start()
    })
    expect(result.current.isListening).toBe(false)
  })

  it("handles start() failures without leaving listening stuck", () => {
    installSpeechRecognition({
      startImpl: () => {
        throw new Error("start failed")
      }
    })
    const onError = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onError }))

    act(() => {
      result.current.start({ lang: "en-US" })
    })

    expect(result.current.supported).toBe(true)
    expect(result.current.isListening).toBe(false)
    expect(onError).toHaveBeenCalledTimes(1)
    const startFailureEvent = onError.mock.calls[0]?.[0] as any
    expect(startFailureEvent?.error).toBe("start-failed")
  })

  it("handles stop() failures and still ends the session", () => {
    installSpeechRecognition({
      stopImpl: () => {
        throw new Error("stop failed")
      }
    })
    const onError = vi.fn()
    const onEnd = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onError, onEnd }))

    act(() => {
      result.current.start({ lang: "en-US" })
    })
    expect(result.current.isListening).toBe(true)

    act(() => {
      result.current.stop()
    })

    expect(result.current.isListening).toBe(false)
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(false)
    expect(onError).toHaveBeenCalledTimes(1)
    const stopFailureEvent = onError.mock.calls[0]?.[0] as any
    expect(stopFailureEvent?.error).toBe("stop-failed")
  })

  it("handles permission denial as a terminal event", () => {
    installSpeechRecognition()
    const onError = vi.fn()
    const onEnd = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onError, onEnd }))

    act(() => {
      result.current.start({ lang: "en-US" })
    })
    expect(result.current.isListening).toBe(true)

    act(() => {
      const event = new Event("error") as Event & { error?: string }
      event.error = "not-allowed"
      recognitionInstance?.onerror?.(event)
    })

    expect(result.current.isListening).toBe(false)
    expect(onError).toHaveBeenCalledTimes(1)
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(false)
    expect((recognitionInstance as any)?.onend).toBeNull()
  })

  it.each([true, false])("ends a failed session without restarting or submitting (autoStop %s)", (autoStop) => {
    installSpeechRecognition()
    const onEnd = vi.fn()
    const onError = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onEnd, onError, autoStop }))
    act(() => result.current.start())
    act(() => {
      recognitionInstance?.onresult?.(makeResultEvent("partial"))
      recognitionInstance?.onerror?.(Object.assign(new Event("error"), { error: "network" }))
      recognitionInstance?.onend?.()
      vi.runOnlyPendingTimers()
    })
    expect(result.current.isListening).toBe(false)
    expect(recognitionInstance?.start).toHaveBeenCalledTimes(1)
    expect(recognitionInstance?.onresult).toBeNull()
    expect(onError).toHaveBeenCalledTimes(1)
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(false)

    act(() => result.current.start({ autoStop: true }))
    act(() => recognitionInstance?.onend?.())
    expect(onEnd).toHaveBeenLastCalledWith(false)
    act(() => result.current.start({ autoStop: true }))
    act(() => {
      recognitionInstance?.onresult?.(makeResultEvent("hello"))
      recognitionInstance?.onend?.()
    })
    expect(onEnd).toHaveBeenLastCalledWith(true)
  })

  const pause = () => {
    recognitionInstance?.onerror?.(Object.assign(new Event("error"), { error: "no-speech" }))
    recognitionInstance?.onend?.()
  }

  it("keeps listening through a pause in speech while auto-stop is off, without looping", () => {
    installSpeechRecognition()
    const onEnd = vi.fn()
    const onError = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onEnd, onError }))
    act(() => result.current.start())
    act(() => {
      vi.advanceTimersByTime(5000)
      pause()
    })
    expect(recognitionInstance?.start).toHaveBeenCalledTimes(2)
    expect(result.current.isListening).toBe(true)
    expect(onError).not.toHaveBeenCalled()
    expect(onEnd).not.toHaveBeenCalled()

    act(() => recognitionInstance?.onresult?.(makeResultEvent("next words")))
    expect(result.current.transcript).toBe("next words")

    // A browser that reports silence at once would otherwise restart without end.
    act(pause)
    expect(recognitionInstance?.start).toHaveBeenCalledTimes(2)
    expect(result.current.isListening).toBe(false)
    expect(onError).toHaveBeenCalledOnce()
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(false)
  })

  it("keeps the words from before a pause in the transcript until dictation starts again", () => {
    installSpeechRecognition()
    const { result } = renderHook(() => useSpeechRecognition())
    act(() => result.current.start())
    act(() => recognitionInstance?.onresult?.(makeResultEvent("first phrase")))
    act(() => { vi.advanceTimersByTime(5000); pause() })
    act(() => recognitionInstance?.onresult?.(makeResultEvent("second")))
    expect(result.current.transcript).toBe("first phrase second")
    act(() => recognitionInstance?.onresult?.(makeResultEvent("second phrase")))
    expect(result.current.transcript).toBe("first phrase second phrase")
    act(() => result.current.stop())
    act(() => result.current.start())
    act(() => recognitionInstance?.onresult?.(makeResultEvent("new")))
    expect(result.current.transcript).toBe("new")
  })

  it("ends a session that hears nothing when auto-stop is on, without submitting", () => {
    installSpeechRecognition()
    const onEnd = vi.fn()
    const onError = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onEnd, onError, autoStop: true }))
    act(() => result.current.start())
    act(() => {
      vi.advanceTimersByTime(5000)
      pause()
    })
    expect(result.current.isListening).toBe(false)
    expect(onError).toHaveBeenCalledOnce()
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(false)
  })

  it("cleans up recognition listeners and stops capture on unmount", () => {
    installSpeechRecognition()
    const { result, unmount } = renderHook(() => useSpeechRecognition())

    act(() => {
      result.current.start({ lang: "en-US" })
    })

    const activeInstance = recognitionInstance
    expect(activeInstance).not.toBeNull()

    unmount()

    expect(activeInstance?.stop).toHaveBeenCalledTimes(1)
    expect((activeInstance as any)?.onresult).toBeNull()
    expect((activeInstance as any)?.onerror).toBeNull()
    expect((activeInstance as any)?.onend).toBeNull()
  })

  it("uses per-call autoStopTimeout override and avoids duplicate terminal callbacks", () => {
    installSpeechRecognition({
      stopImpl: (instance) => {
        instance.onend?.()
      }
    })
    const onEnd = vi.fn()
    const { result } = renderHook(() => useSpeechRecognition({ onEnd }))

    act(() => {
      result.current.start({
        lang: "en-US",
        autoStop: true,
        autoStopTimeout: 321,
        autoSubmit: false
      })
    })

    act(() => {
      recognitionInstance?.onresult?.(makeResultEvent("hello"))
    })

    act(() => {
      vi.advanceTimersByTime(320)
    })
    expect(onEnd).toHaveBeenCalledTimes(0)

    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(onEnd).toHaveBeenCalledExactlyOnceWith(true)
  })
})
