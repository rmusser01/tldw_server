import { useRef, useEffect, useState, useCallback } from "react"

type SpeechRecognitionEvent = {
  results: SpeechRecognitionResultList
  resultIndex: number
}

declare global {
  interface Window {
    SpeechRecognition: any
    webkitSpeechRecognition: any
  }
}

type SpeechRecognitionErrorEventLike = Event & {
  error?: string
  cause?: unknown
}

type SpeechRecognition = {
  lang: string
  interimResults: boolean
  continuous: boolean
  maxAlternatives: number
  grammars: any
  onresult: ((event: SpeechRecognitionEvent) => void) | null
  onerror: ((event: Event) => void) | null
  onend: (() => void) | null
  start: () => void
  stop: () => void
}

type SpeechRecognitionProps = {
  onEnd?: (canSubmit: boolean) => void
  onResult?: (transcript: string) => void
  onError?: (event: SpeechRecognitionErrorEventLike) => void
  autoStop?: boolean
  autoStopTimeout?: number
  autoSubmit?: boolean
}

type ListenArgs = {
  lang?: string
  interimResults?: boolean
  continuous?: boolean
  maxAlternatives?: number
  grammars?: any
  autoStop?: boolean
  autoStopTimeout?: number
  autoSubmit?: boolean
}

type SpeechRecognitionHook = {
  start: (args?: ListenArgs) => void
  isListening: boolean
  stop: () => void
  supported: boolean
  transcript: string
  resetTranscript: () => void
}

const createSyntheticErrorEvent = (
  error: string,
  cause?: unknown
): SpeechRecognitionErrorEventLike => {
  return Object.assign(new Event("error"), { error, cause })
}

const useEventCallback = <T extends (...args: any[]) => any>(
  fn: T,
  dependencies: any[]
) => {
  const ref = useRef<T>()

  useEffect(() => {
    ref.current = fn
  }, [fn, ...dependencies])

  return useCallback(
    (...args: Parameters<T>) => {
      const fn = ref.current
      return fn!(...args)
    },
    [ref]
  )
}

export const useSpeechRecognition = (
  props: SpeechRecognitionProps = {}
): SpeechRecognitionHook => {
  const {
    onEnd = () => {},
    onResult = () => {},
    onError = () => {},
    autoStop = false,
    autoStopTimeout = 5000,
    autoSubmit = false
  } = props

  const recognition = useRef<SpeechRecognition | null>(null)
  const isMounted = useRef<boolean>(true)
  const [listening, setListening] = useState<boolean>(false)
  const [supported, setSupported] = useState<boolean>(false)
  const [liveTranscript, setLiveTranscript] = useState<string>("")
  const silenceTimer = useRef<NodeJS.Timeout | null>(null)
  const lastTranscriptRef = useRef<string>("")
  // Each browser session reports only its own words, so keep those from before a restart.
  const earlierTranscriptRef = useRef<string>("")

  const clearSilenceTimer = useCallback(() => {
    if (silenceTimer.current) {
      clearTimeout(silenceTimer.current)
      silenceTimer.current = null
    }
  }, [])

  const setListeningSafe = useCallback((value: boolean) => {
    if (!isMounted.current) return
    setListening(value)
  }, [])

  const setLiveTranscriptSafe = useCallback((value: string) => {
    if (!isMounted.current) return
    setLiveTranscript(value)
  }, [])

  useEffect(() => {
    isMounted.current = true
    if (typeof window === "undefined") return
    window.SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition
    if (window.SpeechRecognition) {
      setSupported(true)
      recognition.current = new window.SpeechRecognition()
    } else {
      setSupported(false)
      recognition.current = null
    }
    return () => {
      isMounted.current = false
    }
  }, [])

  const resetTranscript = () => {
    setLiveTranscriptSafe("")
    lastTranscriptRef.current = ""
    earlierTranscriptRef.current = ""
  }

  const processResult = (
    event: SpeechRecognitionEvent,
    shouldAutoStop: boolean,
    shouldAutoSubmit: boolean,
    stopTimeout: number
  ) => {
    const heard = Array.from(event.results)
      .map((result) => result[0])
      .map((result) => result.transcript)
      .join("")
    const earlier = earlierTranscriptRef.current
    const transcript = earlier && heard ? `${earlier} ${heard.trimStart()}` : earlier || heard

    onResult(transcript)
    setLiveTranscriptSafe(transcript)
    const changed = transcript !== lastTranscriptRef.current
    lastTranscriptRef.current = transcript

    if (shouldAutoStop && changed) {
      clearSilenceTimer()

      silenceTimer.current = setTimeout(() => {
        if (stop() && shouldAutoSubmit) {
          // Submit the final transcript
          onResult(transcript)
        }
      }, stopTimeout)
    }
  }

  const detachSession = () => {
    clearSilenceTimer()
    setListeningSafe(false)
    if (recognition.current) {
      recognition.current.onresult = null
      recognition.current.onerror = null
      recognition.current.onend = null
    }
  }

  const handleError = (event: SpeechRecognitionErrorEventLike) => {
    // Browsers also fire end after an error. Never restart or submit that session.
    detachSession()
    onError(event)
    onEnd(false)
  }

  const listen = useEventCallback(
    (args: ListenArgs = {}) => {
      if (listening || !supported) return
      const {
        lang = "",
        interimResults = true,
        continuous = false,
        maxAlternatives = 1,
        grammars,
        autoStop: argAutoStop = autoStop,
        autoStopTimeout: argAutoStopTimeout = autoStopTimeout,
        autoSubmit: argAutoSubmit = autoSubmit
      } = args

      setListeningSafe(true)
      resetTranscript()
      clearSilenceTimer()

      let startedAt = 0
      const startSession = () => {
        startedAt = Date.now()
        try {
          recognition.current?.start()
        } catch (error) {
          handleError(createSyntheticErrorEvent("start-failed", error))
        }
      }

      if (recognition.current) {
        recognition.current.lang = lang
        recognition.current.interimResults = interimResults
        recognition.current.onresult = (event) => {
          processResult(event, argAutoStop, argAutoSubmit, argAutoStopTimeout)
        }
        recognition.current.onerror = (event: SpeechRecognitionErrorEventLike) => {
          // A pause in speech is no failure while auto-stop is off: the end event
          // that follows restarts the session. One reported at once would loop.
          if (event.error === "no-speech" && !argAutoStop && Date.now() - startedAt >= 1000) return
          handleError(event)
        }
        recognition.current.continuous = continuous
        recognition.current.maxAlternatives = maxAlternatives

        if (grammars) {
          recognition.current.grammars = grammars
        }
        recognition.current.onend = () => {
          if (recognition.current && !argAutoStop) {
            earlierTranscriptRef.current = lastTranscriptRef.current
            startSession()
          } else {
            detachSession()
            onEnd(Boolean(lastTranscriptRef.current.trim()))
          }
        }
        startSession()
      }
    },
    [
      listening,
      supported,
      recognition,
      autoStop,
      autoStopTimeout,
      autoSubmit,
      clearSilenceTimer,
      setListeningSafe,
      setLiveTranscriptSafe,
      onError,
      onEnd
    ]
  )

  const stop = useEventCallback((): boolean => {
    if (!listening || !supported || !recognition.current?.onend) return false

    detachSession()
    try {
      recognition.current.stop()
    } catch (error) {
      onError(createSyntheticErrorEvent("stop-failed", error))
      onEnd(false)
      return false
    }
    const canSubmit = Boolean(lastTranscriptRef.current.trim())
    onEnd(canSubmit)
    return canSubmit
  }, [listening, supported, recognition, clearSilenceTimer, setListeningSafe, onEnd, onError])

  // Clean up timer on unmount
  useEffect(() => {
    return () => {
      clearSilenceTimer()
      if (recognition.current) {
        recognition.current.onresult = null
        recognition.current.onend = null
        recognition.current.onerror = null
        try {
          recognition.current.stop()
        } catch {}
        recognition.current = null
      }
    }
  }, [clearSilenceTimer])

  return {
    start: listen,
    isListening: listening,
    stop,
    supported,
    transcript: liveTranscript,
    resetTranscript
  }
}
