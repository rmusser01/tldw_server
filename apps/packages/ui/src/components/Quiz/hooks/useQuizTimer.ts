import { useState, useEffect, useLayoutEffect, useRef } from "react"

interface UseQuizTimerOptions {
  attemptId?: number | null
  timeLimitSeconds: number | null | undefined
  startedAt: string | null | undefined
  onExpire?: () => void
  enabled?: boolean
}

interface TimerState {
  minutes: number
  seconds: number
  totalSeconds: number
  isWarning: boolean  // < 5 minutes
  isDanger: boolean   // < 1 minute
  isExpired: boolean
  formattedTime: string
}

const WARNING_THRESHOLD = 5 * 60  // 5 minutes in seconds
const DANGER_THRESHOLD = 60       // 1 minute in seconds

/**
 * Hook for managing a countdown timer during timed quizzes.
 * Updates every second and provides warning states.
 */
export function useQuizTimer({
  attemptId,
  timeLimitSeconds,
  startedAt,
  onExpire,
  enabled = true
}: UseQuizTimerOptions): TimerState | null {
  const [timerState, setTimerState] = useState<TimerState | null>(null)
  const latestOnExpire = useRef(onExpire)
  const expiredAttempt = useRef<{ attemptId?: number | null; deadline: number } | null>(null)
  useLayoutEffect(() => {
    latestOnExpire.current = onExpire
  }, [onExpire])

  useEffect(() => {
    const deadline = startedAt && timeLimitSeconds
      ? Date.parse(startedAt) + timeLimitSeconds * 1000
      : null
    if (!enabled || deadline === null || !Number.isFinite(deadline)) {
      setTimerState(null)
      return
    }

    let timeout: ReturnType<typeof setTimeout> | undefined
    const tick = () => {
      const millisecondsLeft = deadline - Date.now()
      const remaining = Math.max(0, Math.ceil(millisecondsLeft / 1000))
      const minutes = Math.floor(remaining / 60)
      const seconds = remaining % 60
      setTimerState({
        minutes,
        seconds,
        totalSeconds: remaining,
        isWarning: remaining <= WARNING_THRESHOLD && remaining > DANGER_THRESHOLD,
        isDanger: remaining <= DANGER_THRESHOLD && remaining > 0,
        isExpired: remaining === 0,
        formattedTime: `${minutes}:${seconds.toString().padStart(2, "0")}`
      })
      if (remaining > 0) {
        // Align the next displayed second to the server's deadline, including on resume.
        timeout = setTimeout(tick, millisecondsLeft % 1000 || 1000)
      } else if (expiredAttempt.current?.attemptId !== attemptId || expiredAttempt.current?.deadline !== deadline) {
        expiredAttempt.current = { attemptId, deadline }
        latestOnExpire.current?.()
      }
    }

    tick()
    return () => clearTimeout(timeout)
  }, [attemptId, enabled, startedAt, timeLimitSeconds])

  return timerState
}

export default useQuizTimer
