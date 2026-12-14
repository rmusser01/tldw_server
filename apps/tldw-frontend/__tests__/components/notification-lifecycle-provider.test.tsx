import React, { useEffect } from "react"
import { act, render, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  connection: { phase: "connected", isConnected: true, mode: "normal", offlineBypass: false },
  config: null as Record<string, unknown> | null,
  apiKey: "test-api-key" as string | null,
  getUnreadCount: vi.fn(),
  listNotifications: vi.fn(),
  subscribeNotificationsStream: vi.fn()
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => mocks.connection
}))

vi.mock("@web/lib/api/notifications", () => ({
  getUnreadCount: (...args: unknown[]) => mocks.getUnreadCount(...args),
  listNotifications: (...args: unknown[]) => mocks.listNotifications(...args),
  subscribeNotificationsStream: (...args: unknown[]) =>
    mocks.subscribeNotificationsStream(...args)
}))

vi.mock("@web/lib/api", () => ({
  getApiBaseUrl: () => "https://api.example.test/api/v1"
}))

vi.mock("@web/lib/authStorage", () => ({
  getApiBearer: () => null,
  getApiKey: () => mocks.apiKey,
  getEffectiveStoredTldwConfig: vi.fn(() => mocks.config),
  getSessionAccessToken: () => window.localStorage.getItem("access_token")
}))

import {
  NotificationLifecycleProvider,
  useNotificationLifecycle,
  type NotificationLifecycleContextValue
} from "@web/components/notifications/NotificationLifecycleProvider"
import { AUTH_CREDENTIALS_CHANGED_EVENT } from "@web/lib/auth-events"

function Probe({ onValue }: { onValue: (value: NotificationLifecycleContextValue) => void }) {
  const value = useNotificationLifecycle()
  useEffect(() => onValue(value), [onValue, value])
  return (
    <output data-testid="lifecycle">
      {value.state}:{value.unreadCount}:{value.eventSequence}
    </output>
  )
}

const renderProvider = (scopeKey = "notifications:server-a:user-a") => {
  let latest: NotificationLifecycleContextValue | null = null
  const onValue = (value: NotificationLifecycleContextValue) => {
    latest = value
  }
  const view = render(
    <NotificationLifecycleProvider scopeKey={scopeKey}>
      <Probe onValue={onValue} />
    </NotificationLifecycleProvider>
  )
  return {
    ...view,
    latest: () => latest as NotificationLifecycleContextValue,
    rerenderScope: (nextScope: string) =>
      view.rerender(
        <NotificationLifecycleProvider scopeKey={nextScope}>
          <Probe onValue={onValue} />
        </NotificationLifecycleProvider>
      )
  }
}

const jwtFor = (subject: string): string => {
  const payload = window.btoa(JSON.stringify({ sub: subject }))
  return `eyJhbGciOiJub25lIn0.${payload.replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "")}.signature`
}

describe("NotificationLifecycleProvider", () => {
  beforeEach(() => {
    vi.useRealTimers()
    vi.clearAllMocks()
    mocks.connection = { phase: "connected", isConnected: true, mode: "normal", offlineBypass: false }
    window.localStorage.clear()
    mocks.config = null
    mocks.apiKey = "test-api-key"
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 5 })
    mocks.listNotifications.mockResolvedValue({
      items: [{ id: 10, title: "Existing" }],
      total: 1
    })
    mocks.subscribeNotificationsStream.mockImplementation(() => vi.fn())
  })

  it("retires cleared manual single-user credentials while connection state is still connected", async () => {
    vi.useFakeTimers()
    mocks.config = { serverUrl: "https://api.example.test", authMode: "single-user", apiKey: "manual-key" }
    mocks.apiKey = "manual-key"
    const unsubscribe = vi.fn()
    mocks.subscribeNotificationsStream.mockReturnValue(unsubscribe)
    let current: NotificationLifecycleContextValue | null = null
    const view = render(
      <NotificationLifecycleProvider>
        <Probe onValue={(value) => { current = value }} />
      </NotificationLifecycleProvider>
    )
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)

    mocks.config = { ...mocks.config, apiKey: undefined }
    mocks.apiKey = null
    act(() => window.dispatchEvent(new Event("tldw:config-updated")))
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(unsubscribe).toHaveBeenCalledTimes(1)
    expect((current as NotificationLifecycleContextValue | null)?.state).toBe("auth-required")
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)

    mocks.config = { ...mocks.config, apiKey: "replacement-key" }
    mocks.apiKey = "replacement-key"
    act(() => window.dispatchEvent(new Event("tldw:config-updated")))
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
    expect((current as NotificationLifecycleContextValue | null)?.unreadCount).toBe(5)
    view.unmount()
    vi.useRealTimers()
  })

  describe("X01 document retirement", () => {
    beforeEach(() => {
      vi.useFakeTimers()
      vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible")
    })

    afterEach(() => {
      vi.restoreAllMocks()
      vi.useRealTimers()
    })

    it("aborts polling, closes the stream and fences late results until pageshow", async () => {
      const unsubscribe = vi.fn()
      let resolvePoll: ((value: { unread_count: number }) => void) | undefined
      let streamOptions: Record<string, unknown> | undefined
      mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
        streamOptions = options
        return unsubscribe
      })
      mocks.getUnreadCount.mockResolvedValueOnce({ unread_count: 5 }).mockImplementationOnce(
        () => new Promise((resolve) => { resolvePoll = resolve })
      ).mockResolvedValue({ unread_count: 8 })
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(30_000))
      const pollSignal = mocks.getUnreadCount.mock.calls[1][0].signal as AbortSignal
      const retiredStream = streamOptions

      act(() => window.dispatchEvent(new Event("pagehide")))
      expect(pollSignal.aborted).toBe(true)
      expect(unsubscribe).toHaveBeenCalledTimes(1)
      await act(async () => resolvePoll?.({ unread_count: 99 }))
      act(() => (retiredStream?.onEvent as (event: unknown) => void)({
        event: "notification", id: 99, payload: { notification_id: 99 }
      }))
      expect(view.latest().unreadCount).toBe(5)
      expect(view.latest().events).toEqual([])

      await act(async () => view.latest().tryAgain())
      act(() => {
        document.dispatchEvent(new Event("visibilitychange"))
        window.dispatchEvent(new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
          detail: { authenticated: true }
        }))
      })
      await act(async () => vi.advanceTimersByTimeAsync(120_000))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)

      act(() => window.dispatchEvent(new Event("pageshow")))
      await act(async () => vi.advanceTimersByTimeAsync(0))
      expect(view.latest().unreadCount).toBe(8)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
      act(() => window.dispatchEvent(new Event("pageshow")))
      await act(async () => vi.advanceTimersByTimeAsync(0))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(3)
      view.unmount()
    })

    it("aborts pending bootstrap and ignores its completion after pagehide", async () => {
      let resolveBootstrap: ((value: { unread_count: number }) => void) | undefined
      mocks.getUnreadCount.mockImplementationOnce(
        () => new Promise((resolve) => { resolveBootstrap = resolve })
      )
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      const signal = mocks.getUnreadCount.mock.calls[0][0].signal as AbortSignal
      act(() => window.dispatchEvent(new Event("pagehide")))
      expect(signal.aborted).toBe(true)
      await act(async () => resolveBootstrap?.({ unread_count: 99 }))
      expect(view.latest().unreadCount).toBe(0)
      // The cursor read comes first (#4270); nothing follows the aborted count.
      expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
      expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
      view.unmount()
    })

    it.each([401, 403])("preserves terminal HTTP %s across page return", async (status) => {
      mocks.getUnreadCount.mockRejectedValueOnce(Object.assign(new Error("terminal"), { status }))
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      const terminal = view.latest().state
      act(() => {
        window.dispatchEvent(new Event("pagehide"))
        window.dispatchEvent(new Event("pageshow"))
      })
      await act(async () => vi.advanceTimersByTimeAsync(60_000))
      expect(view.latest().state).toBe(terminal)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      await act(async () => view.latest().tryAgain())
      expect(view.latest().unreadCount).toBe(5)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
      view.unmount()
    })

    it("recovers credentials restored while retired only after pageshow", async () => {
      mocks.config = { serverUrl: "https://api.example.test", authMode: "single-user", apiKey: "test-api-key" }
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      act(() => window.dispatchEvent(new Event("pagehide")))
      act(() => {
        mocks.apiKey = null
        mocks.config = { ...mocks.config, apiKey: undefined }
        window.dispatchEvent(new Event("tldw:config-updated"))
      })
      expect(view.latest().state).toBe("auth-required")
      act(() => {
        mocks.apiKey = "test-api-key"
        mocks.config = { ...mocks.config, apiKey: "test-api-key" }
        window.dispatchEvent(new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
          detail: { authenticated: true }
        }))
      })
      await act(async () => vi.advanceTimersByTimeAsync(60_000))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      act(() => window.dispatchEvent(new Event("pageshow")))
      await act(async () => vi.advanceTimersByTimeAsync(0))
      expect(view.latest().unreadCount).toBe(5)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
      view.unmount()
    })

    it("waits for visibility when a retired page returns hidden", async () => {
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      act(() => window.dispatchEvent(new Event("pagehide")))
      vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden")
      act(() => window.dispatchEvent(new Event("pageshow")))
      await act(async () => vi.advanceTimersByTimeAsync(60_000))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible")
      act(() => document.dispatchEvent(new Event("visibilitychange")))
      await act(async () => vi.advanceTimersByTimeAsync(0))
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
      view.unmount()
    })

    it("does not restart an unmounted owner on pageshow", async () => {
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      act(() => window.dispatchEvent(new Event("pagehide")))
      view.unmount()
      act(() => window.dispatchEvent(new Event("pageshow")))
      await act(async () => vi.advanceTimersByTimeAsync(60_000))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    })
  })

  describe("tab visibility", () => {
    let visibility: ReturnType<typeof vi.spyOn>
    beforeEach(() => {
      visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible")
    })
    afterEach(() => {
      visibility.mockRestore()
      vi.useRealTimers()
    })
    const setVisibility = async (state: DocumentVisibilityState) => {
      visibility.mockReturnValue(state)
      await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
    }

    it("does not open streams or poll while initially hidden, including explicit refresh", async () => {
      visibility.mockReturnValue("hidden")
      const view = renderProvider()
      await act(async () => { await Promise.resolve() })
      await act(async () => view.latest().tryAgain())
      expect(mocks.getUnreadCount).not.toHaveBeenCalled()
      expect(mocks.listNotifications).not.toHaveBeenCalled()
      expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
      await setVisibility("visible")
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
      expect(view.latest().unreadCount).toBe(5)
    })

    it("releases a hidden stream and polls, then catches up using a fresh cursor", async () => {
      vi.useFakeTimers()
      const unsubscribe = vi.fn()
      mocks.subscribeNotificationsStream.mockReturnValue(unsubscribe)
      const view = renderProvider()
      await act(async () => vi.advanceTimersByTimeAsync(0))
      const priorStream = mocks.subscribeNotificationsStream.mock.calls[0][0]
      act(() => priorStream.onOpen())
      await setVisibility("hidden")
      expect(unsubscribe).toHaveBeenCalledOnce()
      await act(async () => vi.advanceTimersByTimeAsync(120_000))
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 8 })
      mocks.listNotifications.mockResolvedValue({ items: [{ id: 13 }], total: 1 })
      await setVisibility("visible")
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
      expect(mocks.subscribeNotificationsStream).toHaveBeenLastCalledWith(expect.objectContaining({ after: 13 }))
      expect(view.latest().unreadCount).toBe(8)
      act(() => priorStream.onEvent({ event: "notification", payload: { id: 11 } }))
      expect(view.latest().unreadCount).toBe(8)
      expect(view.latest().events).toHaveLength(0)
      view.unmount()
    })

    it("aborts pending bootstrap on hiding and rejects its delayed result", async () => {
      let resolveOld!: (value: { unread_count: number }) => void
      let signal: AbortSignal | undefined
      mocks.getUnreadCount.mockImplementationOnce((options: { signal: AbortSignal }) => {
        signal = options.signal
        return new Promise(resolve => { resolveOld = resolve })
      })
      const view = renderProvider()
      await waitFor(() => expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1))
      await setVisibility("hidden")
      expect(signal?.aborted).toBe(true)
      await act(async () => resolveOld({ unread_count: 99 }))
      // The cursor read comes first (#4270); nothing follows the aborted count.
      expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
      expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
      expect(view.latest().unreadCount).toBe(0)
      await setVisibility("visible")
      expect(view.latest().unreadCount).toBe(5)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
    })

    it.each([401, 403])("does not retry terminal HTTP %s merely because the tab becomes visible", async (status) => {
      mocks.getUnreadCount.mockRejectedValueOnce(Object.assign(new Error("denied"), { status }))
      const view = renderProvider()
      await waitFor(() => expect(view.latest().state).toBe(status === 401 ? "auth-required" : "unavailable"))
      await setVisibility("hidden")
      await setVisibility("visible")
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      await act(async () => view.latest().tryAgain())
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      expect(view.latest().unreadCount).toBe(5)
    })

    it("clears the prior account while hidden and starts only the new account on activation", async () => {
      const view = renderProvider("notifications:server-a:user-a")
      await waitFor(() => expect(view.latest().unreadCount).toBe(5))
      await setVisibility("hidden")
      view.rerenderScope("notifications:server-a:user-b")
      await act(async () => { await Promise.resolve() })
      expect(view.latest().scopeKey).toBe("notifications:server-a:user-b")
      expect(view.latest().unreadCount).toBe(0)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 2 })
      await setVisibility("visible")
      expect(view.latest().unreadCount).toBe(2)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    })
  })

  it("does not start and abort a throwaway bootstrap during the Strict Mode probe mount", async () => {
    const signals: AbortSignal[] = []
    mocks.getUnreadCount.mockImplementation(
      async (options?: { signal?: AbortSignal }) => {
        if (options?.signal) signals.push(options.signal)
        return { unread_count: 5 }
      }
    )

    const view = render(
      <React.StrictMode>
        <NotificationLifecycleProvider scopeKey="notifications:server-a:user-a">
          <output>notifications</output>
        </NotificationLifecycleProvider>
      </React.StrictMode>
    )

    await waitFor(() => expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1))
    expect(signals).toHaveLength(1)
    expect(signals[0].aborted).toBe(false)
    view.unmount()
  })

  it("owns one bootstrap, one stream, and no unread poll while the stream is active (WP-41)", async () => {
    vi.useFakeTimers()
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledWith(
      expect.objectContaining({ after: 10 })
    )
    expect(view.latest().state).toBe("connecting")

    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("active")
    expect(view.latest().unreadCount).toBe(5)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(120_000)
    })
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)

    act(() =>
      (streamOptions?.onError as ((error: unknown) => void) | undefined)?.(
        Object.assign(new Error("offline"), { status: 503 })
      )
    )
    expect(view.latest().state).toBe("degraded")

    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000)
    })
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)

    view.unmount()
    vi.useRealTimers()
  })

  it("does not overlap unread polls when a prior poll is still pending", async () => {
    vi.useFakeTimers()
    let resolvePoll: ((value: { unread_count: number }) => void) | undefined
    mocks.getUnreadCount
      .mockResolvedValueOnce({ unread_count: 5 })
      .mockImplementationOnce(
        () =>
          new Promise<{ unread_count: number }>((resolve) => {
            resolvePoll = resolve
          })
      )
      .mockResolvedValueOnce({ unread_count: 7 })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)

    await act(async () => resolvePoll?.({ unread_count: 6 }))
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(3)

    view.unmount()
    vi.useRealTimers()
  })

  it.each([
    [401, "auth-required"],
    [403, "unavailable"]
  ] as const)("stops all work after terminal bootstrap HTTP %s", async (status, state) => {
    vi.useFakeTimers()
    mocks.getUnreadCount.mockRejectedValue(Object.assign(new Error("terminal"), { status }))
    const view = renderProvider()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(view.latest().state).toBe(state)
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60_000)
    })
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    // The cursor read comes first (#4270); nothing follows the denied count.
    expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()

    view.unmount()
    vi.useRealTimers()
  })

  it.each([
    [401, "auth-required"],
    [403, "unavailable"]
  ] as const)("does not request counts or a stream after cursor HTTP %s", async (status, state) => {
    vi.useFakeTimers()
    mocks.listNotifications.mockRejectedValue(Object.assign(new Error("terminal"), { status }))
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(5 * 60_000))
    expect(view.latest().state).toBe(state)
    expect(mocks.listNotifications).toHaveBeenCalledTimes(1)
    expect(mocks.getUnreadCount).not.toHaveBeenCalled()
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
    view.unmount()
    vi.useRealTimers()
  })

  it("recovers unavailable only after explicit retry and leaves a failed retry unavailable", async () => {
    mocks.getUnreadCount
      .mockRejectedValueOnce(Object.assign(new Error("forbidden"), { status: 403 }))
      .mockRejectedValueOnce(Object.assign(new Error("still forbidden"), { status: 403 }))
      .mockResolvedValueOnce({ unread_count: 7 })
    const view = renderProvider()
    await waitFor(() => expect(view.latest().state).toBe("unavailable"))

    await act(async () => view.latest().tryAgain())
    expect(view.latest().state).toBe("unavailable")
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()

    await act(async () => view.latest().refreshPermissions())
    expect(view.latest().state).toBe("connecting")
    expect(view.latest().unreadCount).toBe(7)
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
  })

  it("recovers auth-required after an authenticated scope remount and clears stale state immediately", async () => {
    let resolveNext: ((value: { unread_count: number }) => void) | undefined
    mocks.getUnreadCount
      .mockRejectedValueOnce(Object.assign(new Error("expired"), { status: 401 }))
      .mockImplementationOnce(
        () =>
          new Promise<{ unread_count: number }>((resolve) => {
            resolveNext = resolve
          })
      )
    const view = renderProvider("notifications:server-a:user-a")
    await waitFor(() => expect(view.latest().state).toBe("auth-required"))

    view.rerenderScope("notifications:server-a:user-b")
    expect(view.latest().state).toBe("connecting")
    expect(view.latest().unreadCount).toBe(0)

    // The new scope reads its cursor before its count (#4270).
    await waitFor(() => expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2))
    await act(async () => resolveNext?.({ unread_count: 2 }))
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
  })

  it("aborts an in-flight bootstrap before switching scopes", async () => {
    let firstSignal: AbortSignal | undefined
    mocks.getUnreadCount
      .mockImplementationOnce((options?: { signal?: AbortSignal }) => {
        firstSignal = options?.signal
        return new Promise(() => undefined)
      })
      .mockResolvedValueOnce({ unread_count: 2 })
    const view = renderProvider("notifications:server-a:user-a")
    await waitFor(() => expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1))

    view.rerenderScope("notifications:server-a:user-b")

    expect(firstSignal?.aborted).toBe(true)
    await waitFor(() => expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2))
  })

  it("restarts auth-required work after same-principal credentials rotate", async () => {
    mocks.getUnreadCount
      .mockRejectedValueOnce(Object.assign(new Error("expired"), { status: 401 }))
      .mockResolvedValueOnce({ unread_count: 3 })
    const view = renderProvider("notifications:server-a:user-a")
    await waitFor(() => expect(view.latest().state).toBe("auth-required"))

    act(() => {
      window.dispatchEvent(
        new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
          detail: { authenticated: true }
        })
      )
    })

    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    expect(view.latest().unreadCount).toBe(3)
  })

  it("stops and clears scoped work when credentials are removed", async () => {
    const unsubscribe = vi.fn()
    mocks.subscribeNotificationsStream.mockReturnValue(unsubscribe)
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

    act(() => {
      window.dispatchEvent(
        new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
          detail: { authenticated: false }
        })
      )
    })

    expect(unsubscribe).toHaveBeenCalledTimes(1)
    expect(view.latest().state).toBe("auth-required")
    expect(view.latest().unreadCount).toBe(0)
  })

  it("does not restart unavailable work after same-principal credentials rotate", async () => {
    mocks.getUnreadCount.mockRejectedValue(
      Object.assign(new Error("forbidden"), { status: 403 })
    )
    const view = renderProvider("notifications:server-a:user-a")
    await waitFor(() => expect(view.latest().state).toBe("unavailable"))

    act(() => {
      window.dispatchEvent(
        new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
          detail: { authenticated: true }
        })
      )
    })
    await act(async () => Promise.resolve())

    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
    expect(view.latest().state).toBe("unavailable")
  })

  it("does not restart unavailable work after cross-tab same-principal token rotation", async () => {
    mocks.getUnreadCount.mockRejectedValue(
      Object.assign(new Error("forbidden"), { status: 403 })
    )
    const view = renderProvider("notifications:server-a:user-a")
    await waitFor(() => expect(view.latest().state).toBe("unavailable"))

    act(() => {
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: "access_token",
          oldValue: "old-token",
          newValue: "rotated-token"
        })
      )
    })
    await act(async () => Promise.resolve())

    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
    expect(view.latest().state).toBe("unavailable")
  })

  it("clears unavailable state and restarts after a cross-tab principal change", async () => {
    window.localStorage.setItem("access_token", jwtFor("user-a"))
    mocks.getUnreadCount
      .mockRejectedValueOnce(Object.assign(new Error("forbidden"), { status: 403 }))
      .mockResolvedValueOnce({ unread_count: 2 })
    let latest: NotificationLifecycleContextValue | null = null
    render(
      <NotificationLifecycleProvider>
        <Probe onValue={(value) => { latest = value }} />
      </NotificationLifecycleProvider>
    )
    await waitFor(() => expect(latest?.state).toBe("unavailable"))

    const nextToken = jwtFor("user-b")
    act(() => {
      window.localStorage.setItem("access_token", nextToken)
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: "access_token",
          oldValue: jwtFor("user-a"),
          newValue: nextToken
        })
      )
    })

    expect(latest?.state).toBe("connecting")
    expect(latest?.unreadCount).toBe(0)
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
  })

  it("shows transient stream failures as degraded and recovers only on onOpen", async () => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("active")
    act(() =>
      (streamOptions?.onError as ((error: unknown) => void) | undefined)?.(
        Object.assign(new Error("offline"), { status: 503 })
      )
    )
    expect(view.latest().state).toBe("degraded")
    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("active")
  })

  it("resumes the unread poll when the stream errors and stops it again on reopen (WP-41)", async () => {
    vi.useFakeTimers()
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    mocks.getUnreadCount
      .mockResolvedValueOnce({ unread_count: 5 })
      .mockResolvedValue({ unread_count: 8 })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))
    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("active")

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(view.latest().state).toBe("active")
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)

    act(() =>
      (streamOptions?.onError as ((error: unknown) => void) | undefined)?.(
        Object.assign(new Error("offline"), { status: 503 })
      )
    )
    expect(view.latest().state).toBe("degraded")

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    expect(view.latest().unreadCount).toBe(8)

    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("active")

    await act(async () => vi.advanceTimersByTimeAsync(60_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    vi.useRealTimers()
  })

  it("reads the stored auth config once per auth change, not once per render (WP-41)", async () => {
    vi.useFakeTimers()
    mocks.config = { serverUrl: "https://api.example.test", authMode: "single-user", apiKey: "manual-key" }
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const getEffectiveStoredTldwConfig = vi.mocked((await import("@web/lib/authStorage")).getEffectiveStoredTldwConfig)
    const view = renderProvider("notifications:server-a:user-a")
    await act(async () => vi.advanceTimersByTimeAsync(0))
    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    await act(async () => vi.advanceTimersByTimeAsync(0))

    const readsAfterBootstrap = getEffectiveStoredTldwConfig.mock.calls.length
    expect(readsAfterBootstrap).toBeGreaterThan(0)

    view.rerenderScope("notifications:server-a:user-a")
    view.rerenderScope("notifications:server-a:user-a")
    view.rerenderScope("notifications:server-a:user-a")
    expect(getEffectiveStoredTldwConfig.mock.calls.length).toBe(readsAfterBootstrap)

    // A config change still refreshes the projection.
    mocks.config = { serverUrl: "https://api.example.test", authMode: "single-user" }
    mocks.apiKey = null
    act(() => window.dispatchEvent(new Event("tldw:config-updated")))
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(view.latest().state).toBe("auth-required")
    view.unmount()
    vi.useRealTimers()
  })

  it("cancels polling after a terminal stream error", async () => {
    vi.useFakeTimers()
    const unsubscribe = vi.fn()
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return unsubscribe
    })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))

    act(() =>
      (streamOptions?.onError as ((error: unknown) => void) | undefined)?.(
        Object.assign(new Error("forbidden"), { status: 403 })
      )
    )
    expect(view.latest().state).toBe("unavailable")
    expect(unsubscribe).toHaveBeenCalledTimes(1)

    await act(async () => vi.advanceTimersByTimeAsync(5 * 60_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    vi.useRealTimers()
  })

  it("does not install polling when a terminal error fires during stream creation", async () => {
    vi.useFakeTimers()
    const unsubscribe = vi.fn()
    mocks.subscribeNotificationsStream.mockImplementation(
      (options: { onError?: (error: unknown) => void }) => {
        options.onError?.(Object.assign(new Error("forbidden"), { status: 403 }))
        return unsubscribe
      }
    )
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))

    expect(view.latest().state).toBe("unavailable")
    expect(unsubscribe).toHaveBeenCalledTimes(1)

    await act(async () => vi.advanceTimersByTimeAsync(5 * 60_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    vi.useRealTimers()
  })

  it("keeps an open stream degraded until a transient unread bootstrap recovers", async () => {
    vi.useFakeTimers()
    let streamOptions: Record<string, unknown> | undefined
    mocks.getUnreadCount
      .mockRejectedValueOnce(Object.assign(new Error("offline"), { status: 503 }))
      .mockResolvedValueOnce({ unread_count: 4 })
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))

    act(() => (streamOptions?.onOpen as (() => void) | undefined)?.())
    expect(view.latest().state).toBe("degraded")

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(view.latest().state).toBe("active")
    expect(view.latest().unreadCount).toBe(4)
    vi.useRealTimers()
  })

  it("retries a transient cursor bootstrap before opening the stream", async () => {
    vi.useFakeTimers()
    mocks.listNotifications
      .mockRejectedValueOnce(Object.assign(new Error("offline"), { status: 503 }))
      .mockResolvedValueOnce({ items: [{ id: 22 }], total: 1 })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(0))

    expect(view.latest().state).toBe("degraded")
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()

    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledWith(
      expect.objectContaining({ after: 22 })
    )
    vi.useRealTimers()
  })

  describe("unread snapshot reconciliation", () => {
    const notification = (id: number) => ({
      event: "notification", id, payload: { event_id: id, notification_id: id }
    })
    const unreadResponse = () => {
      let resolve!: (result: { unread_count: number }) => void
      const promise = new Promise<{ unread_count: number }>((done) => { resolve = done })
      return { promise, respond: (unread_count: number) => resolve({ unread_count }) }
    }
    const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(0) })
    const mountInbox = async () => {
      const view = renderProvider()
      await settle()
      const stream = mocks.subscribeNotificationsStream.mock.calls[0][0]
      act(() => stream.onOpen())
      return { view, stream }
    }
    beforeEach(() => {
      vi.useFakeTimers()
      mocks.getUnreadCount.mockReset().mockResolvedValue({ unread_count: 2 })
      mocks.listNotifications.mockResolvedValue({ items: [{ id: 101 }], total: 2 })
    })
    afterEach(() => {
      mocks.getUnreadCount.mockReset()
      vi.useRealTimers()
    })

    it("delivers each new row once across snapshot and reconnect replays", async () => {
      const { view, stream } = await mountInbox()
      expect(stream.after).toBe(101)
      act(() => {
        stream.onEvent(notification(101))
        stream.onEvent(notification(101))
      })
      expect(view.latest().unreadCount).toBe(2)
      expect(view.latest().events).toEqual([])

      mocks.getUnreadCount.mockResolvedValue({ unread_count: 3 })
      act(() => {
        stream.onEvent(notification(102))
        stream.onEvent(notification(102))
      })
      await settle()
      expect(view.latest().unreadCount).toBe(3)
      act(() => {
        stream.onError(new TypeError("Lost connection"))
        stream.onOpen()
        stream.onEvent(notification(101))
        stream.onEvent(notification(102))
      })
      await settle()
      expect(view.latest().unreadCount).toBe(3)
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 4 })
      act(() => stream.onEvent(notification(104)))
      await settle()
      expect(view.latest().unreadCount).toBe(4)
      expect(view.latest().events.map(({ event }) => event.id)).toEqual([102, 104])
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
    })

    it("uses the unread endpoint for overlapping coalesced ranges and reset catch-up", async () => {
      const { view, stream } = await mountInbox()
      const range = {
        event: "notifications_coalesced", id: 108,
        payload: { count: 5, from_event_id: 99, to_event_id: 108 }
      }
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 4 })
      act(() => stream.onEvent(range))
      await settle()
      expect(view.latest().unreadCount).toBe(4)
      act(() => {
        stream.onEvent(range)
        stream.onEvent(notification(107))
      })
      expect(view.latest().events.map(({ event }) => event.id)).toEqual([108])

      mocks.getUnreadCount.mockResolvedValue({ unread_count: 1 })
      act(() => {
        stream.onEvent({ event: "reset_required", id: 120,
          payload: { reason: "cursor_too_old", min_event_id: 113, latest_event_id: 120 } })
        stream.onEvent(notification(114))
        stream.onEvent(notification(120))
      })
      await settle()
      expect(view.latest().unreadCount).toBe(1)
      expect(view.latest().events.map(({ event }) => event.event)).toEqual([
        "notifications_coalesced", "reset_required"
      ])
    })

    it("takes the initial count after the cursor and stays quiet on the first heartbeat", async () => {
      mocks.listNotifications.mockImplementationOnce(async () => {
        // A new unread notification was included in the list watermark.
        mocks.getUnreadCount.mockResolvedValue({ unread_count: 3 })
        return { items: [{ id: 102 }], total: 3 }
      })
      const { view, stream } = await mountInbox()
      expect(stream.after).toBe(102)
      expect(view.latest().unreadCount).toBe(3)
      act(() => stream.onEvent({ event: "heartbeat", payload: {} }))
      await settle()
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
    })

    it("does not use a manual count started before the initial cursor", async () => {
      let resolveCursor!: (value: { items: Array<{ id: number }>; total: number }) => void
      mocks.listNotifications.mockImplementationOnce(() => new Promise(resolve => { resolveCursor = resolve }))
      const stale = unreadResponse()
      mocks.getUnreadCount.mockReturnValueOnce(stale.promise).mockResolvedValueOnce({ unread_count: 3 })
      const view = renderProvider()
      await settle()
      act(() => { void view.latest().refreshUnreadCount() })
      await settle()
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)

      await act(async () => resolveCursor({ items: [{ id: 102 }], total: 3 }))
      expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
      await act(async () => stale.respond(2))
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledWith(expect.objectContaining({ after: 102 }))
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    })

    it("reconciles the count when the initial stream connection has to retry", async () => {
      const view = renderProvider()
      await settle()
      const stream = mocks.subscribeNotificationsStream.mock.calls[0][0]
      act(() => stream.onError(new TypeError("Connection failed before opening")))
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 1 })
      act(() => {
        stream.onOpen()
        stream.onEvent({ event: "heartbeat", payload: {} })
      })
      await settle()
      expect(view.latest().unreadCount).toBe(1)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    })

    it("refreshes at the reconnect heartbeat and stays quiet on keepalives", async () => {
      const { view, stream } = await mountInbox()
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 3 })
      act(() => {
        stream.onError(new TypeError("Lost connection"))
        stream.onOpen()
        stream.onEvent({ event: "heartbeat", payload: {} })
      })
      await settle()
      expect(view.latest().unreadCount).toBe(3)
      act(() => {
        stream.onEvent({ event: "message", payload: { heartbeat: true } })
        stream.onEvent({ event: "message", payload: { heartbeat: true } })
      })
      await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
      expect(view.latest().events).toEqual([])
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)

      // The SSE feed also contains already-read rows. Only the count endpoint knows.
      act(() => stream.onEvent(notification(102)))
      await settle()
      expect(view.latest().unreadCount).toBe(3)
    })

    // #4270: the bootstrap reads the cursor, then the count, so every row the
    // count missed has a later ID and the stream replays it. The first opening
    // heartbeat then needs no second count read.
    it("reads the count once on first load, after the cursor, and stays quiet on the opening heartbeat and keepalives", async () => {
      const { view, stream } = await mountInbox()
      expect(mocks.listNotifications.mock.invocationCallOrder[0])
        .toBeLessThan(mocks.getUnreadCount.mock.invocationCallOrder[0])
      act(() => stream.onEvent({ event: "heartbeat", payload: {} }))
      await settle()
      act(() => {
        stream.onEvent({ event: "message", payload: { heartbeat: true } })
        stream.onEvent({ event: "message", payload: { heartbeat: true } })
      })
      await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
      expect(view.latest().events).toEqual([])
      expect(view.latest().unreadCount).toBe(2)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)

      // The SSE feed also contains already-read rows. Only the count endpoint knows.
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 3 })
      act(() => stream.onEvent(notification(102)))
      await settle()
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    })

    it("confirms the count at the opening heartbeat when no count read followed the cursor", async () => {
      mocks.getUnreadCount
        .mockRejectedValueOnce(Object.assign(new Error("offline"), { status: 503 }))
        .mockResolvedValue({ unread_count: 3 })
      const { view, stream } = await mountInbox()
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      act(() => stream.onEvent({ event: "heartbeat", payload: {} }))
      await settle()
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      expect(view.latest().unreadCount).toBe(3)
      expect(view.latest().state).toBe("active")
    })

    it("confirms the count at a reconnected stream's opening heartbeat", async () => {
      const { view, stream } = await mountInbox()
      act(() => stream.onEvent({ event: "heartbeat", payload: {} }))
      await settle()
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(1)
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 1 })
      act(() => {
        stream.onError(new TypeError("Lost connection"))
        stream.onOpen()
        stream.onEvent({ event: "heartbeat", payload: {} })
      })
      await settle()
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      expect(view.latest().unreadCount).toBe(1)
    })

    it("retains a fresh delivery while reconciling an older in-flight fallback count", async () => {
      const { view, stream } = await mountInbox()
      const stale = unreadResponse()
      const fresh = unreadResponse()
      mocks.getUnreadCount.mockReturnValueOnce(stale.promise).mockReturnValueOnce(fresh.promise)
      act(() => stream.onError(new TypeError("Lost connection")))
      await act(async () => { await vi.advanceTimersByTimeAsync(30_000) })
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      act(() => {
        stream.onOpen()
        stream.onEvent(notification(102))
      })
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
      await act(async () => stale.respond(2))
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(3)
      await act(async () => fresh.respond(3))
      await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
      expect(view.latest().unreadCount).toBe(3)
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(3)
    })

    it("reconciles confirmed read and snooze changes with one current count", async () => {
      const { view, stream } = await mountInbox()
      const refresh = view.latest().refreshUnreadCount
      const beforeSnooze = unreadResponse()
      const afterSnooze = unreadResponse()
      mocks.getUnreadCount.mockReturnValueOnce(beforeSnooze.promise).mockReturnValueOnce(afterSnooze.promise)
      act(() => { void refresh(true) })
      await settle()
      expect(view.latest().unreadCount).toBe(1)
      act(() => {
        void refresh(true)
        stream.onEvent(notification(101))
      })
      expect(view.latest().unreadCount).toBe(0)
      await act(async () => beforeSnooze.respond(1))
      expect(view.latest().unreadCount).toBe(0)
      await act(async () => afterSnooze.respond(2))
      expect(view.latest().unreadCount).toBe(2)
      expect(view.latest().refreshUnreadCount).toBe(refresh)
      expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1)
    })

    it("starts at the next account's cursor and discards retired events and reads", async () => {
      const { view, stream } = await mountInbox()
      const oldRead = unreadResponse()
      mocks.getUnreadCount.mockReturnValueOnce(oldRead.promise)
      act(() => { void view.latest().refreshUnreadCount() })
      await settle()
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 1 })
      mocks.listNotifications.mockResolvedValue({ items: [{ id: 2 }], total: 1 })
      view.rerenderScope("notifications:server-a:user-b")
      await settle()
      const nextStream = mocks.subscribeNotificationsStream.mock.calls[1][0]
      expect(nextStream.after).toBe(2)
      act(() => {
        nextStream.onOpen()
        stream.onEvent(notification(200))
        nextStream.onEvent(notification(2))
      })
      await act(async () => oldRead.respond(99))
      expect(view.latest().unreadCount).toBe(1)
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 2 })
      act(() => nextStream.onEvent(notification(3)))
      await settle()
      expect(view.latest().unreadCount).toBe(2)
      expect(view.latest().events.map(({ event }) => event.id)).toEqual([3])
    })

    it("recovers a failed manual count from the fallback poll and stops reading when healthy", async () => {
      const { view } = await mountInbox()
      mocks.getUnreadCount.mockRejectedValueOnce(new TypeError("Lost connection"))
      await act(async () => { await view.latest().refreshUnreadCount(true) })
      expect(view.latest()).toMatchObject({ state: "degraded", unreadCount: 1 })
      mocks.getUnreadCount.mockResolvedValue({ unread_count: 2 })
      await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
      expect(view.latest()).toMatchObject({ state: "active", unreadCount: 2 })
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(3)
    })

    it("retires a denied count even when another delivery has requested a fresher count", async () => {
      const { view, stream } = await mountInbox()
      let deny!: (error: Error) => void
      mocks.getUnreadCount.mockImplementationOnce(() => new Promise((_resolve, reject) => { deny = reject }))
      act(() => { void view.latest().refreshUnreadCount() })
      await settle()
      act(() => stream.onEvent(notification(102)))
      await act(async () => deny(Object.assign(new Error("Forbidden"), { status: 403 })))
      expect(view.latest().state).toBe("unavailable")
      act(() => stream.onEvent(notification(103)))
      await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
      expect(view.latest().events.map(({ event }) => event.id)).toEqual([102])
      expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)
    })
  })

  it("publishes provider-owned events and updates unread count", async () => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

    act(() =>
      (streamOptions?.onEvent as ((event: unknown) => void) | undefined)?.({
        event: "notification",
        id: 11,
        payload: { notification_id: 11, title: "New" }
      })
    )

    expect(view.latest().eventSequence).toBe(1)
    expect(view.latest().latestEvent).toMatchObject({ id: 11 })
    expect(view.latest().unreadCount).toBe(6)
  })

  it.each([
    ["the initial heartbeat event", { event: "heartbeat", payload: {} }],
    ["a heartbeat data frame", { event: "message", payload: { heartbeat: true } }]
  ])("ignores %s without changing the context value", async (_label, heartbeat) => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(view.latest().unreadCount).toBe(5))
    const onEvent = streamOptions?.onEvent as ((event: unknown) => void) | undefined
    const before = view.latest()

    act(() => onEvent?.(heartbeat))

    expect(view.latest()).toBe(before)
    expect(view.latest().events).toEqual([])

    act(() => onEvent?.({ event: "notification", id: 11, payload: { notification_id: 11 } }))

    expect(view.latest()).not.toBe(before)
    expect(view.latest().events.map(({ event }) => event.id)).toEqual([11])
  })

  it("keeps a notification event whose payload carries a heartbeat key", async () => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

    act(() =>
      (streamOptions?.onEvent as ((event: unknown) => void) | undefined)?.({
        event: "notification",
        id: 12,
        payload: { notification_id: 12, heartbeat: true }
      })
    )

    expect(view.latest().events.map(({ event }) => event.id)).toEqual([12])
  })

  it("refreshes the unread total for a coalesced delivery with no range metadata", async () => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
    mocks.getUnreadCount.mockResolvedValue({ unread_count: 6 })

    act(() =>
      (streamOptions?.onEvent as ((event: unknown) => void) | undefined)?.({
        event: "notifications_coalesced",
        id: 14,
        payload: { count: 3 }
      })
    )

    await waitFor(() => expect(view.latest().unreadCount).toBe(6))
  })

  it.each([0, -1, Number.POSITIVE_INFINITY, Number.NaN])(
    "ignores invalid coalesced unread count %s",
    async (count) => {
      let streamOptions: Record<string, unknown> | undefined
      mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
        streamOptions = options
        return vi.fn()
      })
      const view = renderProvider()
      await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

      act(() =>
        (streamOptions?.onEvent as ((event: unknown) => void) | undefined)?.({
          event: "notifications_coalesced",
          id: 14,
          payload: { count }
        })
      )

      expect(view.latest().unreadCount).toBe(5)
    }
  )

  it("retains every stream event delivered in one React batch", async () => {
    let streamOptions: Record<string, unknown> | undefined
    mocks.subscribeNotificationsStream.mockImplementation((options: Record<string, unknown>) => {
      streamOptions = options
      return vi.fn()
    })
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))

    act(() => {
      const onEvent = streamOptions?.onEvent as ((event: unknown) => void) | undefined
      onEvent?.({ event: "notification", id: 11, payload: { notification_id: 11 } })
      onEvent?.({ event: "notification", id: 12, payload: { notification_id: 12 } })
    })

    expect(view.latest().events.map(({ event }) => event.id)).toEqual([11, 12])
    expect(view.latest().eventSequence).toBe(2)
  })

  it("classifies mutation failures once without replaying the mutation", async () => {
    const view = renderProvider()
    await waitFor(() => expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(1))
    const mutation = vi.fn()
    const transient = Object.assign(new Error("try again"), { status: 503 })

    act(() => view.latest().reportMutationError(transient))

    expect(view.latest().state).toBe("degraded")
    expect(view.latest().mutationError).toBe(transient)
    expect(mutation).not.toHaveBeenCalled()

    act(() =>
      view.latest().reportMutationError(Object.assign(new Error("forbidden"), { status: 403 }))
    )
    expect(view.latest().state).toBe("unavailable")
  })

  it("performs no notification work while disabled", async () => {
    render(
      <NotificationLifecycleProvider scopeKey="demo" enabled={false}>
        <Probe onValue={vi.fn()} />
      </NotificationLifecycleProvider>
    )
    await act(async () => Promise.resolve())

    expect(mocks.getUnreadCount).not.toHaveBeenCalled()
    expect(mocks.listNotifications).not.toHaveBeenCalled()
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
  })

  it.each([
    { phase: "unconfigured", isConnected: false },
    { phase: "searching", isConnected: false },
    { phase: "error", isConnected: false },
    { offlineBypass: true },
    { mode: "demo" }
  ])("does not request private notifications without a verified connection: %j", async (state) => {
    mocks.connection = { ...mocks.connection, ...state }
    const view = renderProvider()
    await act(async () => Promise.resolve())

    await act(async () => view.latest().tryAgain())
    expect(mocks.getUnreadCount).not.toHaveBeenCalled()
    expect(mocks.listNotifications).not.toHaveBeenCalled()
    expect(mocks.subscribeNotificationsStream).not.toHaveBeenCalled()
  })

  it("exposes terminal state before an unverified consumer can start its inbox effect", async () => {
    mocks.connection = { ...mocks.connection, isConnected: false, phase: "unconfigured" }
    const requestInbox = vi.fn()
    function InboxConsumer() {
      const { state, connectionVerified } = useNotificationLifecycle()
      useEffect(() => {
        if (connectionVerified && state !== "auth-required" && state !== "unavailable") requestInbox()
      }, [connectionVerified, state])
      return null
    }
    render(<NotificationLifecycleProvider><InboxConsumer /></NotificationLifecycleProvider>)
    await act(async () => Promise.resolve())
    expect(requestInbox).not.toHaveBeenCalled()
  })

  it("projects empty terminal data in the first disconnected render before cleanup effects", async () => {
    const renders: Array<NotificationLifecycleContextValue> = []
    function RenderConsumer() {
      renders.push(useNotificationLifecycle())
      return null
    }
    const view = render(<NotificationLifecycleProvider><RenderConsumer /></NotificationLifecycleProvider>)
    await waitFor(() => expect(renders.at(-1)?.unreadCount).toBe(5))
    const epoch = renders.at(-1)!.lifecycleEpoch
    renders.length = 0
    mocks.connection = { ...mocks.connection, isConnected: false, phase: "unconfigured" }
    view.rerender(<NotificationLifecycleProvider><RenderConsumer /></NotificationLifecycleProvider>)
    expect(renders[0]).toMatchObject({
      state: "auth-required", unreadCount: 0, events: [], latestEvent: null,
      eventSequence: 0, mutationError: null, lifecycleEpoch: epoch
    })
  })

  it("stops and clears disconnected work, ignores late results, and resumes only after verification", async () => {
    vi.useFakeTimers()
    let resolvePoll: ((value: { unread_count: number }) => void) | undefined
    const unsubscribe = vi.fn()
    mocks.subscribeNotificationsStream.mockReturnValue(unsubscribe)
    mocks.getUnreadCount.mockResolvedValueOnce({ unread_count: 5 }).mockImplementationOnce(
      () => new Promise((resolve) => { resolvePoll = resolve })
    ).mockResolvedValue({ unread_count: 2 })
    const view = renderProvider()
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    const pendingSignal = mocks.getUnreadCount.mock.calls[1][0].signal as AbortSignal

    mocks.connection = { ...mocks.connection, phase: "unconfigured", isConnected: false }
    view.rerenderScope("notifications:server-a:user-a")
    expect(pendingSignal.aborted).toBe(true)
    expect(unsubscribe).toHaveBeenCalledTimes(1)
    expect(view.latest().unreadCount).toBe(0)
    expect(view.latest().state).toBe("auth-required")
    await act(async () => resolvePoll?.({ unread_count: 99 }))
    expect(view.latest().unreadCount).toBe(0)

    act(() => window.dispatchEvent(new CustomEvent(AUTH_CREDENTIALS_CHANGED_EVENT, {
      detail: { authenticated: true }
    })))
    view.rerenderScope("notifications:server-a:reentered-key")
    await act(async () => vi.advanceTimersByTimeAsync(60_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(2)

    mocks.connection = { ...mocks.connection, phase: "connected", isConnected: true }
    view.rerenderScope("notifications:server-a:reentered-key")
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(view.latest().unreadCount).toBe(2)
    expect(mocks.subscribeNotificationsStream).toHaveBeenCalledTimes(2)
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(mocks.getUnreadCount).toHaveBeenCalledTimes(4)
    view.unmount()
    vi.useRealTimers()
  })
})
