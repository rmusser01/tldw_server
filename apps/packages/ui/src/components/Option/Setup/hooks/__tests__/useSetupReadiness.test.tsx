// @vitest-environment jsdom

import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { useSetupReadiness } from "../useSetupReadiness"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

vi.mock("@/services/tldw/path-utils", () => ({
  toAllowedPath: (path: string) => path
}))

const createResponse = (data: unknown, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  data,
  error: status >= 400 ? `Request failed: ${status}` : undefined
})

const profilesPayload = {
  setup_access: {
    mode: "first_run",
    needs_setup: true,
    setup_completed: false,
    remote_access_active: false
  },
  lane_ids: ["chat", "embeddings_rag", "speech"],
  supported_statuses: ["not_configured", "ready_with_warnings"],
  supported_overlays: ["restart_required"],
  active_overlays: [],
  overlays: [],
  lanes: [
    { lane_id: "chat", status: "not_configured", label: "Chat" },
    { lane_id: "embeddings_rag", status: "ready_with_warnings", label: "Embeddings/RAG" },
    { lane_id: "speech", status: "not_configured", label: "Speech" }
  ],
  profiles: [
    {
      profile_id: "local_balanced",
      label: "Local Balanced",
      lanes: {}
    }
  ],
  recommended_profile_id: "local_balanced"
}

const statusPayload = {
  ...profilesPayload,
  readiness_status: "not_started",
  operation_status: null
}

describe("useSetupReadiness", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.useRealTimers()
  })

  it("loads readiness profiles and status without provisioning", async () => {
    const requests: string[] = []
    mocks.bgRequest.mockImplementation((init: { path: string }) => {
      requests.push(String(init.path))
      if (String(init.path).endsWith("/profiles")) {
        return Promise.resolve(createResponse(profilesPayload))
      }
      if (String(init.path).split("?")[0].endsWith("/status")) {
        return Promise.resolve(createResponse(statusPayload))
      }
      throw new Error(`Unexpected request: ${init.path}`)
    })

    const { result } = renderHook(() => useSetupReadiness())

    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.profiles?.recommended_profile_id).toBe("local_balanced")
    expect(requests).toContain("/api/v1/setup/readiness/profiles")
    expect(requests).toContain("/api/v1/setup/readiness/status")
    expect(requests).not.toContain("/api/v1/setup/readiness/provision")
  })

  it("maps first-run setup guard failures to the backend setup fallback", async () => {
    mocks.bgRequest.mockResolvedValue(createResponse({ detail: "Setup access is restricted to local requests." }, 403))

    const { result } = renderHook(() => useSetupReadiness())

    await waitFor(() => expect(result.current.guard).toBe("remote_setup_blocked"))
    expect(result.current.fallbackUrl).toBe("/setup")
    expect(result.current.error).toContain("Setup access is restricted")
  })

  it("exposes translation keys for load failures", async () => {
    mocks.bgRequest.mockRejectedValue(new Error("network down"))

    const { result } = renderHook(() => useSetupReadiness())

    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.error).toBe("network down")
    expect(result.current.errorKey).toBe("setupReadiness.errors.load")
  })

  it("uses admin setup readiness endpoints in admin mode", async () => {
    const requests: string[] = []
    mocks.bgRequest.mockImplementation((init: { path: string }) => {
      requests.push(String(init.path))
      if (String(init.path).endsWith("/profiles")) {
        return Promise.resolve(
          createResponse({
            ...profilesPayload,
            setup_access: { ...profilesPayload.setup_access, mode: "admin", needs_setup: false }
          })
        )
      }
      if (String(init.path).split("?")[0].endsWith("/status")) {
        return Promise.resolve(
          createResponse({
            ...statusPayload,
            setup_access: { ...statusPayload.setup_access, mode: "admin", needs_setup: false }
          })
        )
      }
      throw new Error(`Unexpected request: ${init.path}`)
    })

    const { result } = renderHook(() => useSetupReadiness({ mode: "admin" }))

    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(requests).toContain("/api/v1/setup/admin/readiness/profiles")
    expect(requests).toContain("/api/v1/setup/admin/readiness/status")
    expect(result.current.profiles?.setup_access.mode).toBe("admin")
  })

  it("keeps preview and provisioning as separate explicit actions", async () => {
    const requests: Array<{ path: string; body?: string }> = []
    mocks.bgRequest.mockImplementation((init: { path: string; body?: string }) => {
      requests.push({ path: String(init.path), body: init.body })
      if (String(init.path).endsWith("/profiles")) {
        return Promise.resolve(createResponse(profilesPayload))
      }
      if (String(init.path).split("?")[0].endsWith("/status")) {
        return Promise.resolve(createResponse(statusPayload))
      }
      if (String(init.path).endsWith("/preview")) {
        return Promise.resolve(
          createResponse({
            preview_id: "preview-1",
            profile_id: "local_balanced",
            lane_ids: ["chat", "embeddings_rag", "speech"],
            lanes: {},
            overlays: [],
            config_updates: {},
            secret_fields: [],
            install_plan: {},
            operation_required: true
          })
        )
      }
      if (String(init.path).endsWith("/provision")) {
        return Promise.resolve(
          createResponse({
            operation_id: "operation-1",
            operation_status: "queued",
            status_url: "/api/v1/setup/readiness/status",
            status: "provisioning",
            lanes: [],
            overlays: [],
            install_plan_submitted: true,
            config_updates_applied: true
          })
        )
      }
      throw new Error(`Unexpected request: ${init.path}`)
    })

    const { result } = renderHook(() => useSetupReadiness())

    await waitFor(() => expect(result.current.loading).toBe(false))
    await act(async () => {
      await result.current.previewSelection({ profile_id: "local_balanced" })
    })

    expect(requests.some((request) => request.path === "/api/v1/setup/readiness/preview")).toBe(true)
    expect(requests.some((request) => request.path === "/api/v1/setup/readiness/provision")).toBe(false)

    await act(async () => {
      await result.current.provision({ preview_id: "preview-1" })
    })

    const provisionRequest = requests.find(
      (request) => request.path === "/api/v1/setup/readiness/provision"
    )
    expect(requests.map((request) => request.path)).toContain("/api/v1/setup/readiness/status?operation_id=operation-1")
    expect(provisionRequest).toBeTruthy()
    expect(JSON.parse(provisionRequest?.body || "{}")).toEqual({
      preview_id: "preview-1",
      confirmed: true
    })
  })

  it("continues polling readiness status after a transient refresh failure", async () => {
    let statusCalls = 0
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {})

    mocks.bgRequest.mockImplementation((init: { path: string; body?: string }) => {
      const path = String(init.path)
      if (path.endsWith("/profiles")) {
        return Promise.resolve(createResponse(profilesPayload))
      }
      if (path.split("?")[0].endsWith("/status")) {
        statusCalls += 1
        if (statusCalls === 1) return Promise.resolve(createResponse(statusPayload))
        if (statusCalls === 2) {
          return Promise.resolve(
            createResponse({
              ...statusPayload,
              readiness_status: "provisioning",
              operation_status: "running"
            })
          )
        }
        if (statusCalls === 3) {
          return Promise.reject(new Error("transient polling failure"))
        }
        return Promise.resolve(
          createResponse({
            ...statusPayload,
            readiness_status: "ready",
            operation_status: "completed"
          })
        )
      }
      if (path.endsWith("/preview")) {
        return Promise.resolve(
          createResponse({
            preview_id: "preview-1",
            profile_id: "local_balanced",
            lane_ids: ["chat", "embeddings_rag", "speech"],
            lanes: {},
            overlays: [],
            config_updates: {},
            secret_fields: [],
            install_plan: {},
            operation_required: true
          })
        )
      }
      if (path.endsWith("/provision")) {
        return Promise.resolve(
          createResponse({
            operation_id: "operation-1",
            operation_status: "queued",
            status_url: "/api/v1/setup/readiness/status",
            status: "provisioning",
            lanes: [],
            overlays: [],
            install_plan_submitted: true,
            config_updates_applied: false
          })
        )
      }
      throw new Error(`Unexpected request: ${path}`)
    })

    const { result } = renderHook(() => useSetupReadiness())

    await waitFor(() => expect(result.current.loading).toBe(false))
    vi.useFakeTimers()

    await act(async () => {
      await result.current.previewSelection({ profile_id: "local_balanced" })
      await result.current.provision({ preview_id: "preview-1" })
    })
    expect(result.current.status?.operation_status).toBe("running")

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000)
    })
    expect(statusCalls).toBe(3)
    expect(result.current.status?.operation_status).toBe("running")

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000)
    })
    expect(result.current.status?.operation_status).toBe("completed")
    expect(warnSpy).toHaveBeenCalled()
    warnSpy.mockRestore()
  })

  it.each(["queued", "completed"])(
    "keeps the previous failure out of a %s receipt when the first status refresh fails",
    async (operationStatus) => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {})
      const lanes = [{ lane_id: "chat", status: "ready" }]
      mocks.bgRequest.mockImplementation(async ({ path }) => {
        if (path.endsWith("/profiles")) return createResponse(profilesPayload)
        if (path.endsWith("/status")) return createResponse({
          ...statusPayload,
          operation_id: "old",
          operation_status: "failed",
          errors: ["Interrupted"],
          last_provision: { recovery: "Retry the previous installation." }
        })
        if (path.endsWith("/provision")) return createResponse({
          operation_id: "new",
          operation_status: operationStatus,
          status: operationStatus === "queued" ? "provisioning" : "ready",
          lanes,
          overlays: ["restart_required"]
        })
        if (path.endsWith("?operation_id=new")) return createResponse({}, 503)
        throw new Error(`Unexpected request: ${path}`)
      })
      try {
        const { result } = renderHook(() => useSetupReadiness())
        await waitFor(() => expect(result.current.status?.operation_id).toBe("old"))
        await act(async () => { await result.current.provision() })

        expect(warn).toHaveBeenCalled()
        expect(result.current.status?.last_provision?.recovery).toBeUndefined()
        expect(result.current.status?.errors ?? []).toEqual([])
        expect(result.current.status).toMatchObject({
          operation_id: "new",
          operation_status: operationStatus,
          lanes,
          overlays: ["restart_required"]
        })
      } finally {
        warn.mockRestore()
      }
    }
  )

  it("polls a newly queued run even while the previous queued run's poll is pending", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {})
    let oldReads = 0
    let newReads = 0
    let release = () => {}
    const queued = { operation_status: "queued", readiness_status: "provisioning" }
    mocks.bgRequest.mockImplementation(async ({ path }) => {
      if (path.endsWith("/profiles")) return createResponse(profilesPayload)
      if (path.endsWith("/provision")) return createResponse({
        operation_id: "new", operation_status: "queued", status: "provisioning"
      })
      if (path.endsWith("?operation_id=new")) {
        if (++newReads === 1) return createResponse({}, 503)
        return createResponse({ operation_id: "new", operation_status: "completed", readiness_status: "ready" })
      }
      if (++oldReads === 1) return createResponse({ ...queued, operation_id: "old" })
      return new Promise((resolve) => {
        release = () => resolve(createResponse({ ...queued, operation_id: "old" }))
      })
    })
    try {
      vi.useFakeTimers()
      const { result } = renderHook(() => useSetupReadiness())
      await act(async () => { await vi.advanceTimersByTimeAsync(0) })
      expect(result.current.status?.operation_id).toBe("old")
      await act(async () => { await vi.advanceTimersByTimeAsync(3000) })
      expect(oldReads).toBe(2)
      await act(async () => { await result.current.provision() })
      await act(async () => { await vi.advanceTimersByTimeAsync(3000) })
      expect(result.current.status?.operation_status).toBe("completed")
      await act(async () => { release() })
      expect(result.current.status?.operation_id).toBe("new")
    } finally {
      release()
      vi.useRealTimers()
      warn.mockRestore()
    }
  })

  it("ignores a pending global refresh after accepting an operation", async () => {
    let globalReads = 0
    let release: () => void = () => {}
    mocks.bgRequest.mockImplementation(({ path }) => {
      if (path.endsWith("/profiles")) return Promise.resolve(createResponse(profilesPayload))
      if (path.endsWith("/provision")) return Promise.resolve(createResponse({
        operation_id: "new", operation_status: "queued", status: "provisioning"
      }))
      if (path.endsWith("?operation_id=new")) return Promise.resolve(createResponse({
        ...statusPayload, operation_id: "new", operation_status: "completed", readiness_status: "ready"
      }))
      if (++globalReads === 1) return Promise.resolve(createResponse(statusPayload))
      return new Promise(resolve => {
        release = () => resolve(createResponse({ ...statusPayload, operation_id: "old" }))
      })
    })
    const { result } = renderHook(() => useSetupReadiness())
    await waitFor(() => expect(result.current.loading).toBe(false))
    let oldRefresh: ReturnType<typeof result.current.refresh>
    act(() => { oldRefresh = result.current.refresh() })
    await act(async () => { await result.current.provision() })
    await act(async () => { release(); await oldRefresh })
    expect(result.current.status?.operation_id).toBe("new")
  })
})
