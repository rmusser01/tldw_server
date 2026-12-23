import React from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
const service = vi.hoisted(() => ({ create: vi.fn(), list: vi.fn(), queueReady: vi.fn() }))
vi.mock("@/services/audio-studio", () => ({ createAudioStudioGeneration: (...args: unknown[]) => service.create(...args), listAudioStudioJobs: (...args: unknown[]) => service.list(...args), queueReadyExport: (...args: unknown[]) => service.queueReady(...args) }))
vi.mock("../AudioStudioSession", () => ({ useAudioStudioSession: () => ({ ownerKey: "owner-seven", options: { assertCurrent: () => {} } }) }))
import { useCreateAudioStudioGeneration } from "@/hooks/useAudioStudioGeneration"
import { restoreAudioStudioIntents, admitAudioStudioJob } from "../audioStudioAdmission"
import { useAudioStudioStore } from "@/store/audio-studio"
const payload = (key: string) => ({ kind: "speech", provider: "tts", idempotency_key: key, target_resource_kind: "section", target_resource_id: "s", target_revision_id: "r", options: { model: "pocket_tts", voice: "reference" } })
const wrapper = ({ children }: React.PropsWithChildren) => <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
beforeEach(() => { vi.resetAllMocks(); sessionStorage.clear(); useAudioStudioStore.getState().resetAudioStudio(); service.list.mockResolvedValue([]) })
describe("B06 shared admission intent", () => {
  const readyRequest = {
    idempotency_key: "ready-original-key",
    review_id: "review-one",
    omitted_section_ids: ["scratch"],
  }

  it("replays the original Ready request after a lost response and reload alongside legacy work", async () => {
    service.create.mockResolvedValue({ job_id: "legacy", status: "queued" })
    await admitAudioStudioJob("owner-seven", "p", "generation", payload("legacy-operation-key"))
    service.list.mockResolvedValue([{ job_id: "legacy", status: "queued" }])
    service.queueReady.mockRejectedValueOnce(new Error("response dropped"))
      .mockResolvedValueOnce({ job_id: "ready", status: "queued" })
    await expect(admitAudioStudioJob("owner-seven", "p", "ready_export", readyRequest))
      .rejects.toThrow("response dropped")
    useAudioStudioStore.getState().resetAudioStudio()
    restoreAudioStudioIntents("owner-seven")
    expect(useAudioStudioStore.getState().jobIntents.p.job_id).toBe("legacy")

    await expect(admitAudioStudioJob("owner-seven", "p", "ready_export", {
      ...readyRequest, idempotency_key: "ready-new-random-key",
    })).resolves.toMatchObject({ job_id: "ready" })
    expect(service.queueReady.mock.calls.map((call) => call[1])).toEqual([readyRequest, readyRequest])
  })

  it("requires renewed review after the Ready admission replay window", async () => {
    const time = vi.spyOn(Date, "now").mockReturnValue(1000)
    try {
      service.queueReady.mockRejectedValueOnce(new Error("response dropped"))
      await expect(admitAudioStudioJob("owner-seven", "p", "ready_export", readyRequest))
        .rejects.toThrow("response dropped")
      time.mockReturnValue(1000 + (30 * 24 * 60 * 60 * 1000) + 1)
      useAudioStudioStore.getState().resetAudioStudio()
      restoreAudioStudioIntents("owner-seven")
      await expect(admitAudioStudioJob("owner-seven", "p", "ready_export", readyRequest))
        .rejects.toThrow(/review.*again/i)
      expect(service.queueReady).toHaveBeenCalledTimes(1)
      expect(useAudioStudioStore.getState().jobIntents).toEqual({})
    } finally {
      time.mockRestore()
    }
  })

  it("restores a stored pre-pilot admission without a first submission time", () => {
    sessionStorage.setItem("tldw:audio-studio:admissions:owner-seven", JSON.stringify({
      p: { kind: "generation", body: payload("legacy-stored-key"), job_id: "legacy" },
    }))
    restoreAudioStudioIntents("owner-seven")
    expect(useAudioStudioStore.getState().jobIntents.p.job_id).toBe("legacy")
  })

  it("locks two entry points before either request completes", async () => {
    let finish!: (value: unknown) => void
    service.create.mockReturnValueOnce(new Promise((resolve) => { finish = resolve })).mockResolvedValue({ job_id: "duplicate", status: "queued" })
    const { result } = renderHook(() => [useCreateAudioStudioGeneration("p"), useCreateAudioStudioGeneration("p")], { wrapper })
    let first!: Promise<unknown>
    await act(async () => {
      first = result.current[0].mutateAsync(payload("first-operation-key"))
      await waitFor(() => expect(service.create).toHaveBeenCalledTimes(1))
      try { await expect(result.current[1].mutateAsync(payload("second-operation-key"))).rejects.toThrow(/pending|progress|queued/i) }
      finally { finish({ job_id: "j", status: "queued" }); await first }
    })
    expect(service.create).toHaveBeenCalledTimes(1)
  })
  it("reuses the retained key after a lost admission response across entry points", async () => {
    service.create.mockRejectedValueOnce(new Error("response timed out")).mockResolvedValueOnce({ job_id: "j", status: "queued" })
    const { result } = renderHook(() => [useCreateAudioStudioGeneration("p"), useCreateAudioStudioGeneration("p")], { wrapper })
    await act(async () => { await expect(result.current[0].mutateAsync(payload("retained-operation-key"))).rejects.toThrow("response timed out") })
    await act(async () => { await result.current[1].mutateAsync(payload("new-random-operation-key")) })
    expect(service.create.mock.calls.map((call) => call[1].idempotency_key)).toEqual(["retained-operation-key", "retained-operation-key"])
  })
  it("restores an uncertain identity after the page state is reset", async () => {
    service.create.mockRejectedValueOnce(new Error("response timed out")).mockResolvedValueOnce({ job_id: "j", status: "queued" })
    const first = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await expect(first.result.current.mutateAsync(payload("reload-retained-key"))).rejects.toThrow("response timed out") })
    first.unmount(); useAudioStudioStore.getState().resetAudioStudio()
    restoreAudioStudioIntents("owner-seven")
    const second = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await second.result.current.mutateAsync(payload("new-key-after-reload")) })
    expect(service.create.mock.calls.map((call) => call[1].idempotency_key)).toEqual(["reload-retained-key", "reload-retained-key"])
  })
  it("refuses changed inputs until the uncertain admission is reconciled", async () => {
    service.create.mockRejectedValueOnce(new Error("response timed out"))
    const { result } = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await expect(result.current.mutateAsync(payload("original-uncertain-key"))).rejects.toThrow() })
    await act(async () => { await expect(result.current.mutateAsync({ ...payload("new-operation-key"), options: { voice: "different" } })).rejects.toThrow(/pending admission|previous admission/i) })
    expect(service.create).toHaveBeenCalledTimes(1)
  })
  it("creates a fresh intent only after the previous job is known terminal", async () => {
    service.create.mockResolvedValueOnce({ job_id: "j", status: "queued" }).mockResolvedValueOnce({ job_id: "retry", status: "queued" })
    const { result } = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await result.current.mutateAsync(payload("first-admission-key")) })
    service.list.mockResolvedValue([{ job_id: "j", status: "failed" }])
    await act(async () => { await result.current.mutateAsync(payload("legitimate-retry-key")) })
    expect(service.create.mock.calls.map((call) => call[1].idempotency_key)).toEqual(["first-admission-key", "legitimate-retry-key"])
  })
  it("never sends a job when its durable identity cannot be retained", async () => {
    const write = vi.spyOn(Storage.prototype, "setItem").mockImplementationOnce(() => { throw new Error("browser storage full") })
    const { result } = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await expect(result.current.mutateAsync(payload("retain-before-send-key"))).rejects.toThrow("browser storage full") })
    expect(service.create).not.toHaveBeenCalled()
    write.mockRestore()
  })
  it("does not restore another owner's pending identity", async () => {
    service.create.mockRejectedValueOnce(new Error("response timed out"))
    const { result } = renderHook(() => useCreateAudioStudioGeneration("p"), { wrapper })
    await act(async () => { await expect(result.current.mutateAsync(payload("private-pending-key"))).rejects.toThrow() })
    useAudioStudioStore.getState().resetAudioStudio(); restoreAudioStudioIntents("owner-eight")
    expect(useAudioStudioStore.getState().jobIntents).toEqual({})
    restoreAudioStudioIntents("owner-seven")
    expect(useAudioStudioStore.getState().jobIntents.p.body.idempotency_key).toBe("private-pending-key")
  })

  it("does not overwrite uncertain identity in read-only recovery", async () => {
    sessionStorage.setItem("tldw:audio-studio:admissions:owner-seven", "invalid-json")
    await expect(admitAudioStudioJob("owner-seven", "p", "generation", payload("read-only-operation-key"), { assertCanWrite: () => { throw new Error("Read only recovery") } })).rejects.toThrow("Read only recovery")
    expect(service.list).not.toHaveBeenCalled()
    expect(service.create).not.toHaveBeenCalled()
    expect(sessionStorage.getItem("tldw:audio-studio:admissions:owner-seven")).toBe("invalid-json")
  })

})
