import React from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
const service = vi.hoisted(() => ({ jobs: vi.fn(), artifacts: vi.fn(), exact: vi.fn() }))
vi.mock("@/services/audio-studio", () => ({ listAudioStudioJobs: (...args: unknown[]) => service.jobs(...args), listAudioStudioArtifacts: (...args: unknown[]) => service.artifacts(...args), getReadyExportJob: (...args: unknown[]) => service.exact(...args) }))
const session = { ownerKey: "lifecycle-owner", options: { assertCurrent: () => {} } }
vi.mock("../AudioStudioSession", () => ({ useAudioStudioSession: () => session }))
import { useAudioStudioJobs } from "../useAudioStudioJobs"
import { restoreAudioStudioIntents, saveAudioStudioIntent } from "../audioStudioAdmission"
import { useAudioStudioArtifacts } from "@/hooks/useAudioStudioProjects"
import { useAudioStudioStore } from "@/store/audio-studio"
beforeEach(() => { vi.resetAllMocks(); sessionStorage.clear(); useAudioStudioStore.getState().resetAudioStudio() })
describe("B06 completed generation reconciliation", () => {
  it("reads exact Ready status when another tab archived the active project", async () => {
    service.jobs.mockRejectedValue({ status: 404 })
    service.exact.mockResolvedValue({
      project_id: "p", job_id: "archived-ready", job_type: "audio_studio_ready_export",
      status: "running",
    })
    saveAudioStudioIntent(session.ownerKey, "p", {
      kind: "ready_export", job_id: "archived-ready", first_submitted_at: 1000,
      body: { idempotency_key: "stored-ready-export-key", review_id: "review-1", omitted_section_ids: [] },
    })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: React.PropsWithChildren) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => useAudioStudioJobs("p"), { wrapper })
    await waitFor(() => expect(result.current.data?.[0]).toMatchObject({ job_id: "archived-ready", status: "running" }))
    expect(service.exact).toHaveBeenCalledExactlyOnceWith("p", "archived-ready", session.options)
  })

  it("restores a completed Ready job from exact archived status and waits for its output", async () => {
    let finish!: (value: unknown) => void
    service.jobs.mockResolvedValue([])
    service.exact.mockResolvedValue({
      project_id: "p", job_id: "archived-ready", job_type: "audio_studio_ready_export",
      status: "completed", result: { artifact_id: "ready-wav" },
    })
    service.artifacts.mockResolvedValueOnce([]).mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    saveAudioStudioIntent(session.ownerKey, "p", {
      kind: "ready_export", job_id: "archived-ready", first_submitted_at: 1000,
      body: { idempotency_key: "stored-ready-export-key", review_id: "review-1", omitted_section_ids: ["scratch"] },
    })
    useAudioStudioStore.getState().resetAudioStudio()
    restoreAudioStudioIntents(session.ownerKey)

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: React.PropsWithChildren) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => ({ artifacts: useAudioStudioArtifacts("p"), jobs: useAudioStudioJobs("p") }), { wrapper })
    await waitFor(() => expect(result.current.jobs.data?.[0]?.job_id).toBe("archived-ready"))
    expect(service.exact).toHaveBeenCalledWith("p", "archived-ready", session.options)
    expect(Object.values(useAudioStudioStore.getState().jobIntents)).toHaveLength(1)
    await waitFor(() => expect(service.artifacts).toHaveBeenCalledTimes(2))
    await act(async () => finish([{ artifact_id: "ready-wav", artifact_type: "ready_export_wav" }]))
    await waitFor(() => expect(useAudioStudioStore.getState().jobIntents).toEqual({}))
    expect(result.current.artifacts.data?.[0]?.artifact_id).toBe("ready-wav")
    await act(async () => { await result.current.jobs.refetch() })
    expect(result.current.jobs.data?.[0]?.job_id).toBe("archived-ready")
  })

  it("clears a retained Ready admission after the operator purges its output", async () => {
    service.jobs.mockResolvedValue([])
    const completed = {
      project_id: "p", job_id: "archived-ready", job_type: "audio_studio_ready_export",
      status: "completed",
    }
    service.exact.mockResolvedValue({ ...completed, result: { artifact_id: "removed-wav" } })
    service.artifacts.mockResolvedValue([])
    saveAudioStudioIntent(session.ownerKey, "p", {
      kind: "ready_export", job_id: "archived-ready", first_submitted_at: 1000,
      body: { idempotency_key: "stored-ready-export-key", review_id: "review-1", omitted_section_ids: [] },
    })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({ children }: React.PropsWithChildren) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => ({
      artifacts: useAudioStudioArtifacts("p"), jobs: useAudioStudioJobs("p", true),
    }), { wrapper })
    await waitFor(() => expect(result.current.jobs.data?.[0]?.result?.artifact_id).toBe("removed-wav"))
    expect(Object.values(useAudioStudioStore.getState().jobIntents)).toHaveLength(1)
    service.exact.mockResolvedValue({
      ...completed, result: { status: "purged", reason: "artifact_unavailable" },
    })
    await act(async () => { await result.current.jobs.refetch() })
    await waitFor(() => expect(useAudioStudioStore.getState().jobIntents).toEqual({}))
  })

  it("keeps admission locked until newly completed artifacts are loaded", async () => {
    let finish!: (value: unknown) => void
    service.jobs.mockResolvedValue([{ job_id: "j", status: "completed" }])
    service.artifacts.mockResolvedValueOnce([]).mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    saveAudioStudioIntent(session.ownerKey, "p", { kind: "generation", job_id: "j", body: { kind: "speech", provider: "tts", idempotency_key: "retained-operation-key", target_resource_kind: "section", target_resource_id: "s", target_revision_id: "r" } })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrapper = ({children}: React.PropsWithChildren) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result } = renderHook(() => ({ artifacts: useAudioStudioArtifacts("p"), jobs: useAudioStudioJobs("p") }), { wrapper })
    await waitFor(() => expect(result.current.jobs.isSuccess).toBe(true))
    expect(useAudioStudioStore.getState().jobIntents.p).toBeDefined()
    await waitFor(() => expect(service.artifacts).toHaveBeenCalledTimes(2))
    await act(async () => { finish([{ artifact_id: "newly-completed" }]) })
    await waitFor(() => expect(useAudioStudioStore.getState().jobIntents.p).toBeUndefined())
    expect(result.current.artifacts.data?.[0].artifact_id).toBe("newly-completed")
  })
})
