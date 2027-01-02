import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { webcrypto } from "node:crypto"
import { dismissWorkspacePdfUpload, ingestWorkspacePdf, listWorkspacePdfUploads, markWorkspacePdfAttached } from "../workspace-pdf-ingest"
import { servicePromptAuthorityKey } from "../domains/service-prompts"

const io = vi.hoisted(() => ({ upload: vi.fn(), request: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgUpload: io.upload, bgRequest: io.request }))
const requestScope = { config: { serverUrl: "https://owned.test", authMode: "multi-user" as const }, userId: 1 }
const context = () => ({ workspaceId: "workspace", requestScope, assertCurrent: vi.fn() })
const file = () => Object.assign(new File(["PDF"], "book.pdf", { type: "application/pdf" }), { arrayBuffer: async () => new TextEncoder().encode("PDF").buffer })

beforeEach(() => { vi.resetAllMocks(); sessionStorage.clear(); vi.stubGlobal("crypto", webcrypto) })
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

describe("workspace PDF Jobs uploads", () => {
  it.each([
    ["Extracting PDF pages", "Extracting PDF pages"],
    ["process", "Extracting and preparing PDF passages…"],
    ["finalize", "Saving your PDF…"],
    ["embedding", "PDF saved. Preparing search before you select chapters…"]
  ])("waits beyond 60 seconds, retains originals and chunks, and explains phase %s", async (phase, displayed) => {
    vi.useFakeTimers()
    const start = Date.now()
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockImplementation(async () => Date.now() - start < 120000
      ? { status: "processing", progress_message: phase, progress_percent: null }
      : { status: "completed", result: { status: "Success", media_id: 92, title: "Book" } })
    const progress = vi.fn()
    const result = ingestWorkspacePdf({ ...context(), file: file(), onProgress: progress })
    await vi.waitFor(() => expect(io.upload).toHaveBeenCalledTimes(1))
    await vi.advanceTimersByTimeAsync(60001)
    expect(io.upload).toHaveBeenCalledTimes(1)
    expect(progress).toHaveBeenCalledWith(expect.objectContaining({ status: "processing", message: displayed }))
    await vi.advanceTimersByTimeAsync(61000)
    await expect(result).resolves.toMatchObject({ mediaId: 92 })
    expect(io.upload.mock.calls[0][0]).toMatchObject({ path: "/api/v1/media/ingest/jobs", fields: { keep_original_file: true, perform_chunking: true, perform_analysis: false, overwrite: false } })
  })

  it("keeps the PDF and the text search fallback when indexing fails", async () => {
    const warning = "Semantic search is not ready. Use text search."
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValue({ status: "completed", result: {
      status: "Warning", media_id: 92, warnings: ["Metadata incomplete", warning]
    } })
    const result = await ingestWorkspacePdf({ ...context(), file: file() })
    expect(result.mediaId).toBe(92)
    expect(result.warning).toContain(warning)
    expect(result.receipt.status).toBe("completed")
  })

  it("does not call an upload refused when the server itself could not confirm it", async () => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [], errors: ["Could not confirm upload submission"] })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow()
    expect(listWorkspacePdfUploads(context())[0].status).toBe("unknown")
  })

  it.each([undefined, 0, 429, 503])("keeps following a job through a failed status read (%s)", async status => {
    vi.useFakeTimers()
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockRejectedValueOnce(Object.assign(new Error("offline"), { status }))
      .mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    const progress = vi.fn()
    const result = ingestWorkspacePdf({ ...context(), file: file(), onProgress: progress })
    await vi.waitFor(() => expect(io.request).toHaveBeenCalledTimes(1))
    await vi.advanceTimersByTimeAsync(2000)
    await expect(result).resolves.toMatchObject({ mediaId: 92 })
    expect(progress).toHaveBeenCalledWith(expect.objectContaining({ message: expect.stringContaining("Still checking") }))
    expect(io.upload).toHaveBeenCalledTimes(1)
  })

  it("reconnects after the session ended without uploading again", async () => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockRejectedValueOnce(Object.assign(new Error("Sign in again"), { status: 401 }))
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow("Sign in again")
    const [receipt] = listWorkspacePdfUploads(context())
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    await expect(ingestWorkspacePdf({ ...context(), receipt })).resolves.toMatchObject({ mediaId: 92 })
    expect(io.upload).toHaveBeenCalledTimes(1)
  })

  it("renders old saved raw phase messages in readable language", () => {
    const key = 'tldw:workspace-pdf-ingest:v1:workspace:'
    const receipt = { id: "saved", fileName: "book.pdf", fileSize: 4, status: "processing", message: "process" }
    sessionStorage.setItem(key + servicePromptAuthorityKey(requestScope), JSON.stringify([receipt]))
    expect(listWorkspacePdfUploads(context())[0]?.message).toBe("Extracting and preparing PDF passages…")
  })

  it("does not blindly retry an upload whose acceptance is unknown", async () => {
    io.upload.mockRejectedValue(new Error("connection lost during submit"))
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow()
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow(/may still be running/)
    expect(io.upload).toHaveBeenCalledTimes(1)
  })

  it("uploads an unconfirmed file again only when asked, with the same key so the server returns the same job", async () => {
    io.upload.mockRejectedValueOnce(new Error("connection lost during submit"))
      .mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow()
    const progress = vi.fn()
    await expect(ingestWorkspacePdf({ ...context(), file: file(), onProgress: progress })).rejects.toThrow(/may still be running/)
    expect(progress).toHaveBeenLastCalledWith(expect.objectContaining({ status: "unknown" }))
    await expect(ingestWorkspacePdf({ ...context(), file: file(), uploadAgain: true })).resolves.toMatchObject({ mediaId: 92 })
    const keys = io.upload.mock.calls.map(([request]) => request.fields.idempotency_key)
    expect(keys[0]).toEqual(expect.any(String))
    expect(keys).toEqual([keys[0], keys[0]])
  })

  it("lets the user dismiss an unconfirmed upload and start afresh", async () => {
    io.upload.mockRejectedValueOnce(new Error("connection lost during submit"))
      .mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow()
    dismissWorkspacePdfUpload(context(), listWorkspacePdfUploads(context())[0].id)
    expect(listWorkspacePdfUploads(context())).toEqual([])
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).resolves.toMatchObject({ mediaId: 92 })
  })

  it("reports an upload that the page was closed on as unconfirmed, and one still running here as running", async () => {
    let accept!: (value: unknown) => void
    io.upload.mockImplementation(() => new Promise(resolve => { accept = resolve }))
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    const first = ingestWorkspacePdf({ ...context(), file: file() })
    await vi.waitFor(() => expect(io.upload).toHaveBeenCalledTimes(1))
    expect(listWorkspacePdfUploads(context())[0].status).toBe("submitting")
    await expect(ingestWorkspacePdf({ ...context(), file: file(), uploadAgain: true })).rejects.toThrow(/already being/)
    const afterReload = sessionStorage.getItem(Object.keys(sessionStorage)[0])!
    accept({ batch_id: "batch", jobs: [{ id: 7 }] })
    await first
    expect(io.upload).toHaveBeenCalledTimes(1)
    sessionStorage.setItem(Object.keys(sessionStorage)[0], afterReload)
    expect(listWorkspacePdfUploads(context())[0].status).toBe("unknown")
  })

  it.each([
    ["the server refuses the upload", () => io.upload.mockRejectedValueOnce(Object.assign(new Error("Too large"), { status: 413 })), "Too large"],
    ["the server refuses the file in a partial reply", () => io.upload.mockResolvedValueOnce({ batch_id: "batch", jobs: [], errors: ["Validation failed: the file is empty"] }), "the file is empty"],
    ["the job is gone", () => io.request.mockRejectedValueOnce(Object.assign(new Error("Not found"), { status: 404 })), "no longer has this upload"],
    ["the job saved nothing", () => io.request.mockResolvedValueOnce({ status: "completed", result: { status: "Success" } }), "no saved media"],
  ])("allows a new attempt with a new key after %s", async (_case, fail, message) => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    fail()
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow()
    expect(listWorkspacePdfUploads(context())[0]).toMatchObject({ status: "failed", message: expect.stringContaining(message) })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).resolves.toMatchObject({ mediaId: 92 })
    const keys = io.upload.mock.calls.map(([request]) => request.fields.idempotency_key)
    expect(new Set(keys).size).toBe(2)
  })

  it("uploads an attached file again, because its media item may have been deleted since", async () => {
    io.upload.mockResolvedValueOnce({ batch_id: "batch", jobs: [{ id: 7 }] }).mockResolvedValue({ batch_id: "batch-2", jobs: [{ id: 8 }] })
    io.request.mockImplementation(async ({ path }) => ({ status: "completed", result: { status: "Success", media_id: path.endsWith("/8") ? 93 : 92 } }))
    const { receipt } = await ingestWorkspacePdf({ ...context(), file: file() })
    markWorkspacePdfAttached(context(), receipt)
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).resolves.toMatchObject({ mediaId: 93 })
  })

  it("stops waiting at once when the workspace closes, so the next page can reconnect", async () => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValueOnce({ status: "processing" })
      .mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    const controller = new AbortController()
    const first = ingestWorkspacePdf({ ...context(), signal: controller.signal, file: file() })
    await vi.waitFor(() => expect(io.request).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(listWorkspacePdfUploads(context())[0].status).toBe("processing"))
    controller.abort()
    const [receipt] = listWorkspacePdfUploads(context())
    const second = ingestWorkspacePdf({ ...context(), receipt })
    await expect(first).rejects.toMatchObject({ name: "AbortError" })
    await expect(second).resolves.toMatchObject({ mediaId: 92 })
    expect(listWorkspacePdfUploads(context())[0].status).toBe("completed")
  })

  it("rejects completed jobs containing failed results and permits a fresh upload after known failure", async () => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockResolvedValueOnce({ status: "completed", result: { status: "Error", error: "Extraction failed" } })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow("Extraction failed")
    io.request.mockResolvedValue({ status: "completed", result: { status: "Success", media_id: 92 } })
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).resolves.toMatchObject({ mediaId: 92 })
    expect(io.upload).toHaveBeenCalledTimes(2)
  })

  it("keeps receipts isolated by owner and workspace and blocks stale scope completion", async () => {
    const ctx = context()
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockImplementation(async () => { ctx.assertCurrent.mockImplementation(() => { throw new DOMException("Changed", "AbortError") }); return { status: "completed", result: { media_id: 92 } } })
    await expect(ingestWorkspacePdf({ ...ctx, file: file() })).rejects.toMatchObject({ name: "AbortError" })
    expect(listWorkspacePdfUploads({ ...context(), workspaceId: "other" })).toEqual([])
    expect(listWorkspacePdfUploads({ ...context(), requestScope: { ...requestScope, userId: 2 } })).toEqual([])
    expect(JSON.stringify(listWorkspacePdfUploads(context()))).not.toContain("accessToken")
  })

  it.each(["server", "owner", "workspace", "job"])("refuses an explicit receipt from another %s before polling", async boundary => {
    io.upload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 7 }] })
    io.request.mockRejectedValueOnce(Object.assign(new Error("offline"), { status: 401 }))
    await expect(ingestWorkspacePdf({ ...context(), file: file() })).rejects.toThrow("offline")
    const [saved] = listWorkspacePdfUploads(context())
    const changed = context()
    if (boundary === "server") changed.requestScope = { ...requestScope, config: { ...requestScope.config, serverUrl: "https://other.test" } }
    if (boundary === "owner") changed.requestScope = { ...requestScope, userId: 2 }
    if (boundary === "workspace") changed.workspaceId = "other-workspace"
    const receipt = boundary === "job" ? { ...saved, tracking: { ...saved.tracking!, jobIds: [8] } } : saved
    io.request.mockClear().mockResolvedValue({ status: "completed", result: { media_id: 999 } })
    await expect(ingestWorkspacePdf({ ...changed, receipt })).rejects.toThrow(/different connection or workspace/)
    expect(io.request).not.toHaveBeenCalled()
    expect(io.upload).toHaveBeenCalledTimes(1)
  })
})
