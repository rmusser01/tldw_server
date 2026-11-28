import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  runtimeId: undefined as string | undefined,
  manifestVersion: 3,
  sendMessage: vi.fn(),
  bgRequest: vi.fn(),
  bgUpload: vi.fn()
}))

vi.mock("wxt/browser", () => ({
  browser: {
    runtime: {
      get id() {
        return mocks.runtimeId
      },
      getManifest: () => ({
        manifest_version: mocks.manifestVersion
      }),
      sendMessage: (...args: unknown[]) => mocks.sendMessage(...args)
    }
  }
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args),
  bgUpload: (...args: unknown[]) => mocks.bgUpload(...args)
}))

import {
  __resetQuickIngestRuntimeHealthForTests,
  cancelQuickIngestSession as cancelBatch,
  getQuickIngestAnalysisProviderWarning,
  startQuickIngestSession as startBatch,
  submitQuickIngestBatch as submitBatch
} from "@/services/tldw/quick-ingest-batch"
import { classifyError } from "@/components/Common/QuickIngest/ErrorClassification"
import { DUPLICATE_SKIP_MESSAGE } from "@/components/Common/QuickIngest/constants"

const requestScope = { config: { serverUrl: "https://server-a.test", authMode: "single-user" as const, expectedSingleUserApiKeyScope: "synthetic-scope" }, userId: null }
const submitQuickIngestBatch = (input: Parameters<typeof submitBatch>[0]) => submitBatch({ requestScope, ...input })
const startQuickIngestSession = (input: Parameters<typeof startBatch>[0]) => startBatch({ requestScope, ...input })
const cancelQuickIngestSession = (input: Parameters<typeof cancelBatch>[0]) => cancelBatch({ requestScope, ...input })

describe("submitQuickIngestBatch", () => {
  const planPath = "/api/v1/media/collections/quick-ingest-plans/wizard"
  const keyedInput = {
    planKey: "wizard", __quickIngestSessionId: "qi-direct-run", storeRemote: true, processOnly: false,
    conferenceBatchMetadata: { collectionName: "", sharedTags: ["talk"] },
    entries: [{ id: "page", type: "html" as const, url: "https://example.test/talk" }], files: [],
  }
  const planRow = { id: 21, collection_id: 8, source_url: keyedInput.entries[0].url, status: "planned", idempotency_key: "logical-page", retry_count: 0 }
  it.each(["html", "fallback"] as const)("claims exactly one %s write as two tabs recover a draft", async mode => {
    const input = mode === "html" ? keyedInput : { ...keyedInput, entries: [{ ...keyedInput.entries[0], type: "pdf" as const }] }
    let row: any = { ...planRow }
    let stage = "unclaimed"
    let writes = 0
    mocks.bgRequest.mockImplementation(({ path, method, body }) => {
      if (path === planPath && method === "PUT") return { collection_id: 8, items: [{ source_key: "page", item: { ...row }, dispatch_state: stage }] }
      if (path === planPath + "/sources/page/claim") {
        const claimed = row.status === "planned"
        if (claimed) { row = { ...row, status: "processing" }; stage = "reserved" }
        return { claimed, item: { ...row }, dispatch_state: stage }
      }
      if (path.includes("/dispatch/web?")) {
        if (stage !== "reserved") return { dispatched: false, dispatch_state: stage, item: row, result: null }
        stage = "web"; writes++
        return Promise.resolve().then(() => { stage = "settled"; row = { ...row, status: "completed", media_id: 91 }; return { dispatched: true, dispatch_state: stage, item: row, result: { media_ids: [91] } } })
      }
      if (method === "PATCH") { row = { ...row, ...body }; return row }
      throw new Error("Unexpected request " + path)
    })
    mocks.bgUpload.mockImplementation(({ path }) => {
      if (path.includes("/dispatch/jobs?")) {
        if (stage === "reserved") stage = "fallback_ready"
        throw Object.assign(new Error("Queue full"), { status: 429, details: { detail: { code: "plan_jobs_quota_rejected" } } })
      }
      if (!path.includes("/dispatch/add?")) throw new Error("Unexpected " + path)
      if (stage !== "fallback_ready") return { dispatched: false, dispatch_state: stage, item: row, result: null }
      stage = "settled"; writes++; row = { ...row, status: "completed", media_id: 91 }
      return { dispatched: true, dispatch_state: stage, item: row, result: { results: [{ status: "Success", media_id: 91 }] } }
    })
    const attempts = await Promise.all([submitQuickIngestBatch(input), submitQuickIngestBatch(input)])
    const replay = await submitQuickIngestBatch(input)
    expect(writes).toBe(1)
    expect(replay.results).toMatchObject([{ id: "page", mediaId: 91 }])
    expect(attempts.some(attempt => attempt.results?.some(row => row.mediaId === 91))).toBe(true)
  })

  it.each(["claim", "non-idempotent submit"] as const)("leaves the source unconfirmed after losing the %s response", async phase => {
    let claimed = false
    let consumed = false
    let submits = 0
    mocks.bgRequest.mockImplementation(({ path }) => {
      const receipt = { source_key: "page", item: { ...planRow, status: claimed ? "processing" : "planned" }, dispatch_state: consumed ? "web" : claimed ? "reserved" : "unclaimed" }
      if (path === planPath) return { collection_id: 8, items: [receipt] }
      if (path === planPath + "/sources/page") return { collection_id: 8, ...receipt }
      if (path.endsWith("/claim")) {
        claimed = true
        if (phase === "claim") throw new TypeError("Network error")
        return { claimed, item: { ...planRow, status: "processing" }, dispatch_state: "reserved" }
      }
      if (path.includes("/dispatch/web?")) { consumed = true; submits++; throw new TypeError("Network error") }
      throw new Error("Unexpected " + path)
    })
    for (let n = 0; n < 3; n++) expect((await submitQuickIngestBatch(keyedInput)).interruptedItemIds).toEqual(["page"])
    expect(submits).toBe(1)
    expect(mocks.bgRequest.mock.calls.filter(([req]) => req.method === "PATCH")).toHaveLength(0)
  })

  it("reattaches the original accepted job and retains the cancel batch without another claim or upload", async () => {
    const onTrackingMetadata = vi.fn()
    mocks.bgRequest.mockImplementation(({ path }) => {
      if (path === planPath) return { collection_id: 8, items: [{ source_key: "page", item: { ...planRow, status: "processing", latest_job_id: "75" }, dispatch_state: "jobs" }] }
      if (path.endsWith("/jobs/75")) return { ok: true, data: { id: 75, collection_id: "8", planned_item_id: "21", idempotency_key: "logical-page", batch_id: "old-batch", status: "completed", result: { media_id: 39 } } }
      throw new Error("Unexpected " + path)
    })
    expect((await submitQuickIngestBatch({ ...keyedInput, onTrackingMetadata })).results).toMatchObject([{ collectionItemId: 21, mediaId: 39 }])
    expect(onTrackingMetadata).toHaveBeenCalledWith(expect.objectContaining({ batchId: "old-batch", jobIdToItemId: { 75: "page" } }))
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it("resumes an explicit corrected retry under the exact next attempt and retains its saved ID on a lost dispatch acknowledgement", async () => {
    const url = "https://example.test/corrected"
    const retry = { resultId: "page", collectionItemId: "21", retryAttempt: 1, idempotencyKey: "retry-21-1" }
    const previous = { ...planRow, status: "failed" }
    const current = { ...planRow, source_url: url, retry_count: 1, idempotency_key: retry.idempotencyKey, status: "processing" }
    let saved = false
    mocks.bgRequest.mockImplementation(({ path, body }) => {
      const receipt = { source_key: "page", dispatch_state: "settled", item: saved ? { ...current, status: "completed", media_id: 133 } : previous }
      if (path === planPath) return { collection_id: 8, items: [receipt] }
      if (path === planPath + "/sources/page") return { collection_id: 8, ...receipt }
      if (path.endsWith("/claim")) {
        expect(body).toEqual({ retry_count: 1, idempotency_key: retry.idempotencyKey, source_url: url })
        return { claimed: true, item: current, dispatch_state: "reserved" }
      }
      if (path.endsWith("/dispatch/web?retry_count=1&idempotency_key=retry-21-1")) { saved = true; throw new TypeError("Network error") }
      throw new Error("Unexpected " + path)
    })
    const response = await submitQuickIngestBatch({ ...keyedInput,
      entries: [{ ...keyedInput.entries[0], url, sourceUrlEdited: true }],
      conferenceRetry: { collectionId: "8", items: [retry] },
    })
    expect(response.results).toMatchObject([{ mediaId: 133, persisted: true, collectionItemId: 21, retryAttempt: 1 }])
    expect(mocks.bgRequest.mock.calls.map(([req]) => req.method)).toEqual(["PUT", "POST", "POST", "GET"])
  })

  it("keeps a native submission on its qualified route and never falls back on an unrelated 429", async () => {
    const directFile = new File(["notes"], "notes.pdf", { type: "application/pdf" })
    const fileRow = { ...planRow, source_url: "local://notes.pdf" }
    let admitted = false
    mocks.bgRequest.mockImplementation(({ path }) => {
      const receipt = { source_key: "pdf", dispatch_state: admitted ? "settled" : "unclaimed",
        item: { ...fileRow, status: admitted ? "submit_failed" : "planned", error_summary: admitted ? "Daily upload limit" : null } }
      if (path === planPath) return { collection_id: 8, items: [receipt] }
      if (path === planPath + "/sources/pdf") return { collection_id: 8, ...receipt }
      if (path.endsWith("/sources/pdf/claim")) return { claimed: true, item: { ...fileRow, status: "processing" }, dispatch_state: "reserved" }
      throw new Error("Unexpected " + path)
    })
    mocks.bgUpload.mockImplementation(() => {
      admitted = true
      throw Object.assign(new Error("Queue full"), { status: 429, details: { detail: { code: "daily_upload_quota" } } })
    })
    const response = await submitQuickIngestBatch({ ...keyedInput, entries: [], files: [{ id: "pdf", directFile }] })
    expect(response.results).toMatchObject([{ id: "pdf", outcome: "submit_failed", error: "Daily upload limit" }])
    expect(mocks.bgUpload).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      directFile, path: planPath + "/sources/pdf/dispatch/jobs?retry_count=0&idempotency_key=logical-page",
      fields: expect.objectContaining({ media_collection_item_id: 21, idempotency_key: "logical-page" }),
    }))
  })

  it("abandons a plan response after its owner changes before claim", async () => {
    let current = true
    mocks.bgRequest.mockImplementation(() => {
      current = false
      return { collection_id: 8, items: [{ source_key: "page", item: planRow, dispatch_state: "unclaimed" }] }
    })
    await expect(submitQuickIngestBatch({ ...keyedInput, assertCurrent: () => { if (!current) throw new Error("Owner changed") } })).rejects.toThrow("Owner changed")
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it("offers a retryable source after a read-only check confirms its reservation was never dispatched", async () => {
    const { classifyError } = await import("@/components/Common/QuickIngest/ErrorClassification")
    mocks.bgRequest.mockResolvedValue({ source_key: "page", collection_id: 8, item: { ...planRow, status: "processing" }, dispatch_state: "reserved" })
    const response = await submitQuickIngestBatch({ ...keyedInput, checkPlanOnly: true })
    const result = response.results?.[0]
    expect(result).toMatchObject({ outcome: "submit_failed" })
    expect(classifyError(result?.error, result?.data).retryable).toBe(true)
    expect(mocks.bgRequest.mock.calls.map(([req]) => req.method)).toEqual(["GET"])
  })

  it("does not send a source for an unbound receipt-only lookup", async () => {
    await expect(submitQuickIngestBatch({ ...keyedInput, planKey: undefined, checkPlanOnly: true })).rejects.toThrow(/plan/i)
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it.each(["file", "url"])("does not confirm a pre-submit %s stop after another tab consumes its reservation", async kind => {
    const file = kind === "file"
    const item = { ...planRow, source_url: file ? "local://notes.pdf" : planRow.source_url }
    mocks.bgRequest.mockImplementation(async ({ path, method }) => {
      if (path === planPath) return { collection_id: 8, items: [{ source_key: "page", item, dispatch_state: "unclaimed" }] }
      if (path.endsWith("/claim")) {
        await cancelQuickIngestSession({ sessionId: keyedInput.__quickIngestSessionId })
        return { claimed: true, item: { ...item, status: "processing" }, dispatch_state: "reserved" }
      }
      if (method === "PATCH") throw Object.assign(new Error("Already consumed"), { status: 409 })
      if (method === "GET") return { source_key: "page", collection_id: 8, item: { ...item, status: "processing" }, dispatch_state: "jobs" }
      throw new Error("Unexpected request")
    })
    const result = await submitQuickIngestBatch({ ...keyedInput, entries: file ? [] : keyedInput.entries,
      files: file ? [{ id: "page", directFile: new File(["notes"], "notes.pdf") }] : [] })
    expect(result.results).toEqual([])
    expect(result.interruptedItemIds).toEqual(["page"])
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it.each(["old-attempt", "swapped-job", "crossed-poll", "wrong-state", "fractional-media"])(
    "reconciles a %s receipt through the original source before tracking or showing a saved result", async fault => {
      const track = vi.fn()
      const item = { ...planRow, status: "processing", retry_count: 1, idempotency_key: "second-attempt" }
      const job = { id: 76, collection_id: "8", planned_item_id: "21", idempotency_key: item.idempotency_key }
      const sourceGet = planPath + "/sources/page"
      mocks.bgRequest.mockImplementation(({ path, method }) => {
        if (method === "PUT") return { collection_id: 8, items: [{ source_key: "page", item, dispatch_state: "reserved" }] }
        if (path === sourceGet) return { collection_id: 8, source_key: "page", dispatch_state: "settled",
          item: { ...item, status: "completed", media_id: 120 } }
        if (path.includes("/jobs/")) return { ok: true, data: { ...job, batch_id: "unrelated", idempotency_key: "old-key", status: "completed", result: { media_id: 99 } } }
        throw new Error("Unexpected " + path)
      })
      mocks.bgUpload.mockResolvedValue(fault === "old-attempt" || fault === "fractional-media"
        ? { dispatched: false, dispatch_state: "settled", result: null, item: fault === "old-attempt"
          ? { ...planRow, status: "completed", media_id: 99 } : { ...item, status: "completed", media_id: 99.5 } }
        : { dispatched: true, dispatch_state: fault === "wrong-state" ? "web" : "jobs", item: { ...item, latest_job_id: "76" },
          result: { batch_id: "unrelated", jobs: [{ ...job, id: fault === "swapped-job" ? 88 : 76 }] } })
      const response = await submitQuickIngestBatch({ ...keyedInput, entries: [{ ...keyedInput.entries[0], type: "pdf" }], onTrackingMetadata: track })
      expect(response.results).toMatchObject([{ mediaId: 120 }])
      expect(mocks.bgRequest.mock.calls.filter(([req]) => req.path === sourceGet)).toHaveLength(1)
      expect(mocks.bgRequest.mock.calls.some(([req]) => req.path.endsWith("/jobs/88"))).toBe(false)
      expect(track.mock.calls.some(([tracking]) => tracking.batchId || tracking.jobIds?.length)).toBe(false)
    })
  it.each([undefined, -1, 0.5, Number.MAX_SAFE_INTEGER + 1])("rejects an invalid persisted attempt count %s", async retry_count => {
    mocks.bgRequest.mockResolvedValue({ collection_id: 8, items: [{ source_key: "page", dispatch_state: "settled",
      item: { ...planRow, status: "completed", retry_count, media_id: 11 } }] })
    expect((await submitQuickIngestBatch(keyedInput)).results).toMatchObject([{ outcome: "submit_failed" }])
  })

  it.each([[undefined, true], [502, true], [403, false]] as const)("uses the setup transport status %s to decide if the original plan can resume", async (status, retryable) => {
    const { classifyError } = await import("@/components/Common/QuickIngest/ErrorClassification")
    mocks.bgRequest.mockRejectedValue(Object.assign(new Error(status === 403 ? "Authentication timeout" : "Load failed"), { status }))
    const response = await submitQuickIngestBatch(keyedInput)
    const result = response.results?.[0]
    expect(classifyError(result?.error, result?.data).retryable).toBe(retryable)
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it("does not use an incomplete plan response to submit any source", async () => {
    mocks.bgRequest.mockResolvedValue({ collection_id: 8, items: [{ source_key: "page", item: { ...planRow, collection_id: 17 } }] })
    expect((await submitQuickIngestBatch(keyedInput)).results).toMatchObject([{ outcome: "submit_failed" }])
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it.each(["file", "url"] as const)("submits the next native file while its first accepted %s is still processing", async (firstKind) => {
    vi.useFakeTimers()
    const owner = new AbortController()
    try {
      const first = { id: "first", directFile: new File(["sample"], "first.pdf") }
      const second = { id: "second", directFile: new File(["sample"], "second.pdf") }
      let firstComplete = false
      mocks.bgUpload
        .mockResolvedValueOnce({ batch_id: "batch-first", jobs: [{ id: 50 }] })
        .mockResolvedValueOnce({ batch_id: "batch-second", jobs: [{ id: 51 }] })
      mocks.bgRequest.mockImplementation(({ path }) =>
        path.endsWith("/50") && !firstComplete
          ? { ok: true, data: { status: "processing" } }
          : { ok: true, data: { status: "completed", result: { media_id: path.endsWith("/50") ? 450 : 451 } } }
      )
      const onTrackingMetadata = vi.fn()
      const onItemResult = vi.fn()
      const run = submitQuickIngestBatch({
        entries: firstKind === "url" ? [{ id: "first", url: "https://example.com/first.pdf", type: "pdf" }] : [],
        files: firstKind === "file" ? [first, second] : [second],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: "qi-direct-parallel-poll",
        signal: owner.signal,
        onTrackingMetadata,
        onItemResult,
      })
      void run.catch(() => undefined)
      await vi.advanceTimersByTimeAsync(0)
      expect(mocks.bgUpload).toHaveBeenCalledTimes(2)
      expect(mocks.bgUpload.mock.calls[1][0].directFile).toBe(second.directFile)
      expect(onTrackingMetadata.mock.calls.map(([item]) => [item.batchIds, item.jobIdToItemId])).toEqual([
        [["batch-first"], { 50: "first" }],
        [["batch-second"], { 51: "second" }],
      ])
      expect(onItemResult).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ id: "second", mediaId: 451 }))
      firstComplete = true
      await vi.advanceTimersByTimeAsync(1_200)
      expect((await run).results).toEqual(expect.arrayContaining([
        expect.objectContaining({ id: "first", mediaId: 450 }),
        expect.objectContaining({ id: "second", mediaId: 451 }),
      ]))
    } finally {
      owner.abort()
      vi.useRealTimers()
    }
  })

  it.each([403, 404, 410])("interrupts monitoring on an authoritative HTTP %i without failing the server job", async (status) => {
    vi.useFakeTimers()
    const owner = new AbortController()
    try {
      mocks.bgUpload.mockResolvedValue({ batch_id: "inaccessible", jobs: [{ id: 77 }] })
      mocks.bgRequest.mockResolvedValue({ ok: false, status })
      const onItemResult = vi.fn()
      const finished = vi.fn()
      const run = submitQuickIngestBatch({
        entries: [],
        files: [{ id: "pdf", directFile: new File(["sample"], "sample.pdf") }],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: "qi-direct-interrupted",
        signal: owner.signal,
        onItemResult,
      })
      void run.then(finished, () => undefined)
      await vi.advanceTimersByTimeAsync(0)
      expect(finished).toHaveBeenCalledWith(expect.objectContaining({ ok: true, results: [], interruptedJobIds: [77] }))
      expect(onItemResult).not.toHaveBeenCalled()
      await vi.advanceTimersByTimeAsync(10_000)
      expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    } finally {
      owner.abort()
      vi.useRealTimers()
    }
  })

  it("keeps an accepted native job after five minutes and recovers its last known status after an outage", async () => {
    vi.useFakeTimers()
    try {
      mocks.bgUpload.mockResolvedValue({ batch_id: "long-job-batch", jobs: [{ id: 77 }] })
      mocks.bgRequest
        .mockResolvedValueOnce({ ok: true, data: { status: "queued" } })
        .mockRejectedValueOnce(Object.assign(new Error("Service unavailable"), { status: 503 }))
        .mockResolvedValueOnce({ ok: true, data: { status: "running", progress_message: "Extracting PDF text" } })
        .mockResolvedValueOnce({ ok: true, data: { status: "completed", result: { media_id: 42 } } })
      const onJobProgress = vi.fn()
      const onJobStatusUnavailable = vi.fn()
      const onItemResult = vi.fn()
      const startedAt = Date.now()
      const run = submitQuickIngestBatch({
        entries: [],
        files: [{ id: "pdf", directFile: new File(["sample"], "sample.pdf") }],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: "qi-direct-long-job",
        onJobProgress,
        onJobStatusUnavailable,
        onItemResult,
      })
      await vi.advanceTimersByTimeAsync(0)
      expect(onJobProgress).toHaveBeenCalledWith("pdf", expect.objectContaining({ status: "queued" }))
      vi.setSystemTime(startedAt + 6 * 60_000)
      await vi.advanceTimersByTimeAsync(1_200)
      expect(onJobStatusUnavailable).toHaveBeenLastCalledWith(true)
      expect(onItemResult).not.toHaveBeenCalled()
      await vi.advanceTimersByTimeAsync(9_999)
      expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
      await vi.advanceTimersByTimeAsync(1)
      expect(onJobStatusUnavailable).toHaveBeenLastCalledWith(false)
      expect(onJobProgress).toHaveBeenLastCalledWith("pdf", expect.objectContaining({ status: "running" }))
      await vi.advanceTimersByTimeAsync(10_000)
      expect((await run).results).toEqual([expect.objectContaining({ status: "ok", mediaId: 42 })])
    } finally {
      vi.useRealTimers()
    }
  })


  it.each([
    ["doc.pdf", "application/pdf", 250 * 1024 ** 2, "250 MB"],
    ["book.epub", "application/epub+zip", 250 * 1024 ** 2, "250 MB"],
    ["notes.txt", "text/plain", 250 * 1024 ** 2, "250 MB"],
    ["clip.wav", "audio/wav", 1024 ** 3, "1 GB"],
    ["clip.mkv", "", 1024 ** 3, "1 GB"],
  ] as const)("dispatches a native %s at the limit and rejects an oversized submission", async (name, type, limit, label) => {
    mocks.runtimeId = "legacy-extension"
    mocks.manifestVersion = 2
    mocks.sendMessage.mockResolvedValue({ ok: true, sessionId: "legacy-session" })
    mocks.bgUpload.mockResolvedValue({ batch_id: "batch", jobs: [{ id: 77 }] })
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { status: "completed", result: { media_id: 77 } } })
    const exact = new File([], name, { type })
    const oversized = new File([], name, { type })
    Object.defineProperty(exact, "size", { value: limit })
    Object.defineProperty(oversized, "size", { value: limit + 1 })
    const input = {
      entries: [],
      files: [{ id: "accepted", directFile: exact }, { id: "rejected", directFile: oversized }],
      storeRemote: true,
      processOnly: false,
    }

    const ack = await startQuickIngestSession(input)
    expect(ack.sessionId).toMatch(/^qi-direct-/)
    const result = await submitQuickIngestBatch(input)
    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
    expect(mocks.bgUpload.mock.calls[0][0]).toMatchObject({
      path: "/api/v1/media/ingest/jobs",
      fileFieldName: "files",
      timeoutMs: 20 * 60_000,
      preferDirect: true,
    })
    expect(mocks.bgUpload.mock.calls[0][0].directFile).toBe(exact)
    expect(result.results).toMatchObject([
      { id: "accepted", status: "ok", fileName: name },
      { id: "rejected", status: "error", error: `File exceeds ${label} quick-ingest limit` },
    ])
  })

  it.each([true, false])("reconciles a pre-ack stop while keeping the owner signal active (confirmed=%s)", async (confirmed) => {
    const owner = new AbortController()
    const first = new File([], "pending.pdf", { type: "application/pdf" })
    Object.defineProperty(first, "size", { value: 250 * 1024 ** 2 })
    const next = new File([], "next.pdf", { type: "application/pdf" })
    mocks.bgUpload.mockImplementation(({ abortSignal }: { abortSignal: AbortSignal }) =>
      new Promise((_resolve, reject) => {
        abortSignal.addEventListener("abort", () => reject(abortSignal.reason), { once: true })
      })
    )
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { success: confirmed } })
    const sessionId = "qi-direct-upload-cancel"
    const run = submitQuickIngestBatch({
      entries: [],
      files: [{ id: "first", directFile: first }, { id: "next", directFile: next }],
      storeRemote: true,
      processOnly: false,
      signal: owner.signal,
      __quickIngestSessionId: sessionId,
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))

    const token = mocks.bgUpload.mock.calls[0][0].fields.upload_batch_id
    expect(token).toMatch(/^[0-9a-f-]{36}$/)
    expect(await cancelQuickIngestSession({ sessionId, signal: owner.signal })).toEqual({ ok: confirmed })
    expect(mocks.bgUpload.mock.calls[0][0].abortSignal.aborted).toBe(true)
    expect(owner.signal.aborted).toBe(false)
    const result = await run
    expect(result.interruptedItemIds ?? []).toEqual(confirmed ? [] : ["first"])
    expect(result.results).toContainEqual(expect.objectContaining({ id: "next", outcome: "cancelled", error: "Stopped before submission." }))
    if (confirmed) expect(result.results).toContainEqual(expect.objectContaining({ id: "first", outcome: "cancelled", cancellationConfirmed: true }))
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
    expect(mocks.bgRequest).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      path: `/api/v1/media/ingest/jobs/cancel?upload_batch_id=${token}&reason=user_cancelled`,
      abortSignal: owner.signal,
    }))
  })

  it.each([0, 1])("only confirms a keyed native retry when its own job was matched (requested=%d)", async (requested) => {
    mocks.bgUpload.mockImplementation(({ abortSignal }) => new Promise((_resolve, reject) => {
      abortSignal.addEventListener("abort", () => reject(abortSignal.reason), { once: true })
    }))
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { success: true, requested } })
    const sessionId = "qi-direct-native-replay"
    const run = submitQuickIngestBatch({
      entries: [], files: [{ id: "talk", directFile: new File(["data"], "talk.txt") }],
      storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
      conferenceRetry: { collectionId: "7", items: [{
        resultId: "talk", collectionItemId: "8", idempotencyKey: "conference-retry-8-1", retryAttempt: 1,
      }] },
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))
    expect(await cancelQuickIngestSession({ sessionId })).toEqual({ ok: requested === 1 })
    const result = await run
    expect(result.interruptedItemIds ?? []).toEqual(requested ? [] : ["talk"])
    if (requested) expect(result.results).toContainEqual(expect.objectContaining({
      id: "talk", outcome: "cancelled", cancellationConfirmed: true, collectionItemId: 8,
    }))
  })

  it.each(["file", "url"])("leaves the original job and collection state unconfirmed for an unsent keyed %s", async kind => {
    const ids = ["current", "unsent"]
    const sessionId = "qi-direct-retry-stop"
    let accept!: (data: unknown) => void
    mocks.bgUpload.mockImplementationOnce(({ abortSignal }) => new Promise((resolve, reject) => {
      accept = resolve
      abortSignal?.addEventListener("abort", () => reject(abortSignal.reason), { once: true })
    }))
    mocks.bgRequest.mockImplementation(({ method, body }) => {
      if (method === "PATCH") return body
      return method === "GET" ? { ok: true, data: { status: "completed", result: { media_id: 51 } } }
        : { ok: true, data: { success: true, requested: 1 } }
    })
    const run = submitQuickIngestBatch({
      entries: kind === "url" ? ids.map(id => ({ id, url: "https://example.com/" + id + ".pdf", type: "pdf" })) : [],
      files: kind === "file" ? ids.map(id => ({ id, directFile: new File(["data"], id + ".txt") })) : [],
      storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
      conferenceRetry: { collectionId: "7", items: ids.map((id, i) => ({
        resultId: id, collectionItemId: String(11 + i), idempotencyKey: "previous-" + id, retryAttempt: 1,
      })) },
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))
    const stopping = await cancelQuickIngestSession({ sessionId, batchIds: ["previously-accepted"] })
    accept({ batch_id: "current", jobs: [{ id: 51 }] })
    const result = await run
    expect(result.interruptedItemIds).toEqual(["unsent"])
    expect(stopping.ok).toBe(false)
    expect(result.results?.some(row => row.id === "unsent")).toBe(false)
    expect(mocks.bgRequest).not.toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/media/collections/7/items/12", method: "PATCH" }))
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
  })

  it("keeps the aggregate stop unconfirmed while a legacy persistent upload has no cancellation identity", async () => {
    let finishJob!: (value: unknown) => void
    mocks.bgUpload.mockResolvedValueOnce({ batch_id: "accepted", jobs: [{ id: 50 }] })
      .mockRejectedValueOnce(Object.assign(new Error("Concurrent job limit"), { status: 429 }))
      .mockImplementationOnce(({ abortSignal }) => new Promise((_resolve, reject) => {
        abortSignal.addEventListener("abort", () => reject(abortSignal.reason), { once: true })
      }))
    mocks.bgRequest.mockImplementation(({ method }) => method === "GET"
      ? new Promise(resolve => { finishJob = resolve })
      : { ok: true, data: { success: true } })
    const sessionId = "qi-direct-persistent-fallback"
    const run = submitQuickIngestBatch({
      entries: [], files: ["accepted", "legacy"].map(id => ({ id, directFile: new File(["data"], id + ".txt") })),
      storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(3))
    expect(mocks.bgUpload.mock.calls[2][0].path).toBe("/api/v1/media/add")
    expect(await cancelQuickIngestSession({ sessionId })).toEqual({ ok: false })
    finishJob({ ok: true, data: { status: "cancelled" } })
    expect((await run).interruptedItemIds).toEqual(["legacy"])
  })

  it("keeps a saving job when its batch refuses Stop and a concurrent pending upload confirms", async () => {
    let finishJob!: (value: unknown) => void
    mocks.bgUpload.mockResolvedValueOnce({ batch_id: "saving", jobs: [{ id: 50 }] })
      .mockImplementationOnce(({ abortSignal }) => new Promise((_resolve, reject) => {
        abortSignal.addEventListener("abort", () => reject(abortSignal.reason), { once: true })
      }))
    mocks.bgRequest.mockImplementation(({ method, path }) => {
      if (method === "GET") return new Promise(resolve => { finishJob = resolve })
      return { ok: true, data: { success: path.includes("upload_batch_id=") } }
    })
    const sessionId = "qi-direct-mixed-pre-ack"
    const run = submitQuickIngestBatch({
      entries: [], files: ["saving", "pending"].map(id => ({ id, directFile: new File(["test"], id + ".pdf") })),
      storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(2))
    const tokens = mocks.bgUpload.mock.calls.map(([request]) => request.fields.upload_batch_id)
    expect(tokens[1]).toBeTruthy()
    expect(tokens[0]).not.toBe(tokens[1])
    expect(await cancelQuickIngestSession({ sessionId })).toEqual({ ok: false })
    finishJob({ ok: true, data: { status: "completed", result: { media_id: 99 } } })
    expect((await run).results).toMatchObject([
      { id: "saving", status: "ok", mediaId: 99 },
      { id: "pending", outcome: "cancelled", cancellationConfirmed: true },
    ])
  })

  it("submits and tracks a native file when HTTP Web Crypto lacks randomUUID", async () => {
    const getRandomValues = globalThis.crypto.getRandomValues.bind(globalThis.crypto)
    vi.stubGlobal("crypto", { getRandomValues })
    try {
      mocks.bgUpload.mockResolvedValue({ batch_id: "server-batch", jobs: [{ id: 77 }] })
      mocks.bgRequest.mockResolvedValue({ ok: true, data: { status: "completed", result: { media_id: 77 } } })
      const onTrackingMetadata = vi.fn()
      const run = await submitQuickIngestBatch({
        entries: [],
        files: [{ directFile: new File([], "lan.pdf") }],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: "qi-direct-lan",
        onTrackingMetadata,
      })

      expect(run.results).toEqual([expect.objectContaining({ status: "ok", mediaId: 77 })])
      expect(mocks.bgUpload.mock.calls[0][0].fields.upload_batch_id)
        .toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/)
      expect(onTrackingMetadata).toHaveBeenCalledWith(expect.objectContaining({
        batchIds: ["server-batch"],
        jobIds: [77],
      }))
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("allows a large native job to keep processing beyond the normal polling deadline", async () => {
    vi.useFakeTimers()
    try {
      const file = new File([], "clip.mkv")
      Object.defineProperty(file, "size", { value: 1024 ** 3 })
      mocks.bgUpload.mockResolvedValue({ batch_id: "large-batch", jobs: [{ id: 77 }] })
      const startedAt = Date.now()
      mocks.bgRequest
        .mockImplementationOnce(() => {
          vi.setSystemTime(startedAt + 6 * 60_000)
          return { ok: true, data: { status: "running" } }
        })
        .mockResolvedValueOnce({ ok: true, data: { status: "completed", result: { media_id: 77 } } })

      const run = submitQuickIngestBatch({
        entries: [],
        files: [{ id: "large", directFile: file }],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: "qi-direct-large-poll",
      })
      await vi.advanceTimersByTimeAsync(10_000)
      expect((await run).results).toEqual([expect.objectContaining({ id: "large", status: "ok" })])
      expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("keeps conference retry identities on the shared executor in a legacy messaging runtime", async () => {
    mocks.runtimeId = "legacy-extension"
    mocks.manifestVersion = 2
    mocks.sendMessage.mockResolvedValue({ ok: true, sessionId: "legacy-session", results: [] })
    mocks.bgUpload.mockResolvedValue({ batch_id: "retry", jobs: [{ id: 99 }] })
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { status: "completed", result: { status: "Success", media_id: 99 } } })
    const input = { entries: [{ id: "failed", url: "https://source.test/talk.mp4", type: "video" as const }], files: [], storeRemote: true, processOnly: false,
      conferenceRetry: { collectionId: "7", items: [{ resultId: "failed", collectionItemId: "81", retryAttempt: 1, idempotencyKey: "conference-retry-81-1" }] } }
    const ack = await startQuickIngestSession(input)
    const result = await submitQuickIngestBatch({ ...input, __quickIngestSessionId: ack.sessionId })
    expect(result.results).toEqual([expect.objectContaining({ id: "failed", mediaId: 99, collectionItemId: 81, retryAttempt: 1 })])
    expect(mocks.sendMessage).not.toHaveBeenCalled()
  })
  it.each([true, false])("checks the repaired collection URL before retrying a job (accepted=%s)", async accepted => {
    const url = "https://example.org/corrected.pdf"
    mocks.bgRequest.mockImplementation(async request => {
      if (request.body?.source_url) {
        expect(mocks.bgUpload).not.toHaveBeenCalled()
        return { id: 81, source_url: accepted ? url : "https://example.org/rejected.pdf" }
      }
      return { ok: true, data: { status: "completed", result: { media_id: 99 } } }
    })
    mocks.bgUpload.mockResolvedValue({ batch_id: "retry", jobs: [{ id: 99 }] })
    const run = submitQuickIngestBatch({
      entries: [{ id: "edited", type: "pdf", url, sourceUrlEdited: true }], files: [], storeRemote: true, processOnly: false,
      conferenceRetry: { collectionId: "7", items: [{ resultId: "edited", collectionItemId: "81", retryAttempt: 1, idempotencyKey: "conference-retry-81-1" }] },
    })
    if (accepted) {
      expect((await run).results).toEqual([expect.objectContaining({ mediaId: 99, collectionItemId: 81 })])
    } else {
      await expect(run).rejects.toThrow(/source URL/i)
      expect(mocks.bgUpload).not.toHaveBeenCalled()
    }
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({
      method: "PATCH", path: "/api/v1/media/collections/7/items/81",
      body: { source_url: url, retry_count: 1, idempotency_key: "conference-retry-81-1" },
    }))
  })

  it("preserves an included existing item when collection planning fails under global overwrite", async () => {
    mocks.bgRequest.mockRejectedValue(new Error("Collection unavailable"))
    const run = await submitQuickIngestBatch({
      entries: [{ id: "linked", url: "https://example.org/saved.mp4", type: "video",
        playlist: { duplicateStatus: "duplicate_existing" }, conferenceOverride: { selected: true, duplicatePolicy: "include_existing" } }],
      files: [], storeRemote: true, processOnly: false,
      common: { overwrite_existing: true }, conferenceBatchMetadata: { collectionName: "Talks", sharedTags: [] },
    })
    expect(run.results).toMatchObject([{ id: "linked", status: "error", error: expect.stringMatching(/existing Media record was preserved/) }])
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })
  it.each([false, true])(
    "reuses durable collection identity and retry metadata (extension=%s)",
    async (extension) => {
      mocks.runtimeId = extension ? "extension-test" : undefined
      mocks.bgUpload.mockResolvedValue({
        batch_id: "retry-batch",
        jobs: [{ id: 501 }]
      })
      mocks.bgRequest.mockImplementation(async ({ path, body }) => {
        if (path === "/api/v1/media/ingest/jobs/501")
          return {
            ok: true,
            data: { status: "completed", result: { media_id: 3 } }
          }
        if (path === "/api/v1/media/collections/7/items/11")
          return { id: 11, collection_id: 7, ...body }
        throw new Error(`Unexpected new collection path: ${path}`)
      })
      const request = {
        entries: [
          {
            id: "failed-item",
            url: "https://example.com/source.pdf",
            type: "pdf" as const
          }
        ],
        files: [],
        storeRemote: true,
        processOnly: false,
        conferenceBatchMetadata: {
          collectionName: "Existing collection",
          conferenceName: "Conference",
          eventYear: "2026",
          sharedTags: []
        },
        conferenceRetry: {
          collectionId: "7",
          items: [
            {
              resultId: "failed-item",
              collectionItemId: "11",
              retryAttempt: 2,
              idempotencyKey: "conference-retry-11-2"
            }
          ]
        }
      }
      const ack = await startQuickIngestSession(request)
      const response = await submitQuickIngestBatch({
        ...request,
        __quickIngestSessionId: ack.sessionId
      })
      expect(response.results).toMatchObject([
        {
          id: "failed-item",
          status: "ok",
          mediaId: 3,
          collectionItemId: 11,
          retryAttempt: 2,
          idempotencyKey: "conference-retry-11-2"
        }
      ])
      expect(mocks.bgUpload.mock.calls[0][0].fields).toMatchObject({
        media_collection_id: 7,
        media_collection_item_id: 11,
        planned_item_ids: ["11"],
        idempotency_key: "conference-retry-11-2"
      })
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/media/collections/7/items/11",
          method: "PATCH",
          body: expect.objectContaining({
            retry_count: 2,
            idempotency_key: "conference-retry-11-2"
          })
        })
      )
      expect(
        mocks.bgRequest.mock.calls.some(
          ([request]) => request.method === "POST"
        )
      ).toBe(false)
      expect(mocks.sendMessage).not.toHaveBeenCalled()
    }
  )

  it("retains saved-source Warning data through the real direct upload and job poller", async () => {
    const terminal = { status: "Warning", media_id: 1, error: null, warnings: ["Analysis failed for chunk 1"] }
    mocks.bgUpload.mockResolvedValue({ batch_id: "saved-warning", jobs: [{ id: 101 }] })
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { status: "completed", result: terminal, error_message: null } })
    const result = await submitQuickIngestBatch({
      entries: [], files: [{ id: "source", name: "source.txt", type: "text/plain", data: [65] }],
      storeRemote: true, processOnly: false,
    })
    expect(result.results).toEqual([expect.objectContaining({ id: "source", status: "ok", data: terminal })])
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/media/ingest/jobs/101", method: "GET" }))
  })

  beforeEach(() => {
    __resetQuickIngestRuntimeHealthForTests()
    vi.useRealTimers()
    mocks.runtimeId = undefined
    mocks.manifestVersion = 3
    mocks.sendMessage.mockReset()
    mocks.bgRequest.mockReset()
    mocks.bgUpload.mockReset()
  })

  it.each([
    ["account_locked", "auth"],
    ["resource_locked", "unknown"],
    [undefined, "unknown"],
  ])("identifies the account unlock step only for a confirmed plan rejection (%s)", async (code, classification) => {
    mocks.bgRequest.mockRejectedValue(Object.assign(new Error("Locked"), {
      status: 423, details: { detail: code ? { code } : "Locked" },
    }))

    const { results } = await submitQuickIngestBatch(keyedInput)
    expect(results).toHaveLength(1)
    const [item] = results
    expect(item.outcome).toBe("submit_failed")
    const category = classifyError(item.error, item.data, item.httpStatus)
    expect(category).toMatchObject({ classification, retryable: false })
    if (code === "account_locked") expect(category.suggestion).toMatch(/email.*sign in/i)
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(mocks.bgUpload).not.toHaveBeenCalled()
  })

  it.each(["url", "file"])("explains a confirmed account lock for a single %s without submitting again", async (source) => {
    const error = Object.assign(new Error("Locked"), {
      status: 423, details: { detail: { code: "account_locked" } },
    })
    mocks.bgRequest.mockRejectedValue(error)
    mocks.bgUpload.mockRejectedValue(error)
    const { results } = await submitQuickIngestBatch({
      entries: source === "url" ? [{ id: "page", type: "html", url: "https://example.test/article" }] : [],
      files: source === "file" ? [{ id: "note", name: "note.txt", type: "text/plain", data: [65] }] : [],
      storeRemote: true, processOnly: false,
    })
    expect(results).toHaveLength(1)
    const [item] = results
    expect(item.outcome).toBe("submit_failed")
    expect(classifyError(item.error, item.data, item.httpStatus)).toMatchObject({
      classification: "auth", retryable: false, suggestion: expect.stringMatching(/email.*sign in/i),
    })
    expect(mocks.bgRequest.mock.calls.length + mocks.bgUpload.mock.calls.length).toBe(1)
  })

  it("rejects an unowned legacy batch and cancellation before any dispatch", async () => {
    await expect(submitBatch({ entries: [], files: [], storeRemote: true, processOnly: false })).rejects.toThrow()
    await expect(cancelBatch({ sessionId: "qi-direct-old", batchIds: ["foreign-colliding-7"] })).rejects.toThrow()
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    expect(mocks.bgUpload).not.toHaveBeenCalled()
    expect(mocks.sendMessage).not.toHaveBeenCalled()
  })

  it("stops after an authority change during upload without polling or cancelling another owner's job", async () => {
    const controller = new AbortController()
    mocks.bgUpload.mockImplementation(async () => { controller.abort(); return { batch_id: "old-batch", jobs: [{ id: 7 }] } })
    await expect(submitQuickIngestBatch({
      entries: [{ id: "private", url: "https://source.test/doc.pdf", type: "pdf" }], files: [], storeRemote: true, processOnly: false,
      signal: controller.signal,
    })).rejects.toThrow()
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
    expect(mocks.bgUpload.mock.calls[0][0]).toMatchObject({ servicePromptConfig: expect.objectContaining({ serverUrl: "https://server-a.test" }) })
  })

  it("warns when analysis is enabled without an analysis provider", () => {
    expect(
      getQuickIngestAnalysisProviderWarning({
        common: { perform_analysis: true },
        advancedValues: {}
      } as any)
    ).toBe("Choose an analysis provider before running ingest analysis.")
    expect(
      getQuickIngestAnalysisProviderWarning({
        common: { perform_analysis: true },
        advancedValues: { api_name: "openai" }
      } as any)
    ).toBeNull()
    expect(
      getQuickIngestAnalysisProviderWarning({
        common: { perform_analysis: true },
        advancedValues: { api_provider: "openai" }
      } as any)
    ).toBe("Choose an analysis provider before running ingest analysis.")
  })

  it("uses direct upload path when extension runtime id is unavailable", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-1",
      jobs: [{ id: 101 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m1" }
      }
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-1",
          url: "https://example.com/article",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        fields: expect.objectContaining({
          media_type: "document",
          urls: ["https://example.com/article"]
        })
      })
    )
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs/101",
        method: "GET"
      })
    )
    expect(result.ok).toBe(true)
    expect(result.results?.[0]).toMatchObject({
      id: "entry-1",
      status: "ok"
    })
  })

  it("marks duplicate remote file uploads as skipped with guidance", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-duplicate-file",
      jobs: [{ id: 303 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: {
          media_id: "m-duplicate-file",
          db_message: "Media 'existing.pdf' already exists. Overwrite not enabled."
        }
      }
    })

    const result = await submitQuickIngestBatch({
      entries: [],
      files: [
        {
          id: "file-duplicate-1",
          name: "existing.pdf",
          type: "application/pdf",
          data: [1, 2, 3]
        }
      ],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(result.ok).toBe(true)
    expect(result.results?.[0]).toMatchObject({
      id: "file-duplicate-1",
      status: "ok",
      outcome: "skipped",
      fileName: "existing.pdf",
      message: DUPLICATE_SKIP_MESSAGE
    })
  })

  it("surfaces backend ingest job submit errors when no jobs are created", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-upload-error",
      jobs: [],
      errors: ["Validation failed: Claimed filename 'upload' has no extension."]
    })

    const result = await submitQuickIngestBatch({
      entries: [],
      files: [
        {
          id: "file-invalid-pdf",
          name: "upload",
          type: "application/pdf",
          data: [37, 80, 68, 70]
        }
      ],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(result.ok).toBe(true)
    expect(result.results?.[0]).toMatchObject({
      id: "file-invalid-pdf",
      status: "error",
      fileName: "upload",
      error: "Validation failed: Claimed filename 'upload' has no extension."
    })
  })

  it("surfaces completed ingest jobs with backend error payloads as failed results", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-completed-error",
      jobs: [{ id: 909 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: {
          status: "Error",
          error: "File preparation/download failed: Port not allowed: 3000"
        }
      }
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-completed-error",
          url: "http://127.0.0.1:3000/e2e/quick-ingest-source.html",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(result.ok).toBe(true)
    expect(result.results?.[0]).toMatchObject({
      id: "entry-completed-error",
      status: "error",
      error: "File preparation/download failed: Port not allowed: 3000"
    })
  })

  it("marks duplicate direct HTML scrape responses as skipped", async () => {
    mocks.bgRequest.mockResolvedValue({
      status: "Skipped",
      media_id: 37,
      media_ids: [],
      total_articles: 1,
      stored_articles: 0,
      skipped_articles: 1,
      duplicate_articles: 1,
      errors: null
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-duplicate-html",
          url: "http://localhost:8080/e2e/quick-ingest-source.html?repeat=1",
          type: "html"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {},
      __quickIngestSessionId: "qi-direct-duplicate-html"
    })

    expect(result.ok).toBe(true)
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/process-web-scraping",
        method: "POST",
        body: expect.objectContaining({ skip_existing_analysis: true })
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "entry-duplicate-html",
      status: "ok",
      outcome: "skipped",
      mediaId: 37,
      message: DUPLICATE_SKIP_MESSAGE
    })
  })

  it("retains safe extraction categories through direct HTML batch results", async () => {
    mocks.bgRequest.mockResolvedValue({
      status: "persist-ok",
      media_ids: [],
      total_articles: 1,
      stored_articles: 0,
      errors: ["Source access was blocked by the website or outbound access policy."],
      extraction_failures: [{ code: "source_access_denied" }]
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-failed-html",
          url: "http://localhost:8080/e2e/source.html",
          type: "html"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: false,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {},
      __quickIngestSessionId: "qi-direct-failed-html"
    })

    expect(result.ok).toBe(true)
    expect(result.results?.[0]).toMatchObject({
      id: "entry-failed-html",
      status: "error",
      error: "Source access was blocked by the website or outbound access policy.",
      data: { extraction_failures: [{ code: "source_access_denied" }] }
    })
  })

  it.each(["link", "file"])("retains the original HTTP status and message for a rejected %s", async kind => {
    const message = "The archive rejected this source."
    const error = Object.assign(new Error(message), { status: 422 })
    const file = kind === "file"
    const request = file ? mocks.bgUpload : mocks.bgRequest
    request.mockRejectedValueOnce(error)
    const result = await submitQuickIngestBatch({
      entries: file ? [] : [{ id: "source", url: "https://example.org/article", type: "html" }],
      files: file ? [{ id: "source", directFile: new File(["notes"], "source.txt") }] : [],
      storeRemote: false, processOnly: true,
    })
    expect(result.results).toMatchObject([{ id: "source", status: "error", error: message, httpStatus: 422 }])
  })

  it.each([
    { storeRemote: true, ocr: true },
    { storeRemote: true, ocr: false },
    { storeRemote: false, ocr: true },
    { storeRemote: false, ocr: false }
  ])("sends the PDF OCR toggle to processing (remote=$storeRemote, OCR=$ocr)", async ({ storeRemote, ocr }) => {
    mocks.bgUpload.mockResolvedValue(storeRemote
      ? { batch_id: "ocr-batch", jobs: [{ id: 205 }] }
      : { results: [{ status: "Success", content: "Extracted source" }] })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: { status: "completed", result: { status: "Success", media_id: 205 } }
    })
    await submitQuickIngestBatch({
      entries: [],
      files: [{ id: "scan", name: "scan.pdf", type: "application/pdf", data: [37, 80, 68, 70] }],
      storeRemote,
      processOnly: !storeRemote,
      fileDefaults: { document: { ocr } }
    })
    expect(mocks.bgUpload).toHaveBeenCalledWith(expect.objectContaining({
      path: storeRemote ? "/api/v1/media/ingest/jobs" : "/api/v1/media/process-pdfs",
      fields: expect.objectContaining({ enable_ocr: ocr })
    }))
  })

  it("retains an explicit PDF OCR override over preset defaults", async () => {
    mocks.bgUpload.mockResolvedValue({ batch_id: "ocr-override", jobs: [{ id: 206 }] })
    mocks.bgRequest.mockResolvedValue({ ok: true, data: {
      status: "completed", result: { status: "Success", media_id: 206 }
    } })
    await submitQuickIngestBatch({
      entries: [{ id: "scan", url: "https://source.test/scan.pdf", type: "pdf" }],
      files: [], storeRemote: true, processOnly: false,
      fileDefaults: { document: { ocr: true } },
      advancedValues: { enable_ocr: false }
    })
    expect(mocks.bgUpload).toHaveBeenCalledWith(expect.objectContaining({
      fields: expect.objectContaining({ enable_ocr: false })
    }))
  })

  it("uses per-file PDF OCR settings over the batch preset", async () => {
    mocks.bgUpload.mockResolvedValue({ batch_id: "ocr-file", jobs: [{ id: 207 }] })
    mocks.bgRequest.mockResolvedValue({ ok: true, data: {
      status: "completed", result: { status: "Success", media_id: 207 }
    } })
    await submitQuickIngestBatch({
      entries: [],
      files: [{ id: "scan", name: "scan.pdf", type: "application/pdf", data: [37, 80, 68, 70], defaults: { document: { ocr: false } } }],
      storeRemote: true, processOnly: false,
      fileDefaults: { document: { ocr: true } }
    })
    expect(mocks.bgUpload).toHaveBeenCalledWith(expect.objectContaining({
      fields: expect.objectContaining({ enable_ocr: false })
    }))
  })

  it("defaults perform_chunking to true when common options are omitted", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-default-chunking",
      jobs: [{ id: 202 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-default-chunking" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-default-chunking",
          url: "https://example.com/default-chunking",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false
    } as any)

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        fields: expect.objectContaining({
          perform_chunking: true
        })
      })
    )
  })

  it("sends auto chunking fields and suppresses stale manual fields", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-auto-chunking",
      jobs: [{ id: 204 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-auto-chunking" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-auto-chunking",
          url: "https://example.com/auto-chunking",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: true,
        overwrite_existing: false,
        chunking_mode: "auto",
        auto_chunking_goal: "qa_search",
        auto_chunking_use_llm: true
      },
      advancedValues: {
        perform_analysis: false,
        overwrite_existing: true,
        chunk_method: "tokens",
        chunk_size: 1200,
        chunk_overlap: 200,
        use_adaptive_chunking: true,
        hierarchical_chunking: true,
        hierarchical_template: { boundaries: [{ kind: "heading" }] },
        transcription_model: "parakeet-standard"
      },
      chunkingTemplateName: "manual-template",
      autoApplyTemplate: true
    } as any)

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        fields: expect.objectContaining({
          perform_chunking: true,
          perform_analysis: true,
          overwrite_existing: false,
          chunking_mode: "auto",
          auto_chunking_goal: "qa_search",
          auto_chunking_use_llm: true,
          transcription_model: "parakeet-standard"
        })
      })
    )
    const fields = mocks.bgUpload.mock.calls[0][0].fields
    expect(fields).not.toHaveProperty("chunk_method")
    expect(fields).not.toHaveProperty("chunk_size")
    expect(fields).not.toHaveProperty("chunk_overlap")
    expect(fields).not.toHaveProperty("use_adaptive_chunking")
    expect(fields).not.toHaveProperty("hierarchical_chunking")
    expect(fields).not.toHaveProperty("hierarchical_template")
    expect(fields).not.toHaveProperty("chunking_template_name")
    expect(fields).not.toHaveProperty("auto_apply_template")
  })

  it("sends manual chunking fields and templates in manual mode", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-manual-chunking",
      jobs: [{ id: 205 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-manual-chunking" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-manual-chunking",
          url: "https://example.com/manual-chunking",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: true,
        overwrite_existing: false,
        chunking_mode: "manual",
        auto_chunking_goal: "qa_search",
        auto_chunking_use_llm: true
      },
      advancedValues: {
        chunk_method: "tokens",
        chunk_size: 900,
        chunk_overlap: 100
      },
      chunkingTemplateName: "manual-template",
      autoApplyTemplate: true
    } as any)

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        fields: expect.objectContaining({
          perform_chunking: true,
          chunking_mode: "manual",
          chunk_method: "tokens",
          chunk_size: 900,
          chunk_overlap: 100,
          chunking_template_name: "manual-template",
          auto_apply_template: true
        })
      })
    )
    const fields = mocks.bgUpload.mock.calls[0][0].fields
    expect(fields).not.toHaveProperty("auto_chunking_goal")
    expect(fields).not.toHaveProperty("auto_chunking_use_llm")
  })

  it("omits auto and manual chunking controls when chunking is disabled", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-disabled-chunking",
      jobs: [{ id: 206 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-disabled-chunking" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-disabled-chunking",
          url: "https://example.com/disabled-chunking",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false,
        chunking_mode: "auto",
        auto_chunking_goal: "navigation_summary",
        auto_chunking_use_llm: true
      },
      advancedValues: {
        chunk_size: 900,
        chunk_overlap: 100
      },
      chunkingTemplateName: "manual-template",
      autoApplyTemplate: true
    } as any)

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        fields: expect.objectContaining({
          perform_chunking: false
        })
      })
    )
    const fields = mocks.bgUpload.mock.calls[0][0].fields
    expect(fields).not.toHaveProperty("chunking_mode")
    expect(fields).not.toHaveProperty("auto_chunking_goal")
    expect(fields).not.toHaveProperty("auto_chunking_use_llm")
    expect(fields).not.toHaveProperty("chunk_size")
    expect(fields).not.toHaveProperty("chunk_overlap")
    expect(fields).not.toHaveProperty("chunking_template_name")
    expect(fields).not.toHaveProperty("auto_apply_template")
  })

  it("captures direct batch tracking metadata before polling completes", async () => {
    const onTrackingMetadata = vi.fn()

    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-1",
      jobs: [{ id: 1234 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-track" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-track-1",
          url: "https://example.com/tracked",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-1",
      onTrackingMetadata
    } as any)

    expect(onTrackingMetadata).toHaveBeenCalledWith(
      expect.objectContaining({
        mode: "webui-direct",
        sessionId: "qi-direct-1",
        batchId: "batch-1",
        batchIds: ["batch-1"],
        jobIds: [1234],
        jobIdToItemId: {
          "1234": "entry-track-1"
        },
        startedAt: expect.any(Number)
      })
    )
  })

  it("emits per-item direct tracking metadata for both url and file submissions", async () => {
    const onTrackingMetadata = vi.fn()

    mocks.bgUpload
      .mockResolvedValueOnce({
        batch_id: "batch-url-1",
        jobs: [{ id: 501 }]
      })
      .mockResolvedValueOnce({
        batch_id: "batch-file-1",
        jobs: [{ id: 601 }]
      })
    mocks.bgRequest
      .mockResolvedValueOnce({
        ok: true,
        data: {
          status: "completed",
          result: { media_id: "m-url-1" }
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        data: {
          status: "completed",
          result: { media_id: "m-file-1" }
        }
      })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-501",
          url: "https://example.com/per-item-url",
          type: "document"
        }
      ],
      files: [
        {
          id: "file-601",
          name: "session-restore.mkv",
          type: "video/x-matroska",
          data: [1, 2, 3]
        }
      ],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-per-item",
      onTrackingMetadata
    } as any)

    expect(onTrackingMetadata).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        sessionId: "qi-direct-per-item",
        batchId: "batch-url-1",
        batchIds: ["batch-url-1"],
        jobIds: [501],
        jobIdToItemId: {
          "501": "entry-501"
        }
      })
    )
    expect(onTrackingMetadata).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        sessionId: "qi-direct-per-item",
        batchId: "batch-file-1",
        batchIds: ["batch-file-1"],
        jobIds: [601],
        jobIdToItemId: {
          "601": "file-601"
        }
      })
    )
  })

  it("forces direct transport for direct-session submits and polls when runtime messaging exists", async () => {
    mocks.runtimeId = "ext-runtime-1"

    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-direct-transport",
      jobs: [{ id: 818 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-direct-transport" }
      }
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-direct-transport",
          url: "https://example.com/direct-transport",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-transport",
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.sendMessage).not.toHaveBeenCalledWith(
      expect.objectContaining({
        type: "tldw:quick-ingest-batch"
      })
    )
    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        preferDirect: true
      })
    )
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs/818",
        method: "GET",
        returnResponse: true,
        preferDirect: true
      })
    )
  })

  it("tracks only submitted direct items when later queue items fail before job creation", async () => {
    const onTrackingMetadata = vi.fn()

    mocks.bgUpload
      .mockResolvedValueOnce({
        batch_id: "batch-first-only",
        jobs: [{ id: 701 }]
      })
      .mockRejectedValueOnce(new Error("submit failed for second item"))
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-first-only" }
      }
    })

    const response = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-first-submitted",
          url: "https://example.com/first-submitted",
          type: "document"
        },
        {
          id: "entry-never-submitted",
          url: "https://example.com/never-submitted",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-partial-submit",
      onTrackingMetadata
    } as any)

    expect(onTrackingMetadata).toHaveBeenCalledTimes(1)
    expect(onTrackingMetadata).toHaveBeenCalledWith(
      expect.objectContaining({
        sessionId: "qi-direct-partial-submit",
        submittedItemIds: ["entry-first-submitted"],
        jobIdToItemId: {
          "701": "entry-first-submitted"
        }
      })
    )
    expect(response.results).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: "entry-first-submitted",
          status: "ok"
        }),
        expect.objectContaining({
          id: "entry-never-submitted",
          status: "error"
        })
      ])
    )
  })

  it("cancels direct-session tracked batches through backend cancel endpoint", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-direct-cancel",
      jobs: [{ id: 777 }]
    })

    let statusPollCount = 0
    mocks.bgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request?.path || "")
      if (path.includes("/api/v1/media/ingest/jobs/cancel?batch_id=batch-direct-cancel")) {
        return { ok: true, data: { success: true } }
      }
      if (path === "/api/v1/media/ingest/jobs/777") {
        statusPollCount += 1
        return { ok: true, data: { status: statusPollCount > 1 ? "cancelled" : "processing" } }
      }
      return { ok: false, error: "unexpected path" }
    })

    const runPromise = submitQuickIngestBatch({
      entries: [
        {
          id: "entry-cancel-1",
          url: "https://example.com/cancel-me",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "direct-session-1",
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    await vi.waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/media/ingest/jobs/777",
          method: "GET",
          preferDirect: true
        })
      )
    })

    const cancelResponse = await cancelQuickIngestSession({
      sessionId: "direct-session-1",
      reason: "user_cancelled"
    })
    const runResult = await runPromise

    expect(cancelResponse).toEqual({ ok: true })
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining(
          "/api/v1/media/ingest/jobs/cancel?batch_id=batch-direct-cancel"
        ),
        method: "POST",
        preferDirect: true
      })
    )
    expect(runResult.results?.[0]).toMatchObject({
      id: "entry-cancel-1",
      status: "error"
    })
  })

  it.each([true, false])("keeps monitoring after a bulk stop acknowledgement (success=%s) until the job confirms its outcome", async (success) => {
    vi.useFakeTimers()
    const owner = new AbortController()
    try {
      const startedAt = Date.now()
      const sessionId = "qi-direct-long-cancel"
      mocks.bgUpload.mockResolvedValue({ batch_id: "long-cancel", jobs: [{ id: 70 }] })
      let finished = false
      mocks.bgRequest.mockImplementation(({ method }) => {
        if (method === "POST") return { ok: true, data: { success, failed: success ? 0 : 1 } }
        if (finished) return { ok: true, data: { status: "completed", result: { media_id: 70 } } }
        vi.setSystemTime(startedAt + 6 * 60_000)
        return { ok: true, data: { status: "queued" } }
      })
      const settled = vi.fn()
      const run = submitQuickIngestBatch({
        entries: [],
        files: [{ id: "pdf", directFile: new File(["sample"], "sample.pdf") }],
        storeRemote: true,
        processOnly: false,
        __quickIngestSessionId: sessionId,
        signal: owner.signal,
      })
      void run.then(settled, () => undefined)
      await vi.advanceTimersByTimeAsync(0)
      expect(mocks.bgRequest).toHaveBeenCalledTimes(1)

      expect(await cancelQuickIngestSession({ sessionId, signal: owner.signal })).toEqual({ ok: success })
      await vi.advanceTimersByTimeAsync(0)
      expect(settled).not.toHaveBeenCalled()
      finished = true
      await vi.advanceTimersByTimeAsync(10_000)
      expect((await run).results).toEqual([expect.objectContaining({ id: "pdf", status: "ok", mediaId: 70 })])
    } finally {
      owner.abort()
      vi.useRealTimers()
    }
  })

  it("stops submitting later direct items once the session is cancelled", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-stop-1",
      jobs: [{ id: 901 }]
    })

    mocks.bgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request?.path || "")
      if (path.includes("/api/v1/media/ingest/jobs/cancel?batch_id=batch-stop-1")) {
        return { ok: true, data: { success: true } }
      }
      return { ok: true, data: { status: "cancelled" } }
    })

    const runPromise = submitQuickIngestBatch({
      entries: [
        {
          id: "entry-stop-1",
          url: "https://example.com/stop-first",
          type: "document"
        },
        {
          id: "entry-stop-2",
          url: "https://example.com/stop-second",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-session-stop",
      onTrackingMetadata: () => {
        void cancelQuickIngestSession({ sessionId: "qi-direct-session-stop" })
      },
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    const runResult = await runPromise

    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/media/ingest/jobs/cancel?batch_id=batch-stop-1&reason=user_cancelled",
    }))
    expect(runResult.results).toContainEqual(expect.objectContaining({ id: "entry-stop-2", outcome: "cancelled", error: "Stopped before submission." }))
    expect(runResult.results?.filter(item => item.cancellationConfirmed).map(item => item.id)).toEqual(["entry-stop-1"])
  })

  it("uses extension message transport when extension runtime is available", async () => {
    mocks.runtimeId = "ext-1"
    mocks.sendMessage
      .mockResolvedValueOnce({ ok: true })
      .mockResolvedValueOnce({
      ok: true,
      results: [{ id: "entry-1", status: "ok", type: "document" }]
      })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-1",
          url: "https://example.com/article",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.sendMessage).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        type: "tldw:ping"
      })
    )
    expect(mocks.sendMessage).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        type: "tldw:quick-ingest-batch",
        payload: expect.objectContaining({
          entries: expect.any(Array)
        })
      })
    )
    expect(mocks.bgUpload).not.toHaveBeenCalled()
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    expect(result.ok).toBe(true)
  })

  it("falls back to direct mode when runtime ping preflight times out", async () => {
    vi.useFakeTimers()
    mocks.runtimeId = "ext-1"
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-direct-fallback",
      jobs: [{ id: 808 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-fallback" }
      }
    })

    const resultPromise = submitQuickIngestBatch({
      entries: [
        {
          id: "entry-fallback",
          url: "https://example.com/runtime-fallback",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    await vi.advanceTimersByTimeAsync(401)
    const result = await resultPromise

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "tldw:ping"
      })
    )
    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        preferDirect: true
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "entry-fallback",
      status: "ok"
    })
  })

  it("routes html process-only entries through process-web-scraping", async () => {
    mocks.bgRequest.mockResolvedValue({ content: "processed" })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-html",
          url: "https://example.com/page",
          type: "html"
        }
      ],
      files: [],
      storeRemote: false,
      processOnly: true,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {
        custom_headers: '{"x-test":"1"}',
        mode: "persist",
        include_extracted_content: false,
      }
    })

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/process-web-scraping",
        method: "POST",
        body: expect.objectContaining({
          mode: "ephemeral",
          include_extracted_content: true,
          url_input: "https://example.com/page",
          scrape_method: "Individual URLs"
        })
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "entry-html",
      status: "ok",
      type: "html"
    })
  })

  it("routes persisted ordinary web URLs through process-web-scraping", async () => {
    mocks.bgRequest.mockResolvedValue({
      status: "persist-ok",
      media_ids: [123],
      total_articles: 1
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-web-persist",
          url: "https://example.com/article",
          type: "auto"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: false,
        perform_chunking: true,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/process-web-scraping",
        method: "POST",
        body: expect.objectContaining({
          url_input: "https://example.com/article",
          scrape_method: "Individual URLs",
          mode: "persist"
        })
      })
    )
    expect(
      mocks.bgUpload.mock.calls.some(
        ([request]) => request?.path === "/api/v1/media/ingest/jobs"
      )
    ).toBe(false)
    expect(result.results?.[0]).toMatchObject({
      id: "entry-web-persist",
      status: "ok",
      type: "html",
      mediaId: 123,
      persisted: true
    })
  })

  it.each([true, false])(
    "maps perform_analysis=%s to summarize_checkbox without extraction-order fields",
    async (performAnalysis) => {
      mocks.bgRequest.mockResolvedValue({
        status: "persist-ok",
        media_ids: [123],
        total_articles: 1
      })

      await submitQuickIngestBatch({
        entries: [
          {
            id: `entry-analysis-${performAnalysis}`,
            url: "https://example.com/article",
            type: "html"
          }
        ],
        files: [],
        storeRemote: true,
        processOnly: false,
        common: {
          perform_analysis: performAnalysis,
          perform_chunking: true,
          overwrite_existing: false
        },
        advancedValues: {}
      })

      const scrapeCall = mocks.bgRequest.mock.calls.find(
        ([request]) => request?.path === "/api/v1/media/process-web-scraping"
      )
      const body = scrapeCall?.[0]?.body

      expect(body).toMatchObject({ summarize_checkbox: performAnalysis })
      expect(body).not.toHaveProperty("strategy_order")
      expect(body).not.toHaveProperty("extraction_strategy_order")
    }
  )

  it("keeps direct Markdown URLs on the document ingest job route", async () => {
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-markdown-url",
      jobs: [{ id: 778 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-markdown-url" }
      }
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-markdown-url",
          url: "https://example.com/source.md",
          type: "auto"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: false,
        perform_chunking: true,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        fields: expect.objectContaining({
          media_type: "document",
          urls: ["https://example.com/source.md"]
        })
      })
    )
    expect(
      mocks.bgRequest.mock.calls.some(
        ([request]) => request?.path === "/api/v1/media/process-web-scraping"
      )
    ).toBe(false)
    expect(result.results?.[0]).toMatchObject({
      id: "entry-markdown-url",
      status: "ok",
      type: "document"
    })
  })

  it("passes auto chunking fields to process-web-scraping JSON requests", async () => {
    mocks.bgRequest.mockResolvedValue({ content: "processed" })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-html-auto",
          url: "https://example.com/page",
          type: "html"
        }
      ],
      files: [],
      storeRemote: false,
      processOnly: true,
      common: {
        perform_analysis: true,
        perform_chunking: true,
        overwrite_existing: false,
        chunking_mode: "auto",
        auto_chunking_goal: "navigation_summary",
        auto_chunking_use_llm: false
      },
      advancedValues: {
        custom_headers: '{"x-test":"1"}',
        chunk_size: 1200,
        chunk_overlap: 200
      }
    } as any)

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/process-web-scraping",
        method: "POST",
        body: expect.objectContaining({
          url_input: "https://example.com/page",
          scrape_method: "Individual URLs",
          chunking_mode: "auto",
          auto_chunking_goal: "navigation_summary",
          custom_headers: { "x-test": "1" }
        })
      })
    )
    const body = mocks.bgRequest.mock.calls[0][0].body
    expect(body).not.toHaveProperty("auto_chunking_use_llm")
    expect(body).not.toHaveProperty("chunk_size")
    expect(body).not.toHaveProperty("chunk_overlap")
  })

  it("passes manual chunking templates to process-web-scraping JSON requests", async () => {
    mocks.bgRequest.mockResolvedValue({ content: "processed" })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-html-manual",
          url: "https://example.com/manual-page",
          type: "html"
        }
      ],
      files: [],
      storeRemote: false,
      processOnly: true,
      common: {
        perform_analysis: true,
        perform_chunking: true,
        overwrite_existing: false,
        chunking_mode: "manual",
        auto_chunking_goal: "balanced",
        auto_chunking_use_llm: false
      },
      advancedValues: {
        chunk_method: "sentences",
        chunk_size: 900
      },
      chunkingTemplateName: "article-template",
      autoApplyTemplate: true
    } as any)

    const body = mocks.bgRequest.mock.calls[0][0].body
    expect(body).toMatchObject({
      url_input: "https://example.com/manual-page",
      chunking_mode: "manual",
      chunk_method: "sentences",
      chunk_size: 900,
      chunking_template_name: "article-template",
      auto_apply_template: true
    })
    expect(body).not.toHaveProperty("auto_chunking_goal")
  })

  it("uploads process-only files once through the canonical multipart field", async () => {
    mocks.bgUpload.mockResolvedValue({ result: "ok" })
    await submitQuickIngestBatch({
      entries: [],
      files: [{ id: "scan", name: "scan.pdf", type: "application/pdf", data: [1, 2, 3] }],
      storeRemote: true,
      processOnly: true,
      common: { perform_analysis: false, perform_chunking: false, overwrite_existing: false }
    })
    expect(mocks.bgUpload).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/media/process-pdfs", fileFieldName: "files"
    }))
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
  })

  it("routes local files through direct process endpoints in web runtime", async () => {
    mocks.bgUpload.mockResolvedValue({ result: "ok" })

    const result = await submitQuickIngestBatch({
      entries: [],
      files: [
        {
          id: "file-1",
          name: "notes.txt",
          type: "text/plain",
          data: [1, 2, 3]
        }
      ],
      storeRemote: false,
      processOnly: true,
      common: {
        perform_analysis: true,
        perform_chunking: true,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/process-documents",
        method: "POST",
        file: expect.objectContaining({
          name: "notes.txt"
        })
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "file-1",
      status: "ok"
    })
  })

  it("falls back to persistent /media/add when ingest-job submission is rejected by the concurrent-job limit", async () => {
    const queueLimitError = new Error(
      "User 1 has reached the maximum concurrent job limit (5)"
    ) as Error & { status?: number }
    queueLimitError.status = 429

    mocks.bgUpload
      .mockRejectedValueOnce(queueLimitError)
      .mockResolvedValueOnce({
        results: [
          {
            status: "Success",
            db_id: 321,
            metadata: { title: "Queued article fallback" }
          }
        ]
      })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-queue-limit",
          url: "https://example.com/article.md",
          type: "auto"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.bgUpload).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST"
      })
    )
    expect(mocks.bgUpload).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/media/add",
        method: "POST",
        fields: expect.objectContaining({
          urls: ["https://example.com/article.md"]
        })
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "entry-queue-limit",
      status: "ok",
      data: {
        results: [
          expect.objectContaining({
            media_id: 321
          })
        ]
      }
    })
  })

  it.each([false, true])("submits a process-again playlist duplicate while preserving overwrite=%s", async overwrite => {
    mocks.bgUpload.mockResolvedValue({ batch_id: "repeat-batch", jobs: [{ id: 501 }] })
    mocks.bgRequest.mockImplementation(async ({ path, body }: { path: string, body?: any }) => {
      if (path === "/api/v1/media/collections") return { id: 7, name: "Repeat batch", kind: "conference", items: [] }
      if (path === "/api/v1/media/collections/7/items") return { id: 11, collection_id: 7, source_url: body.source_url, status: body.status, duplicate_status: body.duplicate_status }
      if (path === "/api/v1/media/collections/7/items/11") return { id: 11, collection_id: 7, status: body.status }
      if (path === "/api/v1/media/ingest/jobs/501") return { ok: true, data: { status: "completed", result: { media_id: 901 } } }
      throw new Error(`Unexpected path: ${path}`)
    })
    const result = await submitQuickIngestBatch({ entries: [{ id: "repeat-talk", url: "https://youtube.com/watch?v=repeat", type: "video", playlist: { duplicateStatus: "duplicate_existing" }, conferenceOverride: { selected: true, duplicatePolicy: "skip" }, processAgain: true }], files: [], storeRemote: true, processOnly: false, common: { perform_analysis: false, perform_chunking: false, overwrite_existing: overwrite }, conferenceBatchMetadata: { collectionName: "Repeat batch", sharedTags: [] } })
    expect(mocks.bgUpload).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/media/ingest/jobs", fields: expect.objectContaining({ overwrite_existing: overwrite }) }))
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/media/collections/7/items", method: "POST", body: expect.objectContaining({ status: "planned" }) }))
    expect(result.results?.[0]).toMatchObject({ id: "repeat-talk", status: "ok", mediaId: 901 })
  })

  it.each([false, true])("stops every upload and marks partial shared-tag plans unsubmitted (last item created=%s)", async lastCreated => {
    const rows: Array<{ id: number; status: string; metadata: Record<string, unknown> }> = []
    mocks.bgRequest.mockImplementation(async ({ path, method, body }) => {
      if (path === "/api/v1/media/collections") return { id: 7, ...body }
      if (path === "/api/v1/media/collections/7/items") {
        const id = 11 + rows.length
        if (id === 11 || lastCreated) rows.push({ ...body, id, collection_id: 7 })
        if (id === 12) throw new Error("Item write interrupted")
        return rows[0]
      }
      if (path === "/api/v1/media/collections/7") return { id: 7, items: rows }
      if (method === "PATCH") {
        const row = rows.find(item => path.endsWith(`/${item.id}`))
        if (row) Object.assign(row, body)
        return row
      }
      throw new Error(`Unexpected request: ${path}`)
    })
    const result = await submitQuickIngestBatch({
      entries: [{ id: "url", type: "video", url: "https://youtu.be/session" }],
      files: [{ id: "file", directFile: new File(["video"], "session.mp4", { type: "video/mp4" }) }],
      conferenceBatchMetadata: { collectionName: "", sharedTags: ["systems"] },
      storeRemote: true, processOnly: false,
    })
    expect(mocks.bgUpload).not.toHaveBeenCalled()
    expect(result.results).toMatchObject([
      { id: "url", status: "error", outcome: "submit_failed" },
      { id: "file", status: "error", outcome: "submit_failed" },
    ])
    expect(rows.map(row => row.status)).toEqual(lastCreated ? ["submit_failed", "submit_failed"] : ["submit_failed"])
  })

  it("saves per-source metadata for selected videos without shared metadata and binds uploaded files", async () => {
    const directFile = new File(["video"], "local talk.mp4", { type: "video/mp4" })
    const onTrackingMetadata = vi.fn()
    let nextItem = 10
    mocks.bgRequest.mockImplementation(async ({ path, body }) => {
      if (path === "/api/v1/media/collections") return { id: 7, ...body }
      if (path === "/api/v1/media/collections/7/items") {
        const id = ++nextItem
        return { id, collection_id: 7, ...body, idempotency_key: `item-${id}` }
      }
      if (path?.startsWith("/api/v1/media/collections/7/items/")) return body
      return { ok: true, data: { status: "completed", result: { media_id: 901 } } }
    })
    mocks.bgUpload
      .mockResolvedValueOnce({ batch_id: "remote", jobs: [{ id: 501 }] })
      .mockResolvedValueOnce({ batch_id: "local", jobs: [{ id: 502 }] })
    const result = await submitQuickIngestBatch({
      entries: [{ id: "url", type: "video", url: "https://youtu.be/remote", conferenceOverride: {
        selected: true, title: "Remote session", speaker: "Ada", track: "One", tags: ["remote"],
      } }],
      files: [{ id: "file", directFile, conferenceOverride: {
        selected: true, title: "Local session", speaker: "Eve", track: "Two", tags: ["local"],
      } }, { id: "excluded", directFile, conferenceOverride: { selected: false, title: "Excluded" } }],
      storeRemote: true, processOnly: false, onTrackingMetadata,
    })
    const items = mocks.bgRequest.mock.calls.filter(([request]) => request.path === "/api/v1/media/collections/7/items")
    expect(items.map(([request]) => request.body)).toMatchObject([
      { source_url: "https://youtu.be/remote", title: "Remote session", speaker: "Ada", track: "One", tags: ["remote"] },
      { source_url: "local://local%20talk.mp4", source_kind: "file", title: "Local session", speaker: "Eve", track: "Two", tags: ["local"] },
    ])
    expect(mocks.bgUpload.mock.calls[1][0]).toMatchObject({
      directFile, fields: { media_collection_id: 7, media_collection_item_id: 12, idempotency_key: "item-12" },
    })
    expect(onTrackingMetadata).toHaveBeenCalledWith(expect.objectContaining({
      collectionId: "7", plannedItemIds: ["12"], jobIdToCollectionItemId: { "502": "12" },
    }))
    expect(result.results[1]).toMatchObject({ id: "file", collectionItemId: 12, mediaId: 901 })
  })

  it("keeps the durable collection state when a URL or upload retry conflicts", async () => {
    mocks.bgUpload.mockRejectedValue(Object.assign(new Error("Retry identity conflict"), { status: 409 }))
    const response = await submitQuickIngestBatch({
      entries: [{ id: "url", type: "video", url: "https://youtu.be/old" }],
      files: [{ id: "file", directFile: new File(["sample"], "old.mp4") }],
      storeRemote: true, processOnly: false, conferenceRetry: {
        collectionId: "7", items: [
          { resultId: "url", collectionItemId: "11", retryAttempt: 1, idempotencyKey: "retry-11" },
          { resultId: "file", collectionItemId: "12", retryAttempt: 1, idempotencyKey: "retry-12" },
        ],
      },
    })
    expect(response.results).toMatchObject([{ id: "url", status: "error" }, { id: "file", status: "error" }])
    expect(mocks.bgRequest).not.toHaveBeenCalled()
  })

  it("creates planned conference collection items before direct job submission", async () => {
    const onTrackingMetadata = vi.fn()

    mocks.bgUpload
      .mockResolvedValueOnce({
        batch_id: "batch-talk-1",
        jobs: [{ id: 501 }]
      })
      .mockResolvedValueOnce({
        batch_id: "batch-talk-2",
        jobs: [{ id: 502 }]
      })
    mocks.bgRequest.mockImplementation(async (request: { path?: string; body?: any }) => {
      const path = String(request?.path || "")
      if (path === "/api/v1/media/collections") {
        return {
          id: 7,
          name: "Strange Loop 2012",
          kind: "conference",
          source_url: "https://youtube.com/playlist?list=PL-conf",
          metadata: request.body?.metadata || {},
          default_tags: request.body?.default_tags || [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z",
          items: []
        }
      }
      if (path === "/api/v1/media/collections/7/items") {
        const ordinal = Number(request.body?.ordinal || 0)
        return {
          id: ordinal === 1 ? 11 : 12,
          collection_id: 7,
          ordinal,
          source_url: request.body?.source_url,
          normalized_source_id: request.body?.normalized_source_id,
          source_kind: request.body?.source_kind,
          title: request.body?.title,
          speaker: request.body?.speaker,
          duplicate_status: request.body?.duplicate_status || "new",
          status: "planned",
          retry_count: 0,
          idempotency_key: `conference-7-${ordinal}`,
          warnings: [],
          metadata: request.body?.metadata || {},
          tags: request.body?.tags || [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      if (path === "/api/v1/media/ingest/jobs/501" || path === "/api/v1/media/ingest/jobs/502") {
        return {
          ok: true,
          data: {
            status: "completed",
            result: { media_id: path.endsWith("501") ? 901 : 902 }
          }
        }
      }
      if (path === "/api/v1/media/collections/7/items/11" || path === "/api/v1/media/collections/7/items/12") {
        return {
          id: path.endsWith("/11") ? 11 : 12,
          collection_id: 7,
          ordinal: path.endsWith("/11") ? 1 : 2,
          source_url: request.body?.source_url || "https://youtube.com/watch?v=talk",
          duplicate_status: "new",
          status: request.body?.status || "processing",
          retry_count: 0,
          warnings: [],
          metadata: {},
          tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      throw new Error(`Unexpected bgRequest path: ${path}`)
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "talk-1",
          url: "https://youtube.com/watch?v=talk-1",
          type: "video",
          playlist: {
            playlistId: "PL-conf",
            playlistTitle: "Strange Loop 2012",
            ordinal: 1,
            normalizedSourceId: "youtube:video:talk-1",
            duplicateStatus: "new"
          },
          conferenceOverride: {
            selected: true,
            title: "Simplicity Matters",
            speaker: "Rich Hickey",
            tags: ["keynote"]
          }
        },
        {
          id: "talk-2",
          url: "https://youtube.com/watch?v=talk-2",
          type: "video",
          playlist: {
            playlistId: "PL-conf",
            playlistTitle: "Strange Loop 2012",
            ordinal: 2,
            normalizedSourceId: "youtube:video:talk-2",
            duplicateStatus: "new"
          },
          conferenceOverride: {
            selected: true,
            speaker: "Alex Miller"
          }
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      conferenceBatchMetadata: {
        collectionName: "Strange Loop 2012",
        conferenceName: "Strange Loop",
        eventYear: "2012",
        sharedTags: ["conference", "clojure"],
        sourcePlaylistUrl: "https://youtube.com/playlist?list=PL-conf"
      },
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {},
      __quickIngestSessionId: "qi-direct-conference-run",
      onTrackingMetadata
    } as any)

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/collections",
        method: "POST",
        body: expect.objectContaining({
          name: "Strange Loop 2012",
          kind: "conference",
          source_url: "https://youtube.com/playlist?list=PL-conf",
          metadata: expect.objectContaining({
            conference_name: "Strange Loop",
            event_year: "2012",
            source_playlist_url: "https://youtube.com/playlist?list=PL-conf"
          }),
          default_tags: ["conference", "clojure"]
        })
      })
    )
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/collections/7/items",
        method: "POST",
        body: expect.objectContaining({
          ordinal: 1,
          source_url: "https://youtube.com/watch?v=talk-1",
          normalized_source_id: "youtube:video:talk-1",
          title: "Simplicity Matters",
          speaker: "Rich Hickey",
          tags: ["conference", "clojure", "keynote"]
        })
      })
    )
    expect(mocks.bgUpload).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        fields: expect.objectContaining({
          media_collection_id: 7,
          media_collection_item_id: 11,
          idempotency_key: "conference-7-1"
        })
      })
    )
    expect(onTrackingMetadata).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        mode: "webui-direct",
        sessionId: "qi-direct-conference-run",
        batchId: "batch-talk-1",
        collectionId: "7",
        plannedItemIds: ["11"],
        jobIdToCollectionItemId: {
          "501": "11"
        },
        durableMode: "durable_collection"
      })
    )
  })

  it.each([
    {
      label: "duplicate",
      terminalData: {
        status: "duplicate",
        media_ids: [],
        stored_articles: 0,
        duplicate_articles: 1,
        errors: null
      },
      expectedStatus: "skipped_existing"
    },
    {
      label: "result error",
      terminalData: {
        status: "persist-ok",
        media_ids: [],
        stored_articles: 0,
        errors: ["Storage failed for article"]
      },
      expectedStatus: "failed"
    },
    {
      label: "duplicate with result error",
      terminalData: {
        status: "duplicate",
        media_ids: [],
        stored_articles: 0,
        duplicate_articles: 1,
        errors: ["Storage failed for article"]
      },
      expectedStatus: "skipped_existing"
    },
    {
      label: "ordinary success",
      terminalData: {
        status: "persist-ok",
        media_ids: [901],
        stored_articles: 1,
        errors: null
      },
      expectedStatus: "completed"
    }
  ])("patches a conference item to $expectedStatus for $label", async ({
    terminalData,
    expectedStatus
  }) => {
    mocks.bgRequest.mockImplementation(async (request: { path?: string; body?: any }) => {
      const path = String(request?.path || "")
      if (path === "/api/v1/media/collections") {
        return {
          id: 13,
          name: "Conference Batch",
          kind: "conference",
          metadata: {},
          default_tags: [],
          items: []
        }
      }
      if (path === "/api/v1/media/collections/13/items") {
        return {
          id: 131,
          collection_id: 13,
          ordinal: 1,
          source_url: request.body?.source_url,
          duplicate_status: "new",
          status: "planned",
          retry_count: 0,
          warnings: [],
          metadata: {},
          tags: []
        }
      }
      if (path === "/api/v1/media/process-web-scraping") {
        return terminalData
      }
      if (path === "/api/v1/media/collections/13/items/131") {
        return {
          id: 131,
          collection_id: 13,
          source_url: "https://example.com/talk",
          status: request.body?.status
        }
      }
      throw new Error(`Unexpected bgRequest path: ${path}`)
    })

    await submitQuickIngestBatch({
      entries: [
        {
          id: "conference-html",
          url: "https://example.com/talk",
          type: "html",
          conferenceOverride: { selected: true, title: "Conference Talk" }
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      conferenceBatchMetadata: {
        collectionName: "Conference Batch",
        sharedTags: []
      },
      common: {
        perform_analysis: false,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    } as any)

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/collections/13/items/131",
        method: "PATCH",
        body: expect.objectContaining({ status: expectedStatus })
      })
    )
    const terminalPatchStatuses = mocks.bgRequest.mock.calls
      .filter(
        ([request]) =>
          request?.path === "/api/v1/media/collections/13/items/131" &&
          request?.method === "PATCH"
      )
      .map(([request]) => request.body?.status)
    expect(terminalPatchStatuses).toEqual([expectedStatus])
  })

  it("skips direct ingest submission for existing conference items when policy includes existing", async () => {
    mocks.bgRequest.mockImplementation(async (request: { path?: string; body?: any }) => {
      const path = String(request?.path || "")
      if (path === "/api/v1/media/collections") {
        return {
          id: 9,
          name: "Conference Batch",
          kind: "conference",
          metadata: {},
          default_tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z",
          items: []
        }
      }
      if (path === "/api/v1/media/collections/9/items") {
        return {
          id: 91,
          collection_id: 9,
          ordinal: 3,
          source_url: request.body?.source_url,
          duplicate_status: request.body?.duplicate_status,
          status: request.body?.status,
          retry_count: 0,
          idempotency_key: "conference-9-3",
          warnings: [],
          metadata: request.body?.metadata || {},
          tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      if (path === "/api/v1/media/collections/9/items/91") {
        return {
          id: 91,
          collection_id: 9,
          ordinal: 3,
          source_url: "https://youtube.com/watch?v=existing",
          duplicate_status: "duplicate_existing",
          status: request.body?.status,
          retry_count: request.body?.retry_count || 0,
          warnings: [],
          metadata: {},
          tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      throw new Error(`Unexpected bgRequest path: ${path}`)
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "existing-talk",
          url: "https://youtube.com/watch?v=existing",
          type: "video",
          playlist: {
            playlistId: "PL-conf",
            playlistTitle: "Conference Batch",
            ordinal: 3,
            normalizedSourceId: "youtube:video:existing",
            duplicateStatus: "duplicate_existing"
          },
          conferenceOverride: {
            selected: true,
            duplicatePolicy: "include_existing",
            title: "Existing Talk"
          }
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      conferenceBatchMetadata: {
        collectionName: "Conference Batch",
        sharedTags: []
      },
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {},
      __quickIngestSessionId: "qi-direct-duplicate-policy"
    } as any)

    expect(mocks.bgUpload).not.toHaveBeenCalled()
    expect(result.results?.[0]).toMatchObject({
      id: "existing-talk",
      status: "ok",
      outcome: "skipped",
      collectionItemId: 91,
      idempotencyKey: "conference-9-3"
    })
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/collections/9/items",
        method: "POST",
        body: expect.objectContaining({
          status: "skipped_existing",
          metadata: expect.objectContaining({
            duplicate_policy: "include_existing"
          })
        })
      })
    )
  })

  it("marks planned conference items as submit_failed when direct job submission fails", async () => {
    mocks.bgUpload.mockRejectedValueOnce(new Error("job submit failed"))
    mocks.bgRequest.mockImplementation(async (request: { path?: string; body?: any }) => {
      const path = String(request?.path || "")
      if (path === "/api/v1/media/collections") {
        return {
          id: 8,
          name: "Conference Batch",
          kind: "conference",
          metadata: {},
          default_tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z",
          items: []
        }
      }
      if (path === "/api/v1/media/collections/8/items") {
        return {
          id: 81,
          collection_id: 8,
          ordinal: 1,
          source_url: request.body?.source_url,
          duplicate_status: "new",
          status: "planned",
          retry_count: 0,
          warnings: [],
          metadata: {},
          tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      if (path === "/api/v1/media/collections/8/items/81") {
        return {
          id: 81,
          collection_id: 8,
          ordinal: 1,
          source_url: "https://youtube.com/watch?v=failed",
          duplicate_status: "new",
          status: request.body?.status,
          error_summary: request.body?.error_summary,
          retry_count: 0,
          warnings: [],
          metadata: {},
          tags: [],
          created_at: "2026-05-01T00:00:00Z",
          updated_at: "2026-05-01T00:00:00Z"
        }
      }
      throw new Error(`Unexpected bgRequest path: ${path}`)
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "failed-talk",
          url: "https://youtube.com/watch?v=failed",
          type: "video",
          conferenceOverride: {
            selected: true,
            title: "Failed Talk"
          }
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      conferenceBatchMetadata: {
        collectionName: "Conference Batch",
        sharedTags: []
      },
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    } as any)

    expect(result.results?.[0]).toMatchObject({
      id: "failed-talk",
      status: "error",
      error: "job submit failed"
    })
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/collections/8/items/81",
        method: "PATCH",
        body: expect.objectContaining({
          status: "submit_failed",
          error_summary: "job submit failed"
        })
      })
    )
  })

  it("returns a direct session ack for mv3 extension pages", async () => {
    mocks.runtimeId = "ext-1"

    const ack = await startQuickIngestSession({
      entries: [
        {
          id: "entry-1",
          url: "https://example.com/article",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(ack.ok).toBe(true)
    expect(ack.sessionId).toMatch(/^qi-direct-/)
  })

  it("returns a direct session ack when runtime ping preflight times out", async () => {
    vi.useFakeTimers()
    mocks.runtimeId = "ext-1"
    mocks.manifestVersion = 2
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))

    const ackPromise = startQuickIngestSession({
      entries: [
        {
          id: "entry-1",
          url: "https://example.com/article",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    await vi.advanceTimersByTimeAsync(401)
    const ack = await ackPromise

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "tldw:ping"
      })
    )
    expect(ack.ok).toBe(true)
    expect(ack.sessionId).toMatch(/^qi-direct-/)
  })

  it("bypasses background batch orchestration for explicit direct sessions", async () => {
    mocks.runtimeId = "ext-1"
    mocks.bgUpload.mockResolvedValue({
      batch_id: "batch-direct-explicit",
      jobs: [{ id: 818 }]
    })
    mocks.bgRequest.mockResolvedValue({
      ok: true,
      data: {
        status: "completed",
        result: { media_id: "m-direct-explicit" }
      }
    })

    const result = await submitQuickIngestBatch({
      entries: [
        {
          id: "entry-direct-explicit",
          url: "https://example.com/direct-explicit",
          type: "document"
        }
      ],
      files: [],
      storeRemote: true,
      processOnly: false,
      __quickIngestSessionId: "qi-direct-explicit",
      common: {
        perform_analysis: true,
        perform_chunking: false,
        overwrite_existing: false
      },
      advancedValues: {}
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST"
      })
    )
    expect(result.results?.[0]).toMatchObject({
      id: "entry-direct-explicit",
      status: "ok"
    })
  })

  it("marks preplanned collection rows stopped before submission while an in-flight request completes", async () => {
    const sessionId = "qi-direct-planned-stop"
    const entries = ["first", "next"].map(id => ({ id, url: `https://example.com/${id}.pdf`, type: "pdf" as const }))
    let itemId = 10
    let accept!: (data: unknown) => void
    mocks.bgUpload.mockImplementationOnce(() => new Promise(resolve => { accept = resolve }))
    mocks.bgRequest.mockImplementation(({ path, method, body }) => {
      if (path === "/api/v1/media/collections") return { id: 7, name: "Talks", kind: "conference", items: [] }
      if (path === "/api/v1/media/collections/7/items") return {
        ...body, id: ++itemId, collection_id: 7, status: "planned", idempotency_key: `planned-${itemId}`,
      }
      if (method === "PATCH") return body
      return method === "POST" ? { ok: true, data: { success: false } }
        : { ok: true, data: { status: "completed", result: { media_id: 51 } } }
    })
    const run = submitQuickIngestBatch({ entries, files: [], storeRemote: true, processOnly: false,
      conferenceBatchMetadata: { collectionName: "Talks", sharedTags: [] }, __quickIngestSessionId: sessionId })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))
    await cancelQuickIngestSession({ sessionId })
    accept({ batch_id: "planned-batch", jobs: [{ id: 51 }] })
    expect((await run).results).toMatchObject([
      { id: "first", status: "ok", mediaId: 51 },
      { id: "next", outcome: "cancelled", collectionItemId: 12, idempotencyKey: "planned-12" },
    ])
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/media/collections/7/items/12", method: "PATCH",
      body: expect.objectContaining({ status: "cancelled", error_summary: "Stopped before submission." }),
    }))
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
  })

  it("does not submit a fallback when an in-flight URL job submission rejects after stopping", async () => {
    let rejectUpload!: (error: Error) => void
    mocks.bgUpload.mockImplementationOnce(() => new Promise((_resolve, reject) => { rejectUpload = reject }))
    mocks.bgUpload.mockResolvedValue({ results: [{ status: "Success", media_id: 999 }] })
    const sessionId = "qi-direct-stop-fallback"
    const run = submitQuickIngestBatch({
      entries: [{ id: "late", url: "https://example.com/book.pdf", type: "pdf" }],
      files: [], storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))
    await cancelQuickIngestSession({ sessionId })
    rejectUpload(Object.assign(new Error("Concurrent job limit reached"), { status: 429 }))
    expect((await run).results).toMatchObject([{ id: "late", outcome: "submit_failed" }])
    expect(mocks.bgUpload).toHaveBeenCalledTimes(1)
  })

  it("publishes a late URL job id before its stop response and retains the eventual completion", async () => {
    let acceptUpload!: (data: unknown) => void
    mocks.bgUpload.mockImplementation(() => new Promise(resolve => { acceptUpload = resolve }))
    let rejectStop!: (response: unknown) => void
    const onTrackingMetadata = vi.fn()
    mocks.bgRequest.mockImplementation(({ method }) => method === "POST"
      ? new Promise(resolve => { rejectStop = resolve })
      : { ok: true, data: { status: "completed", result: { media_id: 61 } } })
    const sessionId = "qi-direct-late-ack"
    const run = submitQuickIngestBatch({
      entries: [{ id: "late", url: "https://example.com/book.pdf", type: "pdf" }],
      files: [], onTrackingMetadata, storeRemote: true, processOnly: false, __quickIngestSessionId: sessionId,
    })
    await vi.waitFor(() => expect(mocks.bgUpload).toHaveBeenCalledTimes(1))
    await cancelQuickIngestSession({ sessionId })
    acceptUpload({ batch_id: "late-ack", jobs: [{ id: 61 }] })
    await vi.waitFor(() => expect(onTrackingMetadata).toHaveBeenCalledWith(expect.objectContaining({ jobIds: [61] })))
    rejectStop({ ok: false, status: 503 })
    expect((await run).results).toMatchObject([{ id: "late", status: "ok", mediaId: 61 }])
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ method: "POST", path: expect.stringContaining("batch_id=late-ack") }))
  })

  it.each([{ ok: false, status: 503 }, { ok: true, data: { success: false, failed: 1 } }, { ok: true }])("reports rejected, partial or malformed cancellation responses", async (response) => {
    mocks.bgRequest.mockResolvedValue(response)
    await expect(cancelQuickIngestSession({ sessionId: "qi-direct-restore", batchIds: ["batch-a"] })).resolves.toEqual({ ok: false })
  })

  it("cancels direct sessions without routing through background session runtime", async () => {
    mocks.runtimeId = "ext-1"
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { success: true } })

    const response = await cancelQuickIngestSession({
      sessionId: "qi-direct-active",
      reason: "user_cancelled",
      tracking: {
        mode: "webui-direct",
        batchIds: ["batch-direct-cancel"],
        batchId: "batch-direct-cancel"
      }
    } as any)

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining("batch_id=batch-direct-cancel"),
        method: "POST",
        preferDirect: true
      })
    )
    expect(response).toEqual({ ok: true })
  })

  it("sends explicit cancel message with session id", async () => {
    mocks.runtimeId = "ext-1"
    mocks.manifestVersion = 2
    mocks.sendMessage.mockResolvedValueOnce({ ok: true }).mockResolvedValueOnce({
      ok: true
    })

    const response = await cancelQuickIngestSession({
      sessionId: "qi-session-123",
      reason: "user_cancelled"
    })

    expect(mocks.sendMessage).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        type: "tldw:ping"
      })
    )
    expect(mocks.sendMessage).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        type: "tldw:quick-ingest/cancel",
        payload: {
          requestScope,
          sessionId: "qi-session-123",
          reason: "user_cancelled"
        }
      })
    )
    expect(response).toEqual({ ok: true })
  })

  it("cancels persisted direct batches after refresh using tracking metadata", async () => {
    mocks.bgRequest.mockResolvedValue({ ok: true, data: { success: true } })
    const response = await cancelQuickIngestSession({
      sessionId: "qi-direct-restored",
      reason: "user_cancelled",
      tracking: {
        mode: "webui-direct",
        batchIds: ["batch-restore-1", "batch-restore-2"],
        batchId: "batch-restore-2"
      }
    } as any)

    expect(response).toEqual({ ok: true })
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining("batch_id=batch-restore-1"),
        method: "POST",
        preferDirect: true
      })
    )
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining("batch_id=batch-restore-2"),
        method: "POST",
        preferDirect: true
      })
    )
  })
})
