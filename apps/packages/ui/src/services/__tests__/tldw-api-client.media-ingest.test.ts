import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  bgUpload: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args),
  bgUpload: (...args: unknown[]) => mocks.bgUpload(...args),
  bgStream: vi.fn()
}))

vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: vi.fn(async () => null),
    set: vi.fn(async () => undefined),
    remove: vi.fn(async () => undefined)
  }),
  safeStorageSerde: {
    serialize: (value: unknown) => value,
    deserialize: (value: unknown) => value
  }
}))

import { TldwApiClient } from "@/services/tldw/TldwApiClient"

describe("TldwApiClient media ingest contract", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("uses multipart /media/add fields inferred from URL", async () => {
    mocks.bgUpload.mockResolvedValue({ results: [] })

    const client = new TldwApiClient()
    await client.addMedia("https://example.com/article")

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/add",
        method: "POST",
        fields: expect.objectContaining({
          media_type: "document",
          urls: ["https://example.com/article"]
        })
      })
    )
  })

  it("infers video media_type for youtube URLs", async () => {
    mocks.bgUpload.mockResolvedValue({ results: [] })

    const client = new TldwApiClient()
    await client.addMedia("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        fields: expect.objectContaining({
          media_type: "video",
          urls: ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
        })
      })
    )
  })

  it("keeps explicit media_type overrides", async () => {
    mocks.bgUpload.mockResolvedValue({ results: [] })

    const client = new TldwApiClient()
    await client.addMedia("https://example.com/file.mp4", {
      media_type: "audio"
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        fields: expect.objectContaining({
          media_type: "audio",
          urls: ["https://example.com/file.mp4"]
        })
      })
    )
  })

  it("forwards timeout and ingest options with urls list", async () => {
    mocks.bgUpload.mockResolvedValue({ results: [] })

    const client = new TldwApiClient()
    await client.addMedia("https://example.com/video.mp4", {
      timeoutMs: 45000,
      perform_analysis: false,
      perform_chunking: true,
      overwrite_existing: false
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        timeoutMs: 45000,
        fields: expect.objectContaining({
          media_type: "video",
          urls: ["https://example.com/video.mp4"],
          perform_analysis: false,
          perform_chunking: true,
          overwrite_existing: false
        })
      })
    )
  })

  it("keeps request-scope controls out of multipart fields", async () => {
    mocks.bgUpload.mockResolvedValue({ results: [] })
    const controller = new AbortController()
    const requestScope = {
      config: {
        serverUrl: "https://api.example.test",
        authMode: "multi-user" as const,
        authSource: "manual" as const
      },
      userId: 42
    }

    const client = new TldwApiClient()
    await client.addMedia("https://example.com/article", {
      perform_analysis: false,
      requestScope,
      signal: controller.signal
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith({
      path: "/api/v1/media/add",
      method: "POST",
      fields: {
        media_type: "document",
        perform_analysis: false,
        urls: ["https://example.com/article"]
      },
      timeoutMs: undefined,
      abortSignal: controller.signal,
      headers: { "X-TLDW-Expected-User-ID": "42" },
      servicePromptConfig: {
        ...requestScope.config,
        expectedUserId: 42
      }
    })
  })

  it("submits media ingest jobs via multipart fields", async () => {
    mocks.bgUpload.mockResolvedValue({ batch_id: "batch-1", jobs: [] })

    const client = new TldwApiClient()
    await client.submitMediaIngestJobs({
      media_type: "video",
      urls: ["https://example.com/video.mp4"],
      perform_analysis: true,
      timeoutMs: 120000
    })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        timeoutMs: 120000,
        fields: expect.objectContaining({
          media_type: "video",
          urls: ["https://example.com/video.mp4"],
          perform_analysis: true
        })
      })
    )
  })

  it("fetches ingest job detail and batch list endpoints", async () => {
    mocks.bgRequest.mockResolvedValueOnce({ id: 12, status: "queued" })
    mocks.bgRequest.mockResolvedValueOnce({ batch_id: "b1", jobs: [] })

    const client = new TldwApiClient()
    await client.getMediaIngestJob(12)
    await client.listMediaIngestJobs({ batch_id: "b1", limit: 25 })

    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs/12",
        method: "GET"
      })
    )
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/media/ingest/jobs?batch_id=b1&limit=25",
        method: "GET"
      })
    )
  })

  it("preflights playlist URLs through the metadata-only media endpoint", async () => {
    mocks.bgRequest.mockResolvedValue({ playlist_id: "PLtest", items: [] })

    const client = new TldwApiClient()
    await client.preflightPlaylist({
      url: "https://www.youtube.com/playlist?list=PLtest",
      max_items: 34
    })

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/playlists/preflight",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: {
          url: "https://www.youtube.com/playlist?list=PLtest",
          max_items: 34
        }
      })
    )
  })

  it("routes chat document upload preflight and drafts through media endpoints", async () => {
    mocks.bgRequest
      .mockResolvedValueOnce({ files: [] })
      .mockResolvedValueOnce({
        draft_id: "draft-1",
        expires_at: "2026-07-09T00:00:00Z"
      })
      .mockResolvedValueOnce({ draft_id: "draft-1", payload: {} })
      .mockResolvedValueOnce(undefined)

    const client = new TldwApiClient()
    await client.preflightDocumentUpload({
      files: [
        {
          client_id: "file-1",
          filename: "notes.md",
          mime_type: "text/markdown",
          size_bytes: 12
        }
      ]
    })
    await client.createDocumentUploadDraft({ files: [{ id: "file-1" }] })
    await client.getDocumentUploadDraft("draft-1")
    await client.deleteDocumentUploadDraft("draft-1")

    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/media/document-upload/preflight",
        method: "POST"
      })
    )
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/media/document-upload/drafts",
        method: "POST"
      })
    )
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      3,
      expect.objectContaining({
        path: "/api/v1/media/document-upload/drafts/draft-1",
        method: "GET"
      })
    )
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(
      4,
      expect.objectContaining({
        path: "/api/v1/media/document-upload/drafts/draft-1",
        method: "DELETE"
      })
    )
  })

  it("sends server-side playlist preflight timeout derived from timeoutMs", async () => {
    mocks.bgRequest.mockResolvedValue({ playlist_id: "PLtest", items: [] })

    const client = new TldwApiClient()
    await client.preflightPlaylist({
      url: "https://www.youtube.com/playlist?list=PLtest",
      maxItems: 34,
      timeoutMs: 120000
    })

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/playlists/preflight",
        method: "POST",
        body: {
          url: "https://www.youtube.com/playlist?list=PLtest",
          max_items: 34,
          timeout_seconds: 60
        },
        timeoutMs: 120000
      })
    )
  })

  it("uploads character imports using binary payloads", async () => {
    mocks.bgUpload.mockResolvedValue({
      id: 123,
      name: "Imported Character",
      message: "Character imported successfully"
    })

    const client = new TldwApiClient()
    ;(client as any).ensureConfigForRequest = vi.fn(async () => ({ ok: true }))
    const rawBuffer = new Uint8Array([0x89, 0x50, 0x4e, 0x47]).buffer
    const file = {
      name: "card.png",
      type: "image/png",
      arrayBuffer: vi.fn(async () => rawBuffer)
    } as unknown as File

    await client.importCharacterFile(file, { allowImageOnly: true, requestScope: { config: { serverUrl: "https://example.com", authMode: "multi-user" }, userId: "7" } })

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/characters/import",
        method: "POST",
        fileFieldName: "character_file",
        fields: { allow_image_only: true },
        servicePromptConfig: expect.objectContaining({ expectedUserId: "7" }),
        file: expect.objectContaining({
          name: "card.png",
          type: "image/png"
        })
      })
    )

    const callArg = mocks.bgUpload.mock.calls[0][0] as {
      file?: { data?: unknown }
    }
    expect(callArg.file?.data).toBe(rawBuffer)
    expect(Array.isArray(callArg.file?.data)).toBe(false)
  })

  it("uploads yaml character imports through the same endpoint contract", async () => {
    mocks.bgUpload.mockResolvedValue({
      id: 124,
      name: "Imported YAML Character",
      message: "Character imported successfully"
    })

    const client = new TldwApiClient()
    ;(client as any).ensureConfigForRequest = vi.fn(async () => ({ ok: true }))
    const rawBuffer = new TextEncoder().encode("name: YAML Client Test").buffer
    const file = {
      name: "card.yaml",
      type: "text/yaml",
      arrayBuffer: vi.fn(async () => rawBuffer)
    } as unknown as File

    await client.importCharacterFile(file)

    expect(mocks.bgUpload).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/characters/import",
        method: "POST",
        fileFieldName: "character_file",
        file: expect.objectContaining({
          name: "card.yaml",
          type: "text/yaml"
        })
      })
    )

    const callArg = mocks.bgUpload.mock.calls.at(-1)?.[0] as {
      fields?: Record<string, unknown>
    }
    expect(callArg.fields).toBeUndefined()
  })
})
