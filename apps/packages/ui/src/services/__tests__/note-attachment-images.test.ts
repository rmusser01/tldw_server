import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mockBgRequest = vi.hoisted(() => vi.fn())

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

import {
  NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS,
  acquireNoteAttachmentObjectUrl,
  clearNoteAttachmentObjectUrlCache,
  parseNoteAttachmentPath,
  releaseNoteAttachmentObjectUrl
} from "@/services/note-attachment-images"

describe("parseNoteAttachmentPath", () => {
  it.each([
    "/api/v1/notes/22/attachments/diagram.png",
    "/api/v1/notes/abc-uuid/attachments/screenshot-20261211-143022.png",
    "/api/v1/notes/22/attachments/my%20shot.png",
    "/api/v1/notes/22/attachments/a.png?dataset_id=ds-1"
  ])("accepts %s", (src) => {
    expect(parseNoteAttachmentPath(src)).toBe(src)
  })

  it.each([
    "https://evil.test/api/v1/notes/22/attachments/a.png",
    "//evil.test/api/v1/notes/22/attachments/a.png",
    "/api/v1/users/me",
    "/api/v1/notes/22/attachments/",
    "/api/v1/notes/22/attachments/a.png/extra",
    "/api/v1/notes/../attachments/a.png",
    "/api/v1/notes/22/attachments/..",
    "/api/v1/notes/22/attachments/%2e%2e",
    "/api/v1/notes/22/attachments/..%2F..%2Fusers",
    "/api/v1/notes/22/attachments/a%5Cb.png",
    "/api/v1/notes/22/attachments/a.png?other=1",
    "/api/v1/notes/22/attachments/a.png#x",
    "/api/v1/notes/22/attachments/%E0%A4%A"
  ])("rejects %s", (src) => {
    expect(parseNoteAttachmentPath(src)).toBeNull()
  })
})

describe("note attachment object URL cache", () => {
  const acquire = acquireNoteAttachmentObjectUrl
  const release = releaseNoteAttachmentObjectUrl
  const P = "/api/v1/notes/22/attachments/a.png"
  let urlCounter = 0

  beforeEach(() => {
    vi.useFakeTimers()
    clearNoteAttachmentObjectUrlCache()
    mockBgRequest.mockReset()
    mockBgRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: new ArrayBuffer(3),
      headers: { "content-type": "image/png" }
    })
    urlCounter = 0
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => `blob:${++urlCounter}`)
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
  })

  afterEach(() => {
    clearNoteAttachmentObjectUrlCache()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it("fetches once per path with GET + arrayBuffer", async () => {
    const [a, b] = await Promise.all([acquire(P), acquire(P)])
    expect(a).toBe(b)
    expect(mockBgRequest).toHaveBeenCalledTimes(1)
    expect(mockBgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: P,
        method: "GET",
        responseType: "arrayBuffer",
        returnResponse: true
      })
    )
  })

  it("re-acquire within grace period reuses the URL", async () => {
    const url = await acquire(P)
    release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS - 1)
    expect(await acquire(P)).toBe(url)
    expect(mockBgRequest).toHaveBeenCalledTimes(1)
    expect(URL.revokeObjectURL).not.toHaveBeenCalled()
  })

  it("revokes after the grace period once unreferenced", async () => {
    const url = await acquire(P)
    release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
    expect(URL.revokeObjectURL).toHaveBeenCalledWith(url)
  })

  it("does not refetch a failed image that remounts within the grace period", async () => {
    // The notes preview remounts its images on every keystroke.
    mockBgRequest.mockResolvedValueOnce({ ok: false, status: 404, error: "Attachment not found" })
    await expect(acquire(P)).rejects.toThrow("Attachment not found")
    release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS - 1)
    await expect(acquire(P)).rejects.toThrow("Attachment not found")
    expect(mockBgRequest).toHaveBeenCalledTimes(1)
  })

  it("tries a failed image again once it has been off screen for the grace period", async () => {
    mockBgRequest.mockResolvedValueOnce({ ok: false, status: 404, error: "Attachment not found" })
    await expect(acquire(P)).rejects.toThrow("Attachment not found")
    release(P)
    vi.advanceTimersByTime(NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
    await acquire(P)
    expect(mockBgRequest).toHaveBeenCalledTimes(2)
  })

  it("gives an SVG a data: URL, so opening it in a tab does not run it as this app's page", async () => {
    vi.useRealTimers()
    mockBgRequest.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: new TextEncoder().encode('<svg xmlns="http://www.w3.org/2000/svg"/>').buffer,
      headers: { "content-type": "image/svg+xml; charset=utf-8" }
    })
    const url = await acquire("/api/v1/notes/22/attachments/d.svg")
    expect(url).toMatch(/^data:image\/svg\+xml/)
    expect(URL.createObjectURL).not.toHaveBeenCalled()
  })

  it("refuses paths the matcher rejects without calling bgRequest", async () => {
    await expect(acquire("/api/v1/users/me")).rejects.toThrow()
    expect(mockBgRequest).not.toHaveBeenCalled()
  })
})
