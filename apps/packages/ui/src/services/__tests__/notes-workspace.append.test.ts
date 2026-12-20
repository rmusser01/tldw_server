import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({ bgRequest: vi.fn() }))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

import { appendToNote } from "@/services/notes-workspace"

const note = (content: string, version: number) => ({ id: "n1", title: "Reading", content, version })
const conflict = () => Object.assign(new Error("Version mismatch"), { status: 409 })
const puts = () => mocks.bgRequest.mock.calls.map((c) => c[0]).filter((r) => r.method === "PUT")

describe("appendToNote", () => {
  beforeEach(() => mocks.bgRequest.mockReset())

  it("appends below the existing content with the note's version", async () => {
    mocks.bgRequest.mockResolvedValueOnce(note("Old", 3)).mockResolvedValueOnce({})
    await expect(appendToNote("n1", "> q")).resolves.toEqual({ id: "n1", title: "Reading" })
    expect(puts()).toEqual([
      expect.objectContaining({
        path: "/api/v1/notes/n1",
        body: { content: "Old\n\n> q" },
        headers: { "expected-version": "3" }
      })
    ])
  })

  it("writes just the excerpt into an empty note", async () => {
    mocks.bgRequest.mockResolvedValueOnce(note("", 1)).mockResolvedValueOnce({})
    await appendToNote("n1", "> q")
    expect(puts()[0].body).toEqual({ content: "> q" })
  })

  it("re-reads once after a conflict and retries on the newer content", async () => {
    mocks.bgRequest
      .mockResolvedValueOnce(note("Old", 3))
      .mockRejectedValueOnce(conflict())
      .mockResolvedValueOnce(note("Newer", 4))
      .mockResolvedValueOnce({})
    await appendToNote("n1", "> q")
    expect(puts()[1]).toEqual(
      expect.objectContaining({ body: { content: "Newer\n\n> q" }, headers: { "expected-version": "4" } })
    )
  })

  it("rejects after a second conflict", async () => {
    mocks.bgRequest
      .mockResolvedValueOnce(note("Old", 3))
      .mockRejectedValueOnce(conflict())
      .mockResolvedValueOnce(note("Newer", 4))
      .mockRejectedValueOnce(conflict())
    await expect(appendToNote("n1", "> q")).rejects.toThrow("Version mismatch")
    expect(puts()).toHaveLength(2)
  })

  it("never writes when the read fails or the note has no version", async () => {
    mocks.bgRequest.mockRejectedValueOnce(new Error("offline"))
    await expect(appendToNote("n1", "> q")).rejects.toThrow("offline")
    mocks.bgRequest.mockResolvedValueOnce({ id: "n1", title: "Reading", content: "Old" })
    await expect(appendToNote("n1", "> q")).rejects.toThrow(/no version/)
    expect(puts()).toHaveLength(0)
  })
})
