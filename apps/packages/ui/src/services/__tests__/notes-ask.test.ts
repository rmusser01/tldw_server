import { beforeEach, describe, expect, it, vi } from "vitest"

const { ragSearch, getCurrentUser, getConfig } = vi.hoisted(() => ({
  ragSearch: vi.fn(),
  getCurrentUser: vi.fn(),
  getConfig: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { ragSearch, getConfig } }))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: { getCurrentUser } }))

import { askNotes, formatAskInsert } from "../notes-ask"

const reply = {
  generated_answer: "Ferns need shade [1].",
  documents: [{ id: "c1", content: "…", metadata: { note_id: "n2", title: "Ferns" } }]
}

const serverConfig = {
  serverUrl: "https://notes.example.test",
  authMode: "multi-user" as const,
  accessToken: "token-a"
}

describe("askNotes", () => {
  beforeEach(() => {
    ragSearch.mockReset().mockResolvedValue(reply)
    getCurrentUser.mockReset().mockResolvedValue({ id: 1, is_active: true })
    getConfig.mockReset().mockResolvedValue(serverConfig)
  })

  it("scopes a note question to that note and asks for a generated, cited answer", async () => {
    await askNotes("Light?", { kind: "note", noteId: "n1" })
    const [query, options] = ragSearch.mock.calls[0]
    expect(query).toBe("Light?")
    expect(options).toMatchObject({ sources: ["notes"], include_note_ids: ["n1"], enable_generation: true })
  })

  // F2: with generation on, the backend's clarification gate answers "this note"
  // questions with a canned "Could you clarify…", which Insert would put in the note.
  it.each([
    ["this note", { kind: "note", noteId: "n1" } as const],
    ["all notes", { kind: "all" } as const]
  ])("turns off the pre-retrieval clarification gate for %s", async (_name, scope) => {
    await askNotes("What does this note say about pumps?", scope)
    expect(ragSearch.mock.calls[0][1]).toMatchObject({ enable_pre_retrieval_clarification: false })
  })

  it("sends no note filter for all notes", async () => {
    await askNotes("Light?", { kind: "all" })
    expect(ragSearch.mock.calls[0][1]).not.toHaveProperty("include_note_ids")
  })

  it("passes the abort signal on", async () => {
    const { signal } = new AbortController()
    await askNotes("Light?", { kind: "all" }, { signal })
    expect(ragSearch.mock.calls[0][1].signal).toBe(signal)
  })

  it("returns the answer and its sources", async () => {
    await expect(askNotes("Light?", { kind: "all" })).resolves.toEqual({
      answer: "Ferns need shade [1].",
      sources: [{ index: 1, noteId: "n2", title: "Ferns", excerpt: "…" }]
    })
  })

  it("lists only cited sources and drops a citation past the results", async () => {
    ragSearch.mockResolvedValueOnce({
      generated_answer: "Ferns [3], moss [1], ghost [9].",
      documents: [
        { id: "c1", content: "a", metadata: { note_id: "n1", title: "One" } },
        { id: "c2", content: "b", metadata: { note_id: "n2", title: "Two" } },
        { id: "c3", content: "c", metadata: { note_id: "n3", title: "Three" } }
      ]
    })
    const { sources } = await askNotes("Light?", { kind: "all" })
    expect(sources.map((source) => [source.index, source.noteId])).toEqual([[3, "n3"], [1, "n1"]])
  })

  it("rejects when the search rejects, or comes back empty", async () => {
    ragSearch.mockRejectedValueOnce(new Error("boom"))
    await expect(askNotes("Light?", { kind: "all" })).rejects.toThrow("boom")
    ragSearch.mockResolvedValueOnce({ documents: [] })
    await expect(askNotes("Light?", { kind: "all" })).rejects.toMatchObject({ code: "no_answer" })
  })

  it("drops the answer when the account changed meanwhile", async () => {
    getCurrentUser
      .mockResolvedValueOnce({ id: 1, is_active: true })
      .mockResolvedValueOnce({ id: 2, is_active: true })
    await expect(askNotes("Light?", { kind: "all" })).rejects.toMatchObject({ name: "AbortError" })
  })

  it("drops the answer when the server changed meanwhile", async () => {
    getConfig
      .mockResolvedValueOnce(serverConfig)
      .mockResolvedValueOnce({ ...serverConfig, serverUrl: "https://other.example.test" })
    await expect(askNotes("Light?", { kind: "all" })).rejects.toMatchObject({ name: "AbortError" })
  })

  // M7: pinned like the wikilink lookups, so the answer comes from the account that asked.
  it("pins the search to the server and account it started with", async () => {
    await askNotes("Light?", { kind: "all" })
    expect(ragSearch.mock.calls[0][1].requestScope).toEqual({
      config: expect.objectContaining({ serverUrl: "https://notes.example.test", authMode: "multi-user" }),
      userId: 1
    })
  })

  // #64: a failed account check must surface, not drop a good answer as if aborted.
  it.each([
    ["before the search", () => getCurrentUser.mockRejectedValueOnce(new Error("offline"))],
    ["after the search", () =>
      getCurrentUser.mockResolvedValueOnce({ id: 1, is_active: true }).mockRejectedValueOnce(new Error("offline"))]
  ])("reports a failed account check %s", async (_when, arrange) => {
    arrange()
    await expect(askNotes("Light?", { kind: "all" })).rejects.toMatchObject({ code: "owner_check_failed" })
  })
})

describe("formatAskInsert", () => {
  const sources = [
    { index: 1, noteId: "n2", title: "Ferns", excerpt: "" },
    { index: 2, noteId: "n1", title: "Self", excerpt: "" },
    { index: 3, noteId: null, title: "Web", excerpt: "" }
  ]
  it("quotes the question, then the answer, then links to other notes", () => {
    expect(formatAskInsert("Light?", "Ferns need shade [1].", sources, "n1")).toBe(
      "**Q:** Light?\n\nFerns need shade [1].\n\nSources: [1] [[id:n2]]"
    )
  })
  it("leaves out Sources when none remain", () => {
    expect(formatAskInsert("Light?", "Yes.", sources.slice(1), "n1")).toBe("**Q:** Light?\n\nYes.")
  })
})
