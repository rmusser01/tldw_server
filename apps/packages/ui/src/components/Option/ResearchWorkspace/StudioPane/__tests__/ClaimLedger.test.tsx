import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { describe, expect, it, vi } from "vitest"
import { workspaceArtifactDraftPayload, readWorkspaceArtifactClientPayload } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact, WorkspaceSource } from "@/types/workspace"
import { EvidenceDrawer } from "../../EvidenceDrawer"
import { ClaimLedger } from "../ClaimLedger"

const account = vi.hoisted(() => ({ key: "owner" as string | undefined }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => {
    if (!account.key) throw new Error("The account scope is unresolved")
    return { scopeKey: account.key }
  }
}))
const preview = vi.hoisted(() => vi.fn())
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { getWorkspaceSourcePreview: preview }
}))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string, params?: Record<string, number>) =>
  fallback.replace(/{{(\w+)}}/g, (_, key) => String(params?.[key])) }) }))

const source: WorkspaceSource = {
  id: "source-1", mediaId: 42, type: "document", title: "Study", addedAt: new Date()
}
const values = Array.from({ length: 12 }, (_, i) => i < 2 ? "13%" : String(i))
const content = ["| Output |", "| --- |", ...values.map(v => "| " + v + " |")].join("\n")
const claims = values.slice(0, 10).map((v, i) => ({
  claim_id: "c" + i, claim_text: "Output: " + v, status: i === 0 ? "contested" : "verified",
  evidence: [{ doc_id: "media:42", snippet: "Private passage" }]
}))
const report = {
  verdict: "needs_revision", report: { claims },
  unitResults: claims.map((c, i) => ({ unit_id: "data_table:row:" + (i + 1), claim_ids: [c.claim_id] }))
}
const artifact: GeneratedArtifact = {
  id: "table", title: "Study", type: "data_table", content, status: "completed", createdAt: new Date(),
  data: { claimVerification: report, sourceMediaIds: [42] }
}

function open(saved = artifact, sources = [source]) {
  const jump = vi.fn()
  render(<MemoryRouter><ClaimLedger artifact={saved} sources={sources} workspaceId="w" onJump={jump} /></MemoryRouter>)
  return jump
}

describe("read-only ledger", () => {
  it("reopens native saved claims and preserves row numbers and totals when filtering repeated text", () => {
    const serialized = JSON.parse(JSON.stringify(workspaceArtifactDraftPayload(artifact)))
    const jump = open({ ...artifact, data: undefined, ...readWorkspaceArtifactClientPayload(serialized.version_metadata) })
    expect(screen.getAllByText("Output: 13%")).toHaveLength(2)
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "13%" } })
    fireEvent.change(screen.getByLabelText("Filter by result"), { target: { value: "verified" } })
    expect(screen.getByText(/10 of 12 rows checked/)).toBeVisible()
    expect(screen.getAllByText("Output: 13%")).toHaveLength(1)
    fireEvent.click(screen.getByRole("button", { name: "Row 2" }))
    expect(jump).toHaveBeenCalledWith(2)
  })

  it("filters omitted and mismatched checks without changing the denominator", () => {
    open({ ...artifact, content: content.replace("13%", "31%") })
    fireEvent.change(screen.getByLabelText("Filter by issue"), { target: { value: "missing" } })
    expect(screen.getByText("2 of 12 entries")).toBeVisible()
    expect(screen.getByText(/9 of 12 rows checked/)).toBeVisible()
    fireEvent.change(screen.getByLabelText("Filter by issue"), { target: { value: "mismatch" } })
    expect(screen.getByText("1 of 12 entries")).toBeVisible()
    expect(screen.getByText("Output: 13%")).toBeVisible()
  })

  it("withholds a link when checked text differs from the displayed row", () => {
    open({ ...artifact, content: content.replace("13%", "31%") })
    expect(screen.queryByRole("button", { name: "Row 1" })).toBeNull()
    expect(screen.getByText(/9 of 12 rows checked/)).toBeVisible()
  })

  it("never displays stored snippets when the source is missing", () => {
    open(artifact, [])
    expect(screen.queryByText("Private passage")).toBeNull()
    expect(screen.queryByRole("button", { name: "Study" })).toBeNull()
  })

  it("opens authorized workspace evidence without write controls", async () => {
    preview.mockResolvedValueOnce({
      workspace_id: "w", source_id: source.id, media_id: 42, content_available: true,
      snippets: [{ source_id: source.id, media_id: 42, text: "A Private passage in context", chunk_index: 3 }]
    })
    open()
    fireEvent.click(screen.getAllByRole("button", { name: "Study" })[0])
    const drawer = within(await screen.findByTestId("workspace-evidence-drawer"))
    expect(await drawer.findByText("Private passage")).toBeVisible()
    expect(drawer.getByText(/A Private passage in context/)).toBeVisible()
    expect(drawer.queryByText("Save highlight")).toBeNull()
  })

  it("explains unmatched passages and returns focus to the source on close", async () => {
    preview.mockResolvedValueOnce({
      workspace_id: "w", source_id: source.id, media_id: 42, content_available: true,
      snippets: [{ source_id: source.id, media_id: 42, text: "Other text", chunk_index: 0 }]
    })
    open()
    const button = screen.getAllByRole("button", { name: "Study" })[0]
    fireEvent.click(button)
    expect(await screen.findByText("The passage is not in the part of the source shown here.")).toBeVisible()
    expect(screen.queryByText("Private passage")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /close/i }))
    expect(button).toHaveFocus()
  })

  it("does not fetch evidence after an account change", async () => {
    preview.mockClear()
    render(<MemoryRouter><ClaimLedger artifact={artifact} sources={[source]}
      workspaceId="w" scopeKey="previous-account" /></MemoryRouter>)
    fireEvent.click(screen.getAllByRole("button", { name: "Study" })[0])
    expect(await screen.findByText("Source preview unavailable")).toBeVisible()
    expect(preview).not.toHaveBeenCalled()
  })

  it("withholds excerpts when the preview belongs to a different workspace", async () => {
    preview.mockResolvedValueOnce({
      workspace_id: "other", source_id: source.id, media_id: 42, content_available: true,
      snippets: [{ source_id: source.id, media_id: 42, text: "Foreign passage" }]
    })
    open()
    fireEvent.click(screen.getAllByRole("button", { name: "Study" })[0])
    expect(await screen.findByText("Source preview unavailable")).toBeVisible()
    expect(screen.queryByText("Foreign passage")).toBeNull()
  })

  it("does not recover a denied excerpt from the cached report", async () => {
    preview.mockRejectedValueOnce(new Error("Forbidden"))
    open()
    fireEvent.click(screen.getAllByRole("button", { name: "Study" })[0])
    expect(await screen.findByText("Source preview unavailable")).toBeVisible()
    expect(screen.queryByText("Private passage")).toBeNull()
  })
})

describe("more context in the source drawer", () => {
  const answer = { workspace_id: "w", source_id: source.id, media_id: 42, content_available: true,
    snippets: [{ source_id: source.id, media_id: 42, text: "Opening pages", chunk_index: 0 }] }
  const openDrawer = async () => {
    preview.mockReset().mockImplementation(async (_w, _s, query: { max_chars: number; chunk_limit: number }) => {
      if (query.max_chars > 12000 || query.chunk_limit > 10) throw Object.assign(new Error("No"), { status: 422 })
      return answer
    })
    open()
    fireEvent.click(screen.getAllByRole("button", { name: "Study" })[0])
    const drawer = within(await screen.findByTestId("workspace-evidence-drawer"))
    await drawer.findByText("Opening pages")
    return { drawer, expand: drawer.getByRole("button", { name: "Expand context" }) }
  }

  it("never asks for more than the server allows, and stops offering more", async () => {
    const { drawer, expand } = await openDrawer()
    for (let i = 2; i < 5; i++) {
      fireEvent.click(expand)
      expect(drawer.getByText("Opening pages")).toBeVisible()
      await waitFor(() => expect(preview).toHaveBeenCalledTimes(i))
    }
    expect(expand).toBeDisabled()
    expect(await drawer.findByText("Opening pages")).toBeVisible()
    expect(preview.mock.lastCall?.[2]).toMatchObject({ max_chars: 12000, chunk_limit: 10 })
  })

  it("keeps the text when a larger part does not arrive, and tries the same part again", async () => {
    const { drawer, expand } = await openDrawer()
    preview.mockRejectedValueOnce(Object.assign(new Error("Busy"), { status: 502 }))
    fireEvent.click(expand)
    expect(await drawer.findByText("More of the source could not be loaded. Try again.")).toBeVisible()
    expect(drawer.getByText("Opening pages")).toBeVisible()
    fireEvent.click(expand)
    await waitFor(() => expect(preview).toHaveBeenCalledTimes(3))
    expect(preview.mock.calls[2][2]).toEqual(preview.mock.calls[1][2])
    await waitFor(() => expect(drawer.queryByText(/could not be loaded/)).toBeNull())
  })

  it("takes the text away when access is lost", async () => {
    const { drawer, expand } = await openDrawer()
    preview.mockRejectedValueOnce(Object.assign(new Error("Forbidden"), { status: 403 }))
    fireEvent.click(expand)
    expect(await drawer.findByText("Source preview unavailable")).toBeVisible()
    expect(drawer.queryByText("Opening pages")).toBeNull()
  })

  const target = { mediaId: 42, sourceId: source.id, title: "Study", excerpt: "Opening", start: 9000 }
  const direct = async () => {
    preview.mockReset().mockResolvedValue(answer)
    render(<MemoryRouter><EvidenceDrawer open target={target} matchedSource={source} workspaceId="w"
      workspaceTag={null} workspaceOnly expectedScopeKey="owner" onClose={vi.fn()} /></MemoryRouter>)
    await screen.findByText("Opening pages")
    return screen.getByRole("button", { name: "Expand context" })
  }

  it.each(["other", undefined])("takes the text away when the account is now %s", async (key) => {
    const expand = await direct()
    account.key = key
    try {
      fireEvent.click(expand)
      expect(await screen.findByText("Source preview unavailable")).toBeVisible()
      expect(screen.queryByText("Opening pages")).toBeNull()
      expect(screen.queryByText(/could not be loaded/)).toBeNull()
    } finally {
      account.key = "owner"
    }
  })

  it("stops at the longest text for a known place, without a press that changes nothing", async () => {
    const expand = await direct()
    for (let i = 2; !expand.hasAttribute("disabled") && i < 9; i++) {
      fireEvent.click(expand)
      await waitFor(() => expect(preview).toHaveBeenCalledTimes(i))
      await act(async () => {})
    }
    const sizes = preview.mock.calls.map(([, , query]) => query.max_chars)
    expect(sizes).toEqual([5400, 10800, 12000])
  })
})
