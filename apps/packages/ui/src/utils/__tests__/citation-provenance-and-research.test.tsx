import React from "react"
import { render, screen, fireEvent } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { formatDocs } from "@/utils/format-docs"
import {
  buildCitationProvenanceBundle,
  verifyCitationProvenanceEntries
} from "@/utils/citation-provenance"
import { MessageSource } from "@/components/Common/Playground/MessageSource"
import { ResearchRunStatusStack } from "@/components/Option/Playground/ResearchRunStatusStack"
import { tldwClient } from "@/services/tldw/TldwApiClient"

describe("X06 Grounded Citations & X09 Research Handoff Continuity", () => {
  it("formatDocs preserves provenance attributes when metadata provides them", () => {
    const out = formatDocs([
      {
        pageContent: "Exact quote",
        metadata: { source_id: "media-42", chunk_id: "ch-7", revision_id: "rev-3" }
      }
    ])
    expect(out).toBe(
      "<doc id='0' source_id='media-42' chunk_id='ch-7' revision='rev-3'>Source [1]. Page location unavailable\nExact quote</doc>"
    )
    expect(formatDocs([{ pageContent: "Plain", metadata: {} }])).toBe(
      "<doc id='0'>Source [1]. Page location unavailable\nPlain</doc>"
    )
    // Strips quotes, angle brackets, and newlines from attributes (Minor #4)
    expect(
      formatDocs([
        {
          pageContent: "Safe body",
          metadata: {
            source_id: "m1'\"<script>\n",
            chunk_id: "c1><\r\n",
            revision_id: "r1'\"\n"
          }
        }
      ])
    ).toBe("<doc id='0' source_id='m1script' chunk_id='c1' revision='r1'>Source [1]. Page location unavailable\nSafe body</doc>")
  })

  it("builds multi-source citation bundles (media, note, web) and merges backend verification status", async () => {
    const bundle = buildCitationProvenanceBundle(
      [
        {
          id: "note-9",
          name: "Design Note",
          type: "note",
          chunk_id: "c-1",
          revision_id: "2",
          score: 0.91,
          metadata: { source_type: "note" }
        },
        {
          id: "media-5",
          name: "Paper PDF",
          type: "pdf",
          metadata: { media_id: 5, version: "1" }
        }
      ],
      { knowledge_trust: { confidence: 0.92 } }
    )
    expect(bundle?.entries).toHaveLength(2)
    expect(bundle?.entries[0]?.source_type).toBe("note")
    expect(bundle?.entries[1]?.source_type).toBe("media")

    vi.spyOn(tldwClient, "request").mockResolvedValueOnce({
      results: [
        { citation_id: "c-1", status: "drifted", current_revision: "4", reason: "Updated", can_open: true },
        { citation_id: "media-5", status: "deleted", reason: "Deleted", can_open: false }
      ]
    })

    const verified = await verifyCitationProvenanceEntries(bundle!.entries)
    expect(verified[0]?.status).toBe("drifted")
    expect(verified[1]?.status).toBe("deleted")
    expect(verified[1]?.can_open).toBe(false)

    // Chunks >128 citations into <=128 batches and forwards abortSignal (Minor #6 + Critical #6)
    const manyEntries = Array.from({ length: 135 }, (_, i) => ({
      citation_id: `cit-${i}`,
      source_type: "media" as const,
      source_id: `m-${i}`,
      chunk_id: `c-${i}`,
      revision_id: "1",
      content_hash: null,
      title: `Doc ${i}`,
      status: "unverified" as const
    }))
    const controller = new AbortController()
    const batchSpy = vi.spyOn(tldwClient, "request")
    batchSpy.mockClear()
    batchSpy.mockImplementation((init) => {
      const cits = ((init as { body?: { citations?: unknown[] } }).body
        ?.citations ?? []) as Array<{ citation_id: string }>
      return Promise.resolve({
        results: cits.map((c) => ({
          citation_id: c.citation_id,
          status: "verified",
          can_open: true
        }))
      }) as never
    })
    const chunked = await verifyCitationProvenanceEntries(
      manyEntries,
      controller.signal
    )
    expect(chunked).toHaveLength(135)
    expect(chunked.every((e) => e.status === "verified")).toBe(true)
    expect(batchSpy).toHaveBeenCalledTimes(2)
    expect(
      (
        (batchSpy.mock.calls[0]?.[0] as { body?: { citations?: unknown[] } })
          .body?.citations ?? []
      ).length
    ).toBe(128)
    expect(
      (
        (batchSpy.mock.calls[1]?.[0] as { body?: { citations?: unknown[] } })
          .body?.citations ?? []
      ).length
    ).toBe(7)
    expect(batchSpy.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({ abortSignal: controller.signal })
    )
  })

  it("MessageSource renders deleted/locked disclosure badge, suppresses onSourceClick when blocked, and shows current_revision when drifted", () => {
    const onSourceClick = vi.fn()
    const { rerender } = render(
      <MessageSource
        onSourceClick={onSourceClick}
        source={{
          name: "Deleted Spec",
          url: "https://example.com/spec",
          pageContent: "Historical excerpt",
          verification_status: "deleted",
          verification_reason: "Source was removed."
        }}
      />
    )
    expect(screen.getByTestId("source-verification-badge-deleted")).toBeTruthy()
    expect(screen.queryByRole("link")).toBeNull()
    fireEvent.click(screen.getByText("Deleted Spec"))
    expect(onSourceClick).not.toHaveBeenCalled()

    // Drifted citation renders current_revision cleanly
    rerender(
      <MessageSource
        onSourceClick={onSourceClick}
        source={{
          name: "Drifted Note",
          url: "https://example.com/drifted",
          pageContent: "Excerpt",
          verification_status: "drifted",
          verification_reason: "Updated since turn",
          current_revision: "rev-9"
        }}
      />
    )
    expect(
      screen.getByTestId("source-verification-badge-drifted").textContent
    ).toContain("rev-9")
    expect(screen.getByTestId("source-current-revision").textContent).toContain(
      "rev-9"
    )

    // Compact (no-content) branch must ALSO withhold external links when blocked!
    rerender(
      <MessageSource
        source={{
          name: "Locked Compact Note",
          url: "https://example.com/locked",
          verification_status: "locked"
        }}
      />
    )
    expect(screen.getByTestId("source-blocked-compact")).toBeTruthy()
    expect(screen.getByTestId("source-verification-badge-locked")).toBeTruthy()
    expect(screen.queryByRole("link")).toBeNull()
  })

  it("ResearchRunStatusStack keeps expanded terminal runs open across live poll ticks", () => {
    const makeRuns = (tick: number) =>
      Array.from({ length: 5 }, (_, i) => ({
        run_id: `run-${i}`,
        query: `Question ${i} (tick ${tick})`,
        status: "completed" as const,
        phase: "completed",
        control_state: "completed",
        latest_checkpoint_id: null,
        created_at: new Date(1700000000000 + i * 1000).toISOString(),
        updated_at: new Date(1700000000000 + i * 1000 + tick).toISOString()
      }))

    const { rerender } = render(<ResearchRunStatusStack runs={makeRuns(1)} />)
    const showMore = screen.getByRole("button", { name: /show/i })
    fireEvent.click(showMore)
    expect(screen.getAllByTestId("research-run-status-row")).toHaveLength(5)

    // Simulate React Query poll tick returning a brand-new runs array reference
    rerender(<ResearchRunStatusStack runs={makeRuns(2)} />)
    expect(screen.getAllByTestId("research-run-status-row")).toHaveLength(5)
  })
})
