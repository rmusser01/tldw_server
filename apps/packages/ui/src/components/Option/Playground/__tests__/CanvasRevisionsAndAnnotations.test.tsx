// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import * as clipboard from "@/utils/write-clipboard-text"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  captureSelectionAnchor,
  reanchorSelection
} from "@/utils/canvas-anchor"
import { useArtifactsStore } from "@/store/artifacts"
import { ArtifactsPanel } from "@/components/Sidepanel/Chat/ArtifactsPanel"
import { ReviewAnnotationDrawer } from "../ReviewAnnotationDrawer"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, initialValue: unknown) => [initialValue, vi.fn()]
}))

vi.mock("wxt/browser", () => ({
  browser: {}
}))

describe("Horizon 2.3: Canvas Revision Workspace & Revision-Anchored Annotations (R06-R09, D4)", () => {
  beforeEach(() => {
    useArtifactsStore.setState({
      active: null,
      isOpen: false,
      isPinned: false,
      history: [],
      unreadCount: 0,
      documents: {},
      activeDocumentId: null
    })
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it("previews Markdown revisions while editing and copying the original source", async () => {
    const source = [
      "# Results", "", "Use `total`.", "", "| Result | Status |", "| --- | --- |",
      "| Count | Ready |", "", "![Chart](https://example.test/chart.png)"
    ].join("\n")
    const write = vi.spyOn(clipboard, "writeClipboardText").mockResolvedValue(undefined)
    useArtifactsStore.getState().openArtifact({
      id: "report", title: "Report", kind: "markdown", content: source
    })
    const { container } = render(<ArtifactsPanel />)
    expect(await screen.findByRole("heading", { level: 2, name: "Results" }, { timeout: 5000 })).toBeVisible()
    expect(screen.getByText("total").tagName).toBe("CODE")
    expect(screen.getByRole("table")).toHaveAttribute("data-stackable")
    expect(container.querySelector("img")).toBeNull()
    expect(container.querySelector('[id^="artifact-origin-"]')).toBeNull()
    const copy = within(screen.getByRole("group", { name: "Artifact actions" })).getByRole("button", { name: "Copy" })
    await act(async () => { fireEvent.click(copy) })
    expect(write).toHaveBeenCalledWith(source)
    fireEvent.click(screen.getByTestId("canvas-edit-source-trigger"))
    const editor = screen.getByRole("textbox", { name: "Source" })
    expect(editor).toHaveValue(source)
    fireEvent.change(editor, { target: { value: "# Updated" } })
    fireEvent.click(screen.getByTestId("canvas-save-revision-button"))
    expect(await screen.findByRole("heading", { level: 2, name: "Updated" })).toBeVisible()
    expect(screen.queryByRole("table")).toBeNull()
    await act(async () => { fireEvent.click(copy) })
    expect(write).toHaveBeenLastCalledWith("# Updated")
  })

  it("keeps Markdown examples in code artifacts literal", () => {
    useArtifactsStore.getState().openArtifact({
      id: "example", title: "Code", kind: "code", language: "markdown", content: "# Example"
    })
    render(<ArtifactsPanel />)
    expect(screen.getByRole("code")).toHaveTextContent("# Example")
    expect(screen.queryByRole("heading", { name: "Example" })).toBeNull()
  })

  it("re-anchors selection annotations as attached, reattached, or needs_review across text revisions (R06)", () => {
    const v1 = "Intro paragraph. Hybrid BM25 and dense vectors improve recall dramatically. Closing note."
    const anchor = captureSelectionAnchor(v1, "Hybrid BM25 and dense vectors")
    expect(anchor.sha256.length).toBeGreaterThanOrEqual(16)

    // Unchanged text -> attached
    expect(reanchorSelection(v1, anchor).status).toBe("attached")

    // Shifted text with intact quote -> reattached
    const v2 = "Added preface! " + v1
    const shifted = reanchorSelection(v2, anchor)
    expect(shifted.status).toBe("reattached")
    expect(shifted.startOffset).toBe(v2.indexOf("Hybrid BM25 and dense vectors"))

    // Deleted quote -> needs_review
    const v3 = "Completely rewritten document without the original phrase."
    expect(reanchorSelection(v3, anchor).status).toBe("needs_review")
  })

  it("enforces immutable revisions, stale-parent guard, Pin vs Follow Latest, and separate source/preview status (R07-R08)", () => {
    const store = useArtifactsStore.getState()
    store.openArtifact({
      id: "doc-1",
      title: "Architecture Spec",
      content: "graph TD\n  A --> B",
      language: "mermaid",
      kind: "diagram"
    })

    const docAfterV1 = useArtifactsStore.getState().documents["doc-1"]
    expect(docAfterV1.revisions).toHaveLength(1)
    const rev1Id = docAfterV1.revisions[0].id

    // Create v2 from valid parent rev1
    const v2Result = useArtifactsStore.getState().createRevision("doc-1", {
      content: "graph TD\n  A --> C",
      expectedParentRevisionId: rev1Id,
      origin: "user_edit"
    })
    expect(v2Result.ok).toBe(true)
    const docAfterV2 = useArtifactsStore.getState().documents["doc-1"]
    expect(docAfterV2.revisions).toHaveLength(2)
    expect(docAfterV2.revisions[0].content).toBe("graph TD\n  A --> B")
    expect(docAfterV2.revisions[1].content).toBe("graph TD\n  A --> C")

    // Stale parent rev1 rejected when updating head without branching
    const staleAttempt = useArtifactsStore.getState().createRevision("doc-1", {
      content: "graph TD\n  A --> Z",
      expectedParentRevisionId: rev1Id,
      origin: "user_edit"
    })
    expect(staleAttempt).toMatchObject({ ok: false, reason: "stale_parent" })

    // Pin on v1 -> creating v3 keeps active pinned on v1 while incrementing unreadCount
    useArtifactsStore.getState().selectRevision("doc-1", rev1Id)
    useArtifactsStore.getState().setPinMode("doc-1", "pinned_revision")
    const rev2Id = docAfterV2.revisions[1].id
    const v3Result = useArtifactsStore.getState().createRevision("doc-1", {
      content: "graph TD\n  A --> D",
      expectedParentRevisionId: rev2Id,
      origin: "assistant"
    })
    expect(v3Result.ok).toBe(true)
    expect(useArtifactsStore.getState().active?.content).toBe("graph TD\n  A --> B")

    // Preview failure leaves sourceStatus saved intact
    useArtifactsStore
      .getState()
      .setRevisionPreviewStatus("doc-1", rev1Id, "failed", "Syntax error in diagram")
    const updatedRev1 = useArtifactsStore
      .getState()
      .documents["doc-1"].revisions.find((r) => r.id === rev1Id)
    expect(updatedRev1?.sourceStatus).toBe("saved")
    expect(updatedRev1?.previewStatus).toBe("failed")
  })

  it("renders D4 local-only provenance chip, revision controls, and preview failure notice in ArtifactsPanel", () => {
    const store = useArtifactsStore.getState()
    store.openArtifact({
      id: "doc-panel-1",
      title: "Draft Notes",
      content: "**Initial markdown content**",
      language: "markdown",
      kind: "markdown"
    })
    const rev1Id = useArtifactsStore.getState().documents["doc-panel-1"].revisions[0].id
    useArtifactsStore
      .getState()
      .setRevisionPreviewStatus("doc-panel-1", rev1Id, "failed", "Preview parse error")

    render(<ArtifactsPanel />)

    expect(screen.getByTestId("canvas-local-provenance-chip")).toHaveTextContent(
      /On this device · Not synced/i
    )
    expect(screen.getByTestId("canvas-preview-status-banner")).toHaveTextContent(
      /Source saved/i
    )
    expect(screen.getByTestId("canvas-preview-status-banner")).toHaveTextContent(
      /Preview failed/i
    )
    expect(screen.getByText("**Initial markdown content**").tagName).toBe("PRE")
  })

  it("creates and displays revision-anchored review annotations in ReviewAnnotationDrawer", () => {
    const onSave = vi.fn()
    render(
      <ReviewAnnotationDrawer
        open={true}
        seed={{
          excerpt: "hybrid retrieval",
          messageId: "msg-10",
          serverMessageId: null,
          role: "assistant",
          surroundingText: "We use hybrid retrieval for accuracy."
        }}
        annotations={[]}
        resolveAnchorStatus={() => "attached"}
        onCreateAnnotation={onSave}
        onResolveAnnotation={vi.fn()}
        onDeleteAnnotation={vi.fn()}
        onClose={vi.fn()}
      />
    )

    expect(screen.getByTestId("review-annotation-drawer")).toHaveClass("text-caption")
    expect(screen.getByRole("heading", { name: "Review annotations" })).toHaveClass("text-body")
    const commentInput = screen.getByTestId("annotation-comment-input")
    expect(commentInput).toHaveClass("text-caption")
    fireEvent.change(commentInput, {
      target: { value: "Verify BM25 weight against dense score." }
    })
    fireEvent.click(screen.getByTestId("annotation-save-button"))
    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({
        comment: "Verify BM25 weight against dense score.",
        quote: "hybrid retrieval"
      })
    )
  })
})
