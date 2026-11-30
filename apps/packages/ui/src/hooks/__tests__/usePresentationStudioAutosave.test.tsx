import React from "react"
import { act, render } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi } from "vitest"

import { usePresentationStudioAutosave } from "../usePresentationStudioAutosave"
import type { StructuredPresentationStudioRecord } from "@/services/tldw/TldwApiClient"
import { usePresentationStudioStore } from "@/store/presentation-studio"

const clientMocks = vi.hoisted(() => ({
  patchPresentation: vi.fn(),
  getPresentation: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  clonePresentationVisualStyleSnapshot: (style: Record<string, unknown> | null | undefined) =>
    style ? { ...style } : null,
  tldwClient: {
    patchPresentation: (...args: unknown[]) => clientMocks.patchPresentation(...args),
    getPresentation: (...args: unknown[]) => clientMocks.getPresentation(...args)
  }
}))

const AutosaveHarness: React.FC = () => {
  usePresentationStudioAutosave()
  return null
}

describe("usePresentationStudioAutosave", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    clientMocks.patchPresentation.mockReset()
    clientMocks.getPresentation.mockReset()
    usePresentationStudioStore.getState().reset()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  const fixture = (id: string, version = 1): StructuredPresentationStudioRecord => ({
    id,
    content_kind: "structured_slides",
    title: id,
    description: null,
    theme: "black",
    slides: ["one", "two"].map((slideId, order) => ({
      order,
      layout: "content",
      title: slideId,
      content: "Original",
      speaker_notes: "",
      metadata: { studio: { slideId } }
    })),
    created_at: "2026-03-13T00:00:00Z",
    last_modified: "2026-03-13T00:00:00Z",
    deleted: false,
    client_id: "1",
    version
  })

  function deferred<T>() {
    let resolve!: (value: T) => void
    let reject!: (error: Error) => void
    const promise = new Promise<T>((accept, fail) => {
      resolve = accept
      reject = fail
    })
    return { promise, resolve, reject }
  }

  const state = usePresentationStudioStore.getState

  async function startSave() {
    const response = deferred<StructuredPresentationStudioRecord>()
    clientMocks.patchPresentation.mockReturnValueOnce(response.promise)
    state().loadProject(fixture("A"))
    const view = render(<AutosaveHarness />)
    act(() => state().updateSlide("one", { content: "Submitted" }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(800)
    })
    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(1)
    const submitted = clientMocks.patchPresentation.mock.calls[0][1]
    expect(submitted.slides[0].content).toBe("Submitted")
    return { response, accepted: { ...fixture("A", 2), ...submitted }, view }
  }

  it.each(["one", "two"])(
    "saves edits to slide %s made during the preceding PATCH",
    async (slideId) => {
      const { response, accepted } = await startSave()
      const second = deferred<StructuredPresentationStudioRecord>()
      clientMocks.patchPresentation.mockReturnValueOnce(second.promise)
      act(() => state().updateSlide(slideId, { content: "Still editing" }))
      await act(async () => {
        response.resolve(accepted)
      })

      const edited = () => state().slides.find((slide) => slide.metadata.studio.slideId === slideId)
      expect(edited()?.content).toBe("Still editing")
      expect(state().isDirty).toBe(true)
      expect(state().etag).toBe('W/"v2"')
      await act(async () => {
        await vi.advanceTimersByTimeAsync(800)
      })
      expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(2)
      const [id, patch, options] = clientMocks.patchPresentation.mock.calls[1]
      expect([id, options]).toEqual(["A", { ifMatch: 'W/"v2"' }])
      expect(patch.slides).toContainEqual(
        expect.objectContaining({ title: slideId, content: "Still editing" })
      )
      expect(state().isDirty).toBe(true)
      await act(async () => {
        second.resolve({ ...fixture("A", 3), ...patch })
      })
      expect(edited()?.content).toBe("Still editing")
      expect(state().isDirty).toBe(false)
    }
  )

  it.each(["success", "failure", "conflict"])(
    "ignores a stale %s after the project is replaced",
    async (outcome) => {
      const { response, accepted } = await startSave()
      act(() => state().loadProject(fixture("B")))
      await act(async () => {
        if (outcome === "success") response.resolve(accepted)
        else response.reject(new Error(outcome === "conflict" ? "412" : "write failed"))
      })
      expect(state().projectId).toBe("B")
      expect(state().autosaveState).toBe("idle")
      expect(clientMocks.getPresentation).not.toHaveBeenCalled()
    }
  )

  it("ignores an acknowledgement after reopening the same project and ETag", async () => {
    const { response, accepted } = await startSave()
    act(() => {
      state().loadProject(fixture("B"))
      state().loadProject(fixture("A"))
      state().updateSlide("two", { content: "Reopened draft" })
    })
    await act(async () => {
      response.resolve(accepted)
    })
    expect(state().slides[1].content).toBe("Reopened draft")
    expect(state().etag).toBe('W/"v1"')
    expect(state().isDirty).toBe(true)
  })

  it("discards a stale conflict read before issuing a retry for the wrong editor", async () => {
    const { response } = await startSave()
    const detail = deferred<{ record: StructuredPresentationStudioRecord; etag: string }>()
    clientMocks.getPresentation.mockReturnValueOnce(detail.promise)
    await act(async () => {
      response.reject(new Error("412"))
    })
    expect(clientMocks.getPresentation).toHaveBeenCalledWith("A")
    act(() => state().loadProject(fixture("B")))
    await act(async () => {
      detail.resolve({ record: fixture("A", 3), etag: 'W/"v3"' })
    })
    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(1)
    expect(state().projectId).toBe("B")
    expect(state().etag).toBe('W/"v1"')
  })

  it("keeps a newer editor's save active after the original editor unmounts", async () => {
    const { response, accepted, view } = await startSave()
    view.unmount()
    act(() => state().updateSlide("one", { content: "Remounted editor" }))
    const current = deferred<StructuredPresentationStudioRecord>()
    clientMocks.patchPresentation.mockReturnValueOnce(current.promise)
    render(<AutosaveHarness />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(800)
    })
    await act(async () => {
      response.resolve(accepted)
    })
    expect(state().slides[0].content).toBe("Remounted editor")
    expect(state().autosaveState).toBe("saving")
    const [, patch] = clientMocks.patchPresentation.mock.calls[1]
    await act(async () => {
      current.resolve({ ...fixture("A", 3), ...patch })
    })
    expect(state().isDirty).toBe(false)
  })

  it("includes edits made while fetching a conflict and while retrying against its ETag", async () => {
    const { response } = await startSave()
    const detail = deferred<{ record: StructuredPresentationStudioRecord; etag: string }>()
    const retry = deferred<StructuredPresentationStudioRecord>()
    const last = deferred<StructuredPresentationStudioRecord>()
    clientMocks.getPresentation.mockReturnValueOnce(detail.promise)
    clientMocks.patchPresentation
      .mockReturnValueOnce(retry.promise)
      .mockReturnValueOnce(last.promise)
    await act(async () => {
      response.reject(new Error("412 precondition_failed"))
    })
    act(() => state().updateSlide("one", { content: "Changed during conflict read" }))
    const remote = fixture("A", 2)
    remote.slides.push({
      ...remote.slides[0],
      title: "Remote addition",
      metadata: { studio: { slideId: "remote" } }
    })
    await act(async () => {
      detail.resolve({ record: remote, etag: '"remote-tag"' })
    })
    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(2)
    const [, merged, options] = clientMocks.patchPresentation.mock.calls[1]
    expect(options).toEqual({ ifMatch: '"remote-tag"' })
    expect(merged.slides[0].content).toBe("Changed during conflict read")
    expect(merged.slides[2].title).toBe("Remote addition")
    act(() => state().updateSlide("two", { content: "Changed during retry" }))
    await act(async () => {
      retry.resolve({ ...remote, ...merged, version: 3 })
    })
    expect(state().slides[1].content).toBe("Changed during retry")
    expect(state().slides[2].title).toBe("Remote addition")
    expect(state().isDirty).toBe(true)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(800)
    })
    expect(clientMocks.patchPresentation.mock.calls[2][1].slides[1].content).toBe(
      "Changed during retry"
    )
    const [, finalPatch, finalOptions] = clientMocks.patchPresentation.mock.calls[2]
    expect(finalOptions).toEqual({ ifMatch: 'W/"v3"' })
    await act(async () => {
      last.resolve({ ...remote, ...finalPatch, version: 4 })
    })
    expect(state().isDirty).toBe(false)
  })

  it("keeps an unsuccessful draft and retries after another edit without looping on a failure", async () => {
    const { response } = await startSave()
    await act(async () => {
      response.reject(new Error("write failed"))
    })
    expect(state().autosaveState).toBe("error")
    expect(state().slides[0].content).toBe("Submitted")
    expect(state().isDirty).toBe(true)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(1)
    clientMocks.patchPresentation.mockImplementationOnce(async (id, patch) => ({
      ...fixture(id, 2),
      ...patch
    }))
    act(() => state().updateSlide("two", { content: "Retry me" }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(800)
    })
    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(2)
    expect(clientMocks.patchPresentation.mock.calls[1][1].slides[1].content).toBe("Retry me")
    expect(state().isDirty).toBe(false)
  })

  it("merges remote updates and retries after a 412 without dropping local edits", async () => {
    usePresentationStudioStore.getState().loadProject(
      {
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Deck",
        description: null,
        theme: "black",
        visual_style_id: "minimal-academic",
        visual_style_scope: "builtin",
        visual_style_name: "Minimal Academic",
        visual_style_version: 1,
        visual_style_snapshot: {
          id: "minimal-academic",
          scope: "builtin",
          name: "Minimal Academic",
          appearance_defaults: { theme: "white" }
        },
        slides: [
          {
            order: 0,
            layout: "content",
            title: "Opening",
            content: "Server copy",
            speaker_notes: "Original narration",
            metadata: {
              studio: {
                slideId: "slide-1",
                audio: { status: "ready", asset_ref: "output:1" },
                image: { status: "missing" }
              }
            }
          }
        ],
        studio_data: { origin: "blank" },
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:00:00Z",
        deleted: false,
        client_id: "1",
        version: 1
      },
      { etag: 'W/"v1"' }
    )
    usePresentationStudioStore.getState().updateSlide("slide-1", {
      speaker_notes: "Local narration edit"
    })

    clientMocks.patchPresentation
      .mockRejectedValueOnce(new Error("412 precondition_failed"))
      .mockResolvedValueOnce({
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Deck",
        description: null,
        theme: "black",
        visual_style_id: "minimal-academic",
        visual_style_scope: "builtin",
        visual_style_name: "Minimal Academic",
        visual_style_version: 1,
        visual_style_snapshot: {
          id: "minimal-academic",
          scope: "builtin",
          name: "Minimal Academic",
          appearance_defaults: { theme: "white" }
        },
        slides: [
          {
            order: 0,
            layout: "content",
            title: "Opening",
            content: "Server copy",
            speaker_notes: "Local narration edit",
            metadata: {
              studio: {
                slideId: "slide-1",
                audio: { status: "stale", asset_ref: "output:1" },
                image: { status: "missing" }
              }
            }
          },
          {
            order: 1,
            layout: "content",
            title: "Remote slide",
            content: "Added elsewhere",
            speaker_notes: "",
            metadata: {
              studio: {
                slideId: "slide-2",
                audio: { status: "missing" },
                image: { status: "missing" }
              }
            }
          }
        ],
        studio_data: { origin: "blank" },
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:01:00Z",
        deleted: false,
        client_id: "1",
        version: 3
      })
    clientMocks.getPresentation.mockResolvedValue({
      record: {
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Deck",
        description: null,
        theme: "black",
        visual_style_id: "minimal-academic",
        visual_style_scope: "builtin",
        visual_style_name: "Minimal Academic",
        visual_style_version: 1,
        visual_style_snapshot: {
          id: "minimal-academic",
          scope: "builtin",
          name: "Minimal Academic",
          appearance_defaults: { theme: "white" }
        },
        slides: [
          {
            order: 0,
            layout: "content",
            title: "Opening",
            content: "Server copy",
            speaker_notes: "Original narration",
            metadata: {
              studio: {
                slideId: "slide-1",
                audio: { status: "ready", asset_ref: "output:1" },
                image: { status: "missing" }
              }
            }
          },
          {
            order: 1,
            layout: "content",
            title: "Remote slide",
            content: "Added elsewhere",
            speaker_notes: "",
            metadata: {
              studio: {
                slideId: "slide-2",
                audio: { status: "missing" },
                image: { status: "missing" }
              }
            }
          }
        ],
        studio_data: { origin: "blank" },
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:01:00Z",
        deleted: false,
        client_id: "1",
        version: 2
      },
      etag: 'W/"server-tag"'
    })

    render(<AutosaveHarness />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(900)
    })

    await vi.waitFor(() => {
      expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(2)
    })
    expect(clientMocks.getPresentation).toHaveBeenCalledWith("presentation-1")
    expect(clientMocks.patchPresentation.mock.calls[1][2]).toEqual({
      ifMatch: 'W/"server-tag"'
    })
    expect(clientMocks.patchPresentation.mock.calls[1][1]).toEqual(
      expect.objectContaining({
        visual_style_id: "minimal-academic",
        visual_style_scope: "builtin",
        visual_style_name: "Minimal Academic",
        visual_style_version: 1,
        visual_style_snapshot: expect.objectContaining({
          id: "minimal-academic",
          scope: "builtin",
          name: "Minimal Academic"
        }),
        slides: expect.arrayContaining([
          expect.objectContaining({
            speaker_notes: "Local narration edit"
          }),
          expect.objectContaining({
            title: "Remote slide"
          })
        ])
      })
    )

    const state = usePresentationStudioStore.getState()
    expect(state.slides[0]?.speaker_notes).toBe("Local narration edit")
    expect(state.slides[1]?.title).toBe("Remote slide")
    expect(state.isDirty).toBe(false)
  })

  it.each([
    {
      content_kind: "standalone_html",
      html_document: "<!doctype html><title>Private draft</title>",
      html_sha256: "a".repeat(64),
      html_bytes: 50,
      html_slide_count: 1
    },
    {
      content_kind: "unsupported",
      unsupported_content_kind: "future_canvas",
      read_only: true
    },
    {
      content_kind: undefined,
      slides: []
    }
  ])("does not retain a $content_kind record in the structured store", (record) => {
    const store = usePresentationStudioStore.getState()
    const before = JSON.stringify(store)

    expect(() =>
      store.loadProject({
        id: "unsafe-1",
        title: "Unsafe",
        description: null,
        theme: "black",
        created_at: "2026-07-15T00:00:00Z",
        last_modified: "2026-07-15T00:00:01Z",
        deleted: false,
        client_id: "1",
        version: 1,
        ...record
      } as never)
    ).toThrow("Structured presentation required")
    expect(JSON.stringify(usePresentationStudioStore.getState())).toBe(before)
    expect(JSON.stringify(usePresentationStudioStore.getState())).not.toContain("Private draft")
  })

  it("requires the structured discriminator in the store input type", () => {
    expectTypeOf<StructuredPresentationStudioRecord["content_kind"]>().toEqualTypeOf<
      "structured_slides"
    >()
  })

  it("stops structured conflict recovery when detail resolves to standalone HTML", async () => {
    usePresentationStudioStore.getState().loadProject(
      {
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Deck",
        description: null,
        theme: "black",
        slides: [],
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:00:00Z",
        deleted: false,
        client_id: "1",
        version: 1
      },
      { etag: 'W/"v1"' }
    )
    usePresentationStudioStore.getState().updateProjectMeta({ title: "Local edit" })
    clientMocks.patchPresentation.mockRejectedValueOnce(new Error("412 precondition_failed"))
    clientMocks.getPresentation.mockResolvedValue({
      record: {
        ...standaloneDetailForAutosave,
        html_document: "<!doctype html><title>Must stay out of store</title>"
      },
      etag: '"v2"'
    })

    render(<AutosaveHarness />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(900)
    })

    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(1)
    expect(usePresentationStudioStore.getState().autosaveState).toBe("error")
    expect(JSON.stringify(usePresentationStudioStore.getState())).not.toContain(
      "Must stay out of store"
    )
  })

  it("keeps the dirty draft and stops conflict recovery when detail has no ETag", async () => {
    usePresentationStudioStore.getState().loadProject(
      {
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Deck",
        description: null,
        theme: "black",
        slides: [],
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:00:00Z",
        deleted: false,
        client_id: "1",
        version: 1
      },
      { etag: 'W/"v1"' }
    )
    usePresentationStudioStore.getState().updateProjectMeta({ title: "Local edit" })
    clientMocks.patchPresentation.mockRejectedValueOnce(new Error("412 precondition_failed"))
    clientMocks.getPresentation.mockResolvedValue({
      record: {
        id: "presentation-1",
        content_kind: "structured_slides",
        title: "Remote edit",
        description: null,
        theme: "black",
        slides: [],
        created_at: "2026-03-13T00:00:00Z",
        last_modified: "2026-03-13T00:01:00Z",
        deleted: false,
        client_id: "1",
        version: 2
      },
      etag: null
    })

    render(<AutosaveHarness />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(900)
    })

    expect(clientMocks.patchPresentation).toHaveBeenCalledTimes(1)
    expect(clientMocks.getPresentation).toHaveBeenCalledTimes(1)
    expect(usePresentationStudioStore.getState()).toEqual(
      expect.objectContaining({
        title: "Local edit",
        etag: 'W/"v1"',
        isDirty: true,
        autosaveState: "error",
        autosaveError: "Presentation autosave conflict response missing ETag"
      })
    )
  })
})

const standaloneDetailForAutosave = {
  id: "presentation-1",
  content_kind: "standalone_html",
  title: "HTML deck",
  description: null,
  theme: "black",
  source_type: "prompt",
  source_ref: null,
  source_query: null,
  created_at: "2026-03-13T00:00:00Z",
  last_modified: "2026-03-13T00:01:00Z",
  deleted: false,
  client_id: "1",
  version: 2,
  html_sha256: "a".repeat(64),
  html_bytes: 50,
  html_slide_count: 1,
  generation_provenance: {}
}
