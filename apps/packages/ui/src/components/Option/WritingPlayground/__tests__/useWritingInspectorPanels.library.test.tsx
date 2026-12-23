import type { TFunction } from "i18next"
import { act, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useWritingInspectorPanels } from "../hooks/useWritingInspectorPanels"

type Deps = Parameters<typeof useWritingInspectorPanels>[0]

const deps = (activeSessionId: string | null): Deps => ({
  isOnline: true,
  selectedModel: undefined,
  apiProviderOverride: undefined,
  activeSessionId,
  settingsDisabled: false,
  isGenerating: false,
  writingCaps: undefined,
  requestedCaps: undefined,
  requestedCapsLoading: false,
  requestedLogprobsExplicitlyUnsupported: false,
  requestedLogprobsSupported: false,
  requestedTopLogprobsSupported: false,
  settings: { logprobs: false, top_logprobs: null },
  lastGenerationContextRef: { current: null },
  handleGenerate: vi.fn(),
  t: ((key: string) => key) as unknown as TFunction
})

const originalWidth = window.innerWidth
const renderPanels = (width: number) => {
  window.innerWidth = width
  return renderHook(({ id }) => useWritingInspectorPanels(deps(id)), {
    initialProps: { id: null as string | null }
  })
}

describe("useWritingInspectorPanels session list", () => {
  afterEach(() => {
    window.innerWidth = originalWidth
  })

  it("closes the drawer once a session is picked on a narrow screen", () => {
    const view = renderPanels(390)
    expect(view.result.current.libraryOpen).toBe(true)

    view.rerender({ id: "session-1" })
    expect(view.result.current.libraryOpen).toBe(false)

    act(() => view.result.current.setLibraryOpen(true))
    expect(view.result.current.libraryOpen).toBe(true)
  })

  it("starts closed on a narrow screen when a session is already active", () => {
    window.innerWidth = 390
    const seen: boolean[] = []
    renderHook(() => {
      seen.push(useWritingInspectorPanels(deps("session-1")).libraryOpen)
    })
    expect(seen).not.toContain(true)
  })

  it("closes the list when the window narrows with a session active, without showing the drawer", () => {
    window.innerWidth = 1440
    const seen: string[] = []
    const view = renderHook(() => {
      const panels = useWritingInspectorPanels(deps("session-1"))
      seen.push(`${panels.layoutMode} ${panels.libraryOpen}`)
      return panels
    })
    expect(view.result.current.libraryOpen).toBe(true)

    act(() => {
      window.innerWidth = 390
      window.dispatchEvent(new Event("resize"))
    })
    expect(view.result.current.libraryOpen).toBe(false)
    expect(seen).not.toContain("compact true")

    act(() => view.result.current.setLibraryOpen(true))
    act(() => {
      window.innerWidth = 400
      window.dispatchEvent(new Event("resize"))
    })
    expect(view.result.current.libraryOpen).toBe(true)
  })

  it.each([true, false])("restores the pinned list as it was (open: %s) when the window widens again", (open) => {
    const resizeTo = (width: number) =>
      act(() => {
        window.innerWidth = width
        window.dispatchEvent(new Event("resize"))
      })
    window.innerWidth = 1440
    const view = renderHook(() => useWritingInspectorPanels(deps("session-1")))
    act(() => view.result.current.setLibraryOpen(open))

    resizeTo(390)
    expect(view.result.current.libraryOpen).toBe(false)
    resizeTo(1440)
    expect(view.result.current.libraryOpen).toBe(open)
  })

  it("keeps the pinned sidebar open when a session is picked on a wide screen", () => {
    const view = renderPanels(1440)
    view.rerender({ id: "session-1" })
    expect(view.result.current.libraryOpen).toBe(true)
  })
})
