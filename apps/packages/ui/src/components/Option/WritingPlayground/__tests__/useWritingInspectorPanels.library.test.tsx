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

  it("keeps the pinned sidebar open when a session is picked on a wide screen", () => {
    const view = renderPanels(1440)
    view.rerender({ id: "session-1" })
    expect(view.result.current.libraryOpen).toBe(true)
  })
})
