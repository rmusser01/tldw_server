// @vitest-environment jsdom
import React, { useState } from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useDocumentWorkspaceStore as documents } from "@/store/document-workspace"
import type { TldwApiClient } from "@/services/tldw/TldwApiClient"
import { DocumentViewer } from ".."
import { TextSelectionPopover } from "../TextSelectionPopover"

const mocks = vi.hoisted(() => ({
  synth: vi.fn<TldwApiClient["synthesizeSpeech"]>(),
  selection: vi.fn(),
  played: vi.fn()
}))
vi.mock("@/services/tldw", () => ({
  tldwClient: { synthesizeSpeech: mocks.synth },
  tldwModels: { subscribeInvalidation: vi.fn() }
}))
vi.mock("@/hooks/document-workspace/useDocumentOperation", () => ({
  useDocumentOperation: () => ({
    signal: new AbortController().signal,
    isCurrent: () => true,
    requestScope: {
      config: { serverUrl: "https://reader.test", authMode: "multi-user" },
      userId: "fixture"
    }
  })
}))
vi.mock("@/services/tldw/audio-voices", () => ({ fetchTldwVoices: async () => [] }))
vi.mock("@/services/tts", () => ({
  DEFAULT_TLDW_TTS_VOICE: "Bella",
  getTldwTTSSelection: mocks.selection
}))
vi.mock("../PdfSearch", () => ({ PdfSearch: () => null }))
vi.mock("../PdfViewer/PdfDocument", () => ({
  PdfDocument: ({ documentId }: { documentId: number }) => {
    const [text, setText] = useState("First passage")
    return (
      <>
        <button onClick={() => setText("Next passage")}>Select next passage</button>
        {text && (
          <TextSelectionPopover
            documentId={documentId}
            text={text}
            position={{ x: 40, y: 40 }}
            onClose={() => setText("")}
          />
        )}
      </>
    )
  }
}))
function open(id: number) {
  documents
    .getState()
    .openDocument({ id, type: "pdf", title: "Fixture " + id, url: "blob:doc-" + id })
}
function mount() {
  return render(
    <QueryClientProvider
      client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
    >
      <DocumentViewer />
    </QueryClientProvider>
  )
}
function held() {
  let resolve!: (body: ArrayBuffer) => void
  const promise = new Promise<ArrayBuffer>((r) => {
    resolve = r
  })
  return { promise, finish: () => resolve(new ArrayBuffer(8)) }
}
beforeEach(() => {
  localStorage.clear()
  documents.getState().reset()
  documents.setState({ workspaceAuthority: "fixture" })
  open(42)
  mocks.selection.mockReset().mockResolvedValue({ model: "configured", voice: "Bella" })
  mocks.synth.mockReset()
  mocks.played.mockReset()
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:fixture-audio")
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
  vi.stubGlobal(
    "Audio",
    class {
      paused = true
      ended = false
      volume = 1
      onplay: (() => void) | null = null
      constructor(public src: string) {}
      async play() {
        this.paused = false
        mocks.played(this.src, this.volume)
        this.onplay?.()
      }
      pause() {
        this.paused = true
      }
      load() {}
    }
  )
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})
it.each(["selection", "toolbar"] as const)(
  "stops pending speech from the %s before allocating audio",
  async (entry) => {
    const speech = held()
    mocks.synth.mockReturnValue(speech.promise)
    mount()
    fireEvent.click(await screen.findByRole("button", { name: "Listen" }))
    await waitFor(() => expect(mocks.synth).toHaveBeenCalledOnce())
    if (entry === "toolbar") fireEvent.click(screen.getByRole("button", { name: "Read aloud" }))
    const stop = await screen.findByRole("button", {
      name: entry === "toolbar" ? "Stop" : "Stop listening"
    })
    expect(stop).toBeEnabled()
    stop.focus()
    await userEvent.keyboard("{Enter}")
    expect(mocks.synth.mock.calls[0][1]?.signal?.aborted).toBe(true)
    await act(async () => speech.finish())
    expect(URL.createObjectURL).not.toHaveBeenCalled()
    expect(mocks.played).not.toHaveBeenCalled()
  }
)
it("keeps only the latest passage playable and shares replay and download with the toolbar", async () => {
  const old = held(),
    newer = held()
  mocks.synth
    .mockReturnValueOnce(old.promise)
    .mockReturnValueOnce(newer.promise)
    .mockResolvedValue(new ArrayBuffer(8))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Listen" }))
  await waitFor(() => expect(mocks.synth).toHaveBeenCalledTimes(1))
  fireEvent.click(screen.getByRole("button", { name: "Select next passage" }))
  fireEvent.click(await screen.findByRole("button", { name: "Listen" }))
  await waitFor(() => expect(mocks.synth).toHaveBeenCalledTimes(2))
  await act(async () => {
    newer.finish()
    old.finish()
  })
  expect(mocks.played).toHaveBeenCalledTimes(1)
  fireEvent.click(screen.getByRole("button", { name: "Read aloud" }))
  expect(await screen.findByRole("link", { name: "Download audio" })).toHaveAttribute(
    "href",
    "blob:fixture-audio"
  )
  fireEvent.click(screen.getByRole("button", { name: "Stop" }))
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:fixture-audio")
  fireEvent.click(screen.getByRole("button", { name: "Play" }))
  await waitFor(() =>
    expect(mocks.synth.mock.calls.map(([s]) => s)).toEqual([
      "First passage",
      "Next passage",
      "Next passage"
    ])
  )
  expect(mocks.synth.mock.calls[2][1]).toMatchObject({
    voice: "Bella",
    model: "configured",
    speed: 1,
    requestScope: { userId: "fixture" }
  })
})
it.each(["replace document", "leave reader"])("retires a pending request on %s", async (change) => {
  const response = held()
  mocks.synth.mockReturnValue(response.promise)
  const reader = mount()
  fireEvent.click(await screen.findByRole("button", { name: "Listen" }))
  await waitFor(() => expect(mocks.synth).toHaveBeenCalledOnce())
  if (change === "leave reader") reader.unmount()
  else act(() => open(43))
  expect(mocks.synth.mock.calls[0][1]?.signal?.aborted).toBe(true)
  await act(async () => response.finish())
  expect(mocks.played).not.toHaveBeenCalled()
  expect(URL.createObjectURL).not.toHaveBeenCalled()
})
it.each(["replace document", "leave reader"])(
  "releases a playing clip on %s and honors the reader preferences",
  async (change) => {
    localStorage.setItem("tts-speed", "1.5")
    localStorage.setItem("tts-volume", "0.4")
    mocks.selection.mockResolvedValue({ model: "configured", voice: "Fixture Voice" })
    mocks.synth.mockResolvedValue(new ArrayBuffer(8))
    const reader = mount()
    fireEvent.click(await screen.findByRole("button", { name: "Listen" }))
    await waitFor(() => expect(mocks.played).toHaveBeenCalledWith("blob:fixture-audio", 0.4))
    expect(mocks.synth.mock.calls[0][1]).toMatchObject({ speed: 1.5, voice: "Fixture Voice" })
    if (change === "leave reader") reader.unmount()
    else act(() => open(43))
    expect(URL.revokeObjectURL).toHaveBeenCalledExactlyOnceWith("blob:fixture-audio")
    if (change === "replace document") {
      fireEvent.click(screen.getByRole("button", { name: "Read aloud" }))
      expect(screen.queryByRole("link", { name: "Download audio" })).not.toBeInTheDocument()
    }
  }
)
