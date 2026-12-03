// @vitest-environment jsdom
import React from "react"
import {
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  cleanup,
  act
} from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { GenerationPanel } from "@/components/Option/AudiobookStudio/Generation/GenerationPanel"
import { useAudiobookGeneration } from "@/hooks/useAudiobookGeneration"
import { useAudiobookStudioStore as studio } from "@/store/audiobook-studio"
const mocks = vi.hoisted(() => ({ speech: vi.fn(), context: vi.fn() }))
vi.mock("@/services/tts-provider", () => ({
  inferTldwProviderFromModel: () => null,
  resolveTtsProviderContext: mocks.context
}))
vi.mock("@/services/tts", () => ({ getTTSSettings: async () => ({ ttsProvider: "tldw" }) }))
vi.mock("@/hooks/useTtsProviderData", () => ({
  OPENAI_TTS_MODELS: [],
  OPENAI_TTS_VOICES: {},
  useTtsProviderData: () => ({
    providersInfo: { providers: {}, voices: {} },
    tldwTtsModels: [],
    tldwVoiceCatalog: [],
    elevenLabsData: null
  })
}))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ warning: vi.fn() })
}))
type Speech = { buffer: ArrayBuffer; mimeType: string; format: string }
function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((yes, no) => {
    resolve = yes
    reject = no
  })
  return { promise, resolve, reject }
}
const audioResult = (): Speech => ({
  buffer: new Uint8Array([1, 2, 3]).buffer,
  mimeType: "audio/mpeg",
  format: "mp3"
})
let metadata: EventTarget[] = []
function mount() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <GenerationPanel />
    </QueryClientProvider>
  )
}
const makeChapter = (id: string) => ({
  id,
  title: id,
  content: id,
  order: 0,
  voiceConfig: {},
  status: "pending" as const
})
beforeEach(() => {
  mocks.speech.mockReset().mockImplementation(() => new Promise(() => {}))
  mocks.context.mockReset().mockImplementation(async (text: string) => ({
    provider: "tldw",
    supported: true,
    utterance: text,
    synthesize: mocks.speech
  }))
  studio.setState({
    chapters: [makeChapter("A"), makeChapter("B")],
    defaultVoiceConfig: { provider: "tldw" },
    currentGeneratingId: null,
    isGenerating: false,
    generationQueue: []
  })
})
beforeEach(() => {
  metadata = []
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:new-chapter")
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
  vi.stubGlobal(
    "Audio",
    class extends EventTarget {
      duration = 12
      removeAttribute() {}
      load() {}
      constructor() {
        super()
        metadata.push(this)
      }
    }
  )
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})
it("releases a pending chapter when the generation panel unmounts", async () => {
  const view = mount()
  fireEvent.click(screen.getByRole("button", { name: "Generate all" }))
  await waitFor(() => expect(mocks.speech).toHaveBeenCalledOnce())
  view.unmount()
  expect(mocks.speech.mock.calls[0][1].signal.aborted).toBe(true)
  expect(studio.getState().chapters[0].status).toBe("pending")
})
it("allows the cancelled chapter to start again before an uncooperative provider settles", async () => {
  mount()
  fireEvent.click(screen.getByRole("button", { name: "Generate all" }))
  await waitFor(() => expect(mocks.speech).toHaveBeenCalledOnce())
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  expect(mocks.speech.mock.calls[0][1].signal.aborted).toBe(true)
  expect(studio.getState().chapters.map((c) => c.status)).toEqual(["pending", "pending"])
  expect(screen.getByRole("button", { name: "Generate all" })).toBeEnabled()
})

it("does not dispatch synthesis if provider settings resolve after cancellation", async () => {
  const context = deferred<unknown>()
  mocks.context.mockReturnValueOnce(context.promise)
  mount()
  fireEvent.click(screen.getByRole("button", { name: "Generate all" }))
  await waitFor(() => expect(mocks.context).toHaveBeenCalledOnce())
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  await act(async () =>
    context.resolve({ provider: "tldw", supported: true, utterance: "A", synthesize: mocks.speech })
  )
  expect(mocks.speech).not.toHaveBeenCalled()
})
it.each(["resolve", "reject"] as const)(
  "keeps a restarted generation intact when the old provider later chooses to %s",
  async (outcome) => {
    const old = deferred<Speech>(),
      restarted = deferred<Speech>()
    mocks.speech
      .mockReturnValueOnce(old.promise)
      .mockReturnValueOnce(restarted.promise)
      .mockResolvedValue(audioResult())
    mount()
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }))
    await waitFor(() => expect(mocks.speech).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    fireEvent.click(screen.getByRole("button", { name: /Generate (all|remaining)/ }))
    await waitFor(() => expect(mocks.speech).toHaveBeenCalledTimes(2))
    expect(mocks.speech.mock.calls.map(([text]) => text)).toEqual(["A", "A"])
    await act(async () => {
      if (outcome === "resolve") old.resolve(audioResult())
      else old.reject(new DOMException("Aborted", "AbortError"))
    })
    expect(studio.getState()).toMatchObject({
      isGenerating: true,
      currentGeneratingId: "A",
      generationQueue: ["A", "B"]
    })
    expect(metadata).toHaveLength(0)
    await act(async () => restarted.resolve(audioResult()))
    await waitFor(() => expect(metadata).toHaveLength(1))
    await act(async () => metadata[0].dispatchEvent(new Event("loadedmetadata")))
    await waitFor(() => expect(metadata).toHaveLength(2))
    await act(async () => metadata[1].dispatchEvent(new Event("loadedmetadata")))
    expect(studio.getState().chapters.map((c) => [c.id, c.status, c.audioDuration])).toEqual([
      ["A", "completed", 12],
      ["B", "completed", 12]
    ])
  }
)
it("releases only the new object URL on cancellation during audio metadata loading", async () => {
  studio.getState().updateChapter("A", { audioUrl: "blob:previous", audioBlob: new Blob(["old"]) })
  mocks.speech.mockResolvedValue(audioResult())
  mount()
  fireEvent.click(screen.getByRole("button", { name: "Generate all" }))
  await waitFor(() => expect(metadata).toHaveLength(1))
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  await act(async () => metadata[0].dispatchEvent(new Event("loadedmetadata")))
  expect(studio.getState().chapters[0]).toMatchObject({
    status: "pending",
    audioUrl: "blob:previous"
  })
  expect(URL.revokeObjectURL).toHaveBeenCalledExactlyOnceWith("blob:new-chapter")
  expect(mocks.speech).toHaveBeenCalledTimes(1)
})

it("treats a provider abort as cancellation and leaves an unrelated panel unmount harmless", async () => {
  mocks.speech.mockImplementation(
    (_text: string, { signal }: { signal: AbortSignal }) =>
      new Promise((_resolve, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true })
      })
  )
  const owner = renderHook(useAudiobookGeneration)
  const other = renderHook(useAudiobookGeneration)
  const onChapterError = vi.fn()
  const onChapterComplete = vi.fn()
  let result!: Promise<{ success: number; failed: number }>
  act(() => {
    result = owner.result.current.generateAllChapters({
      chapters: studio.getState().chapters,
      onChapterError,
      onChapterComplete
    })
  })
  await waitFor(() => expect(mocks.speech).toHaveBeenCalledOnce())
  other.unmount()
  expect(mocks.speech.mock.calls[0][1].signal.aborted).toBe(false)
  await act(async () => {
    owner.result.current.cancelGeneration()
    expect(await result).toEqual({ success: 0, failed: 0 })
  })
  expect(onChapterError).not.toHaveBeenCalled()
  expect(onChapterComplete).not.toHaveBeenCalled()
  expect(studio.getState()).toMatchObject({
    currentGeneratingId: null,
    isGenerating: false,
    generationQueue: []
  })
})

it("preserves a playable recording when its single-chapter regeneration leaves the editor", async () => {
  const old = new Blob(["original"])
  studio
    .getState()
    .updateChapter("A", { status: "completed", audioBlob: old, audioUrl: "blob:original" })
  const pending = deferred<Speech>()
  mocks.speech.mockReturnValue(pending.promise)
  const row = renderHook(useAudiobookGeneration)
  let run!: Promise<boolean>
  act(() => {
    run = row.result.current.generateSingleChapter(studio.getState().chapters[0])
  })
  await waitFor(() => expect(mocks.speech).toHaveBeenCalledOnce())
  row.unmount()
  expect(mocks.speech.mock.calls[0][1].signal.aborted).toBe(true)
  await act(async () => {
    pending.resolve(audioResult())
    expect(await run).toBe(false)
  })
  expect(studio.getState().chapters[0]).toMatchObject({
    status: "completed",
    audioBlob: old,
    audioUrl: "blob:original"
  })
  expect(URL.createObjectURL).not.toHaveBeenCalled()
  expect(URL.revokeObjectURL).not.toHaveBeenCalled()
})
