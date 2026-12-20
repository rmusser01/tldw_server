import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { getGlobalAudioCaptureSessionCoordinator } from "@/audio"
import { RpgTurnComposer } from "../RpgTurnComposer"

const api = vi.hoisted(() => ({
  transcribeAudio: vi.fn(),
  synthesizeSpeech: vi.fn(),
  appendRoleplayResumeInput: vi.fn(),
  loadServicePromptSnapshot: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: api.loadServicePromptSnapshot
}))
vi.mock("@/services/tldw/rpg", () => ({ rpg: {} }))
vi.mock("@/services/tldw/server-capabilities", () => ({
  getServerCapabilities: vi.fn()
}))

const mic = vi.fn()
const stopTrack = vi.fn()
const play = vi.fn()
const pause = vi.fn()
const revoke = vi.fn()
const stream = { getTracks: () => [{ stop: stopTrack }] }
const coordinator = getGlobalAudioCaptureSessionCoordinator()
const requestScope = {
  userId: 8,
  config: { serverUrl: "https://example.test" }
}
let account: AbortController

class Recorder {
  static current: Recorder
  delay?: Promise<void>
  onerror?: () => void
  state = "inactive"
  mimeType = "audio/webm"
  ondataavailable?: (chunk: { data: Blob }) => void
  onstop?: () => void
  start() {
    Recorder.current = this
    this.state = "recording"
  }
  async stop() {
    this.state = "inactive"
    await this.delay
    this.ondataavailable?.({ data: new Blob(["speech"]) })
    this.onstop?.()
  }
}

function pending<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

const button = (name: string) => screen.getByRole("button", { name })
const click = (name: string) => fireEvent.click(button(name))
const change = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })

const composer = (session = 1, narration = "The bell rings.") => (
  <RpgTurnComposer
    sessionId={session}
    chatId="chat"
    onRefresh={vi.fn()}
    history={[
      { id: "s", role: "system", content: "Private prompt", created_at: "" },
      { id: "u", role: "user", content: "My secret", created_at: "" },
      {
        id: "a",
        role: "assistant",
        content: JSON.stringify({
          narration,
          events: [
            {
              event_type: "note.added",
              event_payload: { note_id: "n", text: "Private note" }
            }
          ]
        }),
        created_at: ""
      }
    ]}
  />
)

async function openVoice() {
  const view = render(composer())
  click("Voice")
  const hold = await screen.findByRole("button", { name: "Hold to talk" })
  return { ...view, hold }
}

async function record(hold: HTMLElement) {
  fireEvent.pointerDown(hold, { button: 0, pointerId: 1 })
  await screen.findByText(/Recording…/)
  fireEvent.pointerUp(hold, { pointerId: 1 })
  await screen.findByRole("button", { name: "Transcribe recording" })
}

describe("RPG voice", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    account = new AbortController()
    api.loadServicePromptSnapshot.mockResolvedValue({
      requestScope,
      scopeSignal: account.signal,
      release: vi.fn()
    })
    api.transcribeAudio.mockResolvedValue({ text: "I sing." })
    api.synthesizeSpeech.mockResolvedValue(new ArrayBuffer(32))
    mic.mockResolvedValue(stream)
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: mic } })
    vi.stubGlobal("MediaRecorder", Recorder)
    vi.stubGlobal(
      "Audio",
      class {
        play = play
        pause = pause
        constructor(public src: string) {}
      }
    )
    vi.stubGlobal(
      "URL",
      class extends URL {
        static createObjectURL = () => "blob:speech"
        static revokeObjectURL = revoke
      }
    )
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("keeps recorded audio local until requested and inserts only reviewed text into the current action", async () => {
    const { hold } = await openVoice()
    expect(mic).not.toHaveBeenCalled()
    change("Player action", "I stand.")
    await record(hold)
    expect(stopTrack).toHaveBeenCalledOnce()
    expect(coordinator.getActiveOwner()).toBeNull()
    expect(api.transcribeAudio).not.toHaveBeenCalled()
    change("Transcription model", "base")
    click("Transcribe recording")
    await screen.findByDisplayValue("I sing.")
    expect(api.transcribeAudio).toHaveBeenCalledWith(
      expect.objectContaining({ type: "audio/webm", size: 6 }),
      {
        requestScope,
        signal: expect.any(AbortSignal),
        model: "base",
        ephemeral: true
      }
    )
    expect(screen.getByLabelText("Player action")).toHaveValue("I stand.")
    change("Transcript", "I speak.")
    change("Player action", "I bow.")
    click("Insert into action")
    expect(screen.getByLabelText("Player action")).toHaveValue(
      "I bow. I speak."
    )
    expect(screen.queryByLabelText("Transcript")).toBeNull()
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled()
  })

  it.each([" ", "Enter"])("records only during a held %j key", async (key) => {
    const { hold } = await openVoice()
    fireEvent.keyDown(hold, { key })
    fireEvent.keyDown(hold, { key, repeat: true })
    await screen.findByText(/Recording…/)
    expect(coordinator.getActiveOwner()).toBe("push_to_talk")
    fireEvent.keyUp(hold, { key })
    await screen.findByRole("button", { name: "Transcribe recording" })
    expect(mic).toHaveBeenCalledOnce()
    expect(stopTrack).toHaveBeenCalledOnce()
    expect(api.transcribeAudio).not.toHaveBeenCalled()
  })

  it("discards the pending clip after a second press and cancel during finalization", async () => {
    const { hold } = await openVoice()
    const finalize = pending<void>()
    fireEvent.pointerDown(hold, { button: 0, pointerId: 1 })
    await screen.findByText(/Recording…/)
    Recorder.current.delay = finalize.promise
    fireEvent.pointerUp(hold, { pointerId: 1 })
    expect(stopTrack).toHaveBeenCalledOnce()
    fireEvent.pointerDown(hold, { button: 0, pointerId: 2 })
    click("Cancel recording")
    await act(async () => finalize.resolve())
    expect(screen.queryByText("Transcribe recording")).toBeNull()
    expect(coordinator.getActiveOwner()).toBeNull()
    expect(mic).toHaveBeenCalledOnce()
    expect(api.transcribeAudio).not.toHaveBeenCalled()
  })

  it("releases the microphone when the hold ends before the first render", async () => {
    const { hold } = await openVoice()
    await act(async () => {
      fireEvent.pointerDown(hold, { button: 0, pointerId: 1 })
      fireEvent.pointerUp(hold, { pointerId: 1 })
    })
    expect(stopTrack).toHaveBeenCalledOnce()
    expect(coordinator.getActiveOwner()).toBeNull()
    expect(screen.queryByText("Transcribe recording")).toBeNull()
  })

  it.each(["release", "cancel"])(
    "discards permission granted after %s",
    async (action) => {
      const permission = pending<typeof stream>()
      mic.mockReturnValueOnce(permission.promise)
      const { hold } = await openVoice()
      fireEvent.keyDown(hold, { key: " " })
      expect(mic).toHaveBeenCalledOnce()
      if (action === "release") fireEvent.keyUp(hold, { key: " " })
      else click("Cancel recording")
      expect(coordinator.getActiveOwner()).toBeNull()
      await act(async () => permission.resolve(stream))
      expect(stopTrack).toHaveBeenCalledOnce()
      expect(api.transcribeAudio).not.toHaveBeenCalled()
      expect(screen.queryByText("Transcribe recording")).toBeNull()
    }
  )

  it.each(["cancel", "blur", "pointercancel", "account"])(
    "discards active capture on %s",
    async (action) => {
      const { hold } = await openVoice()
      fireEvent.pointerDown(hold, { button: 0, pointerId: 1 })
      await screen.findByText(/Recording…/)
      if (action === "cancel") click("Cancel recording")
      if (action === "blur") fireEvent.blur(window)
      if (action === "pointercancel")
        fireEvent.pointerCancel(hold, { pointerId: 1 })
      if (action === "account") act(() => account.abort())
      expect(stopTrack).toHaveBeenCalledOnce()
      expect(coordinator.getActiveOwner()).toBeNull()
      expect(screen.queryByText("Transcribe recording")).toBeNull()
      expect(api.transcribeAudio).not.toHaveBeenCalled()
    }
  )

  it.each(["cancel", "account", "session"])(
    "aborts transcription on %s and ignores a late response",
    async (action) => {
      const result = pending<{ text: string }>()
      api.transcribeAudio.mockReturnValueOnce(result.promise)
      const { hold, rerender } = await openVoice()
      await record(hold)
      click("Transcribe recording")
      await waitFor(() => expect(api.transcribeAudio).toHaveBeenCalledOnce())
      const options = api.transcribeAudio.mock.calls[0][1]
      expect(options.model).toBeUndefined()
      if (action === "cancel") click("Cancel transcription")
      if (action === "account") act(() => account.abort())
      if (action === "session") rerender(composer(2))
      expect(options.signal.aborted).toBe(true)
      await act(async () => result.resolve({ text: "Discarded" }))
      expect(screen.queryByLabelText("Transcript")).toBeNull()
      expect(screen.getByLabelText("Player action")).toHaveValue("")
    }
  )

  it("shows a recorder failure even after the key is released", async () => {
    const { hold } = await openVoice()
    fireEvent.keyDown(hold, { key: " " })
    await screen.findByText(/Recording…/)
    act(() => Recorder.current.onerror?.())
    fireEvent.keyUp(hold, { key: " " })
    expect(screen.getByRole("alert")).toHaveTextContent(/recording/i)
    expect(stopTrack).toHaveBeenCalledOnce()
    expect(api.transcribeAudio).not.toHaveBeenCalled()
  })

  it("stops playback when the visible reply changes", async () => {
    const { rerender } = await openVoice()
    click("Play latest reply")
    await waitFor(() => expect(play).toHaveBeenCalledOnce())
    rerender(composer(1, "The door opens."))
    expect(pause).toHaveBeenCalledOnce()
    expect(revoke).toHaveBeenCalledWith("blob:speech")
  })

  it("allows typing after permission denial and after transcription failure", async () => {
    mic.mockRejectedValueOnce(new DOMException("Denied", "NotAllowedError"))
    api.transcribeAudio.mockRejectedValueOnce(new Error("private"))
    const { hold } = await openVoice()
    fireEvent.keyDown(hold, { key: "Enter" })
    expect(await screen.findByRole("alert")).toHaveTextContent(/permission/i)
    change("Player action", "Use text")
    await record(hold)
    click("Transcribe recording")
    expect(await screen.findByRole("alert")).toHaveTextContent(/transcri/i)
    expect(screen.getByLabelText("Player action")).toHaveValue("Use text")
    expect(button("Send action")).toBeEnabled()
  })

  it.each(["stop", "unmount", "account"])(
    "speaks only visible narration with an NPC voice and releases resources on %s",
    async (action) => {
      const { unmount } = await openVoice()
      expect(api.synthesizeSpeech).not.toHaveBeenCalled()
      change("NPC voice", "am_michael")
      click("Play latest reply")
      await waitFor(() => expect(play).toHaveBeenCalledOnce())
      expect(api.synthesizeSpeech).toHaveBeenCalledWith(
        "The bell rings.",
        expect.objectContaining({
          requestScope,
          signal: expect.any(AbortSignal),
          model: "kokoro",
          voice: "am_michael"
        })
      )
      if (action === "stop") click("Stop playback")
      if (action === "unmount") unmount()
      if (action === "account") act(() => account.abort())
      expect(pause).toHaveBeenCalledOnce()
      expect(revoke).toHaveBeenCalledWith("blob:speech")
    }
  )

  it("cancels pending speech before playback and keeps the reply on provider failure", async () => {
    const result = pending<ArrayBuffer>()
    api.synthesizeSpeech
      .mockReturnValueOnce(result.promise)
      .mockRejectedValueOnce(new Error("private"))
    await openVoice()
    click("Play latest reply")
    await waitFor(() => expect(api.synthesizeSpeech).toHaveBeenCalledOnce())
    click("Stop playback")
    expect(api.synthesizeSpeech.mock.calls[0][1].signal.aborted).toBe(true)
    await act(async () => result.resolve(new ArrayBuffer(16)))
    expect(play).not.toHaveBeenCalled()
    click("Play latest reply")
    expect(await screen.findByRole("alert")).toHaveTextContent(/play/i)
    expect(screen.getByText("The bell rings.")).toBeVisible()
    expect(screen.queryByText("private")).toBeNull()
  })
})
