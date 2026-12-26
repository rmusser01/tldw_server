import { act, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, expect, it, vi } from "vitest"

vi.mock("@/hooks/useTTS", () => ({ useTTS: () => ({ speak: vi.fn(), cancel: vi.fn(), isSpeaking: false }) }))
import { FlashcardStudyAssistantPanel } from "../FlashcardStudyAssistantPanel"

type Recognition = {
  onresult?: (event: unknown) => void
  onerror?: (event: Event) => void
  onend?: () => void
}
let recognition: Recognition

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it("keeps dictated words across a pause, and what the reader typed, while it listens", () => {
  class FakeRecognition {
    start = vi.fn()
    stop = vi.fn()
    constructor() { recognition = this as Recognition }
  }
  vi.stubGlobal("SpeechRecognition", FakeRecognition)
  let now = 1_000_000
  vi.spyOn(Date, "now").mockImplementation(() => now)
  render(
    <MemoryRouter>
      <FlashcardStudyAssistantPanel cardUuid="card" messages={[]} defaultExpanded onRespond={vi.fn()} />
    </MemoryRouter>
  )
  const factCheck = screen.getByRole("button", { name: /fact.?check/i })
  fireEvent.click(factCheck)
  const box = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: /transcript/i })
  const say = (transcript: string) => act(() => recognition.onresult?.({ resultIndex: 0, results: [[{ transcript }]] }))
  fireEvent.click(screen.getByRole("button", { name: /start (dictation|listening)/i }))
  say("Mitochondria make ATP")
  act(() => {
    now += 8000
    recognition.onerror?.(Object.assign(new Event("error"), { error: "no-speech" }))
    recognition.onend?.()
  })
  expect(box().value).toBe("Mitochondria make ATP")
  say("by")
  expect(box().value).toBe("Mitochondria make ATP by")

  fireEvent.change(box(), { target: { value: "Mitochondria make ATP by respiration" } })
  fireEvent.click(factCheck)
  expect(box().value).toBe("Mitochondria make ATP by respiration")
  say("by day")
  expect(box().value).toBe("Mitochondria make ATP by respiration day")
})
