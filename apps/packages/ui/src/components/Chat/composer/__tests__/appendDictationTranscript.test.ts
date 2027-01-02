import { describe, expect, it } from "vitest"
import { appendDictationTranscript, type DictationSession } from "../utils"

type Step = string | { edit: string }

describe("appendDictationTranscript", () => {
  const dictate = (start: string, steps: Step[]) => {
    const session: DictationSession = {}
    return steps.reduce<string>((text, step) =>
      typeof step === "string" ? appendDictationTranscript(text, step, session) : step.edit, start)
  }

  it.each<[string, string, Step[], string]>([
    ["replaces interim words with the current ones", "", ["turn", "turn left", "Turn left now."], "Turn left now."],
    ["keeps the text that was there before", "Please", ["turn", "turn left"], "Please turn left"],
    ["keeps an edit and adds only the words heard since", "", ["ATP is made", { edit: "ATP is made by respiration" }, "ATP is made um"], "ATP is made by respiration um"],
    ["goes on replacing interim words after an edit", "", ["one", { edit: "One," }, "one two", "one three"], "One, three"],
    ["keeps the edit when the words heard before it are corrected", "", ["turn lift", { edit: "turn left" }, "Turn left now"], "turn left now"],
    ["does not bring back text that was sent or cleared", "", ["old words", { edit: "" }, "old words new"], "new"],
    ["changes nothing when the same transcript arrives again", "", ["one", { edit: "one!" }, "one", "one"], "one!"],
  ])("%s", (_name, start, steps, expected) => {
    expect(dictate(start, steps)).toBe(expected)
  })

  it("appends each finished transcript without a session", () => {
    expect(appendDictationTranscript("first", " second ")).toBe("first second")
  })
})
