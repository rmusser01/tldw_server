import { describe, expect, it } from "vitest"
import {
  describeInstructions,
  resolveInstructionsSave
} from "../instructions-state"

const research = { id: "research", title: "Research assistant", content: "Cite sources." }
const brief = { id: "p1", title: "Research brief", content: "Be brief." }

describe("describeInstructions", () => {
  it("names an unedited template", () => {
    expect(describeInstructions({ typedText: "Cite sources.", template: research, library: null, defaultText: "" }))
      .toEqual({ kind: "template", title: "Research assistant", edited: false, text: "Cite sources.", revertText: null, defaultSentFirst: false })
  })
  it("marks an edited template and offers its text back", () => {
    expect(describeInstructions({ typedText: "Cite sources. Be terse.", template: research, library: null, defaultText: "" }))
      .toMatchObject({ kind: "template", edited: true, revertText: "Cite sources." })
  })
  it("shows a library prompt's own text when nothing is typed", () => {
    expect(describeInstructions({ typedText: "", template: null, library: brief, defaultText: "Default." }))
      .toEqual({ kind: "library", title: "Research brief", edited: false, text: "Be brief.", revertText: null, defaultSentFirst: false })
  })
  it("does not call a restored copy of the library text an edit", () => {
    expect(describeInstructions({ typedText: "Be brief.", template: null, library: brief, defaultText: "" }))
      .toMatchObject({ kind: "library", edited: false, revertText: null })
  })
  it("treats different typed text over a library prompt as an edit of it", () => {
    expect(describeInstructions({ typedText: "Be very brief.", template: null, library: brief, defaultText: "" }))
      .toMatchObject({ kind: "library", edited: true, text: "Be very brief.", revertText: "Be brief." })
  })
  it("says the default is sent first under typed text", () => {
    expect(describeInstructions({ typedText: "Answer in French.", template: null, library: null, defaultText: "Default." }))
      .toMatchObject({ kind: "typed", defaultSentFirst: true })
  })
  it("names the default when nothing else is set", () => {
    expect(describeInstructions({ typedText: "", template: null, library: null, defaultText: "Default." }))
      .toMatchObject({ kind: "default", text: "", defaultSentFirst: false })
  })
  it("shows none when nothing resolves", () => {
    expect(describeInstructions({ typedText: "", template: null, library: null, defaultText: "" }).kind).toBe("none")
  })
})

describe("resolveInstructionsSave", () => {
  it("an empty box clears everything", () => {
    expect(resolveInstructionsSave({ text: "  ", templateId: "research", libraryId: "p1" }, brief))
      .toEqual({ selectedSystemPrompt: null, systemPrompt: "", systemPromptTemplateId: null })
  })
  it("keeps an unedited library prompt as a selection", () => {
    expect(resolveInstructionsSave({ text: "Be brief.", templateId: null, libraryId: "p1" }, brief))
      .toEqual({ selectedSystemPrompt: "p1", systemPrompt: "", systemPromptTemplateId: null })
  })
  it("saves an edited library prompt as typed text over the selection", () => {
    expect(resolveInstructionsSave({ text: "Be very brief.", templateId: null, libraryId: "p1" }, brief))
      .toEqual({ selectedSystemPrompt: "p1", systemPrompt: "Be very brief.", systemPromptTemplateId: null })
  })
  it("keeps a saved prompt as typed text in a saved character chat", () => {
    const draft = { text: "Be brief.", templateId: null, libraryId: "p1" }
    expect(resolveInstructionsSave(draft, brief, { savedCharacterChat: true }))
      .toEqual({ selectedSystemPrompt: null, systemPrompt: "Be brief.", systemPromptTemplateId: null })
    expect(resolveInstructionsSave(draft, brief))
      .toEqual({ selectedSystemPrompt: "p1", systemPrompt: "", systemPromptTemplateId: null })
  })
  it("keeps a staged server prompt as typed text in a saved character chat", () => {
    const serverPrompt = { id: 7, title: "Server rules", text: "Follow the house style." }
    expect(resolveInstructionsSave(
      { text: "Follow the house style.", templateId: null, libraryId: null, serverPrompt },
      null,
      { savedCharacterChat: true }
    )).toEqual({ selectedSystemPrompt: null, systemPrompt: "Follow the house style.", systemPromptTemplateId: null })
  })
  it("saves a staged server prompt as a request to copy it", () => {
    const serverPrompt = { id: 7, title: "Server rules", text: "Follow the house style." }
    expect(resolveInstructionsSave({ text: "Follow the house style.", templateId: null, libraryId: null, serverPrompt }, null))
      .toEqual({ selectedSystemPrompt: null, systemPrompt: "", systemPromptTemplateId: null, serverPromptId: 7, previewedServerText: serverPrompt.text })
    expect(resolveInstructionsSave({ text: "Follow it loosely.", templateId: null, libraryId: null, serverPrompt }, null))
      .toEqual({ selectedSystemPrompt: null, systemPrompt: "Follow it loosely.", systemPromptTemplateId: null, serverPromptId: 7, previewedServerText: serverPrompt.text })
  })
  it("keeps the template id on an edited template", () => {
    expect(resolveInstructionsSave({ text: "Cite sources. Be terse.", templateId: "research", libraryId: null }, null))
      .toEqual({ selectedSystemPrompt: null, systemPrompt: "Cite sources. Be terse.", systemPromptTemplateId: "research" })
  })
})
