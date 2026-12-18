import { fireEvent, render, screen, within } from "@testing-library/react"
import React from "react"
import { describe, expect, it, vi } from "vitest"

import type { Prompt } from "@/db/dexie/types"
import { InstructionsSheet, type InstructionsSheetProps } from "../InstructionsSheet"
import { PROMPT_TEMPLATES } from "../SystemPromptTemplates"

vi.mock("react-router-dom", () => ({
  Link: ({ children, to, ...rest }: { children: React.ReactNode; to: string; [key: string]: unknown }) => (
    <a href={to} {...rest}>{children}</a>
  )
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string; [k: string]: unknown }, opts?: Record<string, unknown>) => {
      const template = typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
      const vars = { ...(typeof fallback === "object" ? fallback : {}), ...(opts ?? {}) }
      return template.replace(/\{\{(\w+)\}\}/g, (_m, name) => String(vars[name] ?? ""))
    }
  })
}))

const template = PROMPT_TEMPLATES[0]
const prompt = (over: Partial<Prompt>): Prompt =>
  ({ id: "p", title: "P", content: "", is_system: true, createdAt: 0, ...over }) as Prompt
const brief = prompt({ id: "p1", title: "Research brief", content: "Be brief." })

const renderSheet = (over: Partial<InstructionsSheetProps> = {}) => {
  const props: InstructionsSheetProps = {
    onClose: vi.fn(),
    current: { typedText: template.content, templateId: template.id, libraryId: null },
    library: null,
    libraryResolving: false,
    libraryPrompts: [brief],
    defaultText: "",
    formattingGuideOn: false,
    onSave: vi.fn(),
    ...over
  }
  render(<InstructionsSheet {...props} />)
  return props
}

const box = () => screen.getByRole("textbox", { name: "Instructions text" }) as HTMLTextAreaElement
const source = () => screen.getByTestId("instructions-source")
const rowOf = (title: string) => screen.getByText(title).closest("li") as HTMLElement

describe("InstructionsSheet", () => {
  it("shows the template in use and its text", () => {
    renderSheet()
    expect(screen.getByRole("dialog", { name: "Instructions" })).toBeInTheDocument()
    expect(source()).toHaveTextContent(`Template · ${template.title}`)
    expect(box().value).toBe(template.content)
  })

  it("marks edits and reverts to the template", () => {
    renderSheet()
    fireEvent.change(box(), { target: { value: `${template.content} Be terse.` } })
    expect(source()).toHaveTextContent("(edited)")
    fireEvent.click(screen.getByRole("button", { name: "Revert to template" }))
    expect(box().value).toBe(template.content)
    expect(source()).not.toHaveTextContent("(edited)")
  })

  it("previews the first meaningful line but inserts the full prompt source", () => {
    const content = "\n# **Read** [[Guide|the guide]]\nKeep this detail."
    renderSheet({ libraryPrompts: [{ ...brief, system_prompt: content }] })
    fireEvent.click(screen.getByRole("tab", { name: /My library/ }))
    const row = within(rowOf("Research brief"))
    expect(row.getByText("Read the guide")).toBeInTheDocument()
    fireEvent.click(row.getByRole("button", { name: "Use" }))
    expect(box().value).toBe(content)
  })

  it("uses a library prompt and saves it as a selection", async () => {
    const props = renderSheet()
    fireEvent.click(screen.getByRole("tab", { name: /My library/ }))
    fireEvent.click(within(rowOf("Research brief")).getByRole("button", { name: "Use" }))
    expect(source()).toHaveTextContent("Library · Research brief")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await vi.waitFor(() => expect(props.onClose).toHaveBeenCalled())
    expect(props.onSave).toHaveBeenCalledWith({
      selectedSystemPrompt: "p1",
      systemPrompt: "",
      systemPromptTemplateId: null
    })
  })

  it("Cancel writes nothing after Use and edits", () => {
    const props = renderSheet()
    fireEvent.click(screen.getByRole("tab", { name: /My library/ }))
    fireEvent.click(within(rowOf("Research brief")).getByRole("button", { name: "Use" }))
    fireEvent.change(box(), { target: { value: "Something else" } })
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    expect(props.onSave).not.toHaveBeenCalled()
    expect(props.onClose).toHaveBeenCalled()
  })

  it("searches both tabs", () => {
    renderSheet({ libraryPrompts: [brief, prompt({ id: "z1", title: "Zebra notes", content: "Stripes." })] })
    expect(screen.getByRole("tab", { name: `Templates · ${PROMPT_TEMPLATES.length}` })).toBeInTheDocument()
    fireEvent.change(screen.getByRole("textbox", { name: "Search instructions" }), { target: { value: "zebra" } })
    expect(screen.getByRole("tab", { name: "Templates · 0" })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: "My library · 1" })).toBeInTheDocument()
  })

  it("keeps Use visible and marks the one in use", () => {
    renderSheet()
    const inUse = within(rowOf(template.title)).getByRole("button", { name: "In use" })
    expect(inUse).toBeDisabled()
    const useButtons = screen.getAllByRole("button", { name: "Use" })
    expect(useButtons).toHaveLength(PROMPT_TEMPLATES.length - 1)
    for (const button of useButtons) expect(button.closest(".opacity-0")).toBeNull()
  })

  it("says what else is sent", () => {
    renderSheet({
      current: { typedText: "Answer in French.", templateId: null, libraryId: null },
      defaultText: "D",
      formattingGuideOn: true
    })
    expect(source()).toHaveTextContent("Typed")
    expect(screen.getByText("Also sent first: your default instructions")).toBeInTheDocument()
    expect(screen.getByText(/Also sent: Markdown formatting guide/)).toBeInTheDocument()
  })

  it("points the formatting guide line at Settings", () => {
    renderSheet({ formattingGuideOn: true })
    expect(screen.getByRole("link", { name: "change in Settings" })).toHaveAttribute("href", "/settings/chat")
  })

  it("hides the formatting guide line in a character chat", () => {
    renderSheet({ formattingGuideOn: true, characterNote: { name: "Ada", saved: false } })
    expect(screen.queryByText(/Markdown formatting guide/)).toBeNull()
  })

  it("doesn't call the instructions this chat's", () => {
    renderSheet()
    expect(box()).toHaveAttribute("placeholder", "Tell the model how to answer.")
  })

  it("holds the sheet open and Save to one run while it saves", async () => {
    let finish: () => void = () => {}
    const onSave = vi.fn(() => new Promise<void>((resolve) => { finish = resolve }))
    const props = renderSheet({ onSave })
    fireEvent.change(box(), { target: { value: "Be brief." } })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    fireEvent.click(screen.getByRole("button", { name: /Save/ }))
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" })
    expect(onSave).toHaveBeenCalledTimes(1)
    expect(props.onClose).not.toHaveBeenCalled()
    finish()
    await vi.waitFor(() => expect(props.onClose).toHaveBeenCalledTimes(1))
  })

  it("keeps the draft when the backdrop is clicked", () => {
    const props = renderSheet()
    fireEvent.change(box(), { target: { value: "Half-written rules" } })
    const wrap = document.querySelector(".ant-modal-wrap") as HTMLElement
    fireEvent.mouseDown(wrap)
    fireEvent.mouseUp(wrap)
    fireEvent.click(wrap)
    expect(props.onClose).not.toHaveBeenCalled()
    expect(box().value).toBe("Half-written rules")
  })

  it("says the instructions replace the character's prompt without calling the chat saved", () => {
    renderSheet({
      characterNote: { name: "Ada", saved: true },
      defaultText: "Be kind.",
      current: { typedText: "Speak plainly.", templateId: null, libraryId: null }
    })
    expect(
      screen.getByText("In a character chat like this, these instructions replace Ada's own prompt. Leave the box empty to keep it.")
    ).toBeInTheDocument()
    expect(screen.queryByText(/saved character chat/i)).toBeNull()
    expect(screen.queryByText(/Also sent first/)).toBeNull()
  })

  it("says the character's own prompt is sent when nothing is typed", () => {
    renderSheet({
      characterNote: { name: "Ada", saved: true },
      defaultText: "Be kind.",
      current: { typedText: "", templateId: null, libraryId: null }
    })
    expect(source()).toHaveTextContent("Ada's own prompt")
  })

  it("saves a saved prompt as typed text in a saved character chat", async () => {
    const props = renderSheet({ characterNote: { name: "Ada", saved: true } })
    fireEvent.click(screen.getByRole("tab", { name: /My library/ }))
    fireEvent.click(within(rowOf("Research brief")).getByRole("button", { name: "Use" }))
    expect(
      screen.getByText("A character chat like this can't send a saved prompt, so Save keeps its text as typed instructions.")
    ).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await vi.waitFor(() => expect(props.onClose).toHaveBeenCalled())
    expect(props.onSave).toHaveBeenCalledWith({
      selectedSystemPrompt: null,
      systemPrompt: "Be brief.",
      systemPromptTemplateId: null
    })
  })

  it("says the character's prompt follows in other chats", () => {
    renderSheet({ characterNote: { name: "Ada", saved: false } })
    expect(screen.getByText("Ada's prompt is sent after these instructions.")).toBeInTheDocument()
  })

  it("says nothing about a character when there is none", () => {
    renderSheet()
    expect(screen.queryByText(/own prompt|prompt is sent after/)).toBeNull()
  })

  it("disables Save while the library prompt resolves", () => {
    renderSheet({
      current: { typedText: "", templateId: null, libraryId: "p1" },
      libraryResolving: true
    })
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled()
  })
})
