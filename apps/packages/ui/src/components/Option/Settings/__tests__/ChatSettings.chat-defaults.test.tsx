import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const storage = vi.hoisted(() => ({ values: {} as Record<string, unknown>, set: vi.fn() }))
const server = vi.hoisted(() => ({ read: vi.fn(async () => "Be kind." as string | undefined), write: vi.fn(async () => {}) }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback?: string) => fallback ?? _key })
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [key in storage.values ? storage.values[key] : fallback, (value: unknown) => storage.set(key, value)]
}))
vi.mock("@/services/tldw-server", () => ({
  systemPromptForNonRagOption: server.read,
  setSystemPromptForNonRagOption: server.write
}))

import { PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY } from "@/utils/output-formatting-guide"
import { NewChatDefaultsSettings } from "../NewChatDefaultsSettings"

describe("Defaults for new chats in Settings › Chat", () => {
  beforeEach(() => {
    storage.values = {}
    storage.set.mockReset()
    server.write.mockClear()
  })

  it("keeps the Markdown formatting choice on the same key", () => {
    storage.values[PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY] = true
    render(<NewChatDefaultsSettings />)
    const toggle = screen.getByRole("switch", { name: "Ask models to format answers in Markdown" })
    expect(toggle).toBeChecked()
    fireEvent.click(toggle)
    expect(storage.set).toHaveBeenCalledWith(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)
  })

  it("edits the default instructions new chats start from", async () => {
    render(<NewChatDefaultsSettings />)
    const field = screen.getByRole("textbox", { name: "Default instructions" })
    await waitFor(() => expect(field).toHaveValue("Be kind."))
    fireEvent.change(field, { target: { value: "Be concise" } })
    await waitFor(() => expect(server.write).toHaveBeenCalledWith("Be concise"))
  })

  it("saves default instructions without leaving the box", async () => {
    render(<NewChatDefaultsSettings />)
    const field = screen.getByRole("textbox", { name: "Default instructions" })
    await waitFor(() => expect(field).toHaveValue("Be kind."))
    fireEvent.change(field, { target: { value: "Be brief." } })
    expect(server.write).toHaveBeenLastCalledWith("Be brief.")
  })

  it("keeps typing that beats a slow load", async () => {
    let finishLoad!: (value: string) => void
    server.read.mockImplementationOnce(() => new Promise<string>((resolve) => { finishLoad = resolve }))
    render(<NewChatDefaultsSettings />)
    const field = screen.getByRole("textbox", { name: "Default instructions" })
    fireEvent.change(field, { target: { value: "Mine" } })
    finishLoad("Old")
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(field).toHaveValue("Mine")
  })

  it("sits in Settings › Chat", async () => {
    const fs = await import("node:fs")
    const path = await import("node:path")
    const source = fs.readFileSync(path.resolve(__dirname, "../ChatSettings.tsx"), "utf8")
    expect(source).toContain("<NewChatDefaultsSettings />")
  })
})
