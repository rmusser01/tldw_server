// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  extractChatMacroMetadata,
  PlaygroundMessageMacroAddon
} from "../PlaygroundMessageMacroAddon"

vi.mock("@/services/chat-macros", () => ({
  cancelChatMacroRun: vi.fn(async () => ({ ok: true })),
  getChatMacroRun: vi.fn(async () => ({ ok: false, status: 404 }))
}))

describe("Horizon 2.1: PlaygroundMessageMacroAddon", () => {
  afterEach(() => {
    cleanup()
  })

  it("extracts valid chat_macro metadata and ignores unrelated metadata", () => {
    expect(extractChatMacroMetadata(null)).toBeNull()
    expect(extractChatMacroMetadata({ foo: "bar" })).toBeNull()
    expect(
      extractChatMacroMetadata({
        chat_macro: {
          run_id: "macro-run-42",
          command: "summarize",
          status: "running",
          branch_count: 2
        }
      })
    ).toEqual({
      run_id: "macro-run-42",
      name: null,
      command: "summarize",
      status: "running",
      detail_url: null,
      output_profile: null,
      branch_count: 2
    })
  })

  it("renders MacroStatusCard in /chat and invokes onOpenDetail when Details is clicked", () => {
    const onOpenDetail = vi.fn()
    render(
      <PlaygroundMessageMacroAddon
        metadataExtra={{
          chat_macro: {
            run_id: "macro-run-42",
            command: "summarize",
            status: "running",
            branch_count: 2
          }
        }}
        onOpenDetail={onOpenDetail}
      />
    )
    expect(
      screen.getByTestId("playground-macro-card-macro-run-42")
    ).toBeInTheDocument()
    expect(screen.getByText("/summarize")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "View macro run detail" }))
    expect(onOpenDetail).toHaveBeenCalledWith("macro-run-42")
  })
})
