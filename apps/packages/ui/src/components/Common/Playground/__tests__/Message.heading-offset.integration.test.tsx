import React from "react"
import { App, ConfigProvider } from "antd"
import { act, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { TFunction } from "i18next"
import { PlaygroundMessage } from "../Message"
import { MessageContent, type MessageContentProps } from "../MessageContent"

const settings = vi.hoisted(() => new Map<string, unknown>())
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [settings.get(key) ?? fallback, vi.fn()]
}))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (key: string, fallback?: string) => fallback || key }) }))
vi.mock("@/hooks/useTTS", () => ({ useTTS: () => ({ cancel: vi.fn(), speak: vi.fn(), isSpeaking: false }) }))
vi.mock("@/hooks/useFeedback", () => ({ useFeedback: () => ({ thumb: null, detail: "", sourceFeedback: {}, canSubmit: false, isSubmitting: false, showThanks: false }) }))
vi.mock("@/hooks/useImplicitFeedback", () => ({ useImplicitFeedback: () => ({ trackDwellTime: vi.fn() }) }))
vi.mock("@/hooks/useServerCapabilities", () => ({ useServerCapabilities: () => ({ capabilities: {} }) }))
vi.mock("@/hooks/useTldwAudioStatus", () => ({ useTldwAudioStatus: () => ({ healthState: "ready", voicesAvailable: false }) }))
vi.mock("@/hooks/useDiscoSkills", () => ({ useDiscoSkills: () => ({ enabled: false, stats: null, triggerProbabilityBase: 0, persistComments: false }) }))
vi.mock("../MessageActionsBar", () => ({ MessageActionsBar: () => null }))
vi.mock("@/components/Sidepanel/Chat/FeedbackModal", () => ({ FeedbackModal: () => null }))

const messageProps: React.ComponentProps<typeof PlaygroundMessage> = {
  message: "# Answer", isBot: true, role: "assistant", name: "Assistant", currentMessageIndex: 0, totalMessages: 1,
  onRegenerate: vi.fn(), onContinue: vi.fn(), onEditFormSubmit: vi.fn(), isProcessing: false, isStreaming: false,
  conversationInstanceId: "heading-test"
}
const contentProps: MessageContentProps = {
  t: ((key: string, fallback?: string) => fallback || key) as TFunction,
  message: "# Answer", isBot: true, isStreaming: false, editMode: false, onEditFormSubmit: vi.fn(), onCloseEdit: vi.fn(),
  errorPayload: null, shouldRenderStreamingPlainText: false, renderGreetingMarkdown: false, assistantTextClass: "", chatTextClass: "",
  errorRecoveryActions: [], showInlineImageActions: false, canRegenerateImage: false, imageGenerationMetadata: null
}

describe.each(["safe_markdown", "st_compat"] as const)("Transcript heading propagation in %s", mode => {
  beforeEach(() => {
    settings.clear()
    settings.set("chatRichTextMode", mode)
  })

  it("keeps user and assistant Markdown sizes independent", async () => {
    settings.set("useMarkdownForUserMessage", true)
    settings.set("chatShowCharacterPortraits", false)
    settings.set("chatUserTextSize", "lg")
    settings.set("chatAssistantTextSize", "sm")
    render(
      <App>
        <PlaygroundMessage {...messageProps} isBot={false} role="user" name="You"
          message="**Question**" totalMessages={2} />
        <PlaygroundMessage {...messageProps} message="**Reply**" currentMessageIndex={1} totalMessages={2} />
      </App>
    )
    await act(async () => { await import("../../Markdown") })
    const question = await screen.findByText("Question", { selector: "strong" })
    const reply = await screen.findByText("Reply", { selector: "strong" })
    expect(question.closest(".prose")).toHaveClass("text-xl")
    expect(reply.closest(".prose")).toHaveClass("text-body")
    expect(reply.closest(".prose")).not.toHaveClass("text-message")
  })

  it("keeps Workspace turn headings between the panel title and the authored outline", async () => {
    settings.set("chatShowCharacterPortraits", false)
    settings.set("useMarkdownForUserMessage", true)
    render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <App>
          <h2>Workspace chat</h2>
          <PlaygroundMessage {...messageProps} dynamicUISurface="workspace" headingOffset={1}
            isBot={false} role="user" name="You" message="# Prompt" totalMessages={2} />
          <PlaygroundMessage {...messageProps} dynamicUISurface="workspace" headingOffset={1}
            hideEditAndRegenerate currentMessageIndex={1} totalMessages={2}
            generationInfo={{ model: "tldw:example" }}
            message={"## Answer\n\n#### Detail"} />
        </App>
      </ConfigProvider>
    )
    await act(async () => { await import("../../Markdown") })
    expect(await screen.findByRole("heading", { level: 4, name: "Answer" })).toBeVisible()
    expect(screen.getByRole("heading", { level: 4, name: "Prompt" })).toBeVisible()
    expect(screen.getByRole("heading", { level: 5, name: "Detail" })).toBeVisible()
    expect(screen.getAllByRole("heading", { level: 3 })).toHaveLength(2)
    for (const article of screen.getAllByTestId("chat-message")) {
      expect(article).toHaveAttribute("tabindex", "-1")
      expect(article).toHaveAttribute("data-transcript-message")
    }
  })

  for (const component of ["Message", "MessageContent"] as const) {
    const view = async (message: string, headingOffset?: number, greeting = false) => {
      render(
        <ConfigProvider theme={{ token: { motion: false } }}>
          <App>
            <h1>Chat Workspace</h1>
            {component === "Message"
              ? <PlaygroundMessage {...messageProps} message={message} headingOffset={headingOffset} message_type={greeting ? "greeting" : undefined} openReasoning />
              : <MessageContent {...contentProps} message={message} headingOffset={headingOffset} renderGreetingMarkdown={greeting} openReasoning />}
          </App>
        </ConfigProvider>
      )
      await act(async () => { await import("../../Markdown") })
    }

    it(`${component} keeps default transcript H1 elsewhere`, async () => {
      await view("# Answer")
      await screen.findByRole("heading", { level: 1, name: "Answer" })
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(2)
    })

    it(`${component} reserves H1 for the workspace page on answers`, async () => {
      await view("# Answer", 1)
      await screen.findByRole("heading", { level: 2, name: "Answer" })
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
    })

    it(`${component} offsets greeting headings`, async () => {
      await view("# Welcome", 1, true)
      await screen.findByRole("heading", { level: 2, name: "Welcome" })
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
    })

    it(`${component} offsets expanded reasoning as well as the final answer`, async () => {
      await view("<think>\n# Reasoning\n</think>\n# Answer", 1)
      await screen.findByRole("heading", { level: 2, name: "Answer" })
      await screen.findByRole("heading", { level: 2, name: "Reasoning" })
      expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
    })
  }
})
