import React from "react"
import { render, screen } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeAll, expect, it, vi } from "vitest"
import { StoredChatTranscript } from "../StoredChatTranscript"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === "chatUserTextSize" ? "lg" : key === "chatAssistantTextSize" ? "sm" : fallback
  ]
}))

const i18n = createInstance()
beforeAll(async () => {
  await import("@/components/Common/Markdown")
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
})

it("names stored replies with the recorded model and keeps placeholders out of the outline", () => {
  const base = { history_id: "chat", createdAt: 1, role: "assistant", name: "Cedar", content: "Text" }
  const messages = [
    { ...base, id: "1", modelName: "Cedar", metadataExtra: { model_id: "tldw:recorded" }, generationInfo: { model: "old" } },
    { ...base, id: "2", modelId: "requested", generationInfo: { routing: { resolved_model: "tldw:routed" } } },
    { ...base, id: "3", modelName: "tldw:auto", modelId: "unknown" },
    { ...base, id: "4", role: "user", name: "You", metadataExtra: { model_id: "irrelevant" } }
  ]
  render(<I18nextProvider i18n={i18n}><StoredChatTranscript messages={messages} /></I18nextProvider>)
  const turns = screen.getAllByRole("article")
  expect(turns[0]).toHaveAccessibleName(/Cedar, recorded, .*1 of 4/)
  expect(turns[1]).toHaveAccessibleName(/Cedar, routed, .*2 of 4/)
  expect(turns[2]).not.toHaveAccessibleName(/auto|unknown/)
  expect(turns[3]).not.toHaveAccessibleName(/irrelevant/)
  expect(screen.getAllByRole("heading", { level: 2 })[0]).toHaveTextContent("Cedar, recorded")
})

it("applies reading sizes to stored user and assistant Markdown only", async () => {
  const messages = ["user", "assistant", "system", "tool"].map(role => ({
    role, id: role, history_id: "chat", createdAt: 1, name: role, content: "**" + role + " text**"
  }))
  render(
    <I18nextProvider i18n={i18n}>
      <StoredChatTranscript messages={messages} />
    </I18nextProvider>
  )
  for (const [role, size] of [["user", "text-xl"], ["assistant", "text-body"], ["system", "prose-sm"], ["tool", "prose-sm"]]) {
    const body = (await screen.findByText(role + " text", { selector: "strong" })).closest(".prose")
    expect(body).toHaveClass(size)
    if (size !== "prose-sm") expect(body).not.toHaveClass("prose-sm")
  }
})

it("shows stored assistant failures as plain recovery text without rendering diagnostic Markdown", async () => {
  const content = "__tldw_error__:" + JSON.stringify({
    summary: "Chat failed.", hint: "Try again.", detail: "private_trace [log](https://example.org)"
  })
  const base = { history_id: "chat", createdAt: 1, role: "assistant", name: "Cedar" }
  const messages = [
    { ...base, id: "failed", content },
    { ...base, id: "clipped", content: content.slice(0, -3) }
  ]
  const { container } = render(
    <I18nextProvider i18n={i18n}><StoredChatTranscript messages={messages} /></I18nextProvider>
  )
  expect(container).not.toHaveTextContent(/private_trace|tldw_error/)
  expect(await screen.findByText("Chat failed. Try again.")).toHaveClass("text-body")
  expect(screen.getByText("Could not complete the chat request.")).toBeVisible()
  expect(screen.queryByRole("link")).toBeNull()
  expect(messages[0].content).toBe(content)
})
