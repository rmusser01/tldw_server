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
