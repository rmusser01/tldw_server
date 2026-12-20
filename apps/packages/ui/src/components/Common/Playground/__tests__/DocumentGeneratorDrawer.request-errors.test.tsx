// @vitest-environment jsdom
import React from "react"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { render, screen, waitFor } from "@testing-library/react"
import { ConfigProvider, message } from "antd"
import { expect, it, vi } from "vitest"

import { tldwClient } from "@/services/tldw/TldwApiClient"
import { DocumentGeneratorDrawer } from "../DocumentGeneratorDrawer"

vi.mock("antd", async (importOriginal) => {
  const antd = await importOriginal<typeof import("antd")>()
  return { ...antd, message: { ...antd.message, error: vi.fn() } }
})

vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string | { defaultValue?: string }) =>
    typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  return { useTranslation: () => ({ t }) }
})

vi.mock("@/hooks/useChatModelCatalog", () => ({
  EMPTY_CHAT_MODELS: [],
  useChatModelCatalog: () => ({})
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({ capabilities: { hasChatDocuments: true } })
}))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: () => "standard"
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(),
    listChatDocuments: vi.fn()
  }
}))

it("shows plain recovery copy when Chat document listing is rate limited", async () => {
  vi.mocked(tldwClient.listChatDocuments).mockRejectedValueOnce(
    Object.assign(new Error("rate_limited (GET /api/v1/chat/documents)"), { status: 429 }),
  )

  render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <DocumentGeneratorDrawer open onClose={() => undefined} conversationId="chat-1" />
    </ConfigProvider>,
    { wrapper: LiveAnnouncer }
  )

  await waitFor(() => expect(message.error).toHaveBeenCalledWith(
    "Could not load documents. Wait a moment and try again.",
  ))
  expect(screen.getByTestId("live-announcer-assertive")).toHaveTextContent("Could not load documents. Wait a moment and try again.")
})
