import React from "react"
import { ConfigProvider } from "antd"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { afterEach, beforeAll, expect, it, vi } from "vitest"
import { useTimelineStore } from "@/store/timeline"
import { TimelineModal } from "../TimelineModal"

vi.mock("../GraphCanvas", () => ({ GraphCanvas: () => <div>Graph canvas</div> }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_: string, fallback: unknown) => [fallback]
}))
vi.mock("@/db/dexie/schema", () => ({
  db: {
    chatHistories: {
      get: async () => ({ id: "chat" }),
      where: () => ({ equals: () => ({ toArray: async () => [] }) })
    },
    messages: {
      where: () => ({ equals: () => ({ toArray: async () => [
        { id: "a", role: "user", createdAt: 1, content: "Explain", history_id: "chat" },
        { id: "b", role: "assistant", name: "Cedar", modelName: "Cedar", metadataExtra: { model_id: "tldw:Atlas" }, createdAt: 2, parent_message_id: "a", content: "# First", history_id: "chat" },
        { id: "c", role: "assistant", modelId: "tldw:Birch", createdAt: 3, parent_message_id: "a", content: "**Second**", history_id: "chat" }
      ] }) })
    }
  }
}))

const i18n = createInstance()
beforeAll(async () => {
  await import("@/components/Common/Markdown")
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
})
afterEach(() => useTimelineStore.getState().closeTimeline())

it("reads timeline messages, alternatives and matching results without the canvas", async () => {
  await useTimelineStore.getState().openTimeline("chat")
  render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <I18nextProvider i18n={i18n}><TimelineModal /></I18nextProvider>
    </ConfigProvider>
  )
  const toggle = screen.getByRole("button", { name: "Messages" })
  expect(toggle).toHaveAttribute("aria-pressed", "false")
  fireEvent.click(toggle)
  expect(toggle).toHaveAttribute("aria-pressed", "true")
  expect(screen.queryByText("Graph canvas")).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Zoom in" })).not.toBeInTheDocument()
  const list = screen.getByRole("region", { name: "Timeline messages" })
  expect(list).not.toHaveAttribute("aria-live")
  const turns = within(list).getAllByRole("article")
  expect(turns).toHaveLength(3)
  expect(turns[0]).toHaveAccessibleName(/You.*1 of 3/)
  expect(turns[1]).toHaveAccessibleName(/Assistant.*Cedar, Atlas.*2 of 3/)
  expect(turns[2]).toHaveAccessibleName(/Assistant.*Birch.*3 of 3/)
  expect(within(list).getAllByRole("heading", { level: 2 })).toHaveLength(3)
  await within(list).findByRole("heading", { level: 3, name: "First" })
  await waitFor(() => expect(within(turns[2]).getByText("Alternative reply")).toBeVisible())
  fireEvent.keyDown(list, { key: "ArrowUp", altKey: true })
  expect(turns[2]).toHaveFocus()
  fireEvent.keyDown(turns[2], { key: "ArrowUp", altKey: true })
  expect(turns[1]).toHaveFocus()
  const actions = within(turns[1]).getByRole("button", { name: "Message actions" })
  fireEvent.click(actions)
  const branch = within(turns[1]).getByRole("button", { name: /branch from here/i })
  expect(branch).toBeEnabled()
  branch.focus()
  fireEvent.keyDown(branch, { key: "Escape", keyCode: 27 })
  expect(actions).toHaveFocus()
  expect(actions).toHaveAttribute("aria-expanded", "false")
  fireEvent.change(screen.getByRole("textbox", { name: "Search messages" }), { target: { value: "Second" } })
  await waitFor(() => expect(within(list).getAllByRole("article")).toHaveLength(1))
  expect(within(list).getByRole("article")).toHaveAccessibleName(/Birch.*1 of 1/)
  fireEvent.click(toggle)
  expect(screen.getByText("Graph canvas")).toBeVisible()
})
