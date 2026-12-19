import React from "react"
import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { afterEach, beforeAll, expect, it, vi } from "vitest"
import { useTimelineStore } from "@/store/timeline"
import { TIMELINE_ACTION_EVENT } from "@/utils/timeline-actions"
import { TimelineModal } from "../TimelineModal"

vi.mock("../GraphCanvas", () => ({ GraphCanvas: () => <div>Graph canvas</div> }))
const repeated = vi.hoisted(() => {
  const reply = { role: "assistant", name: "Cedar", modelId: "Atlas", content: "Agreed" }
  return [
    { ...reply, id: "first", history_id: "root", createdAt: 1 },
    { ...reply, id: "second", history_id: "root", createdAt: 2 },
    { ...reply, id: "copy", history_id: "branch", createdAt: 3 },
    { ...reply, id: "retry", history_id: "branch", createdAt: 4 },
    { ...reply, id: "other-model", history_id: "model", createdAt: 5, modelId: "Birch" },
    { ...reply, id: "other-name", history_id: "name", createdAt: 6, name: "Iris" },
    { ...reply, id: "other-role", history_id: "role", createdAt: 7, role: "user" }
  ]
})
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_: string, fallback: unknown) => [fallback]
}))
vi.mock("@/db/dexie/schema", () => ({
  db: {
    chatHistories: {
      get: async (id: string) => ({ id, root_id: id === "branch" ? "root" : id }),
      where: () => ({ equals: (root: string) => ({ toArray: async () =>
        root === "root" ? ["branch", "model", "name", "role"].map(id => ({ id })) : []
      }) })
    },
    messages: {
      bulkGet: async (ids: string[]) => ids.map(id => repeated.find(row => row.id === id)),
      where: () => ({ equals: (id: string) => ({ toArray: async () => id !== "chat"
        ? repeated.filter(row => row.history_id === id) : [
        { id: "a", role: "user", createdAt: 1, content: "Explain", history_id: "chat" },
        { id: "b", role: "assistant", name: "Cedar", modelName: "Cedar", metadataExtra: { model_id: "tldw:Atlas" }, createdAt: 2, parent_message_id: "a", content: "<think>scratchpad</think>\n# First\n\n**Plan** with `code`\n\n![chart](https://example.org/chart.png)", history_id: "chat" },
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

it("keeps message formatting and search highlights when switching from details to reading mode", async () => {
  await useTimelineStore.getState().openTimeline("chat", "b")
  render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <I18nextProvider i18n={i18n}><TimelineModal /></I18nextProvider>
    </ConfigProvider>
  )
  const details = screen.getByRole("region", { name: "Message content" })
  await within(details).findByRole("heading", { level: 3, name: "First" })
  expect(within(details).getByText("code").tagName).toBe("CODE")
  expect(details.querySelector("img")).toBeNull()
  expect(details).not.toHaveTextContent("scratchpad")
  const input = screen.getByRole("textbox", { name: "Search messages" })
  fireEvent.change(input, { target: { value: "Plan" } })
  await screen.findByText("1 match")
  expect(details.querySelector("strong mark")).toHaveTextContent("Plan")
  fireEvent.click(screen.getByRole("button", { name: "Close message details" }))
  expect(details).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Messages" }))
  const list = screen.getByRole("region", { name: "Timeline messages" })
  await waitFor(() => expect(list.querySelector("strong mark")).toHaveTextContent("Plan"))
  expect(list).not.toHaveTextContent("scratchpad")
  act(() => useTimelineStore.getState().setSearchMode("regex"))
  fireEvent.change(input, { target: { value: "Fi.st" } })
  await waitFor(() => expect(list.querySelector("h3 mark")).toHaveTextContent("First"))
  expect(list.querySelector("strong mark")).toBeNull()
  fireEvent.change(input, { target: { value: "scratchpad" } })
  await screen.findByText("No matches")
  expect(within(list).queryByRole("article")).toBeNull()
})

it("keeps separate speakers and occurrences while joining corresponding branch copies", async () => {
  await useTimelineStore.getState().openTimeline("branch")
  const turns = useTimelineStore.getState().graph?.nodes.filter(node => node.type !== "root")
  expect(turns?.map(node => node.message_ids)).toEqual([
    ["first", "copy"], ["second", "retry"], ["other-model"], ["other-name"], ["other-role"]
  ])
  expect(turns?.map(node => node.is_current)).toEqual([true, true, false, false, false])
})

it("navigates matching repeated replies and branches from the focused occurrence in the open chat", async () => {
  await useTimelineStore.getState().openTimeline("branch")
  render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <I18nextProvider i18n={i18n}><TimelineModal /></I18nextProvider>
    </ConfigProvider>
  )
  fireEvent.click(screen.getByRole("button", { name: "Messages" }))
  fireEvent.change(screen.getByRole("textbox", { name: "Search messages" }), { target: { value: "Agreed" } })
  await screen.findByText("5 matches")
  const list = screen.getByRole("region", { name: "Timeline messages" })
  const turns = within(list).getAllByRole("article")
  expect(turns[2]).toHaveAccessibleName(/Cedar, Birch.*3 of 5/)
  expect(turns[3]).toHaveAccessibleName(/Iris, Atlas.*4 of 5/)
  expect(turns[4]).toHaveAccessibleName(/You, Cedar.*5 of 5/)
  const down = { key: "ArrowDown", altKey: true }
  fireEvent.keyDown(list, down)
  fireEvent.keyDown(turns[0], down)
  expect(turns[1]).toHaveFocus()
  expect(turns[1]).toHaveAccessibleName(/Cedar, Atlas.*2 of 5/)
  const onAction = vi.fn()
  window.addEventListener(TIMELINE_ACTION_EVENT, onAction)
  try {
    fireEvent.click(within(turns[1]).getByRole("button", { name: "Message actions" }))
    fireEvent.click(within(turns[1]).getByRole("button", { name: /branch from here/i }))
    await waitFor(() => expect(onAction).toHaveBeenCalledWith(expect.objectContaining({
      detail: { action: "branch", historyId: "branch", messageId: "retry" }
    })))
  } finally {
    window.removeEventListener(TIMELINE_ACTION_EVENT, onAction)
  }
})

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
  await waitFor(() => expect(list.querySelector("strong mark")).toHaveTextContent("Second"))
  fireEvent.click(toggle)
  expect(screen.getByText("Graph canvas")).toBeVisible()
})
