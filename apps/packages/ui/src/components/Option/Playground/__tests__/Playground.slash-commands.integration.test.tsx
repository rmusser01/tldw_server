// @vitest-environment jsdom
/**
 * CC-N1 (#3101): typing a slash command must not run it. Commands run only
 * when the user submits (Enter on the message, or picking the command in the
 * slash menu). Before the fix, `/web` flipped web search on almost every
 * keystroke and `/model` opened the settings dialog mid-word.
 */
import {
  completionMessages,
  createFakeTldwServer,
  getHarnessDb,
  HARNESS_WAIT,
  renderPlayground,
  resetPlaygroundHarness,
  screen,
  sendFromComposer,
  waitFor,
  waitForChatIdle
} from "./harness/playground-harness"
import React from "react"
import { act, fireEvent, within } from "@testing-library/react"
import { beforeEach, describe, expect, it } from "vitest"
import { isMac } from "@/hooks/useKeyboardShortcuts"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import { useSelectServerChat } from "@/hooks/chat/useSelectServerChat"

const MODEL_SETTINGS_TITLE = "Current Chat Model Settings"
// antd ids are all "test-id" under NODE_ENV=test, so a dialog's
// aria-labelledby can resolve to another component; match its title text.
const modelSettingsDialog = () =>
  screen
    .queryAllByRole("dialog")
    .find((dialog) => dialog.textContent?.includes(MODEL_SETTINGS_TITLE)) ?? null

const modelSearch = () => screen.queryByRole("textbox", { name: "Search models" })

const typeOneKeyAtATime = async (
  view: Awaited<ReturnType<typeof renderPlayground>>,
  text: string,
  afterEachKey: (typedSoFar: string) => void
) => {
  let typed = ""
  for (const char of text) {
    await view.user.type(view.composer, char)
    typed += char
    afterEachKey(typed)
  }
}

// Opens a saved server chat the way the sidebar does, to check the draft it kept.
const sourceChat = { id: "" }
const ReopenSourceChat = () => {
  const select = useSelectServerChat()
  return (
    <button
      type="button"
      onClick={() =>
        select({ id: sourceChat.id, title: "First", state: "in-progress", version: 1, source: "webui-chat" } as Parameters<typeof select>[0])
      }>
      Reopen source chat
    </button>
  )
}

// A saved message prompt and the chat's selected library instructions.
const seedSavedPrompts = async () => {
  await getHarnessDb().prompts.add({ id: "brief-1", title: "Research brief", content: "Be brief.", is_system: false, createdAt: 1 } as never)
  await getHarnessDb().prompts.add({ id: "p1", title: "House rules", content: "Follow the house style.", system_prompt: "Follow the house style.", is_system: true, createdAt: 2 } as never)
}

const instructionsState = () => ({
  selectedSystemPrompt: useStoreMessageOption.getState().selectedSystemPrompt,
  systemPrompt: useStoreChatModelSettings.getState().systemPrompt,
  systemPromptTemplateId: useStoreChatModelSettings.getState().systemPromptTemplateId
})

describe("Playground slash commands", { timeout: 60_000 }, () => {
  beforeEach(async () => {
    await resetPlaygroundHarness()
  })

  it("dismisses suggestions without editing the draft or moving its selection", async () => {
    const server = createFakeTldwServer({
      chatCommands: [{ name: "time", description: "Show the current time" }]
    })
    const view = await renderPlayground({ server })
    await view.user.type(view.composer, "  /tim")
    const option = await screen.findByRole("option", { name: /Show the current time/ }, HARNESS_WAIT)
    if (!(view.composer instanceof HTMLTextAreaElement)) throw new Error("Expected the Chat textarea")
    view.composer.setSelectionRange(4, 6)
    await view.user.keyboard("{Escape}")
    expect(view.composer).toHaveValue("  /tim")
    expect(view.composer).toHaveFocus()
    expect([view.composer.selectionStart, view.composer.selectionEnd]).toEqual([4, 6])
    expect(view.composer).not.toHaveAttribute("aria-controls")
    expect(view.composer).not.toHaveAttribute("aria-activedescendant")
    expect(option).not.toBeInTheDocument()
    expect(server.completionRequests()).toHaveLength(0)

    await view.user.keyboard("i")
    const restored = await screen.findByRole("option", { name: /Show the current time/ }, HARNESS_WAIT)
    const list = screen.getByRole("listbox", { name: "Commands" })
    const options = within(list).getAllByRole("option")
    expect(view.composer).toHaveAttribute("aria-activedescendant", options[0].id)
    for (const item of options) {
      if (item === restored) break
      await view.user.keyboard("{ArrowDown}")
    }
    expect(view.composer).toHaveAttribute("aria-activedescendant", restored.id)
    await view.user.keyboard("{Tab}")
    await waitFor(() => expect(view.composer).toHaveValue("/time "), HARNESS_WAIT)
  })

  it("leaves IME confirmation, text selection and newline keys to the editor during slash completion", async () => {
    const server = createFakeTldwServer({
      chatCommands: [{ name: "time", description: "Show the current time" }]
    })
    const view = await renderPlayground({ server })
    await view.user.type(view.composer, "/tim")
    const option = await screen.findByRole("option", { name: /Show the current time/ }, HARNESS_WAIT)
    for (const key of [
      { key: "Enter", isComposing: true },
      { key: "Escape", keyCode: 229 },
      { key: "ArrowDown", shiftKey: true },
      { key: "Tab", shiftKey: true },
      { key: "Enter", shiftKey: true },
    ]) {
      expect(fireEvent.keyDown(view.composer, key)).toBe(true)
      expect(view.composer).toHaveValue("/tim")
      expect(view.composer).toHaveAttribute("aria-activedescendant", option.id)
    }
    expect(server.completionRequests()).toHaveLength(0)
    await view.user.keyboard("{Tab}")
    await waitFor(() => expect(view.composer).toHaveValue("/time "), HARNESS_WAIT)
    expect(view.composer).toHaveFocus()
  })

  it("leaves web search alone while '/web …' is typed and toggles it once on send", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })
    expect(useStoreMessageOption.getState().webSearch).toBe(false)

    await view.user.click(view.composer)
    const seen: string[] = []
    await typeOneKeyAtATime(view, "/web abc", (typed) => {
      if (useStoreMessageOption.getState().webSearch) seen.push(typed)
    })
    expect(seen).toEqual([])
    expect(view.composer).toHaveValue("/web abc")

    await view.user.keyboard("{Enter}")
    await waitFor(
      () => expect(useStoreMessageOption.getState().webSearch).toBe(true),
      HARNESS_WAIT
    )
    await waitForChatIdle()
    expect(useStoreMessageOption.getState().webSearch).toBe(true)
    // The text after the command is sent as the message, with web search on.
    expect(server.find("POST", "/api/v1/research/websearch")).toHaveLength(1)
    const completions = server.completionRequests()
    expect(completions).toHaveLength(1)
    expect(completionMessages(completions[0]).at(-1)).toMatchObject({ role: "user" })
    expect(completionMessages(completions[0]).at(-1)?.content).toContain("abc")
  })

  it("keeps web search unchanged when a typed '/web' is deleted without sending", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/web")
    await view.user.clear(view.composer)

    expect(useStoreMessageOption.getState().webSearch).toBe(false)
  })

  // CC-11 and decision [4]: on the web '@' attaches notes, so without Notes
  // on the server the hint must not promise it.
  it("does not promise @ mentions when the server has no Notes", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    expect(view.composer.getAttribute("placeholder")).not.toContain("@")
    expect(screen.getByText("/ commands")).toBeInTheDocument()
    expect(screen.queryByText(/@ mentions/)).toBeNull()
  })

  // AX-01: '/model' opens the composer's model picker (search focused), not
  // the chat settings, and only once the command is chosen.
  it("opens the model picker only when '/model' is chosen, not while it is typed", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    const openedAt: string[] = []
    await typeOneKeyAtATime(view, "/model", (typed) => {
      if (modelSettingsDialog() || modelSearch()) openedAt.push(typed)
    })
    // The settings dialog is lazy-loaded; give it time to appear if it was opened.
    await new Promise((resolve) => setTimeout(resolve, 1_500))
    if (modelSettingsDialog() || modelSearch()) openedAt.push("after typing")
    expect(openedAt).toEqual([])
    expect(view.composer).toHaveFocus()

    await view.user.keyboard("{Enter}")
    await waitFor(() => expect(modelSearch()).toHaveFocus(), HARNESS_WAIT)
    expect(screen.getByTestId("model-selector")).toHaveAttribute("aria-expanded", "true")
    expect(modelSettingsDialog()).toBeNull()
  })

  it("opens the model picker from the composer with the Switch model shortcut", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    fireEvent.keyDown(view.composer, { key: "e", metaKey: isMac, ctrlKey: !isMac })

    await waitFor(() => expect(modelSearch()).toHaveFocus(), HARNESS_WAIT)
    expect(modelSettingsDialog()).toBeNull()
  })

  // CC-11 (slice a): /new, /prompt and the server's chat commands.
  it("starts a fresh saved chat with '/new', like the header's New chat", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })
    await sendFromComposer(view, "First topic question")
    const previousHistoryId = useStoreMessageOption.getState().historyId

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/new")
    await view.user.keyboard("{Enter}")

    await waitFor(
      () => expect(screen.queryByText("First topic question")).not.toBeInTheDocument(),
      HARNESS_WAIT
    )
    expect(view.composer).toHaveValue("")
    expect(useStoreMessageOption.getState()).toMatchObject({ temporaryChat: false, messages: [] })
    await sendFromComposer(view, "Unrelated question")
    expect(useStoreMessageOption.getState().historyId).not.toBe(previousHistoryId)
    expect(completionMessages(server.completionRequests().at(-1)!)).toEqual([
      { role: "user", content: "Unrelated question" }
    ])
  })

  // CC-11 review: '/new' must not leave its own text behind as the draft of
  // the chat it leaves; text typed after it moves to the new chat.
  it.each([
    ["picked from the menu", "/new", ""],
    ["submitted with text after it", "/new and then this", "and then this"]
  ])("leaves no command draft in the chat '/new' leaves (%s)", async (_how, typed, carried) => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server, extras: <ReopenSourceChat /> })
    await sendFromComposer(view, "First topic question")
    sourceChat.id = String(useStoreMessageOption.getState().serverChatId)

    await view.user.click(view.composer)
    await view.user.type(view.composer, typed)
    await view.user.keyboard("{Enter}")

    await waitFor(
      () => expect(screen.queryByText("First topic question")).not.toBeInTheDocument(),
      HARNESS_WAIT
    )
    await waitForChatIdle()
    expect(server.completionRequests()).toHaveLength(1)
    expect(useStoreMessageOption.getState().messages).toEqual([])
    await waitFor(() => expect(screen.getByTestId("chat-input")).toHaveValue(carried), HARNESS_WAIT)

    // Let the new chat's draft save, then go back to the chat it left.
    await new Promise((resolve) => setTimeout(resolve, 1_200))
    await view.user.click(screen.getByRole("button", { name: "Reopen source chat" }))
    await screen.findByText("First topic question", {}, HARNESS_WAIT)
    await waitForChatIdle()
    await new Promise((resolve) => setTimeout(resolve, 1_200))
    expect(screen.getByTestId("chat-input")).toHaveValue("")
  })

  it("opens the prompt picker with '/prompt'", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/prompt")
    await view.user.keyboard("{Enter}")

    expect(await screen.findByPlaceholderText("Search prompts...", {}, HARNESS_WAIT)).toBeInTheDocument()
    expect(view.composer).toHaveValue("")
    expect(server.completionRequests()).toHaveLength(0)
  })

  it("searches the prompt picker for the text after '/prompt' and sends nothing", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/prompt weekly review")
    await view.user.keyboard("{Enter}")

    expect(await screen.findByPlaceholderText("Search prompts...", {}, HARNESS_WAIT)).toHaveValue("weekly review")
    await waitForChatIdle()
    expect(server.completionRequests()).toHaveLength(0)
    expect(view.composer).toHaveValue("")
  })

  it("inserts through the review from the attach menu and keeps instructions", async () => {
    await seedSavedPrompts()
    const view = await renderPlayground({ server: createFakeTldwServer() })
    act(() => {
      useStoreMessageOption.getState().setSelectedSystemPrompt("p1")
      useStoreChatModelSettings.getState().updateSetting("systemPromptTemplateId", "concise")
    })
    const before = instructionsState()

    await view.user.click(view.composer)
    await view.user.type(view.composer, "Hello")
    const attachments = screen.getByRole("button", { name: "More attachments" })
    await view.user.click(attachments)
    await view.user.click(await screen.findByRole("menuitem", { name: /Insert saved prompt…/ }, HARNESS_WAIT))
    expect(attachments).toHaveAttribute("aria-expanded", "false")
    await view.user.click(await screen.findByRole("menuitem", { name: /Research brief/ }, HARNESS_WAIT))
    await view.user.click(await screen.findByRole("button", { name: "Append" }, HARNESS_WAIT))

    await waitFor(() => expect(view.composer).toHaveValue("Hello\n\nBe brief."), HARNESS_WAIT)
    expect(instructionsState()).toEqual(before)
    expect(before.selectedSystemPrompt).toBe("p1")
  })

  // Improve sits beside Send only while there is a draft; recipes are still reachable from an empty one.
  it("Build from recipe… in the attach menu opens the recipe builder on an empty draft", async () => {
    const view = await renderPlayground({ server: createFakeTldwServer() })
    expect(view.composer).toHaveValue("")
    await view.user.click(screen.getByRole("button", { name: "More attachments" }))
    await view.user.click(await screen.findByRole("menuitem", { name: "Build from recipe…" }, HARNESS_WAIT))
    // antd names every dialog "test-id" here, so find the builder by its own control.
    expect(await screen.findByRole("combobox", { name: "Recipe source" }, HARNESS_WAIT)).toBeInTheDocument()
  })

  it("/prompt opens the message picker with its search", async () => {
    await seedSavedPrompts()
    const view = await renderPlayground({ server: createFakeTldwServer() })
    act(() => useStoreMessageOption.getState().setSelectedSystemPrompt("p1"))
    const before = instructionsState()

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/prompt brief")
    await view.user.keyboard("{Enter}")

    expect(await screen.findByPlaceholderText("Search prompts...", {}, HARNESS_WAIT)).toHaveValue("brief")
    const menu = screen.getByRole("menu")
    expect(await within(menu).findByRole("menuitem", { name: /Research brief/ }, HARNESS_WAIT)).toBeInTheDocument()
    expect(within(menu).queryByRole("menuitem", { name: "Edit system prompt" })).toBeNull()
    expect(instructionsState()).toEqual(before)
  })

  it.each(["/ti", "/tim"])("sends a listed server command once after picking it from %s", async (prefix) => {
    const server = createFakeTldwServer({
      chatCommands: [{ name: "time", description: "Show the current time" }]
    })
    const view = await renderPlayground({ server })

    await view.user.click(view.composer)
    await view.user.type(view.composer, prefix)
    const time = await screen.findByRole("option", { name: /Show the current time/ }, HARNESS_WAIT)
    // "/ti" also matches the local "Steer active agent" label.
    if (prefix === "/ti") {
      const list = within(screen.getByRole("listbox", { name: "Commands" }))
      const options = list.getAllByRole("option")
      for (let i = 0; i < options.indexOf(time); i++) {
        await view.user.keyboard("{ArrowDown}")
      }
    }
    expect(time).toBeVisible()
    expect(time).toHaveAttribute("aria-selected", "true")
    await view.user.keyboard("{Enter}")
    await waitFor(() => expect(view.composer).toHaveValue("/time "), HARNESS_WAIT)
    expect(server.completionRequests()).toHaveLength(0)

    await view.user.type(view.composer, "UTC")
    expect(view.composer).toHaveValue("/time UTC")
    await view.user.keyboard("{Enter}")
    await waitFor(() => expect(server.completionRequests()).toHaveLength(1), HARNESS_WAIT)
    await waitForChatIdle()
    const completions = server.completionRequests()
    expect(completions).toHaveLength(1)
    expect(completionMessages(completions[0]).at(-1)).toEqual({ role: "user", content: "/time UTC" })
  })

  it("keeps the local commands when the server lists none, and asks only once '/' is typed", async () => {
    const server = createFakeTldwServer()
    const view = await renderPlayground({ server })
    // Loading /chat does not ask for the server's commands.
    expect(server.find("GET", "/api/v1/chat/commands")).toHaveLength(0)

    await view.user.click(view.composer)
    await view.user.type(view.composer, "/")
    await waitFor(() => expect(server.find("GET", "/api/v1/chat/commands")).toHaveLength(1), HARNESS_WAIT)
    expect(screen.getByText("/new")).toBeInTheDocument()
    expect(screen.getByText("/prompt")).toBeInTheDocument()
    expect(screen.queryByText("/time")).toBeNull()
    expect(server.unhandled).toEqual([])
  })
})
