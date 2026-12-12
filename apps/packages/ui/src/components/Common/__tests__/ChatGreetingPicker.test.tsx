import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { Character, CharacterApiResponse } from "@/types/character"
import { ChatGreetingPicker } from "../ChatGreetingPicker"
const state = vi.hoisted(() => ({ library: vi.fn(), player: vi.fn(), watchLibrary: vi.fn(), watchDraft: vi.fn(), displayName: "Viewer", loading: false, unavailable: false, retry: vi.fn() }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string, values?: { name?: string }) => values?.name ? fallback.replace("{{name}}", values.name) : fallback }) }))
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: () => [state.displayName] }))
vi.mock("@/hooks/useCharacterGreeting", () => ({ useCharacterGreeting: (props: { selectedCharacter: Character | null; selectedCharacterMode: string | null; serverChatId: string | null; historyId: string | null; messagesLength: number; playgroundReady: boolean }) => ({
  character: props.selectedCharacter, loading: state.loading, unavailable: state.unavailable, retry: state.retry,
  fresh: props.playgroundReady && props.selectedCharacterMode === "tracked" && !!props.selectedCharacter?.id && !props.serverChatId && !props.historyId && props.messagesLength === 0
}) }))
vi.mock("@/services/player-personas", () => ({
  readPlayerLibrary: state.library,
  watchPlayerLibrary: state.watchLibrary
}))
vi.mock("@/services/player-draft-pin", () => ({
  resolveDraftPlayer: state.player,
  watchDraftPlayer: state.watchDraft
}))
vi.mock("antd", () => ({ Select: ({ value, onChange, options, disabled, ...props }: { value: string; onChange: (value: string) => void; options: { value: string; label: string; title?: string }[]; disabled: boolean; "aria-label"?: string }) => <select aria-label={props["aria-label"]} value={value} onChange={event => onChange(event.target.value)} disabled={disabled}>{options.map(option => <option key={option.value} value={option.value} title={option.title}>{option.label}</option>)}</select> }))
const card = { id: "card-1", name: "Guide", first_message: "{{user}} meets {{char}}", alternate_greetings: ["Alternate greeting"] } satisfies CharacterApiResponse
const props = () => ({ selectedCharacter: card, selectedCharacterMode: "tracked" as const, messages: [], historyId: null, serverChatId: null, ready: true, viewKey: "fresh-1", onStartGreeting: vi.fn().mockResolvedValue(undefined), onStartWithMessage: vi.fn() })
afterEach(cleanup)
beforeEach(() => { state.displayName = "Viewer"; state.loading = false; state.unavailable = false; state.retry.mockClear() })

describe("explicit character opening", () => {
  it("exposes explicit opening choices before committing a greeting", () => {
    const input = props(); render(<ChatGreetingPicker {...input} />)
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeEnabled()
    fireEvent.click(screen.getByRole("button", { name: "Start with your message" }))
    expect(input.onStartWithMessage).toHaveBeenCalledOnce()
    expect(input.onStartGreeting).not.toHaveBeenCalled()
  })
  it.each(["Guide", ""])("renders distinct user and character identities (%s)", name => {
    render(<ChatGreetingPicker {...props()} selectedCharacter={{ ...card, name }} />)
    expect(screen.getByText(`Viewer meets ${name || "{{char}}"}`, { selector: "div" })).toBeInTheDocument()
  })
  it.each(["", " \t "])("renders the default user name in previews and alternate labels/titles (%j)", displayName => {
    state.displayName = displayName
    const selectedCharacter = { ...card, alternate_greetings: ["{{username}} greets {{character}}"] } satisfies CharacterApiResponse
    render(<ChatGreetingPicker {...props()} selectedCharacter={selectedCharacter} />)
    expect(screen.getByText("User meets Guide", { selector: "div" })).toBeInTheDocument()
    fireEvent.click(screen.getByText("Alternate greetings"))
    const alternate = screen.getByRole("option", { name: "User greets Guide" })
    expect(alternate).toHaveAttribute("title", "User greets Guide")
  })
  it("updates alternate display names without changing the chosen raw index, seed or option id", async () => {
    const raw = "  {{ you }} meets {{ CHARACTER }}\n  exact $&  "
    const input = { ...props(), selectedCharacter: { ...card, alternate_greetings: ["", raw] } }
    const view = render(<ChatGreetingPicker {...input} />)
    fireEvent.click(screen.getByText("Alternate greetings"))
    const alternate = screen.getByRole("option", { name: "Viewer meets Guide exact $&" }) as HTMLOptionElement
    const id = alternate.value
    fireEvent.change(screen.getByRole("combobox"), { target: { value: id } })
    state.displayName = "  Viewer $&  "
    view.rerender(<ChatGreetingPicker {...input} selectedCharacter={{ ...input.selectedCharacter, name: "Guide $'" }} />)
    const updated = screen.getByRole("option", { name: "Viewer $& meets Guide $' exact $&" })
    expect(updated).toHaveAttribute("title", "Viewer $& meets Guide $'\n  exact $&")
    expect(updated).toHaveValue(id)
    expect(screen.getByRole("combobox")).toHaveValue(id)
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" })))
    expect(input.onStartGreeting).toHaveBeenCalledWith(expect.objectContaining({
      id, text: raw.trim(), seed: { greetingStrategy: "alternate_index", alternateIndex: 1, rawText: raw }
    }), expect.any(Function))
    expect(input.selectedCharacter.alternate_greetings[1]).toBe(raw)
  })
  it("alternate selection and reroll only change preview until explicit start", async () => {
    const input = props(); render(<ChatGreetingPicker {...input} />)
    fireEvent.click(screen.getByText("Alternate greetings"))
    const select = screen.getByRole("combobox", { name: "Choose greeting" })
    const option = screen.getByRole("option", { name: "Alternate greeting" }) as HTMLOptionElement
    fireEvent.change(select, { target: { value: option.value } })
    expect(input.onStartGreeting).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Reroll" }))
    expect(input.onStartGreeting).not.toHaveBeenCalled()
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" })))
    expect(input.onStartGreeting).toHaveBeenCalledWith(expect.objectContaining({ seed: { greetingStrategy: "default", rawText: card.first_message } }), expect.any(Function))
  })
  it("passes the exact raw alternate index zero without a second random selection", async () => {
    const input = props(); render(<ChatGreetingPicker {...input} />)
    fireEvent.click(screen.getByText("Alternate greetings"))
    fireEvent.change(screen.getByRole("combobox"), { target: { value: (screen.getByRole("option", { name: "Alternate greeting" }) as HTMLOptionElement).value } })
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" })))
    expect(input.onStartGreeting).toHaveBeenCalledWith(expect.objectContaining({ seed: { greetingStrategy: "alternate_index", alternateIndex: 0, rawText: "Alternate greeting" } }), expect.any(Function))
  })
  it("offers a first-message action when the card has no opening", () => {
    const input = props(); render(<ChatGreetingPicker {...input} selectedCharacter={{ id: "empty", name: "Guide" } as Character} />)
    fireEvent.click(screen.getByRole("button", { name: "Write the first message" }))
    expect(input.onStartWithMessage).toHaveBeenCalledOnce()
    expect(screen.queryByRole("button", { name: "Start with this greeting" })).not.toBeInTheDocument()
  })
  it("explains a display-only alias and never appends it to an existing chat", () => {
    const input = props(); render(<ChatGreetingPicker {...input} selectedCharacter={{ id: "alias", name: "Guide", greeting: "Alias opening" } as Character} />)
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeDisabled()
    expect(screen.getByText(/cannot be saved with the server/)).toBeInTheDocument()
    expect(input.onStartGreeting).not.toHaveBeenCalled()
  })
  it.each([{ serverChatId: "saved" }, { historyId: "local-saved" }, { selectedCharacterMode: "overlay" as const }])("does not expose startup for existing/incompatible state %j", patch => {
    render(<ChatGreetingPicker {...props()} {...patch} />)
    expect(screen.queryByRole("button", { name: "Start with this greeting" })).not.toBeInTheDocument()
  })
  it.each(["loading", "unavailable"] as const)("keeps own-message choice while %s prevents an unverified opening", key => {
    state[key] = true; render(<ChatGreetingPicker {...props()} />)
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Start with your message" })).toBeEnabled()
    expect(screen.getByRole("status")).toBeInTheDocument()
  })
  it("bounds long preview after the primary choices", () => {
    const selectedCharacter = { ...card, first_message: "Long opening ".repeat(500) } satisfies CharacterApiResponse
    render(<ChatGreetingPicker {...props()} selectedCharacter={selectedCharacter} />)
    const preview = screen.getByText(/^Long opening/, { selector: "div" })
    expect(preview.className).toContain("max-h-48")
    expect(screen.getByRole("button", { name: "Start with this greeting" }).compareDocumentPosition(preview) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })
  it("blocks rapid repeat and the competing own-message action during startup", async () => {
    let finish!: () => void
    const input = props(); input.onStartGreeting.mockReturnValue(new Promise<void>(done => { finish = done }))
    render(<ChatGreetingPicker {...input} />)
    fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" }))
    fireEvent.click(screen.getByRole("button", { name: "Saving opening…" }))
    expect(input.onStartGreeting).toHaveBeenCalledOnce()
    expect(screen.getByRole("button", { name: "Start with your message" })).toBeDisabled()
    await act(async () => finish())
  })
})

it("offers a working Retry without losing the own-message action", () => {
  state.unavailable = true
  render(<ChatGreetingPicker {...props()} />)
  fireEvent.click(screen.getByRole("button", { name: "Retry loading opening" }))
  expect(state.retry).toHaveBeenCalledOnce()
  expect(screen.getByRole("button", { name: "Start with your message" })).toBeEnabled()
})
it("explains unresolved creation and leaves own-message focus available", () => {
  render(<ChatGreetingPicker {...props()} blockedReason="Review the unconfirmed chat first." />)
  expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeDisabled()
  expect(screen.getByText("Review the unconfirmed chat first.")).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Start with your message" })).toBeEnabled()
})
it("retires old busy state on New and an old completion cannot clear the newer operation", async () => {
  const releases: (() => void)[] = []
  const input = props()
  input.onStartGreeting.mockImplementation(() => new Promise<void>(done => releases.push(done)))
  const view = render(<ChatGreetingPicker {...input} />)
  fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" }))
  view.rerender(<ChatGreetingPicker {...input} viewKey="fresh-2" />)
  expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeEnabled()
  fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" }))
  await act(async () => releases[0]())
  expect(screen.getByRole("button", { name: "Saving opening…" })).toBeDisabled()
  expect(input.onStartGreeting).toHaveBeenCalledTimes(2)
  await act(async () => releases[1]())
})

it("retires picker activity on an input revision without changing the preview or sending input", async () => {
  let finish!: () => void
  const input = props(); input.onStartGreeting.mockReturnValue(new Promise<void>(done => { finish = done }))
  const view = render(<ChatGreetingPicker {...input} inputRevision={0} />)
  fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" }))
  view.rerender(<ChatGreetingPicker {...input} inputRevision={1} />)
  expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeEnabled()
  expect(screen.getByRole("button", { name: "Start with your message" })).toBeEnabled()
  expect(screen.getByText("Viewer meets Guide", { selector: "div" })).toBeInTheDocument()
  await act(async () => finish())
})

describe("verified player greeting preview", () => {
  const address = { kind: "fresh" as const, scope: { type: "global" as const }, id: "draft", temporary: false }
  const owner = "a".repeat(64)
  const player = { id: "rin", name: "Rin {{char}} $&", description: "Explorer" }
  const input = () => ({
    ...props(), draftOwnerKey: owner, draftAddress: address,
    selectedCharacter: { ...card, alternate_greetings: ["Welcome {{you}}"] }
  })
  beforeEach(() => {
    state.library.mockReset().mockResolvedValue({})
    state.watchLibrary.mockReset().mockReturnValue(vi.fn())
    state.watchDraft.mockReset().mockReturnValue(vi.fn())
    state.player.mockReset().mockReturnValue({ profile: { ...player, portrait: "private" }, source: "character" })
  })

  it("uses the scoped name in all previews and keeps the raw seed intact", async () => {
    const values = input()
    render(<ChatGreetingPicker {...values} />)
    expect(await screen.findByText("Rin {{char}} $& meets Guide", { selector: "div" })).toBeVisible()
    expect(state.player).toHaveBeenCalledWith({}, owner, card.id, address)
    expect(screen.getByText(/Character default/i)).toBeVisible()
    fireEvent.click(screen.getByText("Alternate greetings"))
    expect(screen.getByRole("option", { name: "Welcome Rin {{char}} $&" })).toHaveAttribute("title", "Welcome Rin {{char}} $&")
    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Start with this greeting" })))
    expect(values.onStartGreeting.mock.calls[0][0].seed).toStrictEqual({
      greetingStrategy: "default", rawText: card.first_message, playerPreview: player
    })
  })

  it("retires a held preview after owner change and follows chat and account defaults", async () => {
    let release!: (value: unknown) => void
    state.library.mockReturnValueOnce(new Promise(resolve => { release = resolve }))
    const values = input()
    const view = render(<ChatGreetingPicker {...values} />)
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeDisabled()
    state.player.mockImplementation((_, key) => key === owner ? { profile: player, source: "account" } : null)
    view.rerender(<ChatGreetingPicker {...values} draftOwnerKey={"b".repeat(64)} />)
    await act(async () => release({}))
    expect(screen.getByText("Viewer meets Guide", { selector: "div" })).toBeVisible()
    expect(state.watchLibrary.mock.results[0].value).toHaveBeenCalledOnce()
    state.player.mockReturnValue({ profile: { ...player, name: "Kit" }, source: "chat" })
    await act(async () => state.watchDraft.mock.calls.at(-1)![0]())
    expect(screen.getByText("Kit meets Guide", { selector: "div" })).toBeVisible()
    expect(screen.getByText(/This chat/i)).toBeVisible()
    state.player.mockReturnValue({ profile: { ...player, name: "Alex" }, source: "account" })
    await act(async () => state.watchLibrary.mock.calls.at(-1)![1]())
    expect(screen.getByText("Alex meets Guide", { selector: "div" })).toBeVisible()
    expect(screen.getByText(/Account default/i)).toBeVisible()
  })

  it("offers Retry without starting with an unverifiable identity", async () => {
    state.library.mockRejectedValueOnce(new Error("storage"))
    render(<ChatGreetingPicker {...input()} />)
    const retry = await screen.findByRole("button", { name: "Retry loading player" })
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeDisabled()
    await act(async () => fireEvent.click(retry))
    expect(screen.getByRole("button", { name: "Start with this greeting" })).toBeEnabled()
  })

  it("skips personal defaults for workspaces and overlay assistants", async () => {
    const scope = { type: "workspace" as const, workspaceId: "a" }
    const view = render(<ChatGreetingPicker {...input()} scope={scope} draftAddress={{ ...address, scope }} />)
    view.rerender(<ChatGreetingPicker {...input()} selectedCharacterMode="overlay" />)
    expect(state.library).not.toHaveBeenCalled()
  })
})
