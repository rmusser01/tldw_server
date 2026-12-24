import userEvent from "@testing-library/user-event"
import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => {
  const useQuery = vi.fn()
  const setSelectedAssistant = vi.fn(async () => undefined)
  const setSelectedCharacter = vi.fn(async () => undefined)
  const initialize = vi.fn(async () => null)
  const listPersonaProfiles = vi.fn(async () => [])
  const capabilities = {
    current: {
      hasCharacters: true,
      hasPersona: true
    }
  }

  return {
    useQuery,
    setSelectedAssistant,
    setSelectedCharacter,
    initialize,
    listPersonaProfiles,
    capabilities,
    setCapabilities(nextCapabilities: typeof capabilities.current) {
      capabilities.current = nextCapabilities
    }
  }
})

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string | { defaultValue?: string }) => {
      if (typeof fallback === "string") return fallback
      if (fallback?.defaultValue) return fallback.defaultValue
      return _key
    }
  })
}))

vi.mock("@tanstack/react-query", () => ({
  useQuery: mocks.useQuery
}))

vi.mock("@plasmohq/storage/hook", async () => {
  const ReactModule =
    await vi.importActual<typeof import("react")>("react")

  return {
    useStorage: (_key: string, initialValue: unknown) =>
      ReactModule.useState(initialValue)
  }
})

vi.mock("wxt/browser", () => ({
  browser: {
    tabs: {
      create: vi.fn(async () => undefined)
    }
  }
}))

vi.mock("antd", async () => {
  const antd = await vi.importActual<typeof import("antd")>("antd")

  const Avatar = ({
    src,
    className
  }: {
    src?: string
    className?: string
  }) =>
    src ? (
      <span
        aria-label="assistant avatar"
        role="img"
        data-avatar-src={src}
        className={className}
        data-testid="persona-avatar"
      />
    ) : null

  return { ...antd, Avatar }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: () => mocks.initialize(),
    getCharacter: async (id: string) => ({ id, name: "Guide" }),
    listPersonaProfiles: () => mocks.listPersonaProfiles()
  }
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: mocks.capabilities.current
  })
}))

vi.mock("@/utils/character-greetings", () => ({
  collectGreetings: vi.fn(() => []),
  pickGreeting: vi.fn(() => null)
}))

vi.mock("@/utils/character-mood", () => ({
  CHARACTER_MOOD_OPTIONS: [],
  getCharacterMoodImagesFromExtensions: vi.fn(() => ({})),
  removeCharacterMoodImage: vi.fn(),
  upsertCharacterMoodImage: vi.fn()
}))

vi.mock("@/utils/message-steering", () => ({
  DEFAULT_MESSAGE_STEERING_PROMPTS: {
    continueAsUser: "",
    impersonateUser: "",
    forceNarrate: ""
  },
  MESSAGE_STEERING_PROMPTS_STORAGE_KEY: "messageSteeringPrompts",
  normalizeMessageSteeringPrompts: vi.fn((value) => value)
}))

vi.mock("@/components/Common/MyChatIdentityMenu", () => ({
  MyChatIdentityMenu: () => null
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    success: vi.fn(),
    error: vi.fn(),
    warning: vi.fn(),
    info: vi.fn()
  })
}))

vi.mock("@/hooks/useAntdModal", () => ({
  useAntdModal: () => ({
    confirm: vi.fn(() => ({
      destroy: vi.fn(),
      update: vi.fn()
    }))
  })
}))

vi.mock("@/hooks/useConfirmModal", () => ({
  useConfirmModal: () => vi.fn(async () => true)
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null, mocks.setSelectedCharacter]
}))

vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [
    {
      kind: "persona",
      id: "persona-1",
      name: "Guide Persona"
    },
    mocks.setSelectedAssistant
  ]
}))

vi.mock("@/hooks/chat/useClearChat", () => ({
  useClearChat: () => vi.fn()
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: { messages: never[]; serverChatId: string | null }) => unknown) =>
    selector({
      messages: [],
      serverChatId: null
    })
}))

vi.mock("@/utils/browser-runtime", () => ({
  getBrowserRuntime: vi.fn(() => null),
  isExtensionRuntime: vi.fn(() => false)
}))

vi.mock("@/utils/characters-route", () => ({
  buildCharactersHash: vi.fn(() => "#/characters"),
  buildCharactersRoute: vi.fn(() => "/characters"),
  resolveCharactersDestinationMode: vi.fn(() => "tab")
}))

import CharacterSelect from "../CharacterSelect"

describe("CharacterSelect assistant picker", () => {
  it.each(["character", "persona"] as const)("shows a catalog failure with retry instead of an empty %s library", async tab => {
    const retry = vi.fn();
    mocks.useQuery.mockImplementation(() => ({ data: [], isLoading: false, isError: true, refetch: retry }));
    render(<CharacterSelect selectedCharacterId={null} setSelectedCharacterId={vi.fn()} openRequest={{ id: 1, tab }} />);
    const alert = await screen.findByRole("alert");
    const button = within(alert).getByRole("button", { name: "Retry" });
    expect(button).toHaveClass("min-h-10", "[@media(pointer:coarse)]:min-h-11");
    fireEvent.click(button);
    expect(retry).toHaveBeenCalledOnce();
    expect(screen.queryByText(/No (characters|personas) available/)).not.toBeInTheDocument();
  });

  beforeEach(() => {
    vi.clearAllMocks()
    mocks.setCapabilities({
      hasCharacters: true,
      hasPersona: true
    })
    mocks.useQuery.mockImplementation(({ queryKey }: { queryKey: string[] }) => {
      if (queryKey[0] === "persona-profiles") {
        return {
          data: [
            {
              id: "persona-1",
              name: "Guide Persona",
              avatar_url: "https://example.com/guide.png"
            }
          ]
        }
      }

      return {
        data: [],
        isLoading: false,
        refetch: vi.fn()
      }
    })
  })

  it.each([
    ["characters-list", "ArrowDown", "First"],
    ["characters-list", "ArrowUp", "Second"],
    ["persona-profiles", "ArrowDown", "First"],
    ["persona-profiles", "ArrowUp", "Second"],
    ["characters-list", "ArrowUp", ""]
  ])("opens %s with %s on %s or search when empty", async (list, key, name) => {
    const characters = list === "characters-list"
    mocks.setCapabilities({ hasCharacters: characters, hasPersona: !characters })
    mocks.useQuery.mockImplementation(({ queryKey }) => ({
      data: name && queryKey[0] === list ? [{ id: "one", name: "First" }, { id: "two", name: "Second" }] : []
    }))
    const select = vi.fn()
    render(<CharacterSelect selectedCharacterId={null} setSelectedCharacterId={select} />)
    const trigger = screen.getByTestId("chat-character-select")
    trigger.focus()
    fireEvent.keyDown(trigger, { key })
    const target = name
      ? await screen.findByRole(characters ? "menuitem" : "button", { name: new RegExp(name) })
      : await screen.findByRole("textbox", { name: /Search characters/ })
    await waitFor(() => expect(target).toHaveFocus())
    fireEvent.keyDown(target, { key: "Escape" })
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(select).not.toHaveBeenCalled()
  })

  it("navigates character results without activating setup actions or selecting favorites", async () => {
    const user = userEvent.setup()
    const select = vi.fn()
    mocks.useQuery.mockImplementation(({ queryKey }) => ({
      data: queryKey[0] === "characters-list" ? [{ id: "guide", name: "Guide" }] : []
    }))
    render(<CharacterSelect selectedCharacterId={null} setSelectedCharacterId={select}
      openRequest={{ id: 1, tab: "character" }} />)
    const trigger = screen.getByTestId("chat-character-select")
    const search = await screen.findByRole("textbox", { name: /Search characters/ })
    await waitFor(() => expect(search).toHaveFocus())
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    const dialog = screen.getByRole("dialog", { name: "Select an assistant" })
    expect(trigger).toHaveAttribute("aria-controls", dialog.id)
    const sort = screen.getByRole("combobox", { name: "Sort characters" })
    expect(fireEvent.keyDown(search, { key: "Escape", isComposing: true })).toBe(true)
    expect(search).toHaveFocus()
    expect(fireEvent.keyDown(search, { key: "ArrowDown", keyCode: 229 })).toBe(true)
    expect(search).toHaveFocus()
    await user.type(search, "zzz{ArrowDown}")
    expect(search).toHaveFocus()
    await user.clear(search)
    await user.keyboard("{ArrowDown}")
    const row = () => screen.getByRole("menuitem", { name: /Guide/ })
    expect(row()).toHaveFocus()
    await user.keyboard("{ArrowUp}")
    expect(search).toHaveFocus()
    await user.tab()
    expect(sort).toHaveFocus()
    await user.keyboard("{ArrowDown}")
    expect(row()).toHaveFocus()
    within(row()).getByRole("button", { name: "Add to favorites" }).focus()
    await user.keyboard("{Enter}")
    expect(within(row()).getByRole("button", { name: "Remove from favorites" })).toHaveFocus()
    expect(select).not.toHaveBeenCalled()
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    await user.keyboard("{Enter}")
    await waitFor(() => expect(screen.getByRole("textbox", { name: /Search characters/ })).toHaveFocus())
    await user.keyboard("{ArrowDown}")
    expect(fireEvent.keyDown(row(), { key: "Enter", which: 13, keyCode: 13 })).toBe(false)
    expect(select).toHaveBeenCalledExactlyOnceWith("guide")
    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("moves past the selected character with the arrow keys", async () => {
    mocks.setCapabilities({ hasCharacters: true, hasPersona: false })
    mocks.useQuery.mockImplementation(({ queryKey }) => ({
      data: queryKey[0] === "characters-list"
        ? [{ id: "a", name: "First" }, { id: "b", name: "Second" }, { id: "c", name: "Third" }] : []
    }))
    render(<CharacterSelect selectedCharacterId="b" setSelectedCharacterId={vi.fn()} />)
    fireEvent.keyDown(screen.getByTestId("chat-character-select"), { key: "ArrowDown" })
    await waitFor(() => expect(screen.getByRole("menuitem", { name: /First/ })).toHaveFocus())
    const items = [/First/, /Second/, /Third/].map(name => screen.getByRole("menuitem", { name }))
    // The antd menu skips items without a layout box, which jsdom never gives.
    for (const item of items) Object.defineProperty(item, "offsetParent", { value: item.parentElement })
    for (const item of items.slice(1)) {
      fireEvent.keyDown(document.activeElement!, { key: "ArrowDown", keyCode: 40 })
      await waitFor(() => expect(item).toHaveFocus())
    }
  })

  it("moves through personas and returns to the trigger after selection", async () => {
    const user = userEvent.setup()
    mocks.useQuery.mockImplementation(({ queryKey }) => ({
      data: queryKey[0] === "persona-profiles"
        ? [{ id: "one", name: "First" }, { id: "two", name: "Second" }] : []
    }))
    render(<CharacterSelect selectedCharacterId={null} setSelectedCharacterId={vi.fn()} />)
    const trigger = screen.getByTestId("chat-character-select")
    await user.click(trigger)
    const search = await screen.findByRole("textbox", { name: /Search personas/ })
    await waitFor(() => expect(search).toHaveFocus())
    expect(screen.getByRole("button", { name: "Personas" })).toHaveAttribute("aria-pressed", "true")
    await user.keyboard("{ArrowDown}")
    expect(screen.getByRole("button", { name: /First/ })).toHaveFocus()
    await user.keyboard("{ArrowUp}")
    expect(search).toHaveFocus()
    await user.keyboard("{ArrowDown}{ArrowDown}")
    expect(screen.getByRole("button", { name: /Second/ })).toHaveFocus()
    await user.keyboard("{Enter}")
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(mocks.setSelectedAssistant).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ id: "two" }))
  })

  it("opens the available catalog when the server only supports personas", async () => {
    mocks.setCapabilities({ hasCharacters: false, hasPersona: true })
    render(<CharacterSelect selectedCharacterId={null} setSelectedCharacterId={vi.fn()}
      openRequest={{ id: 1, tab: "character" }} />)
    const search = await screen.findByRole("textbox", { name: /Search personas/ })
    await waitFor(() => expect(search).toHaveFocus())
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument()
    fireEvent.keyDown(search, { key: "Tab", shiftKey: true })
    expect(screen.getByTestId("chat-character-select")).toHaveFocus()
  })

  it("uses the shared background for an inactive persona option", async () => {
    mocks.useQuery.mockImplementation(({ queryKey }: { queryKey: string[] }) => ({
      data: queryKey[0] === "persona-profiles" ? [{ id: "persona-2", name: "Archive guide" }] : [],
      isLoading: false
    }))
    render(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        openRequest={{ id: 1, tab: "persona" }}
      />
    )

    expect(await screen.findByRole("button", { name: /Archive guide/ })).toHaveClass("bg-bg")
  })

  it("renders the selected persona avatar from current persona data in the trigger button", () => {
    render(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
      />
    )

    const trigger = screen.getByTestId("chat-character-select")
    const avatar = within(trigger).getByTestId("persona-avatar")

    expect(avatar).toHaveAttribute(
      "data-avatar-src",
      "https://example.com/guide.png"
    )
  })

  it("does not render an unsafe persona avatar", () => {
    mocks.useQuery.mockImplementation(({ queryKey }: { queryKey: string[] }) => {
      if (queryKey[0] === "persona-profiles") {
        return {
          data: [
            {
              id: "persona-1",
              name: "Guide Persona",
              avatar_url: "javascript:alert(1)"
            }
          ]
        }
      }

      return {
        data: [],
        isLoading: false,
        refetch: vi.fn()
      }
    })

    render(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
      />
    )

    const trigger = screen.getByTestId("chat-character-select")
    expect(
      within(trigger).queryByTestId("persona-avatar")
    ).not.toBeInTheDocument()
  })

  it("does not replay the same open request when capabilities update", async () => {
    mocks.setCapabilities({
      hasCharacters: true,
      hasPersona: false
    })

    const { rerender } = render(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        openRequest={{ id: 1, tab: "persona" }}
      />
    )

    await waitFor(() => {
      expect(
        screen.getByPlaceholderText("Search characters...")
      ).toBeInTheDocument()
    })

    mocks.setCapabilities({
      hasCharacters: true,
      hasPersona: true
    })
    rerender(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        openRequest={{ id: 1, tab: "persona" }}
      />
    )

    await waitFor(() => {
      expect(
        screen.getByPlaceholderText("Search characters...")
      ).toBeInTheDocument()
    })
    expect(
      screen.queryByPlaceholderText("Search personas...")
    ).not.toBeInTheDocument()
  })

  it("lets persona profile loading errors reject instead of caching an empty catalog", async () => {
    const queryConfigs: Array<{
      queryKey: string[]
      queryFn?: () => Promise<unknown>
    }> = []

    mocks.listPersonaProfiles.mockRejectedValueOnce(
      new Error("persona catalog unavailable")
    )
    mocks.useQuery.mockImplementation((config: { queryKey: string[] }) => {
      queryConfigs.push(config)
      return {
        data: [],
        isLoading: false,
        refetch: vi.fn()
      }
    })

    render(
      <CharacterSelect
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
      />
    )

    const personaQuery = queryConfigs.find(
      (config) => config.queryKey[0] === "persona-profiles"
    )

    expect(personaQuery?.queryFn).toBeTypeOf("function")
    await expect(personaQuery!.queryFn!()).rejects.toThrow(
      "persona catalog unavailable"
    )
  })
})
