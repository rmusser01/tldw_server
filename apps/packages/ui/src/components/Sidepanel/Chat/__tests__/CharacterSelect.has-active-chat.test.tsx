// @vitest-environment jsdom
import React from "react"
import type { MenuProps } from "antd"
import { Storage as PickerStorage } from "@plasmohq/storage"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

// Real zustand store so the derived-boolean selector semantics (re-render only
// when the boolean flips) are exercised end to end.
import { useStoreMessageOption } from "@/store/option"

const dropdownRenders = vi.hoisted(() => ({ count: 0, showPopup: false }))
const useQueryMock = vi.hoisted(() => vi.fn())
const importCharacterFile = vi.hoisted(() => vi.fn())
const notifyError = vi.hoisted(() => vi.fn())
const notifyWarning = vi.hoisted(() => vi.fn())
const notifySuccess = vi.hoisted(() => vi.fn())
const confirmImageOnly = vi.hoisted(() => vi.fn(async () => true))
const characters = vi.hoisted(() => ({
  selected: null as { id: string; name: string; version: number; extensions: unknown } | null,
  get: vi.fn(),
  update: vi.fn(),
  refetch: vi.fn(),
  queryClient: {
    getQueriesData: vi.fn(),
    setQueriesData: vi.fn(),
    setQueryData: vi.fn(),
    invalidateQueries: vi.fn()
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string; mood?: string }) => {
      if (typeof fallback === "string") return fallback
      if (fallback?.defaultValue) return fallback.defaultValue.replace("{{mood}}", fallback.mood ?? "")
      return key
    }
  })
}))

vi.mock("@tanstack/react-query", () => ({
  useQuery: (...args: unknown[]) => useQueryMock(...args),
  useQueryClient: () => characters.queryClient
}))

// Exercise the real WebUI adapter, which updates its hook state before the backend write.
vi.mock("@plasmohq/storage", () =>
  import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage")
)
vi.mock("@plasmohq/storage/hook", () =>
  import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage-hook")
)

vi.mock("wxt/browser", () => ({
  browser: {
    tabs: {
      create: vi.fn(async () => undefined)
    }
  }
}))

vi.mock("antd", async () => {
  const ReactModule = await vi.importActual<typeof import("react")>("react")

  // Render counter: the antd Dropdown mock re-renders exactly once per
  // CharacterSelect render (its children element is recreated each render),
  // so its invocation count observes CharacterSelect re-renders.
  const Dropdown = ({ children, menu, popupRender }: {
    children?: React.ReactNode
    menu?: MenuProps
    popupRender?: (menu: React.ReactNode) => React.ReactNode
  }) => {
    dropdownRenders.count += 1
    const content = <div>{menu?.items?.map(item => {
      if (!item || !("label" in item) || item.type === "group" || item.type === "submenu") return null
      return <div key={item.key} onClick={() => {
        if ("onClick" in item && item.onClick) item.onClick({ key: String(item.key) } as Parameters<NonNullable<MenuProps["onClick"]>>[0])
      }}>{item.label}</div>
    })}</div>
    return <>{children}{dropdownRenders.showPopup && popupRender ? popupRender(content) : content}</>
  }
  const Tooltip = ({ children }: { children?: React.ReactNode }) => (
    <>{children ?? null}</>
  )
  type MockInputProps = React.InputHTMLAttributes<HTMLInputElement> & {
    allowClear?: boolean
    prefix?: React.ReactNode
  }
  const Input = ReactModule.forwardRef<HTMLInputElement, MockInputProps>(
    ({ allowClear: _allowClear, prefix: _prefix, ...props }, ref) => (
      <input ref={ref} {...props} />
    )
  )
  const Select = () => null
  const Empty = () => null
  const Avatar = () => null

  return { Avatar, Dropdown, Empty, Input, Select, Tooltip }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => null),
    importCharacterFile,
    getCharacter: characters.get,
    updateCharacter: characters.update,
    listPersonaProfiles: vi.fn(async () => []),
    fetchWithAuth: vi.fn(async () => ({ ok: false, json: async () => [], text: async () => "" }))
  }
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasCharacters: true, hasPersona: true }
  })
}))

vi.mock("@/utils/character-greetings", () => ({
  collectGreetings: vi.fn(() => []),
  pickGreeting: vi.fn(() => null)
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

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    success: notifySuccess,
    error: notifyError,
    warning: notifyWarning,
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
  useConfirmModal: () => confirmImageOnly
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [characters.selected, vi.fn(async () => undefined)]
}))

vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [null, vi.fn(async () => undefined)]
}))

vi.mock("@/hooks/chat/useClearChat", () => ({
  useClearChat: () => vi.fn()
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

import SidepanelCharacterSelect from "../CharacterSelect"
import { CharacterSelect as CommonCharacterSelect } from "@/components/Common/CharacterSelect"

const greetingMessage = {
  id: "m-greeting",
  message: "Hello there",
  messageType: "character:greeting",
  isBot: true
}
const userMessage = {
  id: "m-user",
  message: "user asks something",
  isBot: false
}

const resetStore = () => {
  useStoreMessageOption.setState({
    messages: [] as never[],
    serverChatId: null
  })
}

const pickCharacterFile = (container: HTMLElement, file: File) => {
  const input = container.querySelector<HTMLInputElement>('input[accept^=".json"]')
  if (!input) throw new Error("Character import input is missing")
  fireEvent.change(input, { target: { files: [file] } })
}

const characterWithPortrait = {
  id: "guide",
  name: "Guide",
  version: 7,
  extensions: { tldw: { mood_images: { happy: "https://example.test/happy.png" } } }
}

const replaceHappyPortrait = (container: HTMLElement) => {
  fireEvent.click(screen.getByText("Replace Happy mood portrait"))
  const input = Array.from(container.querySelectorAll<HTMLInputElement>('input[accept^="image/"]')).at(-1)
  if (!input) throw new Error("Mood portrait input is missing")
  fireEvent.change(input, { target: { files: [new File(["image"], "happy.png", { type: "image/png" })] } })
}

const personaImageKey = "chatUserPersonaImage"
const portraitVisibilityKey = "chatShowCharacterPortraits"
const existingPersonaImage = "data:image/png;base64,b2xk"
const newPersonaImage = "data:image/png;base64,aW1hZ2U="

const selectPersonaImage = (container: HTMLElement) => {
  const input = container.querySelector<HTMLInputElement>('input[accept^="image/"]')
  if (!input) throw new Error("Persona image input is missing")
  fireEvent.change(input, { target: { files: [new File(["image"], "persona.png", { type: "image/png" })] } })
}

const rejectStorageWrite = (key: string) => {
  const write = window.Storage.prototype.setItem
  vi.spyOn(window.Storage.prototype, "setItem").mockImplementation(function (this: Storage, name, value) {
    if (name === key) throw new DOMException("Private storage failure", "QuotaExceededError")
    write.call(this, name, value)
  })
}

beforeEach(() => {
  vi.clearAllMocks()
  window.localStorage.clear()
  importCharacterFile.mockReset()
  resetStore()
  dropdownRenders.count = 0
  dropdownRenders.showPopup = false
  characters.selected = null
  characters.get.mockReset().mockResolvedValue(characterWithPortrait)
  characters.update.mockReset().mockResolvedValue(characterWithPortrait)
  characters.refetch.mockReset().mockResolvedValue({ isError: false })
  characters.queryClient.getQueriesData.mockReset().mockReturnValue([])
  useQueryMock.mockImplementation(({ queryKey }: { queryKey: string[] }) => ({
    data: queryKey[0] === "persona-profiles" || !characters.selected ? [] : [characters.selected],
    isLoading: false,
    refetch: characters.refetch
  }))
})

afterEach(() => vi.restoreAllMocks())

describe.each([
  {
    label: "Sidepanel/Chat/CharacterSelect",
    mount: () =>
      render(
        <SidepanelCharacterSelect
          selectedCharacterId={characters.selected?.id ?? null}
          setSelectedCharacterId={vi.fn()}
        />
      )
  },
  {
    label: "Common/CharacterSelect",
    mount: () => render(<CommonCharacterSelect />)
  }
])("$label", ({ mount }) => {
  it.each([
    [401, "Sign in again or check your API key in Settings."],
    [400, "Check that the file is a valid character card, or choose another file."],
    [500, "Check the character list before importing again."]
  ])("shows actionable import recovery for status %i", async (status, hint) => {
    importCharacterFile.mockRejectedValueOnce(Object.assign(new Error("Internal detail for file /private/test-card.json"), { status }))
    const { container } = mount()
    pickCharacterFile(container, new File(["{}"], "card.json", { type: "application/json" }))

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: `Could not confirm the character import. ${hint}`
    }))
    expect(importCharacterFile).toHaveBeenCalledOnce()
  })

  it("keeps image-only confirmation and explains a failed confirmed import", async () => {
    importCharacterFile
      .mockRejectedValueOnce(Object.assign(new Error("Missing character data"), {
        status: 422,
        details: { detail: { code: "missing_character_data" } }
      }))
      .mockRejectedValueOnce(Object.assign(new Error("Internal rate-limit details"), { status: 429 }))
    const { container } = mount()
    const image = new File(["image only"], "portrait.png", { type: "image/png" })
    pickCharacterFile(container, image)

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not confirm the character import. Wait a moment and try again."
    }))
    expect(confirmImageOnly).toHaveBeenCalledOnce()
    expect(importCharacterFile).toHaveBeenNthCalledWith(2, image, { allowImageOnly: true })
  })

  it("explains a rejected portrait replacement with shared account guidance", async () => {
    characters.selected = characterWithPortrait
    characters.update.mockRejectedValueOnce(Object.assign(new Error("Private character write failure"), { status: 403 }))
    const { container } = mount()
    replaceHappyPortrait(container)

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not confirm the character portrait change. Your account does not have permission for this action."
    }))
    expect(characters.update).toHaveBeenCalledWith("guide", expect.any(Object), 7)
    expect(characters.refetch).not.toHaveBeenCalled()
  })

  it("suggests another file when the browser cannot read the portrait image", async () => {
    characters.selected = characterWithPortrait
    const read = vi.spyOn(FileReader.prototype, "readAsDataURL").mockImplementationOnce(() => {
      throw new Error("Private browser file failure")
    })
    try {
      const { container } = mount()
      replaceHappyPortrait(container)
      await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
        message: "Error",
        description: "Could not read this image. Choose another image and try again."
      }))
      expect(characters.get).not.toHaveBeenCalled()
    } finally {
      read.mockRestore()
    }
  })

  it("asks for a fresh list when another update prevents portrait removal", async () => {
    characters.selected = characterWithPortrait
    characters.update.mockRejectedValueOnce(Object.assign(new Error("Private version conflict"), { status: 409 }))
    mount()
    fireEvent.click(screen.getByText("Remove Happy mood portrait"))

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not confirm the character portrait change. Reload the character list before trying again."
    }))
    expect(characters.update).toHaveBeenCalledWith("guide", { extensions: {} }, 7)
  })

  it.each(["replacement", "removal"])("confirms portrait %s when only the list refresh fails", async change => {
    characters.selected = characterWithPortrait
    const refreshError = new Error("Private request failure during refresh")
    characters.refetch.mockImplementationOnce(async ({ throwOnError }: { throwOnError?: boolean }) => {
      if (throwOnError) throw refreshError
      return { isError: true, error: refreshError }
    })
    const { container } = mount()
    if (change === "replacement") replaceHappyPortrait(container)
    else fireEvent.click(screen.getByText("Remove Happy mood portrait"))

    await waitFor(() => expect(notifyWarning).toHaveBeenCalledExactlyOnceWith({
      message: "Portrait change saved. Reload the page to see the latest portrait."
    }))
    expect(characters.update).toHaveBeenCalledOnce()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it("suggests another file when a persona image cannot be read", async () => {
    vi.spyOn(FileReader.prototype, "readAsDataURL").mockImplementationOnce(() => {
      throw new Error("Private browser file failure")
    })
    const { container } = mount()
    selectPersonaImage(container)

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not read this image. Choose another image and try again."
    }))
    expect(window.localStorage.getItem(personaImageKey)).toBeNull()
  })

  it("keeps the upload action when the browser rejects the persona image write", async () => {
    dropdownRenders.showPopup = true
    rejectStorageWrite(personaImageKey)
    const { container } = mount()
    selectPersonaImage(container)

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not save your image. Choose a smaller image or check your browser storage settings."
    }))
    expect(screen.getByRole("button", { name: "Upload your image" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Remove your image" })).not.toBeInTheDocument()
    expect(notifySuccess).not.toHaveBeenCalled()
  })

  it("acknowledges the saved persona image when only the visibility setting fails", async () => {
    dropdownRenders.showPopup = true
    window.localStorage.setItem(portraitVisibilityKey, JSON.stringify(false))
    rejectStorageWrite(portraitVisibilityKey)
    const { container } = mount()
    selectPersonaImage(container)

    await waitFor(() => expect(notifyWarning).toHaveBeenCalledExactlyOnceWith({
      message: "Your image was saved. Check the large portraits setting to display it."
    }))
    expect(window.localStorage.getItem(personaImageKey)).toBe(JSON.stringify(newPersonaImage))
    expect(window.localStorage.getItem(portraitVisibilityKey)).toBe("false")
    expect(screen.getByRole("button", { name: "Remove your image" })).toBeInTheDocument()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it("keeps the stored persona image visible if removal fails", async () => {
    dropdownRenders.showPopup = true
    window.localStorage.setItem(personaImageKey, JSON.stringify(existingPersonaImage))
    rejectStorageWrite(personaImageKey)
    mount()
    fireEvent.click(await screen.findByRole("button", { name: "Remove your image" }))

    await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
      message: "Error",
      description: "Could not remove your image. Check your browser storage settings and try again."
    }))
    expect(window.localStorage.getItem(personaImageKey)).toBe(JSON.stringify(existingPersonaImage))
    expect(screen.getByRole("button", { name: "Remove your image" })).toBeInTheDocument()
    expect(notifySuccess).not.toHaveBeenCalled()
  })

  it("confirms persona image removal only after the browser accepts the write", async () => {
    dropdownRenders.showPopup = true
    window.localStorage.setItem(personaImageKey, JSON.stringify(existingPersonaImage))
    const write = PickerStorage.prototype.set
    let finishWrite!: () => void
    const pending = new Promise<void>((resolve) => { finishWrite = resolve })
    vi.spyOn(PickerStorage.prototype, "set").mockImplementation(async function (this: PickerStorage, key, value) {
      if (key === personaImageKey) await pending
      return write.call(this, key, value)
    })
    mount()
    fireEvent.click(await screen.findByRole("button", { name: "Remove your image" }))
    try {
      expect(notifySuccess).not.toHaveBeenCalled()
      expect(screen.getByRole("button", { name: "Remove your image" })).toBeInTheDocument()
    } finally {
      finishWrite()
    }

    await waitFor(() => expect(notifySuccess).toHaveBeenCalledExactlyOnceWith({ message: "Persona image removed" }))
    expect(window.localStorage.getItem(personaImageKey)).toBe(JSON.stringify(""))
    expect(screen.getByRole("button", { name: "Upload your image" })).toBeInTheDocument()
  })

  it("does not re-render on last-message text changes and re-renders only when hasActiveChat flips", async () => {
    useStoreMessageOption.setState({
      messages: [greetingMessage] as never[],
      serverChatId: null
    })

    const view = mount()
    await act(async () => {
      await Promise.resolve()
    })
    expect(view.container.textContent ?? "").toBeDefined()
    const baseline = dropdownRenders.count
    expect(baseline).toBeGreaterThan(0)

    // Greeting-only transcript text change: hasActiveChat stays false.
    act(() => {
      useStoreMessageOption.setState({
        messages: [{ ...greetingMessage, message: "a much longer greeting" }] as never[]
      })
    })
    expect(dropdownRenders.count).toBe(baseline)

    // A real user message flips the boolean false -> true: re-render.
    act(() => {
      useStoreMessageOption.setState({
        messages: [greetingMessage, userMessage] as never[]
      })
    })
    expect(dropdownRenders.count).toBeGreaterThan(baseline)

    // Last-message text change (streaming-flush shape: replaced object in a
    // new array): hasActiveChat stays true, no re-render.
    const withUser = dropdownRenders.count
    act(() => {
      useStoreMessageOption.setState({
        messages: [
          greetingMessage,
          { ...userMessage, message: "user asks a much longer question" }
        ] as never[]
      })
    })
    expect(dropdownRenders.count).toBe(withUser)

    // Clearing the transcript flips the boolean back to false: re-render.
    act(() => {
      useStoreMessageOption.setState({ messages: [] as never[] })
    })
    expect(dropdownRenders.count).toBeGreaterThan(withUser)
  })
})

it("restores the full Chat favorite cache and explains a failed write", async () => {
  characters.selected = characterWithPortrait
  const key = ["tldw:listCharacters"]
  const original = [characterWithPortrait]
  characters.queryClient.getQueriesData.mockReturnValue([[key, original]])
  characters.update.mockRejectedValueOnce(Object.assign(new Error("Private favorite failure"), { status: 401 }))
  render(<CommonCharacterSelect />)
  fireEvent.click(screen.getByRole("button", { name: "Add to favorites" }))

  await waitFor(() => expect(notifyError).toHaveBeenCalledExactlyOnceWith({
    message: "Error",
    description: "Could not confirm the favorite change. Sign in again or check your API key in Settings."
  }))
  expect(characters.queryClient.setQueriesData).toHaveBeenCalledOnce()
  expect(characters.queryClient.setQueryData).toHaveBeenCalledExactlyOnceWith(key, original)
})
