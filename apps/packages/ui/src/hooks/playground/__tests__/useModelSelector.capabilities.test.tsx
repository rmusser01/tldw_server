import { toolbar } from "@/styles/tokens/toolbar"
import React from "react"
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { useModelSelector } from "../useModelSelector"
import { ConfigProvider } from "antd"
import userEvent from "@testing-library/user-event"
import { MemoryRouter } from "react-router-dom"
import { ChatModelSelectorDropdown } from "@/components/Option/Playground/ChatModelSelectorDropdown"
import { validateNativeCharacterConfiguration } from "@/hooks/chat/native-character-preflight"
import { normalizeTldwModels } from "@/services/tldw/model-normalization"
import { invalidateChatModels } from "@/services/chat-models-invalidation"

const chatModelSettingsState = vi.hoisted(() => ({
  apiProvider: null as string | null,
  numCtx: null as number | null
}))

const storageSeed = vi.hoisted(() => ({
  values: new Map<string, unknown>()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallbackOrOptions?: unknown, maybeOptions?: Record<string, unknown>) => {
      let template = key
      let options: Record<string, unknown> | undefined
      if (typeof fallbackOrOptions === "string") {
        template = fallbackOrOptions
        options = maybeOptions
      } else if (
        fallbackOrOptions &&
        typeof fallbackOrOptions === "object" &&
        "defaultValue" in (fallbackOrOptions as Record<string, unknown>)
      ) {
        template = String(
          (fallbackOrOptions as { defaultValue?: unknown }).defaultValue ?? key
        )
        options = fallbackOrOptions as Record<string, unknown>
      } else {
        options = maybeOptions
      }
      if (!options) return template
      return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
        const value = options?.[token]
        return value == null ? "" : String(value)
      })
    }
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => {
    const initialValue =
      storageSeed.values.has(key)
        ? storageSeed.values.get(key)
        : key === "favoriteChatModels"
          ? []
          : key === "modelSelectSortMode"
            ? "provider"
            : defaultValue
    const [value, setValue] = React.useState(initialValue)
    return [value, setValue, { isLoading: false }] as const
  }
}))

vi.mock("@/components/Common/ProviderIcon", () => ({
  ProviderIcons: ({ provider }: { provider?: string }) => (
    <span data-testid={`provider-icon-${provider || "unknown"}`} />
  )
}))

vi.mock("@/services/tldw", () => ({
  tldwModels: {
    getProviderDisplayName: (provider: string) =>
      provider ? provider.toUpperCase() : "CUSTOM"
  }
}))

vi.mock("@/utils/provider-registry", () => ({
  getProviderDisplayName: (provider?: string) =>
    provider ? provider.toUpperCase() : "OTHER"
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: { apiProvider: string | null; numCtx: number | null }) => unknown
  ) => selector(chatModelSettingsState)
}))

const unwrapFirstMenuItem = (items: any[]) => {
  if (!Array.isArray(items) || items.length === 0) return null
  const first = items[0]
  if (first?.type === "group" && Array.isArray(first.children)) {
    return first.children[0] ?? null
  }
  return first
}

describe("useModelSelector capability rendering", () => {
  beforeEach(() => {
    storageSeed.values.clear()
    chatModelSettingsState.apiProvider = null
    chatModelSettingsState.numCtx = null
  })

  it("keeps an unqualified model and its raw scope through catalog arrival and reordering", () => {
    const setSelectedModel = vi.fn()
    const openai = { model: "tldw:gpt-4o-mini", id: "gpt-4o-mini", provider: "openai", details: { capabilities: ["vision"] }, context_length: 128000 }
    const custom = { ...openai, provider: "custom-openai-api", details: { capabilities: ["tools"] } }
    const { result, rerender } = renderHook(({ models }) => useModelSelector({
      composerModels: models, selectedModel: "tldw:gpt-4o-mini", setSelectedModel, navigate: vi.fn()
    }), { initialProps: { models: [] as Array<typeof openai> } })
    for (const models of [[], [openai, custom], [custom, openai], [openai]]) {
      rerender({ models })
      expect(result.current.selectedModelMeta).toBeNull()
      expect(result.current.selectedModelKey).toBe("tldw:gpt-4o-mini")
      expect(result.current.modelCapabilities).toEqual([])
      expect(result.current.modelContextLength).toBeNull()
      expect(result.current.modelSelectorWarning).toBe(true)
      expect(result.current.apiModelLabel).toBe("gpt-4o-mini")
      expect(result.current.modelDropdownMenuItems.some(item => item?.key === "current-model")).toBe(false)
    }
    expect(setSelectedModel).not.toHaveBeenCalled()
    const customItem = result.current.modelDropdownMenuItems.flatMap(item => item?.type === "group" ? item.children : [item]).find(item => item?.key === "openai:gpt-4o-mini")
    act(() => customItem?.onClick?.())
    expect(setSelectedModel).toHaveBeenCalledWith("openai:gpt-4o-mini")
    expect(validateNativeCharacterConfiguration({ temporary: false, clientToolCount: 0, settings: {}, model: "openai:gpt-4o-mini" })).toMatchObject({ provider: "openai", model: "gpt-4o-mini" })
  })

  it("uses a genuine provider preference with internal model prefixes and catalog aliases", () => {
    chatModelSettingsState.apiProvider = "llama_cpp"
    const selected = { model: "tldw:Gemma:Q4", provider: "llama", details: { capabilities: ["vision"] } }
    const { result, rerender } = renderHook(({ models }) => useModelSelector({
      composerModels: models, selectedModel: "tldw:Gemma:Q4", setSelectedModel: vi.fn(), navigate: vi.fn()
    }), { initialProps: { models: [{ ...selected, provider: "openai" }, selected] } })
    expect(result.current.selectedModelMeta).toBe(selected)
    expect(result.current.selectedModelKey).toBe("llama:Gemma:Q4")
    expect(result.current.modelSelectorWarning).toBe(false)
    rerender({ models: [selected, { ...selected, provider: "openai" }] })
    expect(result.current.selectedModelMeta).toBe(selected)
  })

  it.each([null, "openai"])("keeps an exact opaque catalog choice ahead of a stale %s provider", provider => {
    chatModelSettingsState.apiProvider = provider
    const model = { model: "Model:Q4", provider: "chrome" }
    const { result, rerender } = renderHook(({ selectedModel }) => useModelSelector({
      composerModels: [model], selectedModel, setSelectedModel: vi.fn(), navigate: vi.fn()
    }), { initialProps: { selectedModel: "chrome:Model:Q4" } })
    expect(result.current.selectedModelMeta).toBe(model)
    expect(result.current.selectedModelKey).toBe("chrome:Model:Q4")
    rerender({ selectedModel: "chrome:model:Q4" })
    expect(result.current.selectedModelMeta).toBeNull()
  })

  it("includes vision/tools/streaming/context and price badges in dropdown items", () => {
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [
          {
            model: "openai/gpt-4o-mini",
            nickname: "GPT-4o mini",
            provider: "openai",
            context_length: 8192,
            details: {
              capabilities: ["vision", "tools", "streaming"],
              price_hint: "$0.15/$0.60"
            }
          }
        ],
        selectedModel: "openai/gpt-4o-mini",
        setSelectedModel: vi.fn(),
        navigate: vi.fn()
      })
    )

    const firstItem = unwrapFirstMenuItem(result.current.modelDropdownMenuItems)
    expect(firstItem).not.toBeNull()

    render(<>{firstItem?.label}</>)

    expect(screen.getByText("Vision")).toHaveClass("text-caption", "whitespace-normal", "[overflow-wrap:anywhere]")
    expect(screen.getByText("$0.15/$0.60")).toHaveClass("text-caption")
    expect(screen.getByRole("button", { name: "Add to favorites" })).toHaveClass(toolbar.iconButton)
    expect(screen.getByText("Tools")).toBeInTheDocument()
    expect(screen.getByText("Streaming")).toBeInTheDocument()
    expect(screen.getByText("8k ctx")).toBeInTheDocument()
    expect(screen.getByText("$0.15/$0.60")).toBeInTheDocument()
  })

  it("defaults to configured models and exposes catalog models only in catalog scope", () => {
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [
          {
            model: "configured-model",
            nickname: "Configured Model",
            provider: "openai",
            is_configured: true
          },
          {
            model: "catalog-model",
            nickname: "Catalog Model",
            provider: "openrouter",
            catalog_only: true
          }
        ],
        selectedModel: "configured-model",
        setSelectedModel: vi.fn(),
        navigate: vi.fn()
      })
    )

    expect(result.current.modelListScope).toBe("configured")
    expect(result.current.filteredModels.map((model: any) => model.model)).toEqual([
      "configured-model"
    ])

    act(() => {
      result.current.setModelListScope("catalog")
    })

    expect(result.current.filteredModels.map((model: any) => model.model)).toEqual([
      "configured-model",
      "catalog-model"
    ])
  })

  it("CC-06: 'All models' adds the server's full catalog and marks models that are not set up", async () => {
    const ready = { model: "tldw:ready-model", provider: "openai", is_configured: true }
    const loadCatalogModels = vi.fn(async () => [
      ready,
      { model: "tldw:claude-catalog", provider: "anthropic", is_configured: false, catalog_only: true }
    ])
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [ready],
        selectedModel: "openai:ready-model",
        setSelectedModel: vi.fn(),
        navigate: vi.fn(),
        loadCatalogModels
      })
    )
    expect(loadCatalogModels).not.toHaveBeenCalled()
    expect(result.current.filteredModels).toHaveLength(1)

    act(() => {
      result.current.setModelListScope("catalog")
    })

    await waitFor(() =>
      expect(result.current.filteredModels.map((model: any) => model.model).sort()).toEqual([
        "tldw:claude-catalog",
        "tldw:ready-model"
      ])
    )
    const items = result.current.modelDropdownMenuItems.flatMap((item: any) =>
      item?.type === "group" ? item.children : [item]
    )
    const catalogItem = items.find((item: any) => item?.key === "anthropic:claude-catalog")
    render(<>{catalogItem?.label}</>)
    expect(screen.getByText("Not set up")).toHaveClass("text-caption", "whitespace-normal")

    act(() => {
      result.current.setModelListScope("configured")
    })
    expect(result.current.filteredModels.map((model: any) => model.model)).toEqual([
      "tldw:ready-model"
    ])
  })

  // #3343: a failed catalog read used to leave the list silently short.
  it("says when 'All models' could not load and offers to try again", async () => {
    const ready = { model: "tldw:ready-model", provider: "openai", is_configured: true }
    const loadCatalogModels = vi
      .fn()
      .mockRejectedValueOnce(new Error("Request failed: HTTP 502"))
      .mockResolvedValueOnce([
        ready,
        { model: "tldw:claude-catalog", provider: "anthropic", is_configured: false, catalog_only: true }
      ])
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [ready],
        selectedModel: "openai:ready-model",
        setSelectedModel: vi.fn(),
        navigate: vi.fn(),
        loadCatalogModels
      })
    )
    const retryItem = () =>
      result.current.modelDropdownMenuItems.find((item: any) => item?.key === "model-catalog-retry") as any

    act(() => {
      result.current.setModelListScope("catalog")
    })
    await waitFor(() => expect(retryItem()).toBeTruthy())
    render(<>{retryItem().label}</>)
    expect(screen.getByText(/Couldn't load all models/)).toBeInTheDocument()

    act(() => {
      retryItem().onClick()
    })
    await waitFor(() =>
      expect(result.current.filteredModels.map((model: any) => model.model)).toContain("tldw:claude-catalog")
    )
    expect(retryItem()).toBeUndefined()
  })

  it("loads 'All models' again for the new account once the chat models are invalidated", async () => {
    const ready = { model: "tldw:ready-model", provider: "openai", is_configured: true }
    const loadCatalogModels = vi
      .fn()
      .mockResolvedValueOnce([ready, { model: "tldw:old-account", provider: "anthropic", catalog_only: true }])
      .mockResolvedValueOnce([ready, { model: "tldw:new-account", provider: "anthropic", catalog_only: true }])
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [ready],
        selectedModel: "openai:ready-model",
        setSelectedModel: vi.fn(),
        navigate: vi.fn(),
        loadCatalogModels
      })
    )
    const names = () => result.current.filteredModels.map((model: any) => model.model)
    act(() => {
      result.current.setModelListScope("catalog")
    })
    await waitFor(() => expect(names()).toContain("tldw:old-account"))

    act(() => {
      invalidateChatModels()
    })

    await waitFor(() => expect(names()).toContain("tldw:new-account"))
    expect(names()).not.toContain("tldw:old-account")
  })

  it.each([null, "tldw"])("CC-06: never names the tldw transport as the provider (stored provider %s)", (provider) => {
    chatModelSettingsState.apiProvider = provider
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [],
        selectedModel: "tldw:gemma3:1b",
        setSelectedModel: vi.fn(),
        navigate: vi.fn()
      })
    )

    expect(result.current.apiModelLabel).toBe("gemma3:1b")
  })

  it("CC-06: names the provider on promoted rows, where no provider group heading does", () => {
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [{ model: "gpt-4o-mini", provider: "openai", is_configured: true }],
        selectedModel: "openai:gpt-4o-mini",
        setSelectedModel: vi.fn(),
        navigate: vi.fn()
      })
    )

    const current = result.current.modelDropdownMenuItems.find(
      (item: any) => item?.key === "current-model"
    )
    render(<>{current?.children?.[0]?.label}</>)
    expect(screen.getByText("OPENAI")).toBeInTheDocument()
  })

  it("uses provider-qualified menu keys and selected metadata when model ids collide", () => {
    chatModelSettingsState.apiProvider = "anthropic"
    const setSelectedModel = vi.fn()

    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [
          {
            model: "shared-model",
            nickname: "OpenAI shared",
            provider: "openai",
            is_configured: true
          },
          {
            model: "shared-model",
            nickname: "Anthropic shared",
            provider: "anthropic",
            is_configured: true
          }
        ],
        selectedModel: "shared-model",
        setSelectedModel,
        navigate: vi.fn()
      })
    )

    const firstItem = unwrapFirstMenuItem(result.current.modelDropdownMenuItems)

    expect(result.current.selectedModelMeta?.provider).toBe("anthropic")
    expect(result.current.selectedModelKey).toBe("anthropic:shared-model")
    expect(firstItem?.key).toBe("anthropic:shared-model")

    act(() => {
      firstItem?.onClick?.()
    })

    expect(setSelectedModel).toHaveBeenCalledWith("anthropic:shared-model")
  })

  it("keeps tldw server transport prefixes out of selected provider:model keys", () => {
    const setSelectedModel = vi.fn()

    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [
          {
            id: "gpt-4o-mini",
            model: "tldw:gpt-4o-mini",
            nickname: "GPT-4o mini",
            provider: "openai",
            is_configured: true
          }
        ],
        selectedModel: "openai:gpt-4o-mini",
        setSelectedModel,
        navigate: vi.fn()
      })
    )

    const firstItem = unwrapFirstMenuItem(result.current.modelDropdownMenuItems)

    expect(result.current.selectedModelKey).toBe("openai:gpt-4o-mini")
    expect(firstItem?.key).toBe("openai:gpt-4o-mini")

    render(<>{firstItem?.label}</>)
    expect(screen.getByTestId("model-selector-option")).toHaveAttribute(
      "data-model-key",
      "openai:gpt-4o-mini"
    )

    act(() => {
      firstItem?.onClick?.()
    })

    expect(setSelectedModel).toHaveBeenCalledWith("openai:gpt-4o-mini")
  })

  it.each(["tldw:llama.cpp:", "llama.cpp:", "llamacpp:"])(
    "resolves setup identity %s without changing the selected model",
    (prefix) => {
      chatModelSettingsState.apiProvider = "openai"
      const setSelectedModel = vi.fn()
      const modelId = "Gemma-4:Q4_K_M"
      const configured = {
        id: modelId,
        model: `tldw:${modelId}`,
        nickname: "Gemma local",
        provider: "llama.cpp",
        is_configured: true,
        details: { capabilities: ["vision"] }
      }
      const { result } = renderHook(() => useModelSelector({
        composerModels: [{ ...configured, provider: "openai", nickname: "Other provider" }, configured],
        selectedModel: `${prefix}${modelId}`,
        setSelectedModel,
        navigate: vi.fn()
      }))
      expect(result.current.selectedModelMeta).toBe(configured)
      expect(result.current.apiModelLabel).toBe("Gemma local (LLAMACPP)")
      expect(result.current.selectedModelKey).toBe(`llamacpp:${modelId}`)
      expect(setSelectedModel).not.toHaveBeenCalled()
    }
  )

  it.each(["tldw:llama.cpp:", "llama:"])("matches actual llama catalogue metadata for %s", (prefix) => {
    const [serverModel] = normalizeTldwModels({ models: [{
      provider: "llama", name: "Gemma-4:Q4_K_M",
      capabilities: { vision: true }, context_window: 8192
    }] })
    const model = {
      ...serverModel,
      model: `tldw:${serverModel.id}`,
      nickname: "Gemma local",
      details: { capabilities: ["vision"] }
    }
    const { result } = renderHook(() => useModelSelector({
      composerModels: [model],
      selectedModel: `${prefix}${serverModel.id}`,
      setSelectedModel: vi.fn(), navigate: vi.fn()
    }))
    expect(result.current.selectedModelMeta).toBe(model)
    expect(result.current.apiModelLabel).toBe("Gemma local (LLAMA)")
    expect(result.current.modelCapabilities).toContain("vision")
    expect(result.current.modelContextLength).toBe(8192)
    expect(result.current.selectedModelKey).toBe("llama:Gemma-4:Q4_K_M")
  })

  it.each(["local-llm", "local"])("matches the existing %s catalogue provider alias", (provider) => {
    const model = { model: "Gemma:Q4", provider, nickname: "Local Gemma" }
    const { result } = renderHook(() => useModelSelector({
      composerModels: [model], selectedModel: "local-llm:Gemma:Q4",
      setSelectedModel: vi.fn(), navigate: vi.fn()
    }))
    expect(result.current.selectedModelMeta).toBe(model)
    expect(result.current.selectedModelKey).toBe("local:Gemma:Q4")
  })

  it("keeps the explicit setup provider while its catalogue is loading", () => {
    const { result } = renderHook(() => useModelSelector({
      composerModels: [],
      modelsLoading: true,
      selectedModel: "tldw:llama.cpp:Gemma-4:Q4_K_M",
      setSelectedModel: vi.fn(),
      navigate: vi.fn()
    }))
    expect(result.current.apiModelLabel).toBe("Gemma-4:Q4_K_M (LLAMACPP)")
    expect(result.current.selectedModelKey).toBe("llamacpp:Gemma-4:Q4_K_M")
  })

  it("does not match a qualified model to a different-case ID or another provider", () => {
    const { result } = renderHook(() => useModelSelector({
      composerModels: [
        { model: "gemma-4", provider: "llama.cpp" },
        { model: "Gemma-4", provider: "openai" }
      ],
      selectedModel: "tldw:llama.cpp:Gemma-4",
      setSelectedModel: vi.fn(),
      navigate: vi.fn()
    }))
    expect(result.current.selectedModelMeta).toBeNull()
    expect(result.current.apiModelLabel).toBe("Gemma-4 (LLAMACPP)")
  })

  it("shows a loading affordance (not the connect-server error) while models load", () => {
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [],
        selectedModel: null,
        setSelectedModel: vi.fn(),
        navigate: vi.fn(),
        modelsLoading: true
      })
    )

    const items = result.current.modelDropdownMenuItems
    expect(items).toHaveLength(1)
    expect(items[0]?.key).toBe("models-loading")

    render(<>{items[0]?.label}</>)
    expect(screen.getByTestId("model-loading")).toBeInTheDocument()
    expect(
      screen.queryByText(/Connect your server in Settings/i)
    ).not.toBeInTheDocument()
  })

  it("offers refresh and settings once loading finishes with no models", () => {
    const onRetryModels = vi.fn()
    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [],
        selectedModel: null,
        setSelectedModel: vi.fn(),
        navigate: vi.fn(),
        modelsLoading: false,
        onRetryModels
      })
    )

    const items = result.current.modelDropdownMenuItems
    expect(items.some((item: any) => item?.key === "no-models")).toBe(true)
    expect(items.some((item: any) => item?.key === "open-model-settings")).toBe(true)

    const refresh = items.find((item) => item?.key === "models-refresh")
    expect(refresh).toBeDefined()
    act(() => {
      if (refresh && "onClick" in refresh) refresh.onClick?.()
    })
    expect(onRetryModels).toHaveBeenCalledOnce()

    const noModels = items.find((item: any) => item?.key === "no-models")
    render(<>{noModels?.label}</>)
    expect(
      screen.getByText(/No models available\. Connect your server in Settings\./i)
    ).toBeInTheDocument()
  })

  it.each(["provider", "localFirst"])("names known local providers in %s menu groups", (sortMode) => {
    storageSeed.values.set("modelSelectSortMode", sortMode)
    const { result } = renderHook(() => useModelSelector({
      composerModels: [
        { id: "shared", provider: "llama", is_configured: true },
        { id: "shared", provider: "custom_openai_api", is_configured: true },
        { id: "hosted", provider: "anthropic", is_configured: true }
      ],
      selectedModel: "custom_openai_api:shared",
      setSelectedModel: vi.fn(), navigate: vi.fn()
    }))
    const groups = result.current.modelDropdownMenuItems.filter(item => item?.type === "group")
    const local = groups.find(group => group.children.some((item: { key: string }) => item.key === "llama:shared"))
    render(<>{local?.label}</>)
    expect(screen.getByText("LLAMA")).toBeInTheDocument()
    if (sortMode === "localFirst") {
      expect(groups.indexOf(local)).toBeLessThan(groups.findIndex(group => group.key === "group-anthropic"))
    }
  })

  it("promotes current and recent configured models ahead of provider groups", () => {
    storageSeed.values.set("chatModelUsageByProviderModel", {
      "google:gemini-1.5-pro": {
        selectedCount: 2,
        lastSelectedAt: 200
      }
    })

    const { result } = renderHook(() =>
      useModelSelector({
        composerModels: [
          {
            model: "gpt-4o-mini",
            nickname: "Current",
            provider: "openai",
            is_configured: true
          },
          {
            model: "gemini-1.5-pro",
            nickname: "Recent",
            provider: "google",
            is_configured: true
          },
          {
            model: "claude-3-5-sonnet",
            nickname: "Provider grouped",
            provider: "anthropic",
            is_configured: true
          }
        ],
        selectedModel: "openai:gpt-4o-mini",
        setSelectedModel: vi.fn(),
        navigate: vi.fn()
      })
    )

    const groups = result.current.modelDropdownMenuItems.filter(
      (item: any) => item?.type === "group"
    )

    expect(groups[0]?.key).toBe("current-model")
    expect(groups[0]?.children?.[0]?.key).toBe("openai:gpt-4o-mini")
    expect(groups[1]?.key).toBe("recent-models")
    expect(groups[1]?.children?.[0]?.key).toBe("google:gemini-1.5-pro")
    expect(groups.some((group: any) => group.key === "group-anthropic")).toBe(true)
  })
})


describe("actual model row keyboard actions", () => {
  function Selector({ select, alternative = false }: { select: (key: string) => void; alternative?: boolean }) {
    const models = useModelSelector({
      composerModels: [{ model: "gpt-test", provider: "openai" }, ...(alternative ? [{ model: "other-test", provider: "openai" }] : [])],
      selectedModel: "openai:gpt-test",
      setSelectedModel: select,
      navigate: () => undefined
    })
    return <ChatModelSelectorDropdown {...models} selectedModel="openai:gpt-test" connectionStatusLabel="Healthy" />
  }
  const open = async (select: (key: string) => void) => {
    storageSeed.values.clear()
    render(<MemoryRouter><ConfigProvider theme={{ token: { motion: false } }}><Selector select={select} /></ConfigProvider></MemoryRouter>)
    const trigger = screen.getByRole("button", { name: "gpt-test (OPENAI)" })
    fireEvent.click(trigger)
    const favorite = await screen.findByRole("button", { name: "Add to favorites" })
    await waitFor(() => expect(favorite).toBeVisible())
    return { trigger, favorite }
  }

  it.each([['Enter', 13], [' ', 32]] as const)("favorites with %s without selecting or closing the model chooser", async (key, keyCode) => {
    const select = vi.fn()
    const { trigger, favorite } = await open(select)
    favorite.focus()
    fireEvent.keyDown(favorite, { key, keyCode, which: keyCode })
    expect(select).not.toHaveBeenCalled()
    // Native button activation dispatches a click after its keyboard event.
    fireEvent.click(favorite)
    expect(await screen.findByRole("button", { name: "Remove from favorites" })).toBeVisible()
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    expect(select).not.toHaveBeenCalled()
  })

  it.each(["{Enter}", " "])("keeps Favorite focus when an unselected row changes groups with %s", async key => {
    storageSeed.values.clear()
    const select = vi.fn()
    const user = userEvent.setup()
    render(<MemoryRouter><ConfigProvider theme={{ token: { motion: false } }}><Selector select={select} alternative /></ConfigProvider></MemoryRouter>)
    const trigger = screen.getByRole("button", { name: "gpt-test (OPENAI)" })
    fireEvent.click(trigger)
    await screen.findByRole("textbox", { name: "Search models" })
    const otherRow = () => screen.getAllByTestId("model-selector-option").find(row => row.dataset.modelKey === "openai:other-test")!
    const favorite = within(otherRow()).getByRole("button", { name: "Add to favorites" })
    favorite.focus()
    await user.keyboard(key)
    const remove = within(otherRow()).getByRole("button", { name: "Remove from favorites" })
    expect(favorite.isConnected).toBe(false)
    expect(remove).toHaveFocus()
    await user.keyboard(key)
    expect(remove.isConnected).toBe(false)
    expect(within(otherRow()).getByRole("button", { name: "Add to favorites" })).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    expect(select).not.toHaveBeenCalled()
  })

  it("selects a keyboard-focused row once and returns focus to the visible trigger", async () => {
    const select = vi.fn()
    const { trigger, favorite } = await open(select)
    const row = favorite.closest('[role="menuitem"]') as HTMLElement
    row.focus()
    fireEvent.keyDown(row, { key: "Enter", keyCode: 13, which: 13 })
    expect(select).toHaveBeenCalledExactlyOnceWith("openai:gpt-test")
    await waitFor(() => expect(trigger).toHaveAttribute("aria-expanded", "false"))
    expect(trigger).toHaveFocus()
  })
})
