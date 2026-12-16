import { focusModelSearchOnOpen, handleModelPickerNavigation } from "@/utils/menu-keyboard"
import { useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import {
  Avatar,
  Dropdown,
  Input,
  Select,
  Tooltip,
  type InputRef,
  type MenuProps
} from "antd"
import { LucideBrain, Star } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import { useStorage } from "@plasmohq/storage/hook"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"
import { SelectedModelSaveFeedback } from "./SelectedModelSaveFeedback"
import { getProviderDisplayName } from "@/utils/provider-registry"
import { ProviderIcons } from "./ProviderIcon"
import { IconButton } from "./IconButton"
import { useStoreChatModelSettings } from "@/store/model"
import {
  getCanonicalModelKey,
  getModelId,
  getModelProvider,
  resolveModelSelectorSelection
} from "@/hooks/playground/modelSelectorUtils"
import { useChatModelReadinessState } from "@/hooks/chat/useChatModelReadinessState"
import { useServerConnectionStatus } from "./useServerConnectionStatus"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import {
  formatChatModelLabel,
  formatChatProviderName,
  getChatModelLabelParts
} from "@/utils/chat-model-label"

export type Props = {
  iconClassName?: string
  showSelectedName?: boolean
}

export type ModelSelectHandle = {
  openAndFocus: () => void
}

type ChatModel = {
  model: string
  nickname?: string
  provider?: string
  details?: {
    capabilities?: string[]
  }
  avatar?: string
  name?: string
}

type ModelSortMode = "favorites" | "az" | "provider" | "localFirst"

const LOCAL_PROVIDERS = new Set([
  "lmstudio",
  "llamafile",
  "ollama",
  "ollama2",
  "llamacpp",
  "vllm",
  "custom",
  "local",
  "tldw",
  "chrome"
])

const ModelSelectBase = (
  { iconClassName = "size-5", showSelectedName = false }: Props,
  ref: React.ForwardedRef<ModelSelectHandle>
) => {
  const { t } = useTranslation("common")
  const { setSelectedModel, selectedModel, selectedModelSaveFailed, retrySelectedModelSave } = useSelectedModel()
  const apiProvider = useStoreChatModelSettings(state => state.apiProvider)
  const selectedModelValue =
    typeof selectedModel === "string" ? selectedModel : null
  const [menuDensity] = useStorage("menuDensity", "comfortable")
  const [favoriteModels, setFavoriteModels] = useStorage<string[]>(
    "favoriteChatModels",
    []
  )
  const [sortMode, setSortMode] = useStorage<ModelSortMode>(
    "modelSelectSortMode",
    "provider"
  )
  const [searchQuery, setSearchQuery] = React.useState("")
  const [dropdownOpen, setDropdownOpen] = React.useState(false)
  const triggerRef = React.useRef<HTMLButtonElement | null>(null)
  const searchInputRef = React.useRef<InputRef | null>(null)
  const popupRef = React.useRef<HTMLDivElement>(null)
  React.useEffect(() => {
    if (dropdownOpen) return focusModelSearchOnOpen(popupRef)
  }, [dropdownOpen])
  const closePicker = (restoreFocus: boolean) => {
    setDropdownOpen(false)
    setSearchQuery("")
    if (restoreFocus) triggerRef.current?.focus({ preventScroll: true })
  }
  React.useImperativeHandle(ref, () => ({
    openAndFocus: () => {
      if (dropdownOpen) searchInputRef.current?.focus({ preventScroll: true })
      else setDropdownOpen(true)
    }
  }), [dropdownOpen])
  const { data, isLoading, isError, refetch } = useChatModelCatalog()

  const selectedSelection = React.useMemo(
    () => resolveModelSelectorSelection(data, selectedModelValue, apiProvider),
    [data, selectedModelValue, apiProvider]
  )

  const favoriteSet = React.useMemo(
    () => new Set((favoriteModels || []).map((value) => String(value))),
    [favoriteModels]
  )

  const toggleFavorite = React.useCallback(
    (modelId: string) => {
      void setFavoriteModels((prev) => {
        const list = Array.isArray(prev) ? prev.map(String) : []
        const next = new Set(list)
        if (next.has(modelId)) {
          next.delete(modelId)
        } else {
          next.add(modelId)
        }
        return Array.from(next)
      })
    },
    [setFavoriteModels]
  )

  const filteredData = React.useMemo(() => {
    const list = Array.isArray(data) ? data : []
    const q = searchQuery.trim().toLowerCase()
    if (!q) return list
    return list.filter((model) => {
      const provider = String(model.provider || "").toLowerCase()
      const name = String(model.nickname || model.model || "").toLowerCase()
      const modelId = String(model.model || "").toLowerCase()
      const providerLabel = getProviderDisplayName(provider).toLowerCase()
      return (
        provider.includes(q) ||
        providerLabel.includes(q) ||
        name.includes(q) ||
        modelId.includes(q)
      )
    })
  }, [data, searchQuery])

  const menuItems = React.useMemo<NonNullable<MenuProps["items"]>>(() => {
    type MenuItem = NonNullable<MenuProps["items"]>[number]
    const normalizedData = filteredData || []

    const toProviderKey = (provider?: string) => {
      const normalized =
        typeof provider === "string" && provider.trim()
          ? provider.trim()
          : "other"
      return normalized.toLowerCase()
    }

    // Local providers keep their own group, named "Local · Ollama" (XS-02).
    const toGroupKey = (providerRaw: string) =>
      providerRaw === "chrome" ? "default" : providerRaw

    const byDisplayLabel = (a: ChatModel, b: ChatModel) => {
      const aProvider = getProviderDisplayName(toProviderKey(a.provider))
      const bProvider = getProviderDisplayName(toProviderKey(b.provider))
      const aLabel = `${aProvider} ${a.nickname || a.model}`.toLowerCase()
      const bLabel = `${bProvider} ${b.nickname || b.model}`.toLowerCase()
      return aLabel.localeCompare(bLabel)
    }

    const buildItem = (model: ChatModel): MenuItem => {
      const providerRaw = toProviderKey(model.provider)
      const providerLabel =
        formatChatProviderName(providerRaw) || getProviderDisplayName(providerRaw)
      const modelLabel = getChatModelLabelParts({ model }).modelName || model.model
      const caps = Array.isArray(model.details?.capabilities)
        ? model.details.capabilities
        : []
      const hasVision = caps.includes("vision")
      const hasTools = caps.includes("tools")
      const hasFast = caps.includes("fast")
      const isFavorite = favoriteSet.has(model.model)
      const favoriteTitle = isFavorite
        ? t("modelSelect.favoriteRemove", "Remove from favorites")
        : t("modelSelect.favoriteAdd", "Add to favorites")

      return {
        key: getCanonicalModelKey(model),
        label: (
          <div className="w-56 gap-2 text-sm inline-flex items-start leading-5">
            <div>
              {model.avatar ? (
                <Avatar src={model.avatar} alt={model.name} size="small" />
              ) : (
                <ProviderIcons
                  provider={providerRaw}
                  className="h-4 w-4 text-text-subtle"
                />
              )}
            </div>
            <div className="flex flex-col min-w-0 flex-1">
              {/* Model first; the provider is secondary and truncates first (XS-02). */}
              <span className="flex min-w-0 items-baseline gap-1.5">
                <span className="min-w-0 truncate font-medium">{modelLabel}</span>
                <span className="min-w-0 max-w-[45%] shrink-[2] truncate text-xs text-text-muted">
                  {providerLabel}
                </span>
              </span>
              {(hasVision || hasTools || hasFast) && (
                <div className="mt-0.5 flex flex-wrap gap-1 text-caption">
                  {hasVision && (
                    <span className="rounded-full bg-primary/10 px-1.5 py-0.5 text-primary">
                      {t("modelSelect.capability.vision", "Vision")}
                    </span>
                  )}
                  {hasTools && (
                    <span className="rounded-full bg-accent/10 px-1.5 py-0.5 text-accent">
                      {t("modelSelect.capability.tools", "Tools")}
                    </span>
                  )}
                  {hasFast && (
                    <span className="rounded-full bg-success/10 px-1.5 py-0.5 text-success">
                      {t("modelSelect.capability.fast", "Fast")}
                    </span>
                  )}
                </div>
              )}
            </div>
            <button
              type="button"
              className="inline-flex min-h-7 min-w-7 items-center justify-center rounded-lg text-text-subtle transition hover:bg-surface2 focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11"
              onMouseDown={(event) => {
                event.preventDefault()
                event.stopPropagation()
              }}
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                toggleFavorite(model.model)
              }}
              onKeyDown={(event) => {
                if (event.key !== "Escape") event.stopPropagation()
              }}
              aria-label={favoriteTitle}
              title={favoriteTitle}
            >
              <Star
                className={`h-3.5 w-3.5 ${
                  isFavorite ? "fill-warn text-warn" : "text-text-subtle"
                }`}
              />
            </button>
          </div>
        ),
        onClick: () => {
          void setSelectedModel(getCanonicalModelKey(model)).catch(() => undefined)
        }
      }
    }

    if (normalizedData.length === 0) {
      return [
        {
          key: "__empty__",
          disabled: true,
          label: (
            <div className="w-56 px-2 py-2 text-xs text-text-muted">
              {t("modelSelect.noMatches", "No models match your search.")}
            </div>
          )
        }
      ]
    }

    if (sortMode === "az") {
      return normalizedData.slice().sort(byDisplayLabel).map(buildItem)
    }

    if (sortMode === "favorites") {
      const favorites = normalizedData.filter((model) =>
        favoriteSet.has(model.model)
      )
      const others = normalizedData.filter(
        (model) => !favoriteSet.has(model.model)
      )
      const items: MenuItem[] = []
      if (favorites.length > 0) {
        items.push({
          type: "group",
          key: "favorites",
          label: t("modelSelect.sort.favorites", "Favorites"),
          children: favorites.slice().sort(byDisplayLabel).map(buildItem)
        })
      }
      items.push(...others.slice().sort(byDisplayLabel).map(buildItem))
      return items
    }

    const groups = new Map<string, MenuItem[]>()
    for (const model of normalizedData) {
      const providerRaw = toProviderKey(model.provider)
      const groupKey = toGroupKey(providerRaw)
      if (!groups.has(groupKey)) groups.set(groupKey, [])
      groups.get(groupKey)!.push(buildItem(model))
    }

    const groupEntries = Array.from(groups.entries())
    if (sortMode === "localFirst") {
      groupEntries.sort(([aKey], [bKey]) => {
        const aLocal = LOCAL_PROVIDERS.has(aKey) || aKey === "default"
        const bLocal = LOCAL_PROVIDERS.has(bKey) || bKey === "default"
        if (aLocal !== bLocal) return aLocal ? -1 : 1
        return aKey.localeCompare(bKey)
      })
    }

    const items: MenuItem[] = []
    for (const [groupKey, children] of groupEntries) {
      const providerText =
        formatChatProviderName(groupKey) || getProviderDisplayName(groupKey)
      const labelText =
        groupKey === "default"
          ? t("modelSelect.group.default", "Default")
          : LOCAL_PROVIDERS.has(groupKey)
            ? `${t("modelSelect.group.local", "Local")} · ${providerText}`
            : providerText
      const iconKey = groupKey === "default" ? "chrome" : groupKey
      items.push({
        type: "group",
        key: `group-${groupKey}`,
        label: (
          <div className="flex items-center gap-1.5 text-xs leading-4 font-medium uppercase tracking-wider text-text-subtle">
            <ProviderIcons provider={iconKey} className="h-3 w-3" />
            <span>{labelText}</span>
          </div>
        ),
        children
      })
    }
    return items
  }, [
    favoriteSet,
    filteredData,
    setSelectedModel,
    sortMode,
    t,
    toggleFavorite
  ])

  // The selected model's name and "model (Provider)" label (XS-02). The chip
  // truncates with CSS so the model name is never cut to a fixed length.
  const selectedModelDisplay = React.useMemo(() => {
    if (!selectedModelValue || !data) return null
    const model = selectedSelection.model
    const modelName = model
      ? getChatModelLabelParts({ model }).modelName
      : getChatModelLabelParts({ modelId: selectedModelValue }).modelName
    return modelName.split("/").pop() || modelName
  }, [selectedModelValue, data, selectedSelection.model])
  const selectedModelLabel = React.useMemo(() => {
    if (!selectedModelValue) return null
    return formatChatModelLabel({
      model: selectedSelection.model,
      modelId: selectedSelection.model ? undefined : selectedModelValue,
      provider: selectedSelection.provider
    })
  }, [selectedModelValue, selectedSelection.model, selectedSelection.provider])
  // The selected model's own status, as on the full chat page (XS-02, CC-01).
  const selectedModelReadiness = useChatModelReadinessState({
    model: selectedSelection.model as Record<string, unknown> | null,
    provider: selectedSelection.model
      ? getModelProvider(selectedSelection.model)
      : selectedSelection.provider,
    modelId: selectedSelection.model
      ? getModelId(selectedSelection.model)
      : selectedModelValue
        ? parseProviderQualifiedModelSelection(selectedModelValue).modelId
        : null
  })
  // As on the full page (#3343): no claim about a model without evidence, and
  // none while the server cannot take a send; the chip names the connection.
  const serverConnection = useServerConnectionStatus()
  const evidencedReadiness =
    (selectedModelReadiness === "working" || selectedModelReadiness === "unreachable") &&
    !serverConnection.blocked
      ? selectedModelReadiness
      : null
  const selectedModelStatusLabel =
    evidencedReadiness === "unreachable"
      ? t("modelSelect.readiness.unreachable", "Unreachable")
      : evidencedReadiness === "working"
        ? t("modelSelect.readiness.working", "Working")
        : selectedModelReadiness
          ? serverConnection.label
          : null
  const selectedModelSummary = selectedModelLabel
    ? [selectedModelLabel, selectedModelStatusLabel].filter(Boolean).join(". ")
    : null

  const saveFeedback = <SelectedModelSaveFeedback failed={selectedModelSaveFailed} onRetry={retrySelectedModelSave} />

  if (isError) {
    return (
      <>{saveFeedback}<IconButton
        ariaLabel={`${t("playground:composer.modelsDiscoveryFailed", "Could not check chat models")}. ${t("playground:characterChatReadiness.model.retryAction", "Try again")}`}
        onClick={() => { void refetch() }}
        dataTestId="chat-model-retry"
        className="h-11 min-w-11 px-2 text-text-muted"
      >
        <LucideBrain className={iconClassName} />
        <span className="ml-1 text-xs">{t("playground:characterChatReadiness.model.retryAction", "Try again")}</span>
      </IconButton></>
    )
  }

  if (isLoading && !data) {
    return (
      <>{saveFeedback}<Tooltip title={t("modelSelect.loading", "Loading models...")}>
        <IconButton
          ariaLabel={t("selectAModel") as string}
          disabled
          dataTestId="chat-model-select"
          className="px-2 text-text-muted animate-pulse"
        >
          <LucideBrain className={iconClassName} />
          <span className="ml-1 hidden sm:inline text-xs">
            {t("modelSelect.loading", "Loading models...")}
          </span>
        </IconButton>
      </Tooltip></>
    )
  }

  return (
    <>
      {saveFeedback}
      {data && data.length > 0 && (
        <Dropdown
          open={dropdownOpen}
          destroyOnHidden
          styles={{ root: { maxWidth: "calc(100vw - 16px)", minWidth: 0 } }}
          onOpenChange={(open) => {
            if (open) setDropdownOpen(true)
            else closePicker(Boolean(popupRef.current?.contains(document.activeElement)))
          }}
          menu={{
            items: menuItems,
            className: `no-scrollbar ${menuDensity === 'compact' ? 'menu-density-compact' : 'menu-density-comfortable'}`,
            selectedKeys: selectedSelection.model ? [getCanonicalModelKey(selectedSelection.model)] : [],
            selectable: true
          }}
          popupRender={(menu) => (
            <div
              ref={popupRef}
              className="w-72 max-w-full max-h-[calc(100dvh-16px)] overflow-y-auto"
              onKeyDownCapture={handleModelPickerNavigation}
              onKeyDown={(event) => {
                // Enter selects on keydown. Avoid a native click on the refocused trigger.
                if (event.key === "Enter" && event.target instanceof HTMLElement &&
                    event.target.matches('[role="menuitem"]')) event.preventDefault()
                if (event.key === "Tab") event.stopPropagation()
                if (event.key === "Escape") {
                  event.stopPropagation()
                  closePicker(true)
                }
              }}
              onBlur={(event) => {
                // A pointer click on the trigger will toggle the dropdown itself.
                if (event.relatedTarget && event.relatedTarget !== triggerRef.current &&
                    !event.currentTarget.contains(event.relatedTarget)) closePicker(false)
              }}
            >
              <div className="flex flex-wrap items-center gap-2 px-2 py-2 border-b border-border">
                <Input
                  ref={searchInputRef}
                  size="small"
                  aria-label={t("playground:composer.modelSearchLabel", "Search models")}
                  placeholder={t("modelSelect.searchPlaceholder", "Search models")}
                  value={searchQuery}
                  allowClear
                  className="min-w-0 flex-1 basis-32"
                  onChange={(event) => setSearchQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Tab" && event.shiftKey) {
                      event.preventDefault()
                      closePicker(true)
                    }
                    if (event.key !== "Escape") event.stopPropagation()
                  }}
                />
                <Select
                  size="small"
                  aria-label={t("playground:composer.modelSortLabel", "Sort models")}
                  value={sortMode}
                  onChange={(value) => setSortMode(value as ModelSortMode)}
                  options={[
                    {
                      value: "favorites",
                      label: t("modelSelect.sort.favorites", "Favorites")
                    },
                    { value: "az", label: t("modelSelect.sort.az", "A-Z") },
                    {
                      value: "provider",
                      label: t("modelSelect.sort.provider", "Provider")
                    },
                    {
                      value: "localFirst",
                      label: t("modelSelect.sort.localFirst", "Local-first")
                    }
                  ]}
                  className="min-w-[120px]"
                  onKeyDown={(event) => {
                    if (event.key !== "Escape") event.stopPropagation()
                  }}
                />
              </div>
              <div className="max-h-[420px] overflow-y-auto no-scrollbar">{menu}</div>
            </div>
          )}
          placement={"topLeft"}
          trigger={["click"]}>
          <Tooltip
            title={
              selectedModelSummary
                ? `${t("modelSelect.tooltip", "Changes model for next message")}: ${selectedModelSummary}`
                : t("modelSelect.tooltip", "Changes model for next message")
            }>
            <IconButton
              ref={triggerRef}
              ariaLabel={
                selectedModelSummary
                  ? `${t("modelSelect.label", "Model")}: ${selectedModelSummary}. ${t("modelSelect.change", "Change model")}`
                  : showSelectedName
                    ? t("modelSelect.choose", "Choose model")
                    : (t("selectAModel") as string)
              }
              hasPopup="menu"
              ariaExpanded={dropdownOpen}
              dataTestId="chat-model-select"
              className="min-w-0 max-w-full px-2 text-text-muted">
              <LucideBrain className={`${iconClassName} shrink-0`} />
              {showSelectedName && selectedModelDisplay ? (
                <>
                  <span className="ml-1.5 min-w-0 max-w-[200px] truncate text-xs font-medium text-text">
                    {selectedModelDisplay}
                  </span>
                  {evidencedReadiness ? (
                    <span
                      aria-hidden="true"
                      data-testid="chat-model-readiness"
                      data-model-readiness={evidencedReadiness}
                      className={`ml-1.5 inline-block size-1.5 shrink-0 rounded-full ${
                        evidencedReadiness === "unreachable" ? "bg-warn" : "bg-success"
                      }`}
                    />
                  ) : null}
                </>
              ) : showSelectedName ? (
                <span className="ml-1.5 text-xs font-medium text-text">
                  {t("modelSelect.choose", "Choose model")}
                </span>
              ) : (
                <span className="ml-1 hidden sm:inline text-xs">
                  {t("modelSelect.label", "Model")}
                </span>
              )}
            </IconButton>
          </Tooltip>
        </Dropdown>
      )}
    </>
  )
}

export const ModelSelect = React.forwardRef<ModelSelectHandle, Props>(
  ModelSelectBase
)
ModelSelect.displayName = "ModelSelect"
