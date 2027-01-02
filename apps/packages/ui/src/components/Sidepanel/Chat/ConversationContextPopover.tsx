import React from "react"
import { Popover } from "antd"
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  CircleDashed,
  Languages,
  Layers,
  Loader2,
  User2
} from "lucide-react"
import { usePopoverDialog } from "@/hooks/usePopoverDialog"
import { useTranslation } from "react-i18next"

import {
  CharacterSelect,
  type SidepanelAssistantSelectOpenDetail,
  type SidepanelAssistantSelectTab
} from "./CharacterSelect"
import {
  formatContextSourceLabel,
  resolveContextReadiness,
  summarizeConversationContextPieces
} from "./conversation-context-utils"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { isExplicitRequestCancellation } from "@/services/request-events"
import { normalizeConversationContextIdList } from "@/services/conversation-context/conversationContextSettings"
import type {
  ConversationContextComposition,
  ConversationContextSelection
} from "@/types/conversation-context"
import type { ConversationContextCompositionStatus } from "@/hooks/chat/useConversationContextComposition"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"

export type ConversationContextAssetOption = {
  id: number
  name: string
  disabled?: boolean
}

type ConversationContextPopoverProps = {
  chatId?: string | null
  selectedCharacterId: string | null
  setSelectedCharacterId: (id: string | null) => void
  composition?: ConversationContextComposition | null
  compositionStatus: ConversationContextCompositionStatus
  saveSelection?: (
    selection: Pick<
      ConversationContextSelection,
      "worldBookIds" | "dictionaryIds"
    >
  ) => Promise<unknown> | unknown
  worldBookOptions?: ConversationContextAssetOption[]
  dictionaryOptions?: ConversationContextAssetOption[]
  disabled?: boolean
  className?: string
  iconClassName?: string
}

const triggerBaseClass =
  "flex min-w-11 sm:min-w-[104px] min-h-11 sm:min-h-10 [@media(pointer:coarse)]:min-h-11 items-center justify-center gap-2 rounded-lg px-2 text-body font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"

const toneClass = {
  ready: "text-text-muted hover:bg-surface2 hover:text-text",
  partial: "bg-warn/10 text-warn hover:bg-warn/20",
  blocked: "bg-danger/10 text-danger hover:bg-danger/20",
  loading: "text-text-muted hover:bg-surface2 hover:text-text"
} as const

const readinessIcon = (tone: keyof typeof toneClass) => {
  if (tone === "loading") return <Loader2 className="size-3.5 animate-spin" />
  if (tone === "blocked") return <AlertTriangle className="size-3.5" />
  if (tone === "partial") return <CircleDashed className="size-3.5" />
  return <CheckCircle2 className="size-3.5" />
}

const toAssetOption = (
  value: unknown,
  kind: "worldbook" | "dictionary"
): ConversationContextAssetOption | null => {
  if (!value || typeof value !== "object") return null
  const record = value as Record<string, unknown>
  const rawId =
    kind === "worldbook" ? (record.world_book_id ?? record.id) : record.id
  const id = Number(rawId)
  if (!Number.isFinite(id) || id <= 0) return null
  const rawName =
    kind === "worldbook" ? (record.world_book_name ?? record.name) : record.name
  const name =
    typeof rawName === "string" && rawName.trim()
      ? rawName.trim()
      : kind === "worldbook"
        ? `Worldbook ${Math.trunc(id)}`
        : `Dictionary ${Math.trunc(id)}`
  return {
    id: Math.trunc(id),
    name,
    disabled:
      kind === "dictionary" && typeof record.is_active === "boolean"
        ? !record.is_active
        : false
  }
}

const normalizeAssetOptions = (
  values: unknown,
  kind: "worldbook" | "dictionary"
): ConversationContextAssetOption[] => {
  const list = Array.isArray(values) ? values : []
  const seen = new Set<number>()
  const options: ConversationContextAssetOption[] = []
  for (const value of list) {
    const option = toAssetOption(value, kind)
    if (!option || seen.has(option.id)) continue
    seen.add(option.id)
    options.push(option)
  }
  return options.sort((a, b) => a.name.localeCompare(b.name))
}

const toggleId = (ids: number[], id: number, checked: boolean): number[] => {
  const next = new Set(ids)
  if (checked) {
    next.add(id)
  } else {
    next.delete(id)
  }
  return Array.from(next).sort((a, b) => a - b)
}

const Section = ({
  icon,
  title,
  value,
  detail
}: {
  icon: React.ReactNode
  title: string
  value: string
  detail?: React.ReactNode
}) => (
  <div className="border-t border-border py-2 first:border-t-0">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <div className="flex min-w-0 items-center gap-2">
        <span className="shrink-0 text-text-subtle">{icon}</span>
        <span className="min-w-0 text-body font-medium text-text">{title}</span>
      </div>
      <span className="ml-auto min-w-0 text-right text-text-subtle">{value}</span>
    </div>
    {detail ? (
      <div className="mt-2 text-text-subtle">{detail}</div>
    ) : null}
  </div>
)

export const ConversationContextPopover: React.FC<
  ConversationContextPopoverProps
> = ({
  chatId,
  selectedCharacterId,
  setSelectedCharacterId,
  composition,
  compositionStatus,
  saveSelection,
  worldBookOptions,
  dictionaryOptions,
  disabled = false,
  className = "",
  iconClassName = "size-4"
}) => {
  const { t } = useTranslation(["sidepanel", "common"])
  const [open, setOpen] = React.useState(false)
  const { triggerRef, triggerProps, dialogProps } = usePopoverDialog(open, setOpen)
  const contextTitle = t("sidepanel:conversationContext.title", "Conversation context")
  const [loadedWorldBookOptions, setLoadedWorldBookOptions] = React.useState<
    ConversationContextAssetOption[]
  >([])
  const [loadedDictionaryOptions, setLoadedDictionaryOptions] = React.useState<
    ConversationContextAssetOption[]
  >([])
  const [assetOptionsLoading, setAssetOptionsLoading] = React.useState(false)
  // The side-panel shell remounts for each account. Within it, feedback follows the chat.
  const contextScope = React.useMemo(() => ({ chatId }), [chatId])
  const [assetOptionsFailure, setAssetOptionsFailure] = React.useState<
    { scope: typeof contextScope; error: unknown } | null
  >(null)
  const [assetSave, setAssetSave] = React.useState<
    | { scope: typeof contextScope; status: "saving" }
    | { scope: typeof contextScope; status: "failed"; error: unknown }
    | null
  >(null)
  const currentAssetSave = assetSave?.scope === contextScope ? assetSave : null
  const saving = currentAssetSave?.status === "saving"
  const assetOptionsErrorText = currentAssetSave?.status === "failed"
    ? formatServerRequestErrorToast(
        currentAssetSave.error,
        t("common:requestError.contextSelectionUnconfirmed", "Could not confirm the context changes."),
        t,
        "reviewContextSelection",
        { connectionRecovery: "reviewContextSelection" }
      )
    : assetOptionsFailure?.scope === contextScope
      ? formatServerRequestErrorToast(
          assetOptionsFailure.error,
          t("common:requestError.contextOptionsLoadFailed", "Could not load context options."),
          t
        )
      : null
  const assetOptionsError = assetOptionsErrorText
    ? <span role="alert">{assetOptionsErrorText}</span>
    : null
  const [assistantSelectOpenRequest, setAssistantSelectOpenRequest] =
    React.useState<{
      id: number
      tab?: SidepanelAssistantSelectTab
    } | null>(null)
  const summary = React.useMemo(
    () => summarizeConversationContextPieces(composition),
    [composition]
  )
  const readiness = React.useMemo(
    () => resolveContextReadiness({ composition, status: compositionStatus }),
    [composition, compositionStatus]
  )
  const hasOptionalContext =
    summary.worldbooks.total > 0 || summary.dictionaries.total > 0
  const worldbookValue =
    summary.worldbooks.total > 0
      ? `${summary.worldbooks.matched} ${t("sidepanel:conversationContext.matched", "matched")} / ${summary.worldbooks.total} ${t("sidepanel:conversationContext.configured", "configured")}`
      : selectedCharacterId
        ? t(
            "sidepanel:conversationContext.characterLoreNotPreviewed",
            "Character lore not previewed"
          )
        : t("sidepanel:conversationContext.none", "None")
  const dictionaryValue =
    summary.dictionaries.total > 0
      ? `${summary.dictionaries.active} ${t("sidepanel:conversationContext.processedInPreview", "processed in preview")} / ${summary.dictionaries.total} ${t("sidepanel:conversationContext.configured", "configured")}`
      : t("sidepanel:conversationContext.none", "None")

  const previewSections = composition?.previewSections ?? []
  const selectedWorldBookIds = React.useMemo(
    () =>
      normalizeConversationContextIdList(composition?.selection.worldBookIds),
    [composition]
  )
  const selectedDictionaryIds = React.useMemo(
    () =>
      normalizeConversationContextIdList(composition?.selection.dictionaryIds),
    [composition]
  )
  const resolvedWorldBookOptions = worldBookOptions ?? loadedWorldBookOptions
  const resolvedDictionaryOptions = dictionaryOptions ?? loadedDictionaryOptions
  const canEditAssets = Boolean(chatId && saveSelection && !disabled)
  const sources = React.useMemo(() => {
    const labels = new Set<string>()
    for (const piece of composition?.pieces ?? []) {
      labels.add(formatContextSourceLabel(piece.source))
    }
    return Array.from(labels)
  }, [composition])

  React.useEffect(() => {
    if (typeof window === "undefined") return
    const handleOpenAssistantSelect = (event: Event) => {
      const detail = (event as CustomEvent<SidepanelAssistantSelectOpenDetail>)
        .detail
      setOpen(true)
      setAssistantSelectOpenRequest((previous) => ({
        id: (previous?.id ?? 0) + 1,
        tab: detail?.tab
      }))
    }
    window.addEventListener(
      "tldw:open-sidepanel-assistant-select",
      handleOpenAssistantSelect
    )
    return () => {
      window.removeEventListener(
        "tldw:open-sidepanel-assistant-select",
        handleOpenAssistantSelect
      )
    }
  }, [])

  React.useEffect(() => {
    if (!open) return
    if (worldBookOptions && dictionaryOptions) return
    let cancelled = false
    setAssetOptionsLoading(true)
    setAssetOptionsFailure(null)

    const load = async () => {
      try {
        await tldwClient.initialize()
        const [worldBookResponse, dictionaryResponse] = await Promise.all([
          worldBookOptions
            ? Promise.resolve(null)
            : tldwClient.listWorldBooks(false),
          dictionaryOptions
            ? Promise.resolve(null)
            : tldwClient.listDictionaries(false, true)
        ])
        if (cancelled) return
        if (!worldBookOptions) {
          setLoadedWorldBookOptions(
            normalizeAssetOptions(
              worldBookResponse?.world_books ?? worldBookResponse,
              "worldbook"
            )
          )
        }
        if (!dictionaryOptions) {
          setLoadedDictionaryOptions(
            normalizeAssetOptions(
              dictionaryResponse?.dictionaries ?? dictionaryResponse,
              "dictionary"
            )
          )
        }
      } catch (error) {
        if (!cancelled && !isExplicitRequestCancellation(error)) {
          setAssetOptionsFailure({ scope: contextScope, error })
        }
      } finally {
        if (!cancelled) setAssetOptionsLoading(false)
      }
    }

    void load()

    return () => {
      cancelled = true
    }
  }, [contextScope, dictionaryOptions, open, worldBookOptions])

  const saveAssetSelection = React.useCallback(
    async (
      nextSelection: Pick<
        ConversationContextSelection,
        "worldBookIds" | "dictionaryIds"
      >
    ) => {
      if (!canEditAssets || !saveSelection) return
      const pending = { scope: contextScope, status: "saving" } as const
      setAssetSave(pending)
      try {
        await saveSelection(nextSelection)
      } catch (error) {
        setAssetSave((current) => {
          if (current !== pending) return current
          return isExplicitRequestCancellation(error)
            ? null
            : { scope: contextScope, status: "failed", error }
        })
        return
      }
      setAssetSave((current) => current === pending ? null : current)
    },
    [canEditAssets, contextScope, saveSelection]
  )

  const handleWorldBookToggle = React.useCallback(
    (id: number, checked: boolean) => {
      void saveAssetSelection({
        worldBookIds: toggleId(selectedWorldBookIds, id, checked),
        dictionaryIds: selectedDictionaryIds
      })
    },
    [saveAssetSelection, selectedDictionaryIds, selectedWorldBookIds]
  )

  const handleDictionaryToggle = React.useCallback(
    (id: number, checked: boolean) => {
      void saveAssetSelection({
        worldBookIds: selectedWorldBookIds,
        dictionaryIds: toggleId(selectedDictionaryIds, id, checked)
      })
    },
    [saveAssetSelection, selectedDictionaryIds, selectedWorldBookIds]
  )

  const renderAssetOptions = (
    options: ConversationContextAssetOption[],
    selectedIds: number[],
    onToggle: (id: number, checked: boolean) => void,
    emptyLabel: string
  ) => {
    if (options.length === 0) {
      return (
        <div className="text-text-subtle">
          {assetOptionsLoading
            ? t("sidepanel:conversationContext.loadingAssets", "Loading...")
            : emptyLabel}
        </div>
      )
    }

    return (
      <div className="grid max-h-28 gap-1 overflow-auto pr-1">
        {options.map((option) => {
          const checked = selectedIds.includes(option.id)
          return (
            <label
              key={option.id}
              className="flex min-h-7 items-center gap-2 text-text">
              <input
                type="checkbox"
                checked={checked}
                disabled={!canEditAssets || saving || option.disabled}
                onChange={(event) => onToggle(option.id, event.target.checked)}
              />
              <span className="min-w-0 truncate">{option.name}</span>
            </label>
          )
        })}
      </div>
    )
  }

  const content = (
    <div
      {...dialogProps}
      aria-label={contextTitle}
      className="w-[320px] max-w-[calc(100vw-32px)] break-words p-3 text-caption">
      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1">
        <div className="flex min-w-0 items-center gap-2">
          <Layers className="size-4 shrink-0 text-text-subtle" />
          <span className="min-w-0 text-body font-semibold text-text">
            {contextTitle}
          </span>
        </div>
        <span
          className={`ml-auto min-w-0 rounded px-2 py-0.5 ${
            readiness.tone === "ready"
              ? "bg-success/10 text-success"
              : readiness.tone === "partial" || readiness.tone === "loading"
                ? "bg-warn/10 text-warn"
                : "bg-danger/10 text-danger"
          }`}>
          {readiness.label}
        </span>
      </div>

      <Section
        icon={<User2 className="size-3.5" />}
        title={t("sidepanel:conversationContext.character", "Character")}
        value={
          selectedCharacterId
            ? t("sidepanel:conversationContext.selected", "Selected")
            : t("sidepanel:conversationContext.none", "None")
        }
        detail={
          <CharacterSelect
            selectedCharacterId={selectedCharacterId}
            setSelectedCharacterId={setSelectedCharacterId}
            iconClassName="size-4"
            className="px-2 text-text-muted hover:text-text"
            openRequest={assistantSelectOpenRequest ?? undefined}
          />
        }
      />
      <Section
        icon={<BookOpen className="size-3.5" />}
        title={t("sidepanel:conversationContext.worldbooks", "Worldbooks")}
        value={worldbookValue}
        detail={
          summary.worldbooks.total > 0 ? (
            <div className="space-y-2">
              <span>
                {summary.worldbooks.explicit}{" "}
                {t("sidepanel:conversationContext.chatScoped", "chat-scoped")}
                {summary.worldbooks.inherited > 0
                  ? `, ${summary.worldbooks.inherited} ${t(
                      "sidepanel:conversationContext.inherited",
                      "inherited"
                    )}`
                  : ""}
              </span>
              {renderAssetOptions(
                resolvedWorldBookOptions,
                selectedWorldBookIds,
                handleWorldBookToggle,
                t("sidepanel:conversationContext.noWorldbooks", "No worldbooks")
              )}
            </div>
          ) : (
            renderAssetOptions(
              resolvedWorldBookOptions,
              selectedWorldBookIds,
              handleWorldBookToggle,
              t("sidepanel:conversationContext.noWorldbooks", "No worldbooks")
            )
          )
        }
      />
      <Section
        icon={<Languages className="size-3.5" />}
        title={t("sidepanel:conversationContext.dictionaries", "Dictionaries")}
        value={dictionaryValue}
        detail={
          summary.dictionaries.total > 0 ? (
            <div className="space-y-2">
              <span>
                {summary.dictionaries.explicit}{" "}
                {t("sidepanel:conversationContext.chatScoped", "chat-scoped")}
              </span>
              {renderAssetOptions(
                resolvedDictionaryOptions,
                selectedDictionaryIds,
                handleDictionaryToggle,
                t(
                  "sidepanel:conversationContext.noDictionaries",
                  "No dictionaries"
                )
              )}
            </div>
          ) : (
            renderAssetOptions(
              resolvedDictionaryOptions,
              selectedDictionaryIds,
              handleDictionaryToggle,
              t(
                "sidepanel:conversationContext.noDictionaries",
                "No dictionaries"
              )
            )
          )
        }
      />

      {assetOptionsError ? (
        <div className="border-t border-border py-2 text-danger">
          {assetOptionsError}
        </div>
      ) : null}

      {!hasOptionalContext && !selectedCharacterId ? (
        <div className="border-t border-border py-2 text-text-subtle">
          {t(
            "sidepanel:conversationContext.noOptionalContext",
            "No optional context"
          )}
        </div>
      ) : null}

      {previewSections.length > 0 ? (
        <div className="border-t border-border pt-2">
          <div className="mb-1 text-label font-semibold uppercase text-text-subtle">
            {t("sidepanel:conversationContext.preview", "Preview")}
          </div>
          <div className="max-h-32 space-y-2 overflow-auto pr-1">
            {previewSections.map((section, index) => (
              <div key={`${section.name}-${index}`}>
                <div className="text-body font-medium text-text">
                  {section.name}
                </div>
                <div className="line-clamp-3 whitespace-pre-wrap text-text-subtle">
                  {section.content}
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {sources.length > 0 ? (
        <div className="mt-2 flex flex-wrap gap-1 border-t border-border pt-2">
          {sources.map((source) => (
            <span
              key={source}
              className="rounded bg-surface2 px-1.5 py-0.5 text-text-subtle">
              {source}
            </span>
          ))}
        </div>
      ) : null}

      {!chatId ? (
        <div className="mt-2 border-t border-border pt-2 text-text-subtle">
          {t(
            "sidepanel:conversationContext.unsavedChat",
            "Edits are available after the chat is created."
          )}
        </div>
      ) : null}
    </div>
  )

  return (
    <Popover
      trigger="click"
      open={open}
      onOpenChange={setOpen}
      placement="topLeft"
      content={content}>
      <button
        type="button"
        ref={triggerRef}
        {...triggerProps}
        data-testid="conversation-context-trigger"
        className={`${triggerBaseClass} ${toneClass[readiness.tone]} ${className}`}
        disabled={disabled}
        aria-disabled={disabled}
        aria-label={t(
          "sidepanel:conversationContext.tooltip",
          "Conversation context"
        )}
        aria-expanded={open}
        title={t(
          "sidepanel:conversationContext.tooltip",
          "Conversation context"
        )}>
        <Layers className={iconClassName} />
        <span className="hidden truncate sm:inline">
          {t("sidepanel:conversationContext.shortLabel", "Context")}
        </span>
        <span className="flex h-4 w-4 shrink-0 items-center justify-center">
          {readinessIcon(readiness.tone)}
        </span>
      </button>
    </Popover>
  )
}

export default ConversationContextPopover
