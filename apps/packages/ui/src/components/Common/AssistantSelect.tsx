import { Dropdown, Input, Tooltip } from "antd"
import type { InputRef } from "antd"
import { useStorage } from "@plasmohq/storage/hook"
import React from "react"
import { Check, Search, Star, UserCircle2, X } from "lucide-react"
import { useTranslation } from "react-i18next"
import type { PersonaInfo } from "@/routes/personaTypes"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { useSelectedAssistant } from "@/hooks/useSelectedAssistant"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { resolveEffectiveAssistantState } from "@/hooks/chat/effective-assistant-state"
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { dispatchChatRouteReplacement } from "@/utils/character-chat-mode-intent"
import {
  OPEN_ASSISTANT_SELECT_EVENT,
  type AssistantSelectOpenDetail,
  type AssistantSelectTab
} from "@/utils/assistant-select-events"
import {
  isProtectedTrackedPersonaUnavailable,
  characterToAssistantSelection,
  personaToAssistantSelection,
  type AssistantSelection
} from "@/types/assistant-selection"
import { handlePickerNavigation, handlePickerResultKeyDown, handlePickerTab } from "@/utils/menu-keyboard"
import { toolbar } from "@/styles/tokens/toolbar"
import { focusFirstVisibleElement } from "@/utils/focus-return"
import {
  buildAssistantOverlaySnapshotFromSelection,
  resolveAssistantOverlaySnapshot
} from "@/utils/assistant-overlay"

type Props = {
  className?: string
  iconClassName?: string
  showLabel?: boolean
  onOpenChange?: (open: boolean) => void
  variant?: "inline" | "dropdown"
  labelOverride?: string
  selectionModePreference?: "tracked" | "overlay"
  initialTab?: AssistantSelectTab
  selection?: AssistantSelection | null
  onSelectionChange?: (selection: AssistantSelection) => void | Promise<void>
  allowPersonaOverlay?: boolean
  trackedSelectionLoading?: boolean
  onTrackedSelection?: (
    selection: AssistantSelection,
    isCurrent?: () => boolean
  ) => boolean | void | Promise<boolean | void>
  onSelectionComplete?: (selection: AssistantSelection) => void | Promise<void>
  /** A first row that clears the selection, for hosts that stage the change. */
  noneOption?: {
    label: string
    selected: boolean
    note?: string | null
    onSelect: () => void
  }
  /** A short note for a row, given the selection a click would apply (mode included). */
  entryNote?: (candidate: AssistantSelection) => string | null
  /** Leaves out the scene button, for hosts that offer their own. */
  hideActorSettings?: boolean
  /** Marks the selected row (or "No character") with a check and aria-current. */
  markSelected?: boolean
}

const withSelectionMode = (
  entry: AssistantSelection,
  selectionMode: "tracked" | "overlay"
): AssistantSelection => ({
  ...entry,
  metadata: { ...(entry.metadata ?? {}), selectionMode }
})

type CharacterSummary = Record<string, unknown> & {
  id?: string | number
  slug?: string
  name?: string
  title?: string
  avatar_url?: string
  system_prompt?: string
  greeting?: string
  extensions?: Record<string, unknown> | null
}

type FavoriteCharacter = {
  id?: string
  slug?: string
  name: string
}

const normalizeCharacterSelection = (
  character: CharacterSummary
): AssistantSelection | null => {
  const normalizedId =
    character.id != null
      ? String(character.id)
      : typeof character.slug === "string" && character.slug.trim().length > 0
        ? character.slug.trim()
        : null
  const normalizedName =
    typeof character.name === "string" && character.name.trim().length > 0
      ? character.name.trim()
      : typeof character.title === "string" && character.title.trim().length > 0
        ? character.title.trim()
        : normalizedId
  if (!normalizedId || !normalizedName) return null
  return characterToAssistantSelection({
    ...character,
    id: normalizedId,
    name: normalizedName
  })
}

const normalizePersonaSelection = (
  persona: PersonaInfo
): AssistantSelection | null => {
  const normalizedId = persona.id != null ? String(persona.id) : null
  const normalizedName =
    typeof persona.name === "string" && persona.name.trim().length > 0
      ? persona.name.trim()
      : normalizedId
  if (!normalizedId || !normalizedName) return null
  return personaToAssistantSelection({
    ...persona,
    id: normalizedId,
    name: normalizedName
  })
}

const byAssistantName = (left: AssistantSelection, right: AssistantSelection) =>
  left.name.localeCompare(right.name)

const normalizeFavoriteEntry = (
  favorite: FavoriteCharacter
): FavoriteCharacter | null => {
  const name = typeof favorite.name === "string" ? favorite.name.trim() : ""
  if (!name) return null
  return {
    id: typeof favorite.id === "string" ? favorite.id : undefined,
    slug: typeof favorite.slug === "string" ? favorite.slug : undefined,
    name
  }
}

export const AssistantSelect: React.FC<Props> = ({
  className = "text-text-muted",
  iconClassName = "size-5",
  showLabel = true,
  onOpenChange,
  variant = "inline",
  labelOverride,
  selectionModePreference = "tracked",
  initialTab,
  selection,
  onSelectionChange,
  onTrackedSelection,
  allowPersonaOverlay = false,
  trackedSelectionLoading = false,
  onSelectionComplete,
  noneOption,
  markSelected = false,
  entryNote,
  hideActorSettings = false
}) => {
  const { t } = useTranslation(["option", "common", "playground"])
  const historySelection = useHistorySelectionContext()
  const personaGuidanceId = React.useId()
  const noteIdBase = React.useId()
  const pickerId = React.useId()
  const [storedAssistant, setSelectedAssistant, assistantMeta] =
    useSelectedAssistant(null)
  const selectedAssistant =
    selection === undefined ? storedAssistant : selection
  const [trackedSelectionPending, setTrackedSelectionPending] =
    React.useState(false)
  const selectionPending =
    !onSelectionChange &&
    (Boolean(assistantMeta?.isLoading) || trackedSelectionPending)
  const historyId = useStoreMessageOption((state) => state.historyId)
  const serverChatId = useStoreMessageOption((state) => state.serverChatId)
  const setHistoryId = useStoreMessageOption((state) => state.setHistoryId)
  const setHistory = useStoreMessageOption((state) => state.setHistory)
  const setMessages = useStoreMessageOption((state) => state.setMessages)
  const setServerChatId = useStoreMessageOption(
    (state) => state.setServerChatId
  )
  const serverChatAssistantKind = useStoreMessageOption(
    (state) => state.serverChatAssistantKind
  )
  const setServerChatAssistantKind = useStoreMessageOption(
    (state) => state.setServerChatAssistantKind
  )
  const serverChatAssistantId = useStoreMessageOption(
    (state) => state.serverChatAssistantId
  )
  const setServerChatAssistantId = useStoreMessageOption(
    (state) => state.setServerChatAssistantId
  )
  const serverChatCharacterId = useStoreMessageOption(
    (state) => state.serverChatCharacterId
  )
  const setServerChatCharacterId = useStoreMessageOption(
    (state) => state.setServerChatCharacterId
  )
  const setServerChatPersonaMemoryMode = useStoreMessageOption(
    (state) => state.setServerChatPersonaMemoryMode
  )
  const setServerChatMetaLoaded = useStoreMessageOption(
    (state) => state.setServerChatMetaLoaded
  )
  const { settings, updateSettings } = useChatSettingsRecord({
    historyId,
    serverChatId
  })
  const [open, setOpen] = React.useState(false)
  React.useEffect(() => {
    onOpenChange?.(open)
  }, [open, onOpenChange])
  const trackedSelectionPendingRef = React.useRef<object | null>(null)
  const selectionLifetimeRef = React.useRef(0)
  const invalidateSelectionLifetime = React.useCallback(() => {
    selectionLifetimeRef.current++
    trackedSelectionPendingRef.current = null
    setTrackedSelectionPending(false)
  }, [])
  React.useLayoutEffect(() => {
    invalidateSelectionLifetime()
    return invalidateSelectionLifetime
  }, [open, selectionModePreference, invalidateSelectionLifetime])
  const [searchText, setSearchText] = React.useState("")
  const selectionModeIntentRef = React.useRef<"tracked" | "overlay">(
    selectionModePreference
  )
  const [requestedSelectionMode, setRequestedSelectionMode] = React.useState(selectionModePreference)
  const publishSelectionModeIntent = React.useCallback((mode: "tracked" | "overlay") => {
    selectionModeIntentRef.current = mode
    setRequestedSelectionMode(mode)
  }, [])
  const trackedPersonaUnavailable = isProtectedTrackedPersonaUnavailable(Boolean(historySelection), "persona", requestedSelectionMode)
  const [activeTab, setActiveTab] = React.useState<"character" | "persona">(
    initialTab ?? selectedAssistant?.kind ?? "character"
  )
  const waitingForTrackedModels = Boolean(trackedSelectionLoading &&
    (onTrackedSelection || onSelectionChange) && requestedSelectionMode === "tracked" &&
    !(activeTab === "persona" && trackedPersonaUnavailable))
  React.useEffect(() => {
    if (initialTab) setActiveTab(initialTab)
  }, [initialTab])
  const [characters, setCharacters] = React.useState<CharacterSummary[]>([])
  const [personas, setPersonas] = React.useState<PersonaInfo[]>([])
  const [charactersLoading, setCharactersLoading] = React.useState(true)
  const [personasLoading, setPersonasLoading] = React.useState(true)
  const [charactersError, setCharactersError] = React.useState(false)
  const [personasError, setPersonasError] = React.useState(false)
  const [favoriteCharacters, setFavoriteCharacters] = useStorage<
    FavoriteCharacter[]
  >("favoriteCharacters", [])
  const searchInputRef = React.useRef<InputRef | null>(null)
  const triggerButtonRef = React.useRef<HTMLButtonElement | null>(null)
  const returnFocusSelectorRef = React.useRef<string | null>(null)
  const eventOpenIntentRef = React.useRef(false)
  const pendingSelectionModeIntentRef = React.useRef<
    "tracked" | "overlay" | null
  >(null)
  const effectiveAssistantState = React.useMemo(
    () =>
      resolveEffectiveAssistantState({
        tracked: {
          assistantKind: serverChatAssistantKind,
          assistantId: serverChatAssistantId,
          characterId: serverChatCharacterId
        },
        settings: settings ?? null,
        draftSelection: selectedAssistant
      }),
    [
      selectedAssistant,
      serverChatAssistantId,
      serverChatAssistantKind,
      serverChatCharacterId,
      settings
    ]
  )

  const popupRef = React.useRef<HTMLDivElement>(null)
  const returnFrameRef = React.useRef<number | null>(null)
  const returnLifetimeRef = React.useRef(0)
  const retireReturnFocus = React.useCallback(() => {
    returnLifetimeRef.current++
    if (returnFrameRef.current !== null) {
      window.cancelAnimationFrame(returnFrameRef.current)
      returnFrameRef.current = null
    }
  }, [])
  React.useLayoutEffect(() => {
    if (open) retireReturnFocus()
  }, [open, retireReturnFocus])
  React.useLayoutEffect(() => () => retireReturnFocus(), [retireReturnFocus])
  const restoreReturnFocus = React.useCallback(() => {
    retireReturnFocus()
    const lifetime = returnLifetimeRef.current
    const selector = returnFocusSelectorRef.current
    returnFocusSelectorRef.current = null
    const ownedFocus = () =>
      document.activeElement === document.body ||
      document.activeElement === triggerButtonRef.current ||
      Boolean(popupRef.current?.contains(document.activeElement))
    if (!ownedFocus()) return
    returnFrameRef.current = window.requestAnimationFrame(() => {
      if (returnLifetimeRef.current !== lifetime) return
      returnFrameRef.current = null
      if (!ownedFocus()) return
      // The dialog owns focus until it closes, even for a rail-initiated pick.
      if (triggerButtonRef.current?.closest('[role="dialog"]')) triggerButtonRef.current.focus()
      else if (selector) focusFirstVisibleElement(selector)
      else if (variant === "dropdown") triggerButtonRef.current?.focus()
    })
  }, [variant, retireReturnFocus])

  const trackedSelectionMatchesActiveChat = React.useCallback(
    (entry: AssistantSelection) => {
      if (entry.kind === "character") {
        return (
          serverChatAssistantKind === "character" &&
          serverChatCharacterId != null &&
          String(serverChatCharacterId) === entry.id
        )
      }

      return (
        serverChatAssistantKind === "persona" &&
        serverChatAssistantId != null &&
        String(serverChatAssistantId) === entry.id
      )
    },
    [serverChatAssistantId, serverChatAssistantKind, serverChatCharacterId]
  )

  const clearActiveServerChat = React.useCallback(() => {
    setHistoryId(null, { preserveServerChatId: false })
    setHistory([])
    setMessages([])
    setServerChatCharacterId(null)
    setServerChatAssistantKind(null)
    setServerChatAssistantId(null)
    setServerChatPersonaMemoryMode(null)
    setServerChatMetaLoaded(false)
    setServerChatId(null)
  }, [
    setHistory,
    setHistoryId,
    setMessages,
    setServerChatAssistantId,
    setServerChatAssistantKind,
    setServerChatCharacterId,
    setServerChatId,
    setServerChatMetaLoaded,
    setServerChatPersonaMemoryMode
  ])

  React.useEffect(() => {
    if (
      selectedAssistant?.kind === "character" ||
      selectedAssistant?.kind === "persona"
    ) {
      setActiveTab(selectedAssistant.kind)
    }
  }, [selectedAssistant?.kind])

  React.useEffect(() => {
    publishSelectionModeIntent(selectionModePreference)
  }, [publishSelectionModeIntent, selectionModePreference])

  React.useEffect(() => {
    if (typeof window === "undefined") return

    const handleOpen = (event: Event) => {
      invalidateSelectionLifetime()
      const detail = (event as CustomEvent<AssistantSelectOpenDetail>).detail
      const requestedTab = detail?.tab
      if (requestedTab === "character" || requestedTab === "persona") {
        setActiveTab(requestedTab as AssistantSelectTab)
      }
      returnFocusSelectorRef.current =
        typeof detail?.returnFocusSelector === "string" &&
        detail.returnFocusSelector.trim().length > 0
          ? detail.returnFocusSelector.trim()
          : null
      const requestedMode = detail?.applyAs ?? selectionModePreference
      publishSelectionModeIntent(requestedMode)
      pendingSelectionModeIntentRef.current = detail?.applyAs ?? null
      eventOpenIntentRef.current = true
      setSearchText("")
      setOpen(true)
    }

    window.addEventListener(OPEN_ASSISTANT_SELECT_EVENT, handleOpen)
    return () => {
      window.removeEventListener(OPEN_ASSISTANT_SELECT_EVENT, handleOpen)
    }
  }, [invalidateSelectionLifetime, publishSelectionModeIntent, selectionModePreference])

  React.useEffect(() => {
    if (!open || typeof window === "undefined") return

    let frameId: number | null = null
    let attempts = 0
    let cancelled = false
    const focusWhenReady = () => {
      if (cancelled) return
      if (searchInputRef.current) {
        searchInputRef.current.focus()
        return
      }
      if (attempts < 10) {
        attempts += 1
        frameId = window.requestAnimationFrame(focusWhenReady)
      }
    }

    frameId = window.requestAnimationFrame(focusWhenReady)

    return () => {
      cancelled = true
      if (frameId !== null) {
        window.cancelAnimationFrame(frameId)
      }
    }
  }, [open])

  const catalogOwnerIsCurrent = assistantMeta?.isCurrent
  React.useLayoutEffect(() => {
    invalidateSelectionLifetime()
    setCharacters([])
    setPersonas([])
  }, [assistantMeta?.assistantKey, catalogOwnerIsCurrent, invalidateSelectionLifetime])

  const loadCharacters = React.useCallback(
    async (isCancelled: () => boolean = () => false) => {
      const current = () => !isCancelled() && (catalogOwnerIsCurrent?.() ?? true)
      if (!current()) return
      setCharactersLoading(true)
      setCharactersError(false)
      try {
        await tldwClient.initialize()
        if (!current()) return
        if (typeof tldwClient.listAllCharacters !== "function") {
          if (current()) {
            setCharacters([])
          }
          return
        }
        const result = await tldwClient.listAllCharacters()
        if (current()) {
          setCharacters(
            Array.isArray(result) ? (result as CharacterSummary[]) : []
          )
        }
      } catch {
        if (current()) {
          setCharacters([])
          setCharactersError(true)
        }
      } finally {
        if (current()) {
          setCharactersLoading(false)
        }
      }
    },
    [catalogOwnerIsCurrent]
  )

  const loadPersonas = React.useCallback(
    async (isCancelled: () => boolean = () => false) => {
      const current = () => !isCancelled() && (catalogOwnerIsCurrent?.() ?? true)
      if (!current()) return
      setPersonasLoading(true)
      setPersonasError(false)
      try {
        await tldwClient.initialize()
        if (!current()) return
        if (typeof tldwClient.listPersonaProfiles !== "function") {
          if (current()) {
            setPersonas([])
          }
          return
        }
        const result = await tldwClient.listPersonaProfiles()
        if (current()) {
          setPersonas(Array.isArray(result) ? (result as PersonaInfo[]) : [])
        }
      } catch {
        if (current()) {
          setPersonas([])
          setPersonasError(true)
        }
      } finally {
        if (current()) {
          setPersonasLoading(false)
        }
      }
    },
    [catalogOwnerIsCurrent]
  )

  React.useEffect(() => {
    if (variant !== "inline" && !open) return

    let cancelled = false
    const isCancelled = () => cancelled

    void loadCharacters(isCancelled)
    void loadPersonas(isCancelled)
    return () => {
      cancelled = true
    }
  }, [loadCharacters, loadPersonas, open, variant])

  const characterEntries = React.useMemo(
    () =>
      characters
        .map(normalizeCharacterSelection)
        .filter((entry): entry is AssistantSelection => Boolean(entry)),
    [characters]
  )
  const personaEntries = React.useMemo(
    () =>
      personas
        .map(normalizePersonaSelection)
        .filter((entry): entry is AssistantSelection => Boolean(entry)),
    [personas]
  )

  const favoriteIndex = React.useMemo(() => {
    const ids = new Set<string>()
    const slugs = new Set<string>()
    const names = new Set<string>()

    ;(favoriteCharacters || [])
      .map(normalizeFavoriteEntry)
      .filter((entry): entry is FavoriteCharacter => Boolean(entry))
      .forEach((entry) => {
        if (entry.id) ids.add(entry.id)
        if (entry.slug) slugs.add(entry.slug)
        names.add(entry.name)
      })

    return { ids, slugs, names }
  }, [favoriteCharacters])

  const isFavoriteCharacter = React.useCallback(
    (entry: AssistantSelection) => {
      const slug =
        typeof entry.slug === "string" && entry.slug.trim().length > 0
          ? entry.slug.trim()
          : ""
      const name = entry.name.trim()
      return (
        favoriteIndex.ids.has(entry.id) ||
        (slug.length > 0 && favoriteIndex.slugs.has(slug)) ||
        favoriteIndex.names.has(name)
      )
    },
    [favoriteIndex]
  )

  const toggleFavoriteCharacter = React.useCallback(
    (entry: AssistantSelection) => {
      const slug =
        typeof entry.slug === "string" && entry.slug.trim().length > 0
          ? entry.slug.trim()
          : undefined
      const nextFavorite: FavoriteCharacter = {
        id: entry.id,
        slug,
        name: entry.name.trim()
      }
      if (!nextFavorite.name) return

      void setFavoriteCharacters((previousFavorites) => {
        const list = Array.isArray(previousFavorites) ? previousFavorites : []
        const nextFavorites = list.filter((favorite) => {
          if (nextFavorite.id && favorite.id === nextFavorite.id) return false
          if (nextFavorite.slug && favorite.slug === nextFavorite.slug)
            return false
          if (favorite.name === nextFavorite.name) return false
          return true
        })

        if (nextFavorites.length === list.length) {
          nextFavorites.push(nextFavorite)
        }

        return nextFavorites
      })
    },
    [setFavoriteCharacters]
  )

  const filteredCharacterEntries = React.useMemo(() => {
    const query = searchText.trim().toLowerCase()
    if (!query) {
      return characterEntries.slice()
    }
    return characterEntries.filter((entry) =>
      entry.name.toLowerCase().includes(query)
    )
  }, [characterEntries, searchText])

  const filteredPersonaEntries = React.useMemo(() => {
    const query = searchText.trim().toLowerCase()
    if (!query) {
      return personaEntries.slice()
    }
    return personaEntries.filter((entry) =>
      entry.name.toLowerCase().includes(query)
    )
  }, [personaEntries, searchText])

  const sortedCharacterEntries = React.useMemo(() => {
    const favorites = filteredCharacterEntries
      .filter(isFavoriteCharacter)
      .sort(byAssistantName)
    const others = filteredCharacterEntries
      .filter((entry) => !isFavoriteCharacter(entry))
      .sort(byAssistantName)
    return [...favorites, ...others]
  }, [filteredCharacterEntries, isFavoriteCharacter])

  const sortedPersonaEntries = React.useMemo(
    () => filteredPersonaEntries.slice().sort(byAssistantName),
    [filteredPersonaEntries]
  )

  const handleSelect = React.useCallback(
    async (entry: AssistantSelection) => {
      if (selectionPending || waitingForTrackedModels || trackedSelectionPendingRef.current) return
      const nextMode =
        pendingSelectionModeIntentRef.current ?? selectionModeIntentRef.current
      if (isProtectedTrackedPersonaUnavailable(Boolean(historySelection), entry.kind, nextMode)) return
      const isTrackedMode =
        effectiveAssistantState.mode === "tracked_character" ||
        effectiveAssistantState.mode === "tracked_persona"
      if (nextMode === "overlay" && isTrackedMode) {
        setOpen(false)
        setSearchText("")
        publishSelectionModeIntent(selectionModePreference)
        pendingSelectionModeIntentRef.current = null
        restoreReturnFocus()
        return
      }

      const nextEntry = withSelectionMode(entry, nextMode)
      if (!onSelectionChange && nextMode === "tracked" && onTrackedSelection) {
        const attempt = {}
        trackedSelectionPendingRef.current = attempt
        setTrackedSelectionPending(true)
        const lifetime = selectionLifetimeRef.current
        try {
          if (
            (await onTrackedSelection(
              nextEntry,
              () => selectionLifetimeRef.current === lifetime
            )) === false ||
            selectionLifetimeRef.current !== lifetime
          )
            return
          await onSelectionComplete?.(nextEntry)
          if (selectionLifetimeRef.current !== lifetime) return
        } finally {
          if (trackedSelectionPendingRef.current === attempt) {
            trackedSelectionPendingRef.current = null
            setTrackedSelectionPending(false)
          }
        }
        setOpen(false)
        setSearchText("")
        publishSelectionModeIntent(selectionModePreference)
        pendingSelectionModeIntentRef.current = null
        restoreReturnFocus()
        return
      }
      setOpen(false)
      setSearchText("")
      publishSelectionModeIntent(selectionModePreference)
      pendingSelectionModeIntentRef.current = null
      restoreReturnFocus()
      if (onSelectionChange) {
        await onSelectionChange(nextEntry)
        return
      }
      if (
        nextMode === "tracked" &&
        !trackedSelectionMatchesActiveChat(nextEntry)
      ) {
        const current = useStoreMessageOption.getState()
        dispatchChatRouteReplacement({
          serverChatId: current.serverChatId,
          historyId: current.historyId,
          restoreRevision: usePlaygroundSessionStore.getState().restoreRevision,
          characterId: nextEntry.kind === "character" ? nextEntry.id : null
        })
        if (serverChatId) clearActiveServerChat()
      }
      await setSelectedAssistant(nextEntry)
      if (nextMode === "overlay") {
        let overlaySnapshot =
          buildAssistantOverlaySnapshotFromSelection(nextEntry)
        try {
          overlaySnapshot = await resolveAssistantOverlaySnapshot(nextEntry)
        } catch (error) {
          console.warn(
            "[AssistantSelect] Failed to resolve overlay snapshot; using summary fallback",
            error
          )
        }

        try {
          await updateSettings({
            assistantOverlay: overlaySnapshot
          })
        } catch (error) {
          console.warn(
            "[AssistantSelect] Failed to persist assistant overlay; keeping local selection",
            error
          )
        }
      }
      await onSelectionComplete?.(nextEntry)
    },
    [
      historySelection,
      publishSelectionModeIntent,
      selectionPending,
      waitingForTrackedModels,
      effectiveAssistantState.mode,
      clearActiveServerChat,
      onSelectionChange,
      onTrackedSelection,
      onSelectionComplete,
      restoreReturnFocus,
      selectionModePreference,
      serverChatId,
      setSelectedAssistant,
      trackedSelectionMatchesActiveChat,
      updateSettings
    ]
  )

  const handleOpenChange = React.useCallback(
    (nextOpen: boolean) => {
      setOpen(nextOpen)
      if (nextOpen) {
        if (eventOpenIntentRef.current) {
          eventOpenIntentRef.current = false
        } else if (pendingSelectionModeIntentRef.current) {
          publishSelectionModeIntent(pendingSelectionModeIntentRef.current)
        } else {
          publishSelectionModeIntent(selectionModePreference)
        }
      }
      if (!nextOpen) {
        setSearchText("")
        eventOpenIntentRef.current = false
        restoreReturnFocus()
      }
    },
    [publishSelectionModeIntent, restoreReturnFocus, selectionModePreference]
  )

  const openActorSettings = React.useCallback(() => {
    setOpen(false)
    setSearchText("")
    publishSelectionModeIntent(selectionModePreference)
    restoreReturnFocus()
    try {
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("tldw:open-actor-settings"))
      }
    } catch {
      // no-op
    }
  }, [publishSelectionModeIntent, restoreReturnFocus, selectionModePreference])

  const buttonLabel =
    labelOverride ||
    selectedAssistant?.name ||
    t("option:assistant.selectAssistant", "Select character or persona")

  const searchLabel = t(
    "option:assistant.searchPlaceholder",
    "Search characters and personas"
  )
  const actorLabel = t(
    "playground:composer.actorTitle",
    "Optional scene context"
  )

  const tabs = [
    {
      key: "character" as const,
      label: t("option:assistant.charactersTab", "Characters"),
      emptyLabel: searchText.trim()
        ? t(
            "option:assistant.noCharacterMatches",
            "No characters match your search."
          )
        : t("option:assistant.noCharacters", "No characters available."),
      entries: sortedCharacterEntries,
      showFavorites: true
    },
    {
      key: "persona" as const,
      label: t("option:assistant.personasTab", "Personas"),
      emptyLabel: searchText.trim()
        ? t(
            "option:assistant.noPersonaMatches",
            "No personas match your search."
          )
        : t("option:assistant.noPersonas", "No personas available."),
      entries: sortedPersonaEntries,
      showFavorites: false
    }
  ]
  const activateTab = (key: AssistantSelectTab) => {
    if (allowPersonaOverlay && key === "character") {
      pendingSelectionModeIntentRef.current = null
      publishSelectionModeIntent(selectionModePreference)
    }
    setActiveTab(key)
  }

  const activeTabDefinition =
    tabs.find((tab) => tab.key === activeTab) ?? tabs[0]
  const activeTabEntries = activeTabDefinition?.entries ?? []
  const activeTabEmptyLabel =
    activeTabDefinition?.emptyLabel ??
    t("option:assistant.noAssistants", "No assistants available.")
  const activeTabShowsFavorites = activeTabDefinition?.showFavorites ?? false
  const activeTabLoading =
    activeTab === "character" ? charactersLoading : personasLoading
  const activeTabError =
    activeTab === "character" ? charactersError : personasError
  const retryActiveTabLoad =
    activeTab === "character" ? loadCharacters : loadPersonas
  const activeTabErrorLabel =
    activeTab === "character"
      ? t("option:assistant.charactersLoadError", "Could not load characters.")
      : t("option:assistant.personasLoadError", "Could not load personas.")
  const activeTabRetryLabel =
    activeTab === "character"
      ? t("option:assistant.retryCharacters", "Retry characters")
      : t("option:assistant.retryPersonas", "Retry personas")
  const catalogLoadingLabel = t(
    "option:assistant.catalogLoadingStatus",
    "Loading character and persona catalogs"
  )
  const activeTabLoadingLabel = t(
    "option:assistant.loadingCatalogs",
    "Loading characters and personas"
  )

  const activeTabContent = assistantMeta?.verificationState === "error" ? (
    <div
      role="alert"
      className="space-y-2 px-3 py-4 text-center text-sm text-text-subtle">
      <p>
        {t(
          "playground:characterChatSessions.verificationFailed",
          "Could not verify your server account. Retry or check your connection settings."
        )}
      </p>
      <button
        type="button"
        className="rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text hover:bg-surface2"
        onClick={assistantMeta.retryVerification}>
        {t(
          "playground:characterChatSessions.retryVerification",
          "Retry account verification"
        )}
      </button>
    </div>
  ) : activeTabLoading ? (
    <div
      role="status"
      aria-label={catalogLoadingLabel}
      className="px-3 py-4 text-center text-sm text-text-subtle">
      {activeTabLoadingLabel}
    </div>
  ) : activeTabError ? (
    <div className="space-y-2 px-3 py-4 text-center text-sm text-text-subtle">
      <p>{activeTabErrorLabel}</p>
      <button
        type="button"
        className="rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text hover:bg-surface2"
        onClick={() => {
          void retryActiveTabLoad()
        }}>
        {activeTabRetryLabel}
      </button>
    </div>
  ) : activeTabEntries.length === 0 ? (
    <div className="px-3 py-4 text-center text-sm text-text-subtle">
      {activeTabEmptyLabel}
    </div>
  ) : (
    <div
      data-testid="assistant-select-menu"
      aria-busy={selectionPending || waitingForTrackedModels}
      className="max-h-80 overflow-y-auto px-2 py-2">
      {waitingForTrackedModels && <p role="status" className="px-2 pb-2 text-sm text-text-muted">
        {t("option:assistant.trackedModelsLoading", "Loading models before tracked chat selection. Wait for discovery to finish, or retry in the model picker.")}
      </p>}
      {activeTab === "persona" && trackedPersonaUnavailable && (
        <div className="px-2 pb-2 text-sm text-text-muted">
          <p id={personaGuidanceId} role="status">
            {t("option:assistant.trackedPersonaUnavailable", "Tracked persona chat is unavailable here. Use a persona prompt overlay in a regular chat, or choose a character for tracked chat.")}
          </p>
          {(!onSelectionChange || allowPersonaOverlay) && effectiveAssistantState.mode !== "tracked_character" && effectiveAssistantState.mode !== "tracked_persona" && (
            <button type="button" disabled={selectionPending} className="mt-2 min-h-[44px] rounded-md border border-border px-3 text-text hover:bg-surface2"
              onClick={() => {
                invalidateSelectionLifetime()
                pendingSelectionModeIntentRef.current = "overlay"
                publishSelectionModeIntent("overlay")
              }}>
              {t("option:assistant.usePersonaOverlay", "Use a persona prompt overlay")}
            </button>
          )}
        </div>
      )}
      {trackedSelectionPending && (
        <p role="status" className="px-2 pb-2 text-sm text-text-subtle">
          {t("option:assistant.checkingSetup", "Checking setup…")}
        </p>
      )}
      <div className="flex flex-col gap-1">
        {activeTabEntries.map((entry) => {
          const isActive =
            selectedAssistant?.kind === entry.kind &&
            selectedAssistant?.id === entry.id
          const note =
            !isActive && entryNote
              ? entryNote(withSelectionMode(entry, requestedSelectionMode))
              : null
          const noteId = note ? `${noteIdBase}-${entry.kind}-${entry.id}` : undefined
          const personaGuidance =
            entry.kind === "persona" && trackedPersonaUnavailable ? personaGuidanceId : undefined
          const isFavorite =
            activeTabShowsFavorites && isFavoriteCharacter(entry)
          const favoriteLabel = isFavorite
            ? t(
                "option:assistant.favoriteRemove",
                `Remove ${entry.name} from favorites`
              )
            : t(
                "option:assistant.favoriteAdd",
                `Add ${entry.name} to favorites`
              )

          return (
            <div
              key={`${entry.kind}:${entry.id}`}
              className="flex items-center gap-2">
              <button
                type="button"
                data-picker-result=""
                aria-label={entry.name}
                disabled={selectionPending || waitingForTrackedModels || (entry.kind === "persona" && trackedPersonaUnavailable)}
                aria-describedby={[personaGuidance, noteId].filter(Boolean).join(" ") || undefined}
                aria-current={markSelected && isActive ? "true" : undefined}
                className={`flex min-w-0 flex-1 items-center gap-2 rounded-md border px-3 py-2 text-left text-sm transition ${
                  isActive
                    ? "border-primary bg-primary/10 text-text"
                    : "border-border bg-bg text-text hover:bg-surface2"
                }`}
                onPointerDown={(event) => {
                  event.stopPropagation()
                }}
                onMouseDown={(event) => {
                  event.preventDefault()
                  event.stopPropagation()
                }}
                onClick={() => {
                  void handleSelect(entry)
                }}>
                {entry.avatar_url ? (
                  <img
                    src={entry.avatar_url}
                    alt={entry.name}
                    className="h-5 w-5 rounded-full"
                  />
                ) : (
                  <UserCircle2 className="h-5 w-5 flex-shrink-0 text-text-subtle" />
                )}
                <span className="min-w-0 flex-1 truncate font-medium">
                  {entry.name}
                </span>
                {note ? (
                  <span id={noteId} className="text-xs text-text-subtle">
                    {note}
                  </span>
                ) : null}
                <span aria-hidden="true" className="text-xs text-text-subtle">
                  {entry.kind === "persona" ? "Persona" : "Character"}
                </span>
                {markSelected && isActive ? (
                  <Check aria-hidden="true" data-testid="assistant-select-check" className="h-4 w-4 flex-shrink-0 text-primary" />
                ) : null}
              </button>
              {activeTabShowsFavorites ? (
                <Tooltip title={favoriteLabel}>
                  <button
                    type="button"
                    className={`${toolbar.iconButton} text-text-subtle transition hover:bg-surface2 focus-visible:ring-2 focus-visible:ring-focus`}
                    aria-label={favoriteLabel}
                    onMouseDown={(event) => {
                      event.preventDefault()
                      event.stopPropagation()
                    }}
                    onClick={(event) => {
                      event.preventDefault()
                      event.stopPropagation()
                      toggleFavoriteCharacter(entry)
                    }}>
                    <Star
                      className={`h-4 w-4 ${
                        isFavorite ? "fill-warn text-warn" : "text-text-subtle"
                      }`}
                    />
                  </button>
                </Tooltip>
              ) : null}
            </div>
          )
        })}
      </div>
    </div>
  )

  const panelContent = (
    <>
      {noneOption ? (
        <div className="px-2 pt-2">
          <button
            type="button"
            aria-label={noneOption.label}
            aria-describedby={noneOption.note && !noneOption.selected ? `${noteIdBase}-none` : undefined}
            aria-current={markSelected && noneOption.selected ? "true" : undefined}
            disabled={selectionPending || waitingForTrackedModels}
            className={`flex w-full items-center gap-2 rounded-md border px-3 py-2 text-left text-sm transition ${
              noneOption.selected
                ? "border-primary bg-primary/10 text-text"
                : "border-border bg-bg text-text hover:bg-surface2"
            }`}
            onPointerDown={(event) => {
              event.stopPropagation()
            }}
            onMouseDown={(event) => {
              event.preventDefault()
              event.stopPropagation()
            }}
            onClick={() => {
              setOpen(false)
              setSearchText("")
              publishSelectionModeIntent(selectionModePreference)
              pendingSelectionModeIntentRef.current = null
              restoreReturnFocus()
              noneOption.onSelect()
            }}>
            <X className="h-5 w-5 flex-shrink-0 text-text-subtle" />
            <span className="min-w-0 flex-1 truncate font-medium">
              {noneOption.label}
            </span>
            {noneOption.note && !noneOption.selected ? (
              <span id={`${noteIdBase}-none`} className="text-xs text-text-subtle">
                {noneOption.note}
              </span>
            ) : null}
            {markSelected && noneOption.selected ? (
              <Check aria-hidden="true" data-testid="assistant-select-check" className="h-4 w-4 flex-shrink-0 text-primary" />
            ) : null}
          </button>
        </div>
      ) : null}
      {activeTabContent}
    </>
  )

  const content = (
    <div
      ref={popupRef}
      id={pickerId}
      role={variant === "dropdown" ? "dialog" : undefined}
      aria-label={variant === "dropdown" ? buttonLabel : undefined}
      onKeyDownCapture={(event) => {
        if (variant === "dropdown") {
          handlePickerTab(event, triggerButtonRef.current, () => handleOpenChange(false))
        }
        handlePickerNavigation(event, "[data-picker-result]:enabled")
      }}
      data-testid="assistant-select-panel"
      onBlur={(event) => {
        const next = event.relatedTarget
        if (variant === "dropdown" && next instanceof Node && next !== triggerButtonRef.current &&
            !event.currentTarget.contains(next)) handleOpenChange(false)
      }}
      onKeyDown={(event) => {
        // Keep Tab within the picker controls until focus leaves the popup.
        if (variant === "dropdown" && event.key === "Tab") event.stopPropagation()
        handlePickerResultKeyDown(event)
        if (
          variant !== "dropdown" ||
          event.key !== "Escape" ||
          event.defaultPrevented ||
          event.nativeEvent.isComposing
        )
          return
        event.preventDefault()
        event.stopPropagation()
        setOpen(false)
        restoreReturnFocus()
      }}
      className="w-[320px] max-w-[calc(100vw-2rem)] max-h-[calc(100dvh-2rem)] overflow-y-auto rounded-lg border border-border bg-surface text-text shadow-lg">
      <div className="border-b border-border p-2">
        <Input
          ref={searchInputRef}
          aria-label={searchLabel}
          placeholder={searchLabel}
          prefix={<Search className="size-4 text-text-subtle" />}
          value={searchText}
          allowClear
          size="small"
          onChange={(event) => setSearchText(event.target.value)}
          onKeyDown={(event) => {
            event.stopPropagation()
            if (event.key === "Escape" && !event.nativeEvent.isComposing) {
              event.preventDefault()
              setOpen(false)
              restoreReturnFocus()
            }
          }}
        />
      </div>
      <div
        role="tablist"
        onKeyDown={(event) => {
          if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.nativeEvent.isComposing) return
          const current = tabs.findIndex(tab => tab.key === activeTab)
          let next: number
          switch (event.key) {
            case "ArrowLeft": next = (current + tabs.length - 1) % tabs.length; break
            case "ArrowRight": next = (current + 1) % tabs.length; break
            case "Home": next = 0; break
            case "End": next = tabs.length - 1; break
            default: return
          }
          event.preventDefault()
          event.stopPropagation()
          activateTab(tabs[next].key)
          event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
        }}
        aria-label={t("option:assistant.tabList", "Character or persona")}
        className="flex items-center gap-1 border-b border-border px-2 pt-2">
        {tabs.map((tab) => {
          const isActive = tab.key === activeTab
          return (
            <button
              key={tab.key}
              id={`${pickerId}-tab-${tab.key}`}
              tabIndex={isActive ? 0 : -1}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-controls={`${pickerId}-panel-${tab.key}`}
              className={`rounded-t-md px-3 py-2 text-sm transition ${
                isActive
                  ? "bg-surface2 font-medium text-text"
                  : "text-text-subtle hover:text-text"
              }`}
              onClick={() => activateTab(tab.key)}>
              {tab.label}
            </button>
          )
        })}
      </div>
      {tabs.map(tab => (
        <div
          key={tab.key}
          id={`${pickerId}-panel-${tab.key}`}
          role="tabpanel"
          hidden={tab.key !== activeTab}
          aria-labelledby={`${pickerId}-tab-${tab.key}`}>
          {tab.key === activeTab && panelContent}
        </div>
      ))}
      {hideActorSettings ? null : (
        <div className="border-t border-border p-2">
          <button
            type="button"
            className="w-full rounded-md px-3 py-2 text-left text-sm font-medium text-text transition hover:bg-surface2"
            onClick={openActorSettings}>
            {actorLabel}
          </button>
        </div>
      )}
    </div>
  )

  if (variant === "inline") {
    return content
  }

  return (
    <Dropdown
      open={open}
      onOpenChange={handleOpenChange}
      menu={{ items: [] }}
      getPopupContainer={(trigger) => trigger.closest<HTMLElement>(".ant-modal-container") ?? trigger.ownerDocument.body}
      popupRender={() => content}
      classNames={{
        root: "assistant-select-dropdown bg-surface text-text shadow-lg"
      }}
      placement="topLeft"
      trigger={["click"]}>
      <Tooltip title={buttonLabel}>
        <button
          ref={triggerButtonRef}
          type="button"
          data-testid="character-select"
          className={`inline-flex items-center gap-2 ${className}`.trim()}
          aria-label={buttonLabel}
          aria-haspopup="dialog"
          aria-controls={open ? pickerId : undefined}
          aria-expanded={open}
          onClick={() => {
            pendingSelectionModeIntentRef.current = null
            publishSelectionModeIntent(selectionModePreference)
          }}>
          <UserCircle2 className={iconClassName} />
          {showLabel ? (
            <span className="max-w-[180px] truncate text-sm">
              {buttonLabel}
            </span>
          ) : null}
        </button>
      </Tooltip>
    </Dropdown>
  )
}

export default AssistantSelect
