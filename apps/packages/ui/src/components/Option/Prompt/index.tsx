import { PromptStudioStoreProvider } from "@/store/prompt-studio"
import { usePromptInventory } from "@/hooks/usePromptInventory"
import { usePromptLocalAuthority } from "@/hooks/usePromptLocalAuthority"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  Skeleton,
  Table,
  Tooltip,
  notification,
  Modal,
  Drawer,
  Input,
  Form,
  Segmented,
  Tag,
  Select,
  Pagination,
  type InputRef
} from "antd"
import { Computer, Zap, Star, StarOff, UploadCloud, Download, Trash2, Pen, Undo2, AlertTriangle, Layers, Cloud, Clipboard, Copy, Keyboard, FolderPlus, Play, LayoutGrid, List, Bookmark, BookmarkPlus, X, SlidersHorizontal } from "lucide-react"
import { PromptActionsMenu } from "./PromptActionsMenu"
import { SyncStatusBadge } from "./SyncStatusBadge"
import { PromptBulkActionBar } from "./PromptBulkActionBar"
import type { PromptGalleryDensity } from "./PromptGalleryCard"
import {
  PromptListTable,
  type PromptTableDensity
} from "./PromptListTable"
import { PromptListToolbar } from "./PromptListToolbar"
import { PromptSidebar } from "./PromptSidebar"
import { SmartCollections } from "./SmartCollections"
import { FacetedFilters } from "./FacetedFilters"
import { FilterPresets } from "./FilterPresets"
import { useContextualHints } from "./useContextualHints"
import { useFilterPresets, type FilterPreset } from "./useFilterPresets"
import { normalizePromptSegment, type PromptSegment, type PromptListQueryState, type PromptRowVM, type PromptSavedView } from "./prompt-workspace-types"
import { HomePromptLibrary } from "./HomePromptLibrary"
// buildSyncBatchPlan moved to usePromptFilteredData hook
import React, { Suspense, useMemo, useRef, useState, useEffect } from "react"
import { useTranslation } from "react-i18next"
import { useNavigate, useSearchParams } from "react-router-dom"
import { autoCleanupTrash, getAllPrompts } from "@/db/dexie/helpers"
import { extractTemplateVariables } from "./prompt-template-variable-utils"
// getAllCopilotPrompts, upsertCopilotPrompts moved to usePromptInteractions hook
import { tagColors } from "@/utils/color"
// isFireFoxPrivateMode moved to usePromptUtilities hook
// useConfirmDanger moved to usePromptUtilities hook
import { useServerOnline } from "@/hooks/useServerOnline"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import FeatureEmptyState from "@/components/Common/FeatureEmptyState"
import { Alert } from "@/components/ui/primitives"
// useMessageOption moved to usePromptInteractions hook
import { useDebounce } from "@/hooks/useDebounce"
import {
  pullFromStudio
} from "@/services/prompt-sync"
import {
  fetchPromptCapabilities
} from "@/services/prompts-api"
// prompt-studio imports moved to usePromptInteractions hook
// execute-playground-provider-utils, tldwClient, usePromptStudioStore moved to usePromptInteractions hook
import {
  type TagMatchMode
} from "./custom-prompts-utils"
import {
  buildSyncBatchPlan,
  type SyncBatchTask
} from "./sync-batch-utils"
// filterCopilotPrompts moved to usePromptInteractions hook
import {
  filterTrashPromptsByName,
  getTrashDaysRemaining,
  getTrashRemainingSeverity
} from "./trash-prompts-utils"
// isPromptInCollection moved to usePromptFilteredData hook
import { usePromptSync } from "./hooks/usePromptSync"
import { usePromptEditor } from "./hooks/usePromptEditor"
import { usePromptBulkActions } from "./hooks/usePromptBulkActions"
import { usePromptImportExport } from "./hooks/usePromptImportExport"
import { usePromptCollections } from "./hooks/usePromptCollections"
import { usePromptUtilities } from "./hooks/usePromptUtilities"
import { usePromptFilteredData } from "./hooks/usePromptFilteredData"
import { usePromptInteractions } from "./hooks/usePromptInteractions"
import {
  classifyPromptRecipe,
  cloneSavedRecipeSource,
  getRecipePersistenceState
} from "./prompt-recipe-library"
import { isEditableTarget } from "@/utils/editable-target"

const PromptDrawer = React.lazy(() =>
  import("./PromptDrawer").then((module) => ({ default: module.PromptDrawer }))
)
const ConflictResolutionModal = React.lazy(() =>
  import("./ConflictResolutionModal").then((module) => ({
    default: module.ConflictResolutionModal
  }))
)
const PromptInspectorPanel = React.lazy(() =>
  import("./PromptInspectorPanel").then((module) => ({
    default: module.PromptInspectorPanel
  }))
)
const PromptFullPageEditor = React.lazy(() =>
  import("./PromptFullPageEditor").then((module) => ({
    default: module.PromptFullPageEditor
  }))
)
const ProjectSelector = React.lazy(() =>
  import("./ProjectSelector").then((module) => ({ default: module.ProjectSelector }))
)
const PromptGalleryCard = React.lazy(() =>
  import("./PromptGalleryCard").then((module) => ({
    default: module.PromptGalleryCard
  }))
)
const PromptStarterCards = React.lazy(() =>
  import("./PromptStarterCards").then((module) => ({
    default: module.PromptStarterCards
  }))
)
const ContextualHint = React.lazy(() =>
  import("./ContextualHint").then((module) => ({ default: module.ContextualHint }))
)
const StudioTabContainer = React.lazy(() =>
  import("./Studio/StudioTabContainer").then((module) => ({
    default: module.StudioTabContainer
  }))
)
const VersionHistoryDrawer = React.lazy(() =>
  import("./Studio/Prompts/VersionHistoryDrawer").then((module) => ({
    default: module.VersionHistoryDrawer
  }))
)

type PromptSortKey = "title" | "modifiedAt" | null
type PromptSortOrder = "ascend" | "descend" | null
type PromptSortState = {
  key: PromptSortKey
  order: PromptSortOrder
}

const PROMPTS_CUSTOM_SORT_STORAGE_KEY = "tldw-prompts-custom-sort-v1"
const PROMPTS_TABLE_DENSITY_STORAGE_KEY = "tldw-prompts-table-density-v1"
const PROMPTS_VIEW_MODE_STORAGE_KEY = "tldw-prompts-view-mode-v1"
const PROMPTS_GALLERY_DENSITY_STORAGE_KEY = "tldw-prompts-gallery-density-v1"
export const PROMPTS_COPILOT_HELP_STORAGE_KEY = "tldw-prompts-copilot-help-dismissed-v1"
const PROMPTS_MOBILE_BREAKPOINT_PX = 768
const EMPTY_TRASH_CONFIRM_TOKEN = "DELETE"

const readPromptSortState = (): PromptSortState => {
  if (typeof window === "undefined") {
    return { key: null, order: null }
  }
  try {
    const raw = window.sessionStorage.getItem(PROMPTS_CUSTOM_SORT_STORAGE_KEY)
    if (!raw) {
      return { key: null, order: null }
    }
    const parsed = JSON.parse(raw) as PromptSortState
    const allowedKeys: PromptSortKey[] = ["title", "modifiedAt", null]
    const allowedOrders: PromptSortOrder[] = ["ascend", "descend", null]
    if (!allowedKeys.includes(parsed?.key) || !allowedOrders.includes(parsed?.order)) {
      return { key: null, order: null }
    }
    return parsed
  } catch {
    return { key: null, order: null }
  }
}

const readPromptTableDensity = (): PromptTableDensity => {
  if (typeof window === "undefined") {
    return "comfortable"
  }
  try {
    const raw = window.localStorage.getItem(PROMPTS_TABLE_DENSITY_STORAGE_KEY)
    if (raw === "compact" || raw === "dense" || raw === "comfortable") {
      return raw
    }
    return "comfortable"
  } catch {
    return "comfortable"
  }
}

type PromptViewMode = "table" | "gallery"

const readPromptViewMode = (): PromptViewMode => {
  if (typeof window === "undefined") return "table"
  try {
    const raw = window.localStorage.getItem(PROMPTS_VIEW_MODE_STORAGE_KEY)
    if (raw === "table" || raw === "gallery") return raw
    return "table"
  } catch {
    return "table"
  }
}

const readPromptGalleryDensity = (): PromptGalleryDensity => {
  if (typeof window === "undefined") return "rich"
  try {
    const raw = window.localStorage.getItem(PROMPTS_GALLERY_DENSITY_STORAGE_KEY)
    if (raw === "rich" || raw === "compact") return raw
    return "rich"
  } catch {
    return "rich"
  }
}

export const PromptBody = () => {
  const authority = usePromptLocalAuthority()
  if (!authority.ready && !authority.localOnlyReady) return null
  return (
    <PromptStudioStoreProvider key={authority.ready ? authority.ownerId ?? "local" : "resolving"}>
      <PromptBodyForOwner ownerId={authority.ownerId} draftScopeKey={authority.ownerId ?? `local:${authority.boundaryKey}`} />
    </PromptStudioStoreProvider>
  )
}

const PromptBodyForOwner = ({ ownerId, draftScopeKey }: { ownerId: string | null; draftScopeKey: string }) => {
  const queryClient = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()
  const { t } = useTranslation(["settings", "common", "option"])
  const navigate = useNavigate()
  const isOnline = useServerOnline()
  const {
    config: canonicalConnectionConfig,
    loading: canonicalConnectionLoading
  } = useCanonicalConnectionConfig()
  const promptBackendKey = useMemo(
    () =>
      canonicalConnectionLoading || !canonicalConnectionConfig
        ? null
        : buildChatSurfaceScopeKeyFromConfig(canonicalConnectionConfig),
    [canonicalConnectionConfig, canonicalConnectionLoading]
  )
  // Get initial segment from URL param
  const initialSegment = normalizePromptSegment(searchParams.get("tab"))

  // Track the last processed prompt deep-link so later prompt links still work.
  const lastProcessedPromptIdRef = useRef<string | null>(null)

  // Handle ?project= filter for showing prompts from a specific project
  const projectFilter = searchParams.get("project")

  const [searchText, setSearchText] = useState("")
  const [typeFilter, setTypeFilter] =
    useState<PromptListQueryState["typeFilter"]>("all")
  const [usageFilter, setUsageFilter] = useState<"all" | "used" | "unused">(
    "all"
  )
  const [tagFilter, setTagFilter] = useState<string[]>([])
  const [tagMatchMode, setTagMatchMode] = useState<TagMatchMode>("any")
  const [syncFilter, setSyncFilter] = useState<string>("all")
  const [filterPresetSaving, setFilterPresetSaving] = useState(false)
  const [filterPresetName, setFilterPresetName] = useState("")
  const [filterChangeCount, setFilterChangeCount] = useState(0)
  const filterSignatureInitializedRef = useRef(false)
  const [currentPage, setCurrentPage] = useState(1)
  const [resultsPerPage, setResultsPerPage] = useState(20)
  const [tableDensity, setTableDensity] = useState<PromptTableDensity>(() =>
    readPromptTableDensity()
  )
  const [isCompactViewport, setIsCompactViewport] = useState(() =>
    typeof window !== "undefined"
      ? window.innerWidth < PROMPTS_MOBILE_BREAKPOINT_PX
      : false
  )
  const [viewMode, setViewMode] = useState<PromptViewMode>(() => {
    if (typeof window !== "undefined") {
      try {
        const stored = window.localStorage.getItem(PROMPTS_VIEW_MODE_STORAGE_KEY)
        if (stored === "table" || stored === "gallery") return stored
      } catch {
        // ignore
      }
      if (window.innerWidth < PROMPTS_MOBILE_BREAKPOINT_PX) {
        return "gallery"
      }
    }
    return readPromptViewMode()
  })
  const [galleryDensity, setGalleryDensity] = useState<PromptGalleryDensity>(() =>
    readPromptGalleryDensity()
  )
  const [promptSort, setPromptSort] = useState<PromptSortState>(() =>
    readPromptSortState()
  )
  const searchInputRef = useRef<InputRef | null>(null)
  const [mobileFiltersOpen, setMobileFiltersOpen] = useState(false)
  const [statusAnnouncement, setStatusAnnouncement] = useState("")
  const [trashSearchText, setTrashSearchText] = useState("")
  const [emptyTrashConfirmOpen, setEmptyTrashConfirmOpen] = useState(false)
  const [emptyTrashConfirmText, setEmptyTrashConfirmText] = useState("")
  const emptyTrashSubmittingRef = useRef(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [savedView, setSavedView] = useState<PromptSavedView>("all")
  const [historyDrawerOpen, setHistoryDrawerOpen] = useState(false)
  const [historyPromptId, setHistoryPromptId] = useState<number | null>(null)
  const [historySource, setHistorySource] = useState<"studio" | "library">("studio")
  const [renameCollectionModalOpen, setRenameCollectionModalOpen] = useState(false)
  const [renameCollectionValue, setRenameCollectionValue] = useState("")
  const [copilotHelpDismissed, setCopilotHelpDismissed] = useState(() => {
    if (typeof window === "undefined") return false
    try {
      return window.localStorage.getItem(PROMPTS_COPILOT_HELP_STORAGE_KEY) === "true"
    } catch {
      return false
    }
  })
  const { presets: filterPresets, savePreset: saveFilterPreset, deletePreset: deleteFilterPreset } = useFilterPresets()
  const { shouldShow: shouldShowHint, dismiss: dismissHint, markShown: markHintShown } = useContextualHints()

  const debouncedSearchText = useDebounce(searchText, 300)
  const normalizedSearchText = debouncedSearchText.trim()

  const { data, status } = usePromptInventory("fetchAllPrompts")

  const { data: trashData, status: trashStatus } = usePromptInventory("fetchDeletedPrompts", { deleted: true })

  const { data: promptCapabilities } = useQuery({
    queryKey: ["promptCapabilities", promptBackendKey],
    queryFn: fetchPromptCapabilities,
    enabled: isOnline && Boolean(promptBackendKey),
    retry: false
  })
  const recipePersistence = getRecipePersistenceState(
    isOnline,
    promptCapabilities
  )
  const savedRecipes = useMemo(
    () =>
      (Array.isArray(data) ? data : []).flatMap((prompt: any) =>
        classifyPromptRecipe(prompt).kind === "recipe"
          ? [cloneSavedRecipeSource(prompt)]
          : []
      ),
    [data]
  )

  // --- Utility Hooks ---

  const utils = usePromptUtilities({ t, data })
  const {
    confirmDanger,
    guardPrivateMode,
    getPromptKeywords,
    getPromptTexts,
    getPromptType,
    getPromptModifiedAt,
    getPromptUsageCount,
    getPromptLastUsedAt,
    formatRelativePromptTime,
    getPromptRecordById,
    isFireFoxPrivateMode
  } = utils

  // --- Hooks ---

  // Auto-purge expired 30-day trash items on mount (ADR-147 / C6)
  useEffect(() => {
    if (isFireFoxPrivateMode || typeof autoCleanupTrash !== "function") return
    void autoCleanupTrash()
      .then((purged) => {
        if (purged > 0) {
          queryClient.invalidateQueries({ queryKey: ["fetchDeletedPrompts"] })
        }
      })
      .catch(() => {
        // Ignore cleanup errors in restricted environments
      })
  }, [isFireFoxPrivateMode, queryClient])

  const sync = usePromptSync({
    expectedOwnerId: ownerId,
    queryClient,
    isOnline,
    t
  })

  const editor = usePromptEditor({
    expectedOwnerId: ownerId,
    queryClient,
    isOnline,
    t,
    guardPrivateMode,
    getPromptTexts,
    getPromptKeywords,
    getPromptRecordById,
    confirmDanger,
    syncPromptAfterLocalSave: sync.syncPromptAfterLocalSave,
    recipePersistenceAvailable: recipePersistence.available,
    onEmptyTrashSuccess: () => {
      bulk.setTrashSelectedRowKeys([])
    }
  })

  const bulk = usePromptBulkActions({
    queryClient,
    data,
    isOnline,
    isFireFoxPrivateMode,
    t,
    guardPrivateMode,
    getPromptKeywords,
    buildPromptUpdatePayload: editor.buildPromptUpdatePayload,
    confirmDanger
  })

  const importExport = usePromptImportExport({
    expectedOwnerId: ownerId,
    queryClient,
    data,
    isOnline,
    t,
    guardPrivateMode,
    confirmDanger
  })

  const collections = usePromptCollections({
    queryClient,
    isOnline,
    t,
    setSelectedRowKeys: bulk.setSelectedRowKeys
  })

  const openEmptyTrashConfirm = React.useCallback(() => {
    emptyTrashSubmittingRef.current = false
    setEmptyTrashConfirmText("")
    setEmptyTrashConfirmOpen(true)
  }, [])

  const closeEmptyTrashConfirm = React.useCallback(() => {
    emptyTrashSubmittingRef.current = false
    setEmptyTrashConfirmOpen(false)
    setEmptyTrashConfirmText("")
  }, [])

  const handleEmptyTrashConfirm = React.useCallback(() => {
    if (
      emptyTrashConfirmText !== EMPTY_TRASH_CONFIRM_TOKEN ||
      editor.isEmptyingTrash ||
      emptyTrashSubmittingRef.current
    ) {
      return
    }
    emptyTrashSubmittingRef.current = true
    setEmptyTrashConfirmOpen(false)
    setEmptyTrashConfirmText("")
    editor.emptyTrashMutation()
  }, [editor.emptyTrashMutation, editor.isEmptyingTrash, emptyTrashConfirmText])

  const interactions = usePromptInteractions({
    expectedOwnerId: ownerId,
    queryClient,
    isOnline,
    initialSegment,
    t,
    getPromptTexts,
    getPromptKeywords,
    getPromptRecordById,
    getPromptModifiedAt,
    getPromptUsageCount,
    getPromptLastUsedAt,
    editorMarkPromptAsUsed: editor.markPromptAsUsed
  })
  const {
    openCopilotEdit, setOpenCopilotEdit,
    editCopilotId, setEditCopilotId,
    editCopilotForm,
    copilotSearchText, setCopilotSearchText,
    copilotKeyFilter, setCopilotKeyFilter,
    copilotData, copilotStatus,
    copilotPromptIncludesTextPlaceholder,
    copilotPromptKeyOptions, filteredCopilotData,
    updateCopilotPrompt, isUpdatingCopilotPrompt,
    copyCopilotPromptToClipboard, copyPromptShareLink,
    insertPrompt, setInsertPrompt,
    handleInsertChoice, handleUsePromptInChat, handleApplyRecipe,
    localQuickTestPrompt, localQuickTestInput, setLocalQuickTestInput,
    localQuickTestOutput, isRunningLocalQuickTest, localQuickTestRunInfo,
    closeLocalQuickTestModal, handleQuickTest, runLocalQuickTest,
    inspectorOpen, inspectorPrompt,
    closeInspector, openPromptInspector,
    shortcutsHelpOpen, setShortcutsHelpOpen,
    selectedSegment, setSelectedSegment,
    hasStudio
  } = interactions
  const selectedSegmentRef = useRef(selectedSegment)
  selectedSegmentRef.current = selectedSegment

  // --- Effects ---

  // Sync URL params with selected segment after interactions initialize the tab state.
  useEffect(() => {
    const currentTab = searchParams.get("tab")
    const expectedTab = selectedSegment === "custom" ? null : selectedSegment

    if (currentTab !== expectedTab) {
      const newParams = new URLSearchParams(searchParams)
      // The router applies URL changes late, so these params may still hold a link already used.
      if (lastProcessedPromptIdRef.current && newParams.get("prompt") === lastProcessedPromptIdRef.current) {
        newParams.delete("prompt")
        newParams.delete("source")
      }
      if (expectedTab) {
        newParams.set("tab", expectedTab)
      } else {
        newParams.delete("tab")
      }
      setSearchParams(newParams, { replace: true })
    }
  }, [searchParams, selectedSegment, setSearchParams])

  useEffect(() => {
    setCurrentPage(1)
  }, [
    normalizedSearchText,
    projectFilter,
    typeFilter,
    syncFilter,
    usageFilter,
    savedView,
    collections.collectionFilter,
    tagFilter,
    tagMatchMode,
  ])

  const filterSignature = React.useMemo(
    () =>
      JSON.stringify({
        typeFilter,
        syncFilter,
        usageFilter,
        tagFilter,
        tagMatchMode,
        savedView
      }),
    [typeFilter, syncFilter, usageFilter, tagFilter, tagMatchMode, savedView]
  )

  useEffect(() => {
    if (!filterSignatureInitializedRef.current) {
      filterSignatureInitializedRef.current = true
      return
    }
    setFilterChangeCount((count) => Math.min(3, count + 1))
  }, [filterSignature])

  useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.sessionStorage.setItem(
        PROMPTS_CUSTOM_SORT_STORAGE_KEY,
        JSON.stringify(promptSort)
      )
    } catch {
      // Ignore session storage failures in restricted browser modes.
    }
  }, [promptSort])

  useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(
        PROMPTS_TABLE_DENSITY_STORAGE_KEY,
        tableDensity
      )
    } catch {
      // Ignore storage failures in restricted browser modes.
    }
  }, [tableDensity])

  useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(PROMPTS_VIEW_MODE_STORAGE_KEY, viewMode)
    } catch {
      // Ignore storage failures in restricted browser modes.
    }
  }, [viewMode])

  useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(
        PROMPTS_GALLERY_DENSITY_STORAGE_KEY,
        galleryDensity
      )
    } catch {
      // Ignore storage failures in restricted browser modes.
    }
  }, [galleryDensity])

  // Force table view for trash/copilot/studio segments
  useEffect(() => {
    if (selectedSegment === "trash" || selectedSegment === "copilot" || selectedSegment === "studio") {
      setViewMode("table")
    }
  }, [selectedSegment])

  useEffect(() => {
    if (typeof window === "undefined") return
    const handleResize = () => {
      setIsCompactViewport(window.innerWidth < PROMPTS_MOBILE_BREAKPOINT_PX)
    }
    window.addEventListener("resize", handleResize)
    return () => {
      window.removeEventListener("resize", handleResize)
    }
  }, [])

  // Handle ?prompt= deep-link for opening a specific prompt
  useEffect(() => {
    const promptId = searchParams.get("prompt")
    if (!promptId) {
      lastProcessedPromptIdRef.current = null
      return
    }
    if (lastProcessedPromptIdRef.current === promptId) return
    if (status !== "success" || !Array.isArray(data)) return

    const source = searchParams.get("source")

    const clearPromptParam = () => {
      const newParams = new URLSearchParams(searchParams)
      newParams.delete("prompt")
      newParams.delete("source")
      setSearchParams(newParams, { replace: true })
    }

    const openPromptDrawer = (promptRecord: any) => {
      clearPromptParam()
      editor.openFullEditor(promptRecord)
    }

    lastProcessedPromptIdRef.current = promptId

    // First try local prompt IDs.
    const localPromptRecord = data.find((p: any) => p.id === promptId)
    if (localPromptRecord) {
      openPromptDrawer(localPromptRecord)
      return
    }

    const parsedServerPromptId = Number(promptId)
    const isServerPromptLink =
      Number.isInteger(parsedServerPromptId) &&
      parsedServerPromptId > 0 &&
      (source === "studio" || source === null)

    const getSharedPromptFailureDescription = (errorMessage?: string) => {
      const normalized = String(errorMessage || "").toLowerCase()
      const isAccessDenied =
        normalized.includes("401") ||
        normalized.includes("403") ||
        normalized.includes("forbidden") ||
        normalized.includes("unauthor") ||
        normalized.includes("not authenticated") ||
        normalized.includes("api key")
      if (isAccessDenied) {
        return t("managePrompts.notification.sharedPromptAccessDeniedDesc", {
          defaultValue:
            "You don't have permission to open this shared prompt. Check your server login and project access."
        })
      }
      return t("managePrompts.notification.sharedPromptNotFoundDesc", {
        defaultValue:
          "The shared prompt could not be pulled from the server. It may not exist or you may not have access."
      })
    }

    const notifyImportedButUnavailable = (description: string) => {
      notification.warning({
        message: t("managePrompts.notification.sharedPromptImportedUnavailable", {
          defaultValue: "Prompt imported but couldn't be opened"
        }),
        description
      })
    }

    if (isOnline && isServerPromptLink) {
      clearPromptParam()
      const segmentAtStart = selectedSegmentRef.current
      void (async () => {
        const syncResult = await pullFromStudio(parsedServerPromptId)
        if (!syncResult.success) {
          notification.warning({
            message: t("managePrompts.notification.promptNotFound", {
              defaultValue: "Prompt not found"
            }),
            description: getSharedPromptFailureDescription(syncResult.error)
          })
          return
        }
        try {
          const refreshedPrompts = await queryClient.fetchQuery({
            queryKey: ["fetchAllPrompts", ownerId, "resolved"],
            queryFn: () => getAllPrompts(ownerId)
          })
          const importedPrompt = (Array.isArray(refreshedPrompts)
            ? refreshedPrompts
            : []
          ).find(
            (item: any) =>
              item?.id === syncResult.localId ||
              item?.serverId === parsedServerPromptId
          )
          if (!importedPrompt) {
            notifyImportedButUnavailable(
              t("managePrompts.notification.sharedPromptImportedMissingLocalDesc", {
                defaultValue:
                  "The shared prompt was imported, but it could not be located in local prompts yet. Refresh and try again."
              })
            )
            return
          }

          if (selectedSegmentRef.current !== segmentAtStart) {
            notification.info({
              message: t("managePrompts.notification.sharedPromptImported", {
                defaultValue: "Shared prompt imported"
              }),
              description: t("managePrompts.notification.sharedPromptSegmentChanged", {
                defaultValue:
                  "The prompt was imported but you navigated away. Switch back to the Custom tab to view it."
              })
            })
            return
          }

          notification.success({
            message: t("managePrompts.notification.sharedPromptImported", {
              defaultValue: "Shared prompt imported"
            })
          })
          openPromptDrawer(importedPrompt)
        } catch {
          notifyImportedButUnavailable(
            t("managePrompts.notification.sharedPromptImportedRefreshFailedDesc", {
              defaultValue:
                "The shared prompt was imported, but local prompts could not be refreshed. Refresh the page and try again."
            })
          )
        }
      })()
      return
    }

    clearPromptParam()
    if (!isOnline && isServerPromptLink) {
      notification.warning({
        message: t("managePrompts.notification.promptNotFound", {
          defaultValue: "Prompt not found"
        }),
        description: t("managePrompts.notification.sharedPromptOfflineDesc", {
          defaultValue:
            "This shared prompt link requires an online server connection."
        })
      })
      return
    }

    notification.warning({
      message: t("managePrompts.notification.promptNotFound", {
        defaultValue: "Prompt not found"
      }),
      description: t("managePrompts.notification.promptNotFoundDesc", {
        defaultValue: "The requested prompt could not be found. It may have been deleted."
      })
    })
  }, [searchParams, data, status, setSearchParams, isOnline, queryClient, t, editor, ownerId])

  const promptLoadFailed = status === "error"
  const copilotLoadFailed = isOnline && copilotStatus === "error"
  const loadErrorDescription = [
    promptLoadFailed
      ? t(
          "managePrompts.loadErrorDetail",
          "Custom prompts couldn't be retrieved from local storage."
        )
      : null,
    copilotLoadFailed
      ? t(
          "managePrompts.copilotLoadErrorDetail",
          "Copilot prompts couldn't be retrieved."
        )
      : null
  ]
    .filter(Boolean)
    .join(" ")

  // Handle ?edit=<id> and ?new=1 URL params for full editor
  const handledEditorIntentRef = React.useRef<string | null>(null)
  useEffect(() => {
    if (status !== "success" || !Array.isArray(data)) return
    const editIdParam = searchParams.get("edit")
    const isNew = searchParams.get("new")
    const intent = editIdParam ? `edit:${editIdParam}` : isNew === "1" ? "new" : null
    if (!intent) {
      handledEditorIntentRef.current = null
      return
    }
    if (handledEditorIntentRef.current === intent) return
    if (editIdParam && !editor.fullEditorOpen) {
      const prompt = data.find((p: any) => String(p.id) === editIdParam)
      if (prompt) {
        handledEditorIntentRef.current = intent
        editor.openFullEditor(prompt)
      }
    } else if (isNew === "1" && !editor.fullEditorOpen) {
      handledEditorIntentRef.current = intent
      editor.openFullEditor()
    } else if (editor.fullEditorOpen) {
      handledEditorIntentRef.current = intent
    }
  }, [status, data, searchParams, editor.fullEditorOpen, editor.openFullEditor])

  // --- Computed ---

  const filteredDataHook = usePromptFilteredData({
    data,
    normalizedSearchText,
    projectFilter,
    typeFilter,
    syncFilter,
    usageFilter,
    tagFilter,
    tagMatchMode,
    savedView,
    selectedCollection: collections.selectedCollection,
    currentPage,
    resultsPerPage,
    promptSort,
    getPromptKeywords,
    getPromptTexts,
    getPromptType,
    getPromptModifiedAt,
    getPromptUsageCount,
    getPromptLastUsedAt,
    t
  })
  const {
    allTags,
    pendingSyncCount,
    localSyncBatchPlan,
    sidebarCounts,
    sortedFilteredData,
    customPromptRows,
    tableTotal
  } = filteredDataHook

  const filteredTrashData = useMemo(() => {
    if (!Array.isArray(trashData)) return []
    return filterTrashPromptsByName(trashData, trashSearchText)
  }, [trashData, trashSearchText])

  const customPromptTableQuery: PromptListQueryState = {
    searchText,
    typeFilter: typeFilter,
    syncFilter: syncFilter as PromptListQueryState["syncFilter"],
    usageFilter,
    tagFilter,
    tagMatchMode,
    sort: {
      key: promptSort.key,
      order: promptSort.order
    },
    page: currentPage,
    pageSize: resultsPerPage,
    savedView
  }

  const customPromptsLoading = status === "pending"

  const activeFilterCount = useMemo(() => {
    let count = 0
    if (savedView !== "all") count += 1
    if (typeFilter !== "all") count += 1
    if (syncFilter !== "all") count += 1
    if (usageFilter !== "all") count += 1
    if (tagFilter.length > 0) count += tagFilter.length
    if (collections.collectionFilter !== "all") count += 1
    return count
  }, [
    savedView,
    typeFilter,
    syncFilter,
    usageFilter,
    tagFilter.length,
    collections.collectionFilter
  ])

  const resetAllFilters = React.useCallback(() => {
    setSavedView("all")
    setTypeFilter("all")
    setSyncFilter("all")
    setUsageFilter("all")
    setTagFilter([])
    collections.setCollectionFilter("all")
  }, [collections])

  // Announce search/filter count updates for screen readers (#prompts-status-announcer)
  useEffect(() => {
    if (status !== "success") return
    if (normalizedSearchText.length > 0 || activeFilterCount > 0) {
      setStatusAnnouncement(
        t("managePrompts.a11y.filteredResults", {
          defaultValue: "Showing {{count}} matching prompts",
          count: tableTotal
        })
      )
    } else {
      setStatusAnnouncement("")
    }
  }, [status, normalizedSearchText, activeFilterCount, tableTotal, t])

  const setSelectedRowKeysStable = bulk.setSelectedRowKeys
  React.useEffect(() => {
    // Only clear selection for items that are no longer visible
    const visibleIds = new Set(sortedFilteredData.map((p: any) => p.id))
    setSelectedRowKeysStable((prev) => {
      const stillVisible = prev.filter((key) => visibleIds.has(key as string))
      if (stillVisible.length !== prev.length) {
        if (stillVisible.length < prev.length && prev.length > 0) {
          notification.info({
            message: t("managePrompts.selectionFiltered", {
              defaultValue: "Some selected items were filtered out"
            }),
            duration: 2
          })
        }
        return stillVisible
      }
      return prev
    })
  }, [sortedFilteredData, t, setSelectedRowKeysStable])

  // --- Callbacks ---

  const handleOpenCustomPrompt = React.useCallback(
    (promptId: string) => {
      const promptRecord = getPromptRecordById(promptId)
      if (!promptRecord) return
      if (classifyPromptRecipe(promptRecord).kind !== "ordinary") {
        editor.openFullEditor(promptRecord)
        return
      }
      openPromptInspector(promptId)
    },
    [editor.openFullEditor, getPromptRecordById, openPromptInspector]
  )

  const handleCopyCopilotToCustom = React.useCallback(
    (record: { key?: string; prompt?: string }) => {
      interactions.copyCopilotToCustom(record, (vals) =>
        editor.openFullEditor({
          name: vals?.name || "",
          user_prompt: vals?.user_prompt || ""
        })
      )
    },
    [interactions.copyCopilotToCustom, editor.openFullEditor]
  )

  // Keyboard shortcuts: N = new prompt, / = focus search, Esc = close help modal, ? = open shortcut help
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const isInput = isEditableTarget(e.target)
      if (e.key === "Escape") {
        if (shortcutsHelpOpen) {
          setShortcutsHelpOpen(false)
          return
        }
        return
      }
      if (isInput) return
      if (
        (e.key === "?" || (e.key === "/" && e.shiftKey)) &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        e.preventDefault()
        setShortcutsHelpOpen(true)
        return
      }
      if (
        (e.key === "n" || e.key === "N") &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !editor.fullEditorOpen &&
        !shortcutsHelpOpen
      ) {
        e.preventDefault()
        editor.openFullEditor()
        return
      }
      if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault()
        searchInputRef.current?.focus()
      }
    }
    document.addEventListener("keydown", handler)
    return () => document.removeEventListener("keydown", handler)
  }, [editor.fullEditorOpen, shortcutsHelpOpen, editor.openFullEditor])

  // Clear project filter
  const clearProjectFilter = () => {
    const newParams = new URLSearchParams(searchParams)
    newParams.delete("project")
    setSearchParams(newParams, { replace: true })
  }

  const handleLoadFilterPreset = React.useCallback((preset: FilterPreset) => {
    setCurrentPage(1)
    setTypeFilter(preset.typeFilter as any)
    setSyncFilter(preset.syncFilter as any)
    setUsageFilter(preset.usageFilter || "all")
    setTagFilter(preset.tagFilter)
    setTagMatchMode(preset.tagMatchMode)
    setSavedView(preset.savedView)
  }, [])

  const buildCurrentFilterPreset = React.useCallback(
    () => ({
      typeFilter,
      syncFilter,
      usageFilter,
      tagFilter: [...tagFilter],
      tagMatchMode,
      savedView,
    }),
    [typeFilter, syncFilter, usageFilter, tagFilter, tagMatchMode, savedView]
  )

  const handleSaveFilterPreset = React.useCallback(
    (name: string) => {
      saveFilterPreset(name, buildCurrentFilterPreset())
    },
    [buildCurrentFilterPreset, saveFilterPreset]
  )

  const handleToolbarFilterPresetSave = React.useCallback(
    () => {
      const trimmed = filterPresetName.trim()
      if (!trimmed) return
      if (
        filterPresets.some((preset) => preset.name.toLowerCase() === trimmed.toLowerCase())
      ) {
        notification.warning({
          message: t("managePrompts.filterPresets.duplicateName", {
            defaultValue: "A preset with this name already exists."
          })
        })
        return
      }
      handleSaveFilterPreset(trimmed)
      setFilterPresetName("")
      setFilterPresetSaving(false)
      markHintShown("filter-presets")
      dismissHint("filter-presets")
    },
    [dismissHint, filterPresetName, filterPresets, handleSaveFilterPreset, markHintShown, t]
  )

  const handleCustomPromptTableQueryChange = React.useCallback(
    (patch: Partial<PromptListQueryState>) => {
      const nextPage =
        typeof patch.page === "number" ? patch.page : currentPage
      const nextPageSize =
        typeof patch.pageSize === "number" ? patch.pageSize : resultsPerPage

      if (nextPageSize !== resultsPerPage) {
        setResultsPerPage(nextPageSize)
        setCurrentPage(1)
      } else if (nextPage !== currentPage) {
        setCurrentPage(nextPage)
      }

      if (patch.sort) {
        const rawNextKey = patch.sort.key
        const nextKey: PromptSortKey =
          rawNextKey === "title" || rawNextKey === "modifiedAt"
            ? rawNextKey
            : null
        const nextOrder = patch.sort.order || null
        setPromptSort({
          key: nextOrder ? nextKey : null,
          order: nextOrder
        })
      }
    },
    [currentPage, resultsPerPage]
  )

  const buildPromptRetryTaskById = React.useCallback(
    (id: string): SyncBatchTask | null => {
      if (!isOnline) return null

      const promptRecord = getPromptRecordById(id)
      if (
        !promptRecord ||
        (promptRecord.syncStatus !== "pending" && promptRecord.syncStatus !== "error")
      ) {
        return null
      }

      const plan = buildSyncBatchPlan([
        {
          prompt: {
            id: String(promptRecord.id || id),
            name: promptRecord.name,
            title: promptRecord.title,
            syncStatus: promptRecord.syncStatus,
            sourceSystem: promptRecord.sourceSystem,
            serverId: promptRecord.serverId,
            studioProjectId: promptRecord.studioProjectId
          },
          syncStatus: promptRecord.syncStatus
        }
      ])

      return plan.tasks[0] || null
    },
    [getPromptRecordById, isOnline]
  )

  const canRetryPromptSync = React.useCallback(
    (row: PromptRowVM) => {
      if (sync.batchSyncState.running) return false
      if (
        (row.syncStatus !== "pending" && row.syncStatus !== "error") ||
        row.sourceSystem === "copilot"
      ) {
        return false
      }
      return buildPromptRetryTaskById(row.id) !== null
    },
    [buildPromptRetryTaskById, sync.batchSyncState.running]
  )

  const handleRetryPromptSyncById = React.useCallback(
    (id: string) => {
      if (sync.batchSyncState.running) return
      const task = buildPromptRetryTaskById(id)
      if (!task) return
      void sync.runBatchSync([task])
    },
    [buildPromptRetryTaskById, sync.batchSyncState.running, sync.runBatchSync]
  )

  const handleRetryPromptSync = React.useCallback(
    (row: PromptRowVM) => {
      handleRetryPromptSyncById(row.id)
    },
    [handleRetryPromptSyncById]
  )

  const renderCustomPromptTitleMeta = React.useCallback(
    (row: PromptRowVM) => {
      if (!isCompactViewport) return null
      return (
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <span className="text-[11px] text-text-muted">
            {formatRelativePromptTime(row.updatedAt)}
          </span>
          <Tooltip
            title={
              !isOnline
                ? t("managePrompts.sync.offlineTooltip", {
                    defaultValue:
                      "Sync unavailable (offline). Showing last known status."
                  })
                : undefined
            }
          >
            <span className={!isOnline ? "opacity-60" : undefined}>
              <SyncStatusBadge
                syncStatus={row.syncStatus}
                sourceSystem={row.sourceSystem}
                serverId={row.serverId}
                compact
                onClick={
                  isOnline && row.syncStatus === "conflict"
                    ? () => sync.openConflictResolution(row.id)
                    : undefined
                }
                onRetry={
                  canRetryPromptSync(row)
                    ? () => handleRetryPromptSync(row)
                    : undefined
                }
              />
            </span>
          </Tooltip>
        </div>
      )
    },
    [
      canRetryPromptSync,
      formatRelativePromptTime,
      handleRetryPromptSync,
      isCompactViewport,
      isOnline,
      sync.openConflictResolution,
      t
    ]
  )

  const renderCustomPromptActions = React.useCallback(
    (row: PromptRowVM) => {
      const promptRecord = getPromptRecordById(row.id)
      const actionDisabled = isFireFoxPrivateMode || !promptRecord
      const isRecipe = classifyPromptRecipe(promptRecord).kind === "recipe"
      return (
        <PromptActionsMenu
          promptId={row.id}
          disabled={actionDisabled}
          syncStatus={row.syncStatus}
          serverId={row.serverId}
          studioPromptId={row.serverId}
          inlineUseInChat={true}
          isRecipe={isRecipe}
          onEdit={() => {
            if (!promptRecord) return
            editor.openFullEditor(promptRecord)
          }}
          onDuplicate={() => {
            if (!promptRecord) return
            editor.handleDuplicatePrompt(promptRecord)
          }}
          onUseInChat={() => {
            if (!promptRecord) return
            if (isRecipe) {
              editor.openFullEditor(promptRecord)
              return
            }
            void handleUsePromptInChat(promptRecord)
          }}
          onQuickTest={
            isRecipe
              ? undefined
              : () => {
                  if (!promptRecord) return
                  void handleQuickTest(promptRecord)
                }
          }
          onPromoteToStudio={
            isOnline && promptRecord && !isRecipe
              ? () => {
                  if (row.serverId && promptRecord.studioProjectId) {
                    interactions.setStudioSelectedProjectId(promptRecord.studioProjectId)
                    interactions.setStudioSelectedPromptId(row.serverId as number)
                    interactions.setStudioActiveSubTab("prompts")
                    setSelectedSegment("studio")
                    return
                  }
                  sync.setPromptToSync(promptRecord.id)
                  sync.setProjectSelectorOpen(true)
                }
              : undefined
          }
          onDelete={() => {
            if (!promptRecord) return
            void editor.handleDeletePrompt(promptRecord)
          }}
          onShareLink={
            row.serverId && promptRecord
              ? () => {
                  void copyPromptShareLink(promptRecord)
                }
              : undefined
          }
          onViewHistory={
            promptRecord?.serverLibraryId
              ? () => {
                  setHistorySource("library")
                  setHistoryPromptId(promptRecord.serverLibraryId as number)
                  setHistoryDrawerOpen(true)
                }
              : row.serverId
                ? () => {
                    setHistorySource("studio")
                    setHistoryPromptId(row.serverId as number)
                    setHistoryDrawerOpen(true)
                  }
                : undefined
          }
          onPushToServer={
            isOnline && promptRecord
              ? () => {
                  sync.setPromptToSync(promptRecord.id)
                  sync.setProjectSelectorOpen(true)
                }
              : undefined
          }
          onPullFromServer={
            isOnline && row.serverId && promptRecord
              ? () => {
                  sync.pullFromStudioMutation({
                    serverId: row.serverId as number,
                    localId: promptRecord.id
                  })
                }
              : undefined
          }
          onUnlink={
            isOnline && row.serverId && promptRecord
              ? () => {
                  sync.unlinkPromptMutation(promptRecord.id)
                }
              : undefined
          }
          onResolveConflict={
            isOnline && row.syncStatus === "conflict"
              ? () => {
                  sync.openConflictResolution(row.id)
                }
              : undefined
          }
          onRetrySync={
            canRetryPromptSync(row)
              ? () => {
                  handleRetryPromptSync(row)
                }
              : undefined
          }
        />
      )
    },
    [
      copyPromptShareLink,
      getPromptRecordById,
      editor,
      handleQuickTest,
      handleUsePromptInChat,
      isFireFoxPrivateMode,
      isOnline,
      sync,
      canRetryPromptSync,
      handleRetryPromptSync
    ]
  )

  function customPrompts() {
    const bulkActionTouchClass = isCompactViewport
      ? "min-h-[44px] px-3 py-2"
      : "px-2 py-1"

    return (
      <div data-testid="prompts-custom">
        {/* Project filter banner - shown when filtering by project */}
        {projectFilter && (
          <Alert
            variant="info"
            className="mb-4"
            title={t("managePrompts.projectFilter.active", {
              defaultValue: "Filtering by project"
            })}
          >
            <p>
              {t("managePrompts.projectFilter.description", {
                defaultValue: "Showing prompts linked to Project #{{projectId}}. Clear the filter to see all prompts.",
                projectId: projectFilter
              })}
            </p>
            <div className="mt-2">
              <button
                onClick={clearProjectFilter}
                className="text-sm text-primary hover:underline"
                data-testid="prompts-clear-project-filter"
              >
                {t("managePrompts.projectFilter.clear", { defaultValue: "Show all prompts" })}
              </button>
            </div>
          </Alert>
        )}
        <div className="mb-6 space-y-3">
          {/* Bulk action bar - shown in BOTH Table and Gallery views (ADR-147) */}
          {bulk.selectedRowKeys.length > 0 && (
            <PromptBulkActionBar mode="legacy">
              <span className="text-sm text-primary-text">
                {t("managePrompts.bulk.selected", {
                  defaultValue: "{{count}} selected",
                  count: bulk.selectedRowKeys.length
                })}
              </span>
              <button
                onClick={() => bulk.triggerBulkExport()}
                data-testid="prompts-bulk-export"
                className={`inline-flex items-center gap-1 rounded border border-primary/30 text-sm text-primary-text hover:bg-primary/10 ${bulkActionTouchClass}`}>
                <Download className="size-3" /> {t("managePrompts.bulk.export", { defaultValue: "Export selected" })}
              </button>
              <button
                onClick={() => bulk.setBulkKeywordModalOpen(true)}
                disabled={bulk.isBulkAddingKeyword}
                data-testid="prompts-bulk-add-keyword"
                className={`inline-flex items-center gap-1 rounded border border-primary/30 text-sm text-primary-text hover:bg-primary/10 disabled:opacity-50 ${bulkActionTouchClass}`}>
                {t("managePrompts.bulk.addKeyword", { defaultValue: "Add keyword" })}
              </button>
              <button
                onClick={() =>
                  bulk.bulkToggleFavorite({
                    ids: bulk.selectedRowKeys.map((key) => String(key)),
                    favorite: !bulk.allSelectedAreFavorite
                  })
                }
                disabled={bulk.isBulkFavoriting}
                data-testid="prompts-bulk-toggle-favorite"
                className={`inline-flex items-center gap-1 rounded border border-primary/30 text-sm text-primary hover:bg-primary/10 disabled:opacity-50 ${bulkActionTouchClass}`}>
                {bulk.allSelectedAreFavorite ? (
                  <StarOff className="size-3" />
                ) : (
                  <Star className="size-3" />
                )}
                {bulk.allSelectedAreFavorite
                  ? t("managePrompts.bulk.unfavorite", {
                      defaultValue: "Unfavorite selected"
                    })
                  : t("managePrompts.bulk.favorite", {
                      defaultValue: "Favorite selected"
                    })}
              </button>
              {isOnline && (
                <button
                  onClick={() =>
                    bulk.bulkPushToServer(bulk.selectedRowKeys.map((key) => String(key)))
                  }
                  disabled={bulk.isBulkPushing}
                  data-testid="prompts-bulk-push-server"
                  className={`inline-flex items-center gap-1 rounded border border-primary/30 text-sm text-primary hover:bg-primary/10 disabled:opacity-50 ${bulkActionTouchClass}`}>
                  <Cloud className="size-3" />
                  {t("managePrompts.bulk.pushToServer", {
                    defaultValue: "Push to server"
                  })}
                </button>
              )}
              <button
                onClick={async () => {
                  if (guardPrivateMode()) return
                  const ok = await confirmDanger({
                    title: t("common:confirmTitle", { defaultValue: "Please confirm" }),
                    content: t("managePrompts.bulk.deleteConfirm", {
                      defaultValue: "Are you sure you want to delete {{count}} prompts?",
                      count: bulk.selectedRowKeys.length
                    }),
                    okText: t("common:delete", { defaultValue: "Delete" }),
                    cancelText: t("common:cancel", { defaultValue: "Cancel" })
                  })
                  if (!ok) return
                  bulk.bulkDeletePrompts(bulk.selectedRowKeys as string[])
                }}
                disabled={bulk.isBulkDeleting}
                data-testid="prompts-bulk-delete"
                className={`inline-flex items-center gap-1 rounded border border-danger/30 text-sm text-danger hover:bg-danger/10 disabled:opacity-50 ${bulkActionTouchClass}`}>
                <Trash2 className="size-3" /> {t("managePrompts.bulk.delete", { defaultValue: "Delete selected" })}
              </button>
              <button
                onClick={() => bulk.setSelectedRowKeys([])}
                data-testid="prompts-clear-selection"
                className={`ml-auto inline-flex items-center rounded text-sm text-text-muted hover:text-text ${isCompactViewport ? "min-h-[44px] px-2" : ""}`}>
                {t("common:clearSelection", { defaultValue: "Clear selection" })}
              </button>
            </PromptBulkActionBar>
          )}
          {isOnline && (sync.batchSyncState.running || sync.batchSyncState.failed.length > 0) && (
            <div
              data-testid="prompts-batch-sync-status"
              className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-surface2 p-2"
            >
              {sync.batchSyncState.running ? (
                <span className="text-sm text-text-muted">
                  {t("managePrompts.sync.batchProgress", {
                    defaultValue: "Syncing {{completed}} of {{total}} prompts...",
                    completed: sync.batchSyncState.completed,
                    total: sync.batchSyncState.total
                  })}
                </span>
              ) : (
                <span className="text-sm text-warn">
                  {t("managePrompts.sync.batchFailedCount", {
                    defaultValue:
                      "{{count}} prompt(s) failed in the last batch run. Retry to continue.",
                    count: sync.batchSyncState.failed.length
                  })}
                </span>
              )}
            </div>
          )}
          {isOnline && (
            <div
              data-testid="prompts-collections-panel"
              className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-surface2 p-2"
            >
              <Select
                value={collections.collectionFilter}
                onChange={(value) =>
                  collections.setCollectionFilter(
                    value === "all" ? "all" : Number(value)
                  )
                }
                loading={collections.promptCollectionsStatus === "pending"}
                style={{ minWidth: isCompactViewport ? "100%" : 260 }}
                data-testid="prompts-collection-filter"
                options={[
                  {
                    label: t("managePrompts.collections.filterAll", {
                      defaultValue: "All collections"
                    }),
                    value: "all"
                  },
                  ...collections.promptCollections.map((collection) => ({
                    label: `${collection.name} (${collection.prompt_ids?.length || 0})`,
                    value: collection.collection_id
                  }))
                ]}
              />
              <button
                type="button"
                onClick={() => collections.setCreateCollectionModalOpen(true)}
                data-testid="prompts-collection-create"
                className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-2 text-sm font-medium text-text hover:bg-surface2 focus:outline-none focus:ring-2 focus:ring-focus focus:ring-offset-2"
              >
                <FolderPlus className="size-4" />
                {t("managePrompts.collections.create", {
                  defaultValue: "New collection"
                })}
              </button>
              {collections.selectedCollection && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      setRenameCollectionValue(collections.selectedCollection!.name)
                      setRenameCollectionModalOpen(true)
                    }}
                    disabled={collections.isRenamingPromptCollection}
                    data-testid="prompts-collection-rename"
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-2 text-sm text-text hover:bg-surface disabled:opacity-50"
                  >
                    <Pen className="size-3.5" />
                    {t("common:rename", { defaultValue: "Rename" })}
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      const ok = await confirmDanger({
                        title: t("managePrompts.collections.deleteTitle", {
                          defaultValue: "Delete prompt folder?"
                        }),
                        content: t("managePrompts.collections.deleteConfirm", {
                          defaultValue:
                            'Delete folder "{{name}}"? Prompts inside it will not be deleted.',
                          name: collections.selectedCollection!.name
                        }),
                        okText: t("common:delete", { defaultValue: "Delete" }),
                        cancelText: t("common:cancel", { defaultValue: "Cancel" })
                      })
                      if (ok) {
                        collections.deletePromptCollectionMutation(
                          collections.selectedCollection!.collection_id
                        )
                      }
                    }}
                    disabled={collections.isDeletingPromptCollection}
                    data-testid="prompts-collection-delete"
                    className="inline-flex items-center gap-1 rounded-md border border-danger/30 px-2 py-2 text-sm text-danger hover:bg-danger/10 disabled:opacity-50"
                  >
                    <Trash2 className="size-3.5" />
                    {t("common:delete", { defaultValue: "Delete" })}
                  </button>
                </>
              )}
              {collections.selectedCollection && bulk.selectedRowKeys.length > 0 && (
                <>
                  <button
                    type="button"
                    onClick={() =>
                      collections.addPromptsToCollectionMutation({
                        collection: collections.selectedCollection!,
                        prompts: bulk.selectedPromptRows
                      })
                    }
                    disabled={collections.isAssigningPromptCollection}
                    data-testid="prompts-collection-add-selected"
                    className="inline-flex items-center gap-2 rounded-md border border-primary/40 px-2 py-2 text-sm font-medium text-primary-text hover:bg-primary/10 disabled:opacity-50"
                  >
                    {t("managePrompts.collections.addSelected", {
                      defaultValue: "Add selected to collection"
                    })}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      collections.removePromptsFromCollectionMutation({
                        collection: collections.selectedCollection!,
                        prompts: bulk.selectedPromptRows
                      })
                    }
                    disabled={collections.isRemovingFromCollection}
                    data-testid="prompts-collection-remove-selected"
                    className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-2 text-sm font-medium text-text hover:bg-surface disabled:opacity-50"
                  >
                    {t("managePrompts.collections.removeSelected", {
                      defaultValue: "Remove selected"
                    })}
                  </button>
                </>
              )}
            </div>
          )}
          <PromptListToolbar
            mode="legacy"
            className="flex flex-wrap items-start justify-between gap-3 sm:items-center"
          >
            {/* Left: Action buttons */}
            <div className="flex flex-wrap items-center gap-2">
              <Tooltip title={t("managePrompts.newPromptHint", { defaultValue: "New prompt (N)" })}>
              <button
                onClick={() => editor.openFullEditor()}
                data-testid="prompts-add"
                className="inline-flex min-h-9 items-center rounded-md border border-transparent bg-primary px-3 py-2 text-sm font-medium leading-4 text-primary-foreground shadow-sm hover:bg-primaryStrong focus:outline-none focus:ring-2 focus:ring-focus focus:ring-offset-2 disabled:opacity-50">
                {t("managePrompts.newPromptBtn", { defaultValue: "New prompt" })}
              </button>
              </Tooltip>
              <div className="inline-flex items-center rounded-md border border-border overflow-hidden">
                <button
                  onClick={() => importExport.triggerExport()}
                  data-testid="prompts-export"
                  aria-label={t("managePrompts.exportLabel", { defaultValue: "Export prompts" })}
                  className="inline-flex items-center gap-2 px-2 py-2 text-md font-medium leading-4 text-text hover:bg-surface2">
                  <Download className="size-4" /> {t("managePrompts.export", { defaultValue: "Export" })}
                </button>
                <Select
                  value={importExport.exportFormat}
                  onChange={(v) => importExport.setExportFormat(v as "json" | "csv" | "markdown")}
                  data-testid="prompts-export-format"
                  options={[
                    { label: "JSON", value: "json" },
                    { label: "CSV", value: "csv" },
                    { label: "Markdown", value: "markdown" }
                  ]}
                  variant="borderless"
                  style={{ width: 120 }}
                  popupMatchSelectWidth={false}
                />
              </div>
              {isOnline &&
                (localSyncBatchPlan.tasks.length > 0 ||
                  sync.batchSyncState.failed.length > 0 ||
                  sync.batchSyncState.running) && (
                  <Tooltip
                    title={
                      localSyncBatchPlan.skippedConflicts > 0
                        ? t("managePrompts.sync.batchConflictHint", {
                            defaultValue:
                              "{{count}} conflict prompt(s) require manual resolution.",
                            count: localSyncBatchPlan.skippedConflicts
                          })
                        : undefined
                    }
                  >
                    <button
                      type="button"
                      onClick={sync.handleBatchSyncAction}
                      data-testid="prompts-sync-all"
                      className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-2 text-md font-medium leading-4 text-text hover:bg-surface2 disabled:opacity-50"
                    >
                      <Cloud className="size-4" />
                      {sync.batchSyncState.running
                        ? t("managePrompts.sync.batchCancel", {
                            defaultValue: "Cancel sync"
                          })
                        : sync.batchSyncState.failed.length > 0
                          ? t("managePrompts.sync.batchRetryFailed", {
                              defaultValue: "Retry failed ({{count}})",
                              count: sync.batchSyncState.failed.length
                            })
                          : t("managePrompts.sync.batchSyncAll", {
                              defaultValue: "Sync all"
                            })}
                    </button>
                  </Tooltip>
                )}
              {/* Import controls grouped together */}
              <div className="inline-flex items-center rounded-md border border-border overflow-hidden">
                <button
                  onClick={() => {
                    if (guardPrivateMode()) return
                    importExport.fileInputRef.current?.click()
                  }}
                  data-testid="prompts-import"
                  className="inline-flex items-center gap-2 px-2 py-2 text-md font-medium leading-4 text-text hover:bg-surface2">
                  <UploadCloud className="size-4" /> {t("managePrompts.import", { defaultValue: "Import" })}
                </button>
                <Select
                  value={importExport.importMode}
                  onChange={(v) => importExport.setImportMode(v as any)}
                  data-testid="prompts-import-mode"
                  options={[
                    { label: t("managePrompts.importMode.merge", { defaultValue: "Merge" }), value: "merge" },
                    { label: t("managePrompts.importMode.replaceWithBackup", { defaultValue: "Replace (backup)" }), value: "replace" }
                  ]}
                  variant="borderless"
                  style={{ width: 130 }}
                  popupMatchSelectWidth={false}
                />
              </div>
              <Tooltip
                title={t("managePrompts.shortcuts.openHint", {
                  defaultValue: "Keyboard shortcuts (?)"
                })}
              >
                <button
                  type="button"
                  onClick={() => setShortcutsHelpOpen(true)}
                  data-testid="prompts-shortcuts-help-button"
                  aria-label={t("managePrompts.shortcuts.openLabel", {
                    defaultValue: "Open keyboard shortcuts"
                  })}
                  className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-2 text-md font-medium leading-4 text-text hover:bg-surface2 focus:outline-none focus:ring-2 focus:ring-focus focus:ring-offset-2"
                >
                  <Keyboard className="size-4" aria-hidden="true" />
                  {t("managePrompts.shortcuts.openButton", {
                    defaultValue: "Shortcuts"
                  })}
                </button>
              </Tooltip>
              <input
                ref={importExport.fileInputRef}
                type="file"
                accept="application/json"
                className="hidden"
                data-testid="prompts-import-file"
                aria-label={t("managePrompts.importFileLabel", { defaultValue: "Import prompts file" })}
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) importExport.handleImportFile(file)
                  e.currentTarget.value = ""
                }}
              />
            </div>
            {/* Right: Search, Filters Drawer (compact/collapsed), View toggle & Presets */}
            <div className="flex w-full flex-wrap items-stretch gap-2 sm:w-auto sm:items-center sm:justify-end">
              <div
                data-testid="prompts-search-control"
                className="w-full sm:w-auto"
              >
                <Input
                  ref={searchInputRef}
                  allowClear
                  placeholder={t("managePrompts.searchWithScope", { defaultValue: "Search name, content, keywords..." })}
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  data-testid="prompts-search"
                  aria-label={t("managePrompts.search", { defaultValue: "Search prompts..." })}
                  suffix={<kbd className="rounded border border-border px-1 text-xs text-text-subtle">/</kbd>}
                  style={{ width: isCompactViewport ? "100%" : 260 }}
                />
              </div>
              {(isCompactViewport || sidebarCollapsed) && selectedSegment === "custom" && (
                <button
                  type="button"
                  onClick={() => setMobileFiltersOpen(true)}
                  data-testid="prompts-filters-drawer-trigger"
                  className="inline-flex min-h-9 w-full items-center justify-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm font-medium text-text hover:bg-surface2 sm:w-auto"
                >
                  <SlidersHorizontal className="size-4" aria-hidden="true" />
                  <span>
                    {t("managePrompts.filters.button", { defaultValue: "Filters" })}
                  </span>
                  {activeFilterCount > 0 && (
                    <span className="rounded-full bg-primary/15 px-1.5 py-0.5 text-xs font-semibold text-primary-text">
                      {activeFilterCount}
                    </span>
                  )}
                </button>
              )}
              {selectedSegment === "custom" && (
                <div className="w-full sm:w-auto">
                  <Segmented
                    value={viewMode}
                    onChange={(value) =>
                      setViewMode(value as PromptViewMode)
                    }
                    size="small"
                    data-testid="prompts-view-mode"
                    aria-label="View mode"
                    options={[
                      {
                        value: "table",
                        icon: <List className="h-3.5 w-3.5" />,
                        label: "Table"
                      },
                      {
                        value: "gallery",
                        icon: <LayoutGrid className="h-3.5 w-3.5" />,
                        label: "Gallery"
                      }
                    ]}
                  />
                </div>
              )}
              {viewMode === "gallery" && selectedSegment === "custom" && (
                <div className="w-full sm:w-auto">
                  <Segmented
                    value={galleryDensity}
                    onChange={(value) =>
                      setGalleryDensity(value as PromptGalleryDensity)
                    }
                    size="small"
                    data-testid="prompts-gallery-density"
                    aria-label="Gallery density"
                    options={[
                      { value: "rich", label: "Rich" },
                      { value: "compact", label: "Compact" }
                    ]}
                  />
                </div>
              )}
              {(viewMode === "table" || selectedSegment !== "custom") && (
                <div className="w-full sm:w-auto">
                  <Segmented
                    value={tableDensity}
                    onChange={(value) =>
                      setTableDensity(value as PromptTableDensity)
                    }
                    size="small"
                    data-testid="prompts-table-density"
                    aria-label={t("managePrompts.tableDensity.label", {
                      defaultValue: "Table density"
                    })}
                    options={[
                      {
                        value: "comfortable",
                        label: t("managePrompts.tableDensity.comfortable", {
                          defaultValue: "Comfortable"
                        })
                      },
                      {
                        value: "compact",
                        label: t("managePrompts.tableDensity.compact", {
                          defaultValue: "Compact"
                        })
                      },
                      {
                        value: "dense",
                        label: t("managePrompts.tableDensity.dense", {
                          defaultValue: "Dense"
                        })
                      }
                    ]}
                  />
                </div>
              )}
              {selectedSegment === "custom" && (
                <div
                  className="w-full sm:w-auto"
                  data-testid="prompts-filter-preset-toolbar"
                >
                  {filterPresetSaving ? (
                    <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
                      <Input
                        autoFocus
                        value={filterPresetName}
                        onChange={(event) => setFilterPresetName(event.target.value)}
                        onPressEnter={handleToolbarFilterPresetSave}
                        placeholder={t("managePrompts.filterPresets.namePlaceholder", {
                          defaultValue: "Preset name"
                        })}
                        aria-label={t("managePrompts.filterPresets.nameLabel", {
                          defaultValue: "Filter preset name"
                        })}
                        data-testid="prompts-filter-preset-toolbar-name"
                        style={{ width: isCompactViewport ? "100%" : 160 }}
                        maxLength={50}
                      />
                      <button
                        type="button"
                        onClick={handleToolbarFilterPresetSave}
                        disabled={!filterPresetName.trim()}
                        data-testid="prompts-filter-preset-toolbar-confirm"
                        className="inline-flex min-h-8 items-center gap-1.5 rounded-md border border-primary/40 px-2 py-1.5 text-sm font-medium text-primary hover:bg-primary/10 disabled:opacity-50"
                      >
                        <BookmarkPlus className="size-4" aria-hidden="true" />
                        {t("common:save", { defaultValue: "Save" })}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setFilterPresetSaving(false)
                          setFilterPresetName("")
                        }}
                        aria-label={t("common:cancel", { defaultValue: "Cancel" })}
                        data-testid="prompts-filter-preset-toolbar-cancel"
                        className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md border border-border text-text-muted hover:bg-surface2 hover:text-text"
                      >
                        <X className="size-4" aria-hidden="true" />
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setFilterPresetSaving(true)}
                      data-testid="prompts-filter-preset-save-toolbar"
                      className="inline-flex min-h-8 w-full items-center justify-center gap-1.5 rounded-md border border-border px-2 py-1.5 text-sm font-medium text-text hover:bg-surface2 sm:w-auto"
                    >
                      <BookmarkPlus className="size-4" aria-hidden="true" />
                      {t("managePrompts.filterPresets.saveFilters", {
                        defaultValue: "Save filters"
                      })}
                    </button>
                  )}
                </div>
              )}
            </div>
          </PromptListToolbar>
          {activeFilterCount > 0 && (
            <div
              className="flex flex-wrap items-center gap-1.5 text-xs"
              data-testid="prompts-active-filters"
            >
              <span className="font-medium text-text-muted">
                {t("managePrompts.filters.activeLabel", { defaultValue: "Active filters:" })}
              </span>
              {savedView !== "all" && (
                <Tag closable onClose={() => setSavedView("all")}>
                  {t("managePrompts.filters.viewChip", { defaultValue: "View: {{view}}", view: savedView })}
                </Tag>
              )}
              {typeFilter !== "all" && (
                <Tag closable onClose={() => setTypeFilter("all")}>
                  {t("managePrompts.filters.typeChip", { defaultValue: "Type: {{type}}", type: typeFilter })}
                </Tag>
              )}
              {syncFilter !== "all" && (
                <Tag closable onClose={() => setSyncFilter("all")}>
                  {t("managePrompts.filters.syncChip", { defaultValue: "Sync: {{sync}}", sync: syncFilter })}
                </Tag>
              )}
              {usageFilter !== "all" && (
                <Tag closable onClose={() => setUsageFilter("all")}>
                  {t("managePrompts.filters.usageChip", { defaultValue: "Usage: {{usage}}", usage: usageFilter })}
                </Tag>
              )}
              {tagFilter.map((tag) => (
                <Tag
                  key={tag}
                  closable
                  onClose={() => setTagFilter((prev) => prev.filter((item) => item !== tag))}
                >
                  #{tag}
                </Tag>
              ))}
              <button
                type="button"
                onClick={resetAllFilters}
                data-testid="prompts-clear-all-filters"
                className="ml-1 text-xs font-medium text-primary-text hover:underline"
              >
                {t("managePrompts.filters.clearAll", { defaultValue: "Clear all" })}
              </button>
            </div>
          )}
        </div>

        {filterPresets.length > 0 && (
          <div
            className="mb-3 flex flex-wrap items-center gap-2"
            data-testid="prompts-filter-preset-chips"
          >
            <span className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              {t("managePrompts.filterPresets.quickLabel", {
                defaultValue: "Filter presets"
              })}
            </span>
            {filterPresets.slice(0, 5).map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => handleLoadFilterPreset(preset)}
                className="inline-flex min-h-8 items-center gap-1.5 rounded-full border border-border bg-bg px-2.5 py-1 text-sm text-text-muted hover:border-primary/40 hover:bg-primary/10 hover:text-primary"
                data-testid={`prompts-filter-preset-chip-${preset.id}`}
              >
                <Bookmark className="size-3.5" aria-hidden="true" />
                {preset.name}
              </button>
            ))}
            {filterPresets.length > 5 && (
              <span className="text-xs text-text-muted">
                +{filterPresets.length - 5}
              </span>
            )}
          </div>
        )}

        {customPromptsLoading && <Skeleton paragraph={{ rows: 8 }} />}

        {status === "success" && Array.isArray(data) && data.length === 0 && (
          <>
            <FeatureEmptyState
              title={t("settings:managePrompts.emptyTitle", {
                defaultValue: "No custom prompts yet"
              })}
              description={t("settings:managePrompts.emptyDescription", {
                defaultValue:
                  "Create reusable prompts for recurring tasks, workflows, and team conventions."
              })}
              examples={[
                t("settings:managePrompts.emptyExample1", {
                  defaultValue:
                    "Save your favorite system prompt for summaries, explanations, or translations."
                }),
                t("settings:managePrompts.emptyExample2", {
                  defaultValue:
                    "Create quick prompts for common actions like drafting emails or refining notes."
                })
              ]}
              primaryActionLabel={t("settings:managePrompts.emptyPrimaryCta", {
                defaultValue: "Create prompt"
              })}
              onPrimaryAction={() => editor.openFullEditor()}
            />
            <div className="mt-6">
              <h3 className="mb-3 text-sm font-medium text-text-muted">
                Or start with a template
              </h3>
              <Suspense fallback={null}>
                <PromptStarterCards
                  onUse={(starter) => editor.openFullEditor(starter)}
                />
              </Suspense>
            </div>
          </>
        )}

        {status === "success" && Array.isArray(data) && data.length >= 5 && shouldShowHint("keyboard-shortcuts") && (
          <Suspense fallback={null}>
            <ContextualHint
              id="keyboard-shortcuts"
              message="Press Enter to preview, E to edit, or ? for all keyboard shortcuts."
              visible={true}
              onDismiss={dismissHint}
              onShown={markHintShown}
            />
          </Suspense>
        )}

        {filterChangeCount >= 3 && shouldShowHint("filter-presets") && (
          <Suspense fallback={null}>
            <ContextualHint
              id="filter-presets"
              message={t("managePrompts.filterPresets.hint", {
                defaultValue:
                  "Save this filter combination as a preset to reuse it later."
              })}
              visible={true}
              onDismiss={dismissHint}
              onShown={markHintShown}
            />
          </Suspense>
        )}

        {status === "success" && Array.isArray(data) && data.length > 0 && viewMode === "table" && (
          <PromptListTable
            rows={customPromptRows}
            total={tableTotal}
            loading={customPromptsLoading}
            isOnline={isOnline}
            isCompactViewport={isCompactViewport}
            query={customPromptTableQuery}
            selectedIds={bulk.selectedRowKeys.map((key) => String(key))}
            onQueryChange={handleCustomPromptTableQueryChange}
            onSelectionChange={(ids) => bulk.setSelectedRowKeys(ids)}
            onRowOpen={handleOpenCustomPrompt}
            onEdit={editor.handleEditPromptById}
            onToggleFavorite={editor.handleTogglePromptFavorite}
            onOpenConflictResolution={sync.openConflictResolution}
            canRetrySync={canRetryPromptSync}
            onRetrySync={handleRetryPromptSyncById}
            renderActions={renderCustomPromptActions}
            renderTitleMeta={renderCustomPromptTitleMeta}
            favoriteButtonTestId={(row) => `prompt-favorite-${row.id}`}
            formatRelativeTime={formatRelativePromptTime}
            selectionDisabled={isFireFoxPrivateMode}
            columnLabels={{
              title: t("managePrompts.columns.title"),
              preview: t("managePrompts.columns.prompt"),
              tags: t("managePrompts.tags.label", {
                defaultValue: "Keywords"
              }),
              updated: t("managePrompts.columns.modified", {
                defaultValue: "Updated"
              }),
              lastUsed: t("managePrompts.columns.lastUsed", {
                defaultValue: "Last used"
              }),
              status: t("managePrompts.columns.sync", {
                defaultValue: "Sync"
              }),
              actions: t("managePrompts.columns.actions"),
              author: t("managePrompts.form.author.label", {
                defaultValue: "Author"
              }),
              system: t("managePrompts.form.systemPrompt.shortLabel", {
                defaultValue: "System"
              }),
              user: t("managePrompts.form.userPrompt.shortLabel", {
                defaultValue: "User"
              }),
              unknown: t("common:unknown", {
                defaultValue: "Unknown"
              }),
              offlineStatus: t("managePrompts.sync.offlineTooltip", {
                defaultValue:
                  "Sync unavailable (offline). Showing last known status."
              }),
                edit: t("managePrompts.tooltip.edit"),
                recipe: t("managePrompts.recipe.badge", {
                  defaultValue: "Recipe"
                }),
                recipeSystem: t("managePrompts.recipe.targetSystem", {
                  defaultValue: "System"
                }),
                recipeUser: t("managePrompts.recipe.targetUser", {
                  defaultValue: "User"
                })
            }}
            paginationShowTotal={(total, range) =>
              t("managePrompts.pagination.summary", {
                defaultValue: "{{start}}-{{end}} of {{total}} prompts",
                start: range[0],
                end: range[1],
                total
              })
            }
            tableDensity={tableDensity}
          />
        )}

        {status === "success" && Array.isArray(data) && data.length > 0 && viewMode === "gallery" && (
          <div className="space-y-4" data-testid="prompts-gallery-view">
            <div className={`grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 ${
              galleryDensity === "compact" ? "gap-3" : "gap-4"
            }`}>
              <Suspense fallback={null}>
                {customPromptRows.map((prompt) => {
                  const isSelected = bulk.selectedRowKeys.includes(prompt.id)
                  return (
                    <PromptGalleryCard
                      key={prompt.id}
                      prompt={prompt}
                      onClick={() => handleOpenCustomPrompt(prompt.id)}
                      density={galleryDensity}
                      selected={isSelected}
                      selectionDisabled={isFireFoxPrivateMode}
                      onToggleSelect={(next) => {
                        bulk.setSelectedRowKeys((prev) =>
                          next
                            ? Array.from(new Set([...prev, prompt.id]))
                            : prev.filter((k) => k !== prompt.id)
                        )
                      }}
                      isOnline={isOnline}
                      onOpenConflictResolution={() =>
                        sync.openConflictResolution(prompt.id)
                      }
                      onRetrySync={
                        canRetryPromptSync(prompt)
                          ? () => handleRetryPromptSyncById(prompt.id)
                          : undefined
                      }
                      onToggleFavorite={(next) => editor.handleTogglePromptFavorite(prompt.id, next)}
                      renderActions={() => renderCustomPromptActions(prompt)}
                    />
                  )
                })}
              </Suspense>
            </div>
            {tableTotal > resultsPerPage && (
              <div className="flex justify-end">
                <Pagination
                  current={currentPage}
                  pageSize={resultsPerPage}
                  total={tableTotal}
                  showSizeChanger
                  pageSizeOptions={["10", "20", "50", "100"]}
                  onChange={(page, pageSize) => {
                    if (pageSize !== resultsPerPage) {
                      setResultsPerPage(pageSize)
                      setCurrentPage(1)
                    } else {
                      setCurrentPage(page)
                    }
                  }}
                  showTotal={(total, range) =>
                    t("managePrompts.pagination.summary", {
                      defaultValue: "{{start}}-{{end}} of {{total}} prompts",
                      start: range[0],
                      end: range[1],
                      total
                    })
                  }
                />
              </div>
            )}
          </div>
        )}
      </div>
    )
  }

  function copilotPrompts() {
    const dismissCopilotHelp = () => {
      setCopilotHelpDismissed(true)
      try {
        window.localStorage.setItem(PROMPTS_COPILOT_HELP_STORAGE_KEY, "true")
      } catch {
        // Ignore storage failures in restricted browser modes.
      }
    }

    return (
      <div className="space-y-4">
        {!copilotHelpDismissed && (
          <div
            className="flex items-start gap-3 rounded-md border border-primary/20 bg-primary/5 p-3 text-sm text-text"
            data-testid="prompts-copilot-help"
          >
            <div className="min-w-0 flex-1">
              <p className="font-semibold">
                {t("managePrompts.copilotHelp.title", {
                  defaultValue: "Copilot prompts"
                })}
              </p>
              <p className="mt-1 text-text-muted">
                {t("managePrompts.copilotHelp.description", {
                  defaultValue:
                    "Copilot prompts are browser-local quick-action templates (summary, translate, explain, and custom actions). Edit them directly—even offline—or copy one to Custom."
                })}
              </p>
            </div>
            <button
              type="button"
              onClick={dismissCopilotHelp}
              aria-label={t("common:dismiss", { defaultValue: "Dismiss" })}
              data-testid="prompts-copilot-help-dismiss"
              className="shrink-0 rounded p-1 text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus:ring-2 focus:ring-focus"
            >
              <X className="size-4" aria-hidden="true" />
            </button>
          </div>
        )}

        {copilotStatus === "pending" && <Skeleton paragraph={{ rows: 8 }} />}

        {copilotStatus === "success" && Array.isArray(copilotData) && copilotData.length === 0 && (
          <FeatureEmptyState
            title={t("managePrompts.copilotEmptyTitle", {
              defaultValue: "No Copilot prompts available"
            })}
            description={t("managePrompts.copilotEmptyDescription", {
              defaultValue:
                "Copilot prompts are predefined templates provided by your tldw server."
            })}
            examples={[
              t("managePrompts.copilotEmptyExample1", {
                defaultValue:
                  "Check your server version or configuration if you expect Copilot prompts to be available."
              }),
              t("managePrompts.copilotEmptyExample2", {
                defaultValue:
                  "After updating your server, reload the extension and return to this tab."
              })
            ]}
            primaryActionLabel={t("settings:healthSummary.diagnostics", {
              defaultValue: "Open Diagnostics"
            })}
            onPrimaryAction={() => navigate("/settings/health")}
          />
        )}

        {copilotStatus === "success" && Array.isArray(copilotData) && copilotData.length > 0 && (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <Input
                value={copilotSearchText}
                onChange={(event) => setCopilotSearchText(event.target.value)}
                allowClear
                placeholder={t("managePrompts.copilot.search.placeholder", {
                  defaultValue: "Search copilot prompts..."
                })}
                style={{ width: 260 }}
                data-testid="copilot-search"
              />
              <Select
                value={copilotKeyFilter}
                onChange={(value) => setCopilotKeyFilter(value)}
                options={[
                  {
                    label: t("managePrompts.copilot.filter.all", {
                      defaultValue: "All prompt types"
                    }),
                    value: "all"
                  },
                  ...copilotPromptKeyOptions
                ]}
                style={{ width: 200 }}
                data-testid="copilot-key-filter"
              />
            </div>

            {filteredCopilotData.length === 0 ? (
              <div className="rounded-md border border-border p-4 text-sm text-text-muted">
                {t("managePrompts.copilot.search.empty", {
                  defaultValue: "No copilot prompts match the current filters."
                })}
              </div>
            ) : (
              <Table
                className={`prompts-table prompts-table-density-${tableDensity}`}
                size={tableDensity === "comfortable" ? "middle" : "small"}
                columns={[
                  {
                    title: t("managePrompts.columns.title"),
                    dataIndex: "key",
                    key: "key",
                    render: (content) => (
                      <span className="line-clamp-1">
                        <Tag color={tagColors[content || "default"]}>
                          {t(`common:copilot.${content}`)}
                        </Tag>
                      </span>
                    )
                  },
                  {
                    title: t("managePrompts.columns.prompt"),
                    dataIndex: "prompt",
                    key: "prompt",
                    render: (content) => <span className="line-clamp-1">{content}</span>
                  },
                  {
                    render: (_, record) => (
                      <div className="flex items-center gap-1">
                        <Tooltip title={t("managePrompts.tooltip.edit")}>
                          <button
                            type="button"
                            aria-label={t("managePrompts.tooltip.edit")}
                            onClick={() => {
                              setEditCopilotId(record.key)
                              editCopilotForm.setFieldsValue(record)
                              setOpenCopilotEdit(true)
                            }}
                            data-testid={`copilot-action-edit-${record.key}`}
                            className="inline-flex min-h-8 min-w-8 items-center justify-center rounded p-2 text-text-muted hover:bg-bg-muted/70 focus:outline-none focus:ring-2 focus:ring-primary"
                          >
                            <Pen className="size-4" />
                          </button>
                        </Tooltip>
                        <Tooltip
                          title={t("managePrompts.copilot.copyToCustom.button", {
                            defaultValue: "Copy to Custom"
                          })}
                        >
                          <button
                            type="button"
                            aria-label={t("managePrompts.copilot.copyToCustom.button", {
                              defaultValue: "Copy to Custom"
                            })}
                            onClick={() => handleCopyCopilotToCustom(record)}
                            data-testid={`copilot-action-copy-custom-${record.key}`}
                            className="inline-flex min-h-8 min-w-8 items-center justify-center rounded p-2 text-text-muted hover:bg-bg-muted/70 focus:outline-none focus:ring-2 focus:ring-primary"
                          >
                            <Copy className="size-4" />
                          </button>
                        </Tooltip>
                        <Tooltip
                          title={t("managePrompts.copilot.copyToClipboard.button", {
                            defaultValue: "Copy to clipboard"
                          })}
                        >
                          <button
                            type="button"
                            aria-label={t("managePrompts.copilot.copyToClipboard.button", {
                              defaultValue: "Copy to clipboard"
                            })}
                            onClick={() => {
                              void copyCopilotPromptToClipboard(record)
                            }}
                            data-testid={`copilot-action-copy-clipboard-${record.key}`}
                            className="inline-flex min-h-8 min-w-8 items-center justify-center rounded p-2 text-text-muted hover:bg-bg-muted/70 focus:outline-none focus:ring-2 focus:ring-primary"
                          >
                            <Clipboard className="size-4" />
                          </button>
                        </Tooltip>
                      </div>
                    )
                  }
                ]}
                dataSource={filteredCopilotData}
                rowKey={(record) => record.key}
              />
            )}
          </>
        )}
      </div>
    )
  }

  function trashPrompts() {
    const trashCount = Array.isArray(trashData) ? trashData.length : 0
    const filteredTrashCount = filteredTrashData.length

    const formatDeletedAt = (timestamp: number | null | undefined) => {
      if (!timestamp) return ""
      const date = new Date(timestamp)
      const now = new Date()
      const diffMs = now.getTime() - date.getTime()
      const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24))
      if (diffDays === 0) return t("managePrompts.trash.today", { defaultValue: "Today" })
      if (diffDays === 1) return t("managePrompts.trash.yesterday", { defaultValue: "Yesterday" })
      if (diffDays < 7) return t("managePrompts.trash.daysAgo", { defaultValue: "{{count}} days ago", count: diffDays })
      return date.toLocaleDateString()
    }

    return (
      <div data-testid="prompts-trash">
        <div className="mb-6">
          {trashCount > 0 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between p-3 bg-warn/10 rounded-md border border-warn/30">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="size-4 text-warn" />
                  <span className="text-sm">
                    {t("managePrompts.trash.autoDeleteWarning", {
                      defaultValue: "Prompts in trash are automatically deleted after 30 days."
                    })}
                  </span>
                </div>
                <button
                  onClick={openEmptyTrashConfirm}
                  disabled={editor.isEmptyingTrash}
                  className="inline-flex items-center gap-1 px-2 py-1 text-sm rounded border border-danger/30 text-danger hover:bg-danger/10 disabled:opacity-50">
                  <Trash2 className="size-3" />
                  {t("managePrompts.trash.emptyTrash", { defaultValue: "Empty Trash" })}
                </button>
              </div>

              <Input
                value={trashSearchText}
                onChange={(event) => setTrashSearchText(event.target.value)}
                allowClear
                placeholder={t("managePrompts.trash.searchPlaceholder", {
                  defaultValue: "Search deleted prompts..."
                })}
                style={{ width: 320, maxWidth: "100%" }}
                data-testid="prompts-trash-search"
              />

              {bulk.trashSelectedRowKeys.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 p-2 rounded-md border border-primary/20 bg-primary/5">
                  <span className="text-sm font-medium text-text">
                    {t("managePrompts.bulk.selectedCount", {
                      defaultValue: "{{count}} selected",
                      count: bulk.trashSelectedRowKeys.length
                    })}
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      data-testid="prompts-trash-bulk-restore"
                      onClick={() =>
                        bulk.bulkRestorePrompts(
                          bulk.trashSelectedRowKeys.map((key) => String(key))
                        )
                      }
                      disabled={bulk.isBulkRestoring}
                      className="inline-flex min-h-8 items-center gap-1 rounded border border-primary/30 px-3 py-1.5 text-sm text-primary-text hover:bg-primary/10 disabled:opacity-50"
                    >
                      <Undo2 className="size-3.5" />
                      {t("managePrompts.trash.restoreSelected", {
                        defaultValue: "Restore selected"
                      })}
                    </button>
                    <button
                      type="button"
                      data-testid="prompts-trash-bulk-delete"
                      onClick={async () => {
                        const ids = bulk.trashSelectedRowKeys.map((key) => String(key))
                        const ok = await confirmDanger({
                          title: t("managePrompts.trash.bulkPermanentDeleteTitle", {
                            defaultValue: "Delete selected permanently?"
                          }),
                          content: t("managePrompts.trash.bulkPermanentDeleteContent", {
                            defaultValue:
                              "Permanently delete {{count}} selected prompt(s)? This cannot be undone.",
                            count: ids.length
                          }),
                          okText: t("common:delete", { defaultValue: "Delete" }),
                          cancelText: t("common:cancel", { defaultValue: "Cancel" })
                        })
                        if (!ok) return
                        const results = await Promise.allSettled(
                          ids.map((id) => editor.permanentDeletePromptAsync(id))
                        )
                        const failedIds = ids.filter(
                          (_, idx) => results[idx].status === "rejected"
                        )
                        bulk.setTrashSelectedRowKeys(failedIds)
                      }}
                      className="inline-flex min-h-8 items-center gap-1 rounded border border-danger/30 px-3 py-1.5 text-sm text-danger hover:bg-danger/10"
                    >
                      <Trash2 className="size-3.5" />
                      {t("managePrompts.trash.deleteSelectedPermanently", {
                        defaultValue: "Delete permanently"
                      })}
                    </button>
                    <button
                      type="button"
                      data-testid="prompts-trash-clear-selection"
                      onClick={() => bulk.setTrashSelectedRowKeys([])}
                      className="inline-flex min-h-8 items-center rounded px-2 py-1 text-sm text-text-muted hover:text-text"
                    >
                      {t("common:clearSelection", { defaultValue: "Clear selection" })}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {trashStatus === "pending" && <Skeleton paragraph={{ rows: 8 }} />}

        {trashStatus === "success" && trashCount === 0 && (
          <FeatureEmptyState
            title={t("managePrompts.trash.emptyTitle", { defaultValue: "Trash is empty" })}
            description={t("managePrompts.trash.emptyDescription", {
              defaultValue: "Deleted prompts will appear here for 30 days before being permanently removed."
            })}
            examples={[
              t("managePrompts.trash.emptyExample1", {
                defaultValue: "You can restore deleted prompts at any time while they're in the trash."
              })
            ]}
          />
        )}

        {trashStatus === "success" && trashCount > 0 && (
          <>
            {filteredTrashCount === 0 ? (
              <div className="rounded-md border border-border p-4 text-sm text-text-muted">
                {t("managePrompts.trash.searchEmpty", {
                  defaultValue: "No deleted prompts match your search."
                })}
              </div>
            ) : (
              <Table
                className={`prompts-table prompts-table-density-${tableDensity}`}
                size={tableDensity === "comfortable" ? "middle" : "small"}
                scroll={{ x: "max-content" }}
                data-testid="prompts-trash-table"
                columns={[
                  {
                    title: t("managePrompts.columns.title"),
                    dataIndex: "title",
                    key: "title",
                    render: (_: any, record: any) => (
                      <div className="flex max-w-64 flex-col">
                        <span className="line-clamp-1 font-medium text-text">
                          {record?.name || record?.title}
                        </span>
                        {record?.author && (
                          <span className="text-xs text-text-muted">
                            {t("managePrompts.form.author.label", { defaultValue: "Author" })}: {record.author}
                          </span>
                        )}
                      </div>
                    )
                  },
                  {
                    title: t("managePrompts.columns.prompt", {
                      defaultValue: "Prompt"
                    }),
                    key: "contentPreview",
                    render: (_: any, record: any) => {
                      const { systemText, userText } = getPromptTexts(record)
                      const preview = (
                        userText ||
                        systemText ||
                        (typeof record?.content === "string" ? record.content : "")
                      ).trim()

                      if (!preview) {
                        return (
                          <span className="text-xs text-text-muted">
                            {t("managePrompts.trash.noPreview", {
                              defaultValue: "No content preview"
                            })}
                          </span>
                        )
                      }

                      return (
                        <Tooltip title={preview}>
                          <span className="line-clamp-2 max-w-[26rem] text-sm">
                            {preview}
                          </span>
                        </Tooltip>
                      )
                    }
                  },
                  {
                    title: t("managePrompts.trash.deletedAt", { defaultValue: "Deleted" }),
                    key: "deletedAt",
                    width: 140,
                    render: (_: any, record: any) => (
                      <span className="text-sm text-text-muted">
                        {formatDeletedAt(record.deletedAt)}
                      </span>
                    )
                  },
                  {
                    title: t("managePrompts.trash.remaining", {
                      defaultValue: "Remaining"
                    }),
                    key: "remaining",
                    width: 140,
                    render: (_: any, record: any) => {
                      const remainingDays = getTrashDaysRemaining(record.deletedAt)
                      const severity = getTrashRemainingSeverity(remainingDays)
                      const className =
                        severity === "danger"
                          ? "text-danger"
                          : severity === "warning"
                            ? "text-warn"
                            : "text-text-muted"
                      const label =
                        remainingDays <= 0
                          ? t("managePrompts.trash.remainingExpired", {
                              defaultValue: "Due now"
                            })
                          : `${remainingDays} ${
                              remainingDays === 1
                                ? t("managePrompts.trash.dayLeft", { defaultValue: "day left" })
                                : t("managePrompts.trash.daysLeft", { defaultValue: "days left" })
                            }`

                      return (
                        <span
                          className={`text-sm ${className}`}
                          data-testid={`prompts-trash-remaining-${record.id}`}
                        >
                          {label}
                        </span>
                      )
                    }
                  },
                  {
                    title: t("managePrompts.columns.actions"),
                    width: 160,
                    render: (_: any, record: any) => (
                      <div className="flex items-center gap-2">
                        <Tooltip title={t("managePrompts.trash.restore", { defaultValue: "Restore" })}>
                          <button
                            type="button"
                            data-testid={`prompts-trash-restore-${record.id}`}
                            onClick={() => editor.restorePromptMutation(record.id)}
                            className="inline-flex items-center gap-1 px-2 py-1 text-sm rounded border border-primary/30 text-primary hover:bg-primary/10">
                            <Undo2 className="size-3" />
                            {t("managePrompts.trash.restore", { defaultValue: "Restore" })}
                          </button>
                        </Tooltip>
                        <Tooltip title={t("managePrompts.trash.deletePermanently", { defaultValue: "Delete permanently" })}>
                          <button
                            type="button"
                            onClick={async () => {
                              const ok = await confirmDanger({
                                title: t("managePrompts.trash.permanentDeleteTitle", { defaultValue: "Delete permanently?" }),
                                content: t("managePrompts.trash.permanentDeleteContent", {
                                  defaultValue: "This prompt will be permanently deleted. This action cannot be undone."
                                }),
                                okText: t("common:delete", { defaultValue: "Delete" }),
                                cancelText: t("common:cancel", { defaultValue: "Cancel" })
                              })
                              if (!ok) return
                              editor.permanentDeletePromptMutation(record.id)
                            }}
                            aria-label={t("managePrompts.trash.deletePermanently", { defaultValue: "Delete permanently" })}
                            className="inline-flex min-h-8 min-w-8 items-center justify-center rounded text-text-muted hover:bg-danger/10 hover:text-danger">
                            <Trash2 className="size-4" />
                          </button>
                        </Tooltip>
                      </div>
                    )
                  }
                ]}
                dataSource={filteredTrashData}
                rowKey={(record) => record.id}
                rowSelection={{
                  selectedRowKeys: bulk.trashSelectedRowKeys,
                  onChange: (keys) => bulk.setTrashSelectedRowKeys(keys)
                }}
              />
            )}
          </>
        )}
      </div>
    )
  }

  const deferredPromptSurfaceFallback = null

  const renderStudioTabContainer = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <StudioTabContainer />
    </Suspense>
  )

  const renderPromptDrawer = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <PromptDrawer
        key={JSON.stringify([draftScopeKey, editor.drawerMode, editor.drawerInitialValues?.id ?? "new"])}
        draftScopeKey={draftScopeKey}
        open={editor.drawerOpen}
        onClose={() => {
          editor.setDrawerOpen(false)
          editor.setDrawerInitialValues(null)
        }}
        mode={editor.drawerMode}
        initialValues={editor.drawerInitialValues}
        onSubmit={editor.handleDrawerSubmit}
        isLoading={editor.drawerMode === "create" ? editor.savePromptLoading : editor.isUpdatingPrompt}
        allTags={allTags}
      />
    </Suspense>
  )

  const renderPromptFullPageEditor = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <PromptFullPageEditor
        key={JSON.stringify([draftScopeKey, editor.fullEditorMode, editor.fullEditorInitialValues?.id ?? "new"])}
        draftScopeKey={draftScopeKey}
        open={editor.fullEditorOpen}
        onClose={editor.closeFullEditor}
        mode={editor.fullEditorMode}
        initialValues={editor.fullEditorInitialValues}
        onSubmit={editor.handleFullEditorSubmit}
        isLoading={editor.savePromptLoading || editor.isUpdatingPrompt}
        allTags={allTags}
        savedRecipes={savedRecipes}
        recipePersistenceAvailable={recipePersistence.available}
        recipePersistenceUnavailableReason={recipePersistence.reason}
        onApplyRecipe={(compiledText, target) => {
          if (handleApplyRecipe(compiledText, target)) {
            editor.closeFullEditor()
          }
        }}
        onSaveRecipeAsNew={editor.handleSaveRecipeAsNew}
        onUpdateRecipe={editor.handleUpdateRecipe}
        onQuickTest={
          editor.fullEditorInitialValues?.id
            ? () => {
                const promptRecord = getPromptRecordById(
                  String(editor.fullEditorInitialValues.id)
                )
                if (promptRecord) {
                  void handleQuickTest(promptRecord)
                }
              }
            : undefined
        }
        onViewHistory={
          editor.fullEditorInitialValues?.serverLibraryId
            ? () => {
                setHistorySource("library")
                setHistoryPromptId(editor.fullEditorInitialValues.serverLibraryId as number)
                setHistoryDrawerOpen(true)
              }
            : editor.fullEditorInitialValues?.serverId
              ? () => {
                  setHistorySource("studio")
                  setHistoryPromptId(editor.fullEditorInitialValues.serverId as number)
                  setHistoryDrawerOpen(true)
                }
              : undefined
        }
      />
    </Suspense>
  )

  const renderPromptInspectorPanel = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <PromptInspectorPanel
        open={inspectorOpen}
        prompt={inspectorPrompt}
        onClose={closeInspector}
        onEdit={(promptId) => {
          const promptRecord = getPromptRecordById(promptId)
          if (!promptRecord) return
          closeInspector()
          editor.openFullEditor(promptRecord)
        }}
        onUseInChat={(promptId) => {
          const promptRecord = getPromptRecordById(promptId)
          if (!promptRecord) return
          closeInspector()
          void handleUsePromptInChat(promptRecord)
        }}
        onToggleFavorite={(promptId, next) => {
          editor.handleTogglePromptFavorite(promptId, next)
        }}
        onQuickTest={(promptId) => {
          const promptRecord = getPromptRecordById(promptId)
          if (!promptRecord) return
          closeInspector()
          void handleQuickTest(promptRecord)
        }}
        onShareLink={
          inspectorPrompt?.serverId
            ? (promptId) => {
                const promptRecord = getPromptRecordById(promptId)
                if (promptRecord) {
                  void copyPromptShareLink(promptRecord)
                }
              }
            : undefined
        }
        onViewHistory={
          (() => {
            const promptRecord = inspectorPrompt?.id
              ? getPromptRecordById(inspectorPrompt.id)
              : null
            if (promptRecord?.serverLibraryId) {
              return () => {
                setHistorySource("library")
                setHistoryPromptId(promptRecord.serverLibraryId as number)
                setHistoryDrawerOpen(true)
              }
            }
            if (inspectorPrompt?.serverId) {
              return () => {
                setHistorySource("studio")
                setHistoryPromptId(inspectorPrompt.serverId as number)
                setHistoryDrawerOpen(true)
              }
            }
            return undefined
          })()
        }
        onPromoteToStudio={
          isOnline
            ? (promptId) => {
                const promptRecord = getPromptRecordById(promptId)
                if (!promptRecord) return
                closeInspector()
                if (promptRecord.serverId && promptRecord.studioProjectId) {
                  interactions.setStudioSelectedProjectId(promptRecord.studioProjectId)
                  interactions.setStudioSelectedPromptId(promptRecord.serverId as number)
                  interactions.setStudioActiveSubTab("prompts")
                  setSelectedSegment("studio")
                  return
                }
                sync.setPromptToSync(promptRecord.id)
                sync.setProjectSelectorOpen(true)
              }
            : undefined
        }
        onOpenConflictResolution={
          isOnline ? (promptId) => sync.openConflictResolution(promptId) : undefined
        }
        onRetrySync={
          inspectorPrompt && canRetryPromptSync(inspectorPrompt as unknown as PromptRowVM)
            ? (promptId) => handleRetryPromptSyncById(promptId)
            : undefined
        }
        onDuplicate={(promptId) => {
          const promptRecord = getPromptRecordById(promptId)
          if (!promptRecord) return
          editor.handleDuplicatePrompt(promptRecord)
        }}
        onDelete={(promptId) => {
          const promptRecord = getPromptRecordById(promptId)
          if (!promptRecord) return
          closeInspector()
          void editor.handleDeletePrompt(promptRecord)
        }}
      />
    </Suspense>
  )

  const renderProjectSelector = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <ProjectSelector
        open={sync.projectSelectorOpen}
        onClose={() => {
          sync.setProjectSelectorOpen(false)
          sync.setPromptToSync(null)
        }}
        onSelect={(projectId) => {
          if (sync.promptToSync) {
            sync.pushToStudioMutation({
              localId: sync.promptToSync,
              projectId
            })
          }
        }}
        loading={sync.isPushing}
      />
    </Suspense>
  )

  const renderConflictResolutionModal = () => (
    <Suspense fallback={deferredPromptSurfaceFallback}>
      <ConflictResolutionModal
        open={sync.conflictModalOpen}
        loading={sync.isLoadingConflictInfo || sync.isResolvingConflict}
        conflictInfo={sync.conflictInfo}
        onClose={sync.closeConflictResolution}
        onResolve={sync.handleResolveConflict}
      />
    </Suspense>
  )

  return (
    <div className="min-w-0 max-w-full">
      {/* Screen reader status announcements */}
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
        id="prompts-status-announcer"
      >
        {statusAnnouncement}
      </div>

      {/* Firefox Private Mode Warning */}
      {isFireFoxPrivateMode && (
        <Alert
          variant="warning"
          icon={<AlertTriangle className="size-4" />}
          className="mb-4"
          title={t("managePrompts.privateMode.title", { defaultValue: "Limited functionality in Private Mode" })}
        >
          {t("managePrompts.privateMode.description", {
            defaultValue: "Firefox Private Mode doesn't support IndexedDB. You can view existing prompts, but creating, editing, or importing prompts is disabled. Use a normal window for full functionality."
          })}
        </Alert>
      )}
      {(promptLoadFailed || copilotLoadFailed) && (
        <Alert
          variant="error"
          className="mb-4"
          title={t(
            "managePrompts.partialLoad",
            "Some prompt data isn't available"
          )}
        >
          {
            loadErrorDescription ||
            t(
              "managePrompts.loadErrorHelp",
              "Check your server connection and refresh to try again."
            )
          }
        </Alert>
      )}
      <div className="flex min-w-0 max-w-full gap-0">
        {/* Sidebar - desktop only */}
        {!isCompactViewport && (
          <PromptSidebar
            collapsed={sidebarCollapsed}
            onToggleCollapsed={() => setSidebarCollapsed((p) => !p)}
            selectedSegment={selectedSegment}
            onSegmentChange={(s) => setSelectedSegment(s as PromptSegment)}
            trashCount={trashData?.length}
            isOnline={isOnline}
            hasStudio={hasStudio}
            pendingSyncCount={pendingSyncCount}
            savedView={savedView}
            onSavedViewChange={setSavedView}
            smartCounts={sidebarCounts.smartCounts}
            typeFilter={typeFilter}
            onTypeFilterChange={(v) => setTypeFilter(v as any)}
            typeCounts={sidebarCounts.typeCounts}
            syncFilter={syncFilter}
            onSyncFilterChange={setSyncFilter}
            syncCounts={sidebarCounts.syncCounts}
            usageFilter={usageFilter}
            onUsageFilterChange={setUsageFilter}
            tagFilter={tagFilter}
            onTagFilterChange={setTagFilter}
            tagMatchMode={tagMatchMode}
            onTagMatchModeChange={setTagMatchMode}
            tagCounts={sidebarCounts.tagCounts}
            presets={filterPresets}
            onLoadPreset={handleLoadFilterPreset}
            onSavePreset={handleSaveFilterPreset}
            onDeletePreset={deleteFilterPreset}
          />
        )}

        {/* Main content area */}
        <div className="flex-1 min-w-0">

      {/* Mobile segment tabs */}
      {isCompactViewport && (
      <div className="flex w-full max-w-full flex-col items-start gap-1 overflow-x-auto px-4 pb-1 mb-4">
        <Segmented
          size="middle"
          options={[
            {
              label: (
                <span className="flex items-center gap-1">
                  {t("managePrompts.segmented.customShort", {
                    defaultValue: "Custom"
                  })}
                  {pendingSyncCount > 0 && (
                    <Tooltip
                      title={t("managePrompts.sync.pendingCountTooltip", {
                        defaultValue:
                          "{{count}} prompt(s) have local changes pending sync.",
                        count: pendingSyncCount
                      })}
                    >
                      <span
                        data-testid="prompts-pending-sync-count"
                        className="rounded-full bg-warn/20 px-1.5 py-0.5 text-xs text-warn-text"
                      >
                        {pendingSyncCount}
                      </span>
                    </Tooltip>
                  )}
                </span>
              ),
              value: "custom"
            },
            {
              label: t("managePrompts.segmented.home", { defaultValue: "Home library" }),
              value: "home"
            },
            {
              label: (
                <Tooltip title={t("managePrompts.segmented.copilotTooltip", {
                  defaultValue: "Browser-local Copilot prompt templates for quick actions"
                })}>
                  <span>{t("managePrompts.segmented.copilotShort", { defaultValue: "Copilot" })}</span>
                </Tooltip>
              ),
              value: "copilot"
            },
            {
              label: (
                <Tooltip title={t("managePrompts.segmented.studioTooltip", {
                  defaultValue: "Browse and import prompts from Prompt Studio projects on the server"
                })}>
                  <span className="flex items-center gap-1">
                    <Cloud className="size-3" />
                    {t("managePrompts.segmented.studio", { defaultValue: "Studio" })}
                  </span>
                </Tooltip>
              ),
              value: "studio",
              disabled: !isOnline || hasStudio === false
            },
            {
              label: (
                <span className="flex items-center gap-1">
                  <Trash2 className="size-3" />
                  {t("managePrompts.segmented.trash", { defaultValue: "Trash" })}
                  {(trashData?.length || 0) > 0 && (
                    <span className="rounded-full bg-text-muted/20 px-1.5 py-0.5 text-xs">
                      {trashData?.length}
                    </span>
                  )}
                </span>
              ),
              value: "trash"
            }
          ]}
          data-testid="prompts-segmented"
          value={selectedSegment}
          onChange={(value) => {
            setSelectedSegment(value as PromptSegment)
          }}
        />
        <p className="text-xs text-text-muted ">
          {selectedSegment === "custom"
            ? t("managePrompts.segmented.helpCustom", {
                defaultValue:
                  "Create and manage reusable prompts you can insert into chat."
              })
            : selectedSegment === "home"
            ? t("managePrompts.segmented.helpHome", { defaultValue: "Prompts and recipes saved on your server." })
            : selectedSegment === "copilot"
            ? t("managePrompts.segmented.helpCopilot", {
                defaultValue:
                  "View and tweak browser-local Copilot quick-action prompts."
              })
            : selectedSegment === "studio"
            ? t("managePrompts.segmented.helpStudio", {
                defaultValue:
                  "Full Prompt Studio: manage projects, prompts, test cases, evaluations, and optimizations."
              })
            : t("managePrompts.segmented.helpTrash", {
                defaultValue:
                  "Restore or permanently delete prompts. Items auto-delete after 30 days."
              })}
        </p>
      </div>
      )}
      <div className={isCompactViewport ? "px-4" : "p-4"}>
      {selectedSegment === "custom" && customPrompts()}
      {selectedSegment === "home" && <HomePromptLibrary key={ownerId} ownerId={ownerId} online={isOnline} />}
      {selectedSegment === "copilot" && copilotPrompts()}
      {selectedSegment === "studio" && renderStudioTabContainer()}
      {selectedSegment === "trash" && trashPrompts()}
      </div>

      </div>
      </div>

      {renderPromptDrawer()}

      {renderPromptFullPageEditor()}

      {renderPromptInspectorPanel()}

      <Suspense fallback={null}>
        <VersionHistoryDrawer
          open={historyDrawerOpen}
          promptId={historyPromptId}
          source={historySource}
          onClose={() => setHistoryDrawerOpen(false)}
        />
      </Suspense>

      <Drawer
        title={t("managePrompts.filters.drawerTitle", { defaultValue: "Filters & Quick Views" })}
        placement="left"
        open={mobileFiltersOpen}
        onClose={() => setMobileFiltersOpen(false)}
        size={isCompactViewport ? "90%" : 320}
        data-testid="prompts-filters-drawer"
      >
        <div className="space-y-4">
          <SmartCollections
            activeView={savedView}
            onViewChange={(next) => {
              setSavedView(next)
              setMobileFiltersOpen(false)
            }}
            counts={sidebarCounts.smartCounts}
          />
          <FacetedFilters
            typeFilter={typeFilter}
            onTypeFilterChange={(v) => setTypeFilter(v as any)}
            typeCounts={sidebarCounts.typeCounts}
            syncFilter={syncFilter}
            onSyncFilterChange={setSyncFilter}
            syncCounts={sidebarCounts.syncCounts}
            usageFilter={usageFilter}
            onUsageFilterChange={setUsageFilter}
            tagFilter={tagFilter}
            onTagFilterChange={setTagFilter}
            tagMatchMode={tagMatchMode}
            onTagMatchModeChange={setTagMatchMode}
            tagCounts={sidebarCounts.tagCounts}
          />
          <FilterPresets
            presets={filterPresets}
            onLoad={(preset) => {
              handleLoadFilterPreset(preset)
              setMobileFiltersOpen(false)
            }}
            onSave={handleSaveFilterPreset}
            onDelete={deleteFilterPreset}
          />
          {activeFilterCount > 0 && (
            <button
              type="button"
              onClick={() => {
                resetAllFilters()
                setMobileFiltersOpen(false)
              }}
              className="w-full rounded-md border border-border px-3 py-2 text-sm font-medium text-text hover:bg-surface2"
            >
              {t("managePrompts.filters.clearAll", { defaultValue: "Clear all filters" })}
            </button>
          )}
        </div>
      </Drawer>

      <Modal
        title={t("managePrompts.collections.renameTitle", {
          defaultValue: "Rename collection"
        })}
        open={renameCollectionModalOpen}
        onCancel={() => {
          setRenameCollectionModalOpen(false)
          setRenameCollectionValue("")
        }}
        onOk={() => {
          if (!collections.selectedCollection || !renameCollectionValue.trim()) return
          collections.renamePromptCollectionMutation({
            collectionId: collections.selectedCollection.collection_id,
            name: renameCollectionValue.trim()
          })
          setRenameCollectionModalOpen(false)
          setRenameCollectionValue("")
        }}
        okText={t("common:save", { defaultValue: "Save" })}
        cancelText={t("common:cancel", { defaultValue: "Cancel" })}
        okButtonProps={{
          loading: collections.isRenamingPromptCollection,
          disabled: renameCollectionValue.trim().length === 0
        }}
        data-testid="prompts-collection-rename-modal"
      >
        <Input
          autoFocus
          value={renameCollectionValue}
          onChange={(e) => setRenameCollectionValue(e.target.value)}
          onPressEnter={() => {
            if (!collections.selectedCollection || !renameCollectionValue.trim()) return
            collections.renamePromptCollectionMutation({
              collectionId: collections.selectedCollection.collection_id,
              name: renameCollectionValue.trim()
            })
            setRenameCollectionModalOpen(false)
            setRenameCollectionValue("")
          }}
          placeholder={t("managePrompts.collections.namePlaceholder", {
            defaultValue: "Collection name"
          })}
          data-testid="prompts-collection-rename-input"
        />
      </Modal>

      <Modal
        title={t("managePrompts.modal.editTitle")}
        open={openCopilotEdit}
        onCancel={() => setOpenCopilotEdit(false)}
        footer={null}>
        <Form
          onFinish={(values) =>
            updateCopilotPrompt({
              key: editCopilotId,
              prompt: values.prompt
            })
          }
          layout="vertical"
          form={editCopilotForm}>
          <Form.Item
            name="prompt"
            label={t("managePrompts.form.prompt.label")}
            extra={
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span>
                  {t("managePrompts.form.prompt.copilotPlaceholderHint", {
                    defaultValue: "Must include placeholder"
                  })}
                </span>
                <Tag color={copilotPromptIncludesTextPlaceholder ? "green" : "orange"}>
                  {"{text}"}
                </Tag>
                <span
                  data-testid="copilot-text-placeholder-status"
                  className={
                    copilotPromptIncludesTextPlaceholder
                      ? "text-success"
                      : "text-warn"
                  }
                >
                  {copilotPromptIncludesTextPlaceholder
                    ? t("managePrompts.form.prompt.copilotPlaceholderPresent", {
                        defaultValue: "placeholder detected"
                      })
                    : t("managePrompts.form.prompt.copilotPlaceholderMissing", {
                        defaultValue: "missing placeholder"
                      })}
                </span>
              </div>
            }
            rules={[
              {
                required: true,
                message: t("managePrompts.form.prompt.required")
              },
              {
                validator: (_, value) => {
                  if (value && value.includes("{text}")) {
                    return Promise.resolve()
                  }
                  return Promise.reject(
                    new Error(
                      t("managePrompts.form.prompt.missingTextPlaceholder")
                    )
                  )
                }
              }
            ]}>
            <Input.TextArea
              placeholder={t("managePrompts.form.prompt.placeholder")}
              autoSize={{ minRows: 3, maxRows: 10 }}
              data-testid="copilot-edit-prompt-input"
            />
          </Form.Item>

          <Form.Item>
            <button
              data-testid="copilot-edit-save"
              disabled={isUpdatingCopilotPrompt}
              className="inline-flex justify-center w-full text-center mt-4 items-center rounded-md border border-transparent bg-primary px-2 py-2 text-sm font-medium leading-4 text-primary-foreground shadow-sm hover:bg-primaryStrong focus:outline-none focus:ring-2 focus:ring-focus focus:ring-offset-2 disabled:opacity-50">
              {isUpdatingCopilotPrompt
                ? t("managePrompts.form.btnEdit.saving")
                : t("managePrompts.form.btnEdit.save")}
            </button>
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={t("managePrompts.trash.emptyConfirmTitle", { defaultValue: "Empty Trash?" })}
        open={emptyTrashConfirmOpen}
        onCancel={closeEmptyTrashConfirm}
        onOk={handleEmptyTrashConfirm}
        okText={t("managePrompts.trash.emptyTrash", { defaultValue: "Empty Trash" })}
        cancelText={t("common:cancel", { defaultValue: "Cancel" })}
        okButtonProps={{
          danger: true,
          disabled:
            emptyTrashConfirmText !== EMPTY_TRASH_CONFIRM_TOKEN ||
            editor.isEmptyingTrash,
          loading: editor.isEmptyingTrash
        }}
        mask={{ closable: false }}
        data-testid="prompts-empty-trash-confirm-modal"
      >
        <div className="space-y-3" data-testid="prompts-empty-trash-confirm">
          <Alert
            variant="error"
            title={t("managePrompts.trash.emptyConfirmWarningTitle", {
              defaultValue: "This permanently deletes every prompt in trash"
            })}
          >
            {t("managePrompts.trash.emptyConfirmContent", {
              defaultValue:
                "This will permanently delete {{count}} prompts. This action cannot be undone.",
              count: Array.isArray(trashData) ? trashData.length : 0
            })}
          </Alert>
          <label
            className="block text-sm font-medium text-text"
            htmlFor="prompts-empty-trash-confirm-input"
          >
            {t("managePrompts.trash.emptyConfirmTypeLabel", {
              defaultValue: "Type DELETE to confirm"
            })}
          </label>
          <Input
            id="prompts-empty-trash-confirm-input"
            value={emptyTrashConfirmText}
            onChange={(event) => setEmptyTrashConfirmText(event.target.value)}
            onPressEnter={handleEmptyTrashConfirm}
            placeholder={EMPTY_TRASH_CONFIRM_TOKEN}
            autoComplete="off"
            data-testid="prompts-empty-trash-confirm-input"
          />
          <p className="text-xs text-text-muted">
            {t("managePrompts.trash.emptyConfirmScope", {
              defaultValue:
                "Individual prompt deletes still use the standard confirmation."
            })}
          </p>
        </div>
      </Modal>

      <Modal
        title={t("managePrompts.bulk.addKeyword", { defaultValue: "Add keyword" })}
        open={bulk.bulkKeywordModalOpen}
        onCancel={() => {
          bulk.setBulkKeywordModalOpen(false)
          bulk.setBulkKeywordValue("")
        }}
        onOk={() =>
          bulk.bulkAddKeyword({
            ids: bulk.selectedRowKeys.map((key) => String(key)),
            keyword: bulk.bulkKeywordValue
          })
        }
        okText={t("common:add", { defaultValue: "Add" })}
        cancelText={t("common:cancel", { defaultValue: "Cancel" })}
        okButtonProps={{
          disabled:
            bulk.bulkKeywordValue.trim().length === 0 || bulk.isBulkAddingKeyword,
          loading: bulk.isBulkAddingKeyword
        }}
      >
        <Input
          autoFocus
          value={bulk.bulkKeywordValue}
          onChange={(event) => bulk.setBulkKeywordValue(event.target.value)}
          onPressEnter={() => {
            if (
              bulk.bulkKeywordValue.trim().length === 0 ||
              bulk.isBulkAddingKeyword
            ) {
              return
            }
            bulk.bulkAddKeyword({
              ids: bulk.selectedRowKeys.map((key) => String(key)),
              keyword: bulk.bulkKeywordValue
            })
          }}
          placeholder={t("managePrompts.tags.addPlaceholder", {
            defaultValue: "Enter keyword"
          })}
          data-testid="prompts-bulk-keyword-input"
        />
      </Modal>

      <Modal
        title={t("managePrompts.quickTest.modalTitle", {
          defaultValue: "Quick test prompt"
        })}
        open={!!localQuickTestPrompt}
        onCancel={closeLocalQuickTestModal}
        footer={[
          <button
            key="cancel"
            type="button"
            data-testid="prompts-local-quick-test-cancel"
            className="inline-flex items-center justify-center rounded-md border border-border bg-bg px-3 py-2 text-sm text-text hover:bg-surface2"
            onClick={closeLocalQuickTestModal}
            disabled={isRunningLocalQuickTest}
          >
            {t("common:cancel", { defaultValue: "Cancel" })}
          </button>,
          <button
            key="run"
            type="button"
            data-testid="prompts-local-quick-test-run"
            className="inline-flex items-center justify-center rounded-md border border-transparent bg-primary px-3 py-2 text-sm text-primary-foreground hover:bg-primaryStrong disabled:opacity-50"
            onClick={() => {
              void runLocalQuickTest()
            }}
            disabled={isRunningLocalQuickTest}
          >
            <Play className="mr-1 size-4" />
            {isRunningLocalQuickTest
              ? t("managePrompts.quickTest.running", { defaultValue: "Running..." })
              : t("managePrompts.quickTest.runAction", { defaultValue: "Run test" })}
          </button>
        ]}
        width={720}
      >
        {localQuickTestPrompt && (
          <div className="space-y-3">
            <div className="rounded border border-border bg-surface2 p-3">
              <div className="text-sm font-medium text-text">
                {localQuickTestPrompt.name}
              </div>
              {localQuickTestPrompt.systemText && (
                <div className="mt-2 text-xs text-text-muted">
                  <span className="font-medium">
                    {t("managePrompts.systemPrompt", {
                      defaultValue: "System prompt"
                    })}
                    :
                  </span>{" "}
                  <span className="line-clamp-2">{localQuickTestPrompt.systemText}</span>
                </div>
              )}
              {localQuickTestPrompt.userText && (
                <div className="mt-2 text-xs text-text-muted">
                  <span className="font-medium">
                    {t("managePrompts.quickPrompt", {
                      defaultValue: "Quick prompt"
                    })}
                    :
                  </span>{" "}
                  <span className="line-clamp-3">{localQuickTestPrompt.userText}</span>
                </div>
              )}
            </div>

            <div className="space-y-1">
              <label
                htmlFor="prompts-local-quick-test-input"
                className="text-sm font-medium text-text"
              >
                {t("managePrompts.quickTest.inputLabel", {
                  defaultValue: "Sample input"
                })}
              </label>
              <Input.TextArea
                id="prompts-local-quick-test-input"
                value={localQuickTestInput}
                onChange={(event) => setLocalQuickTestInput(event.target.value)}
                placeholder={t("managePrompts.quickTest.inputPlaceholder", {
                  defaultValue:
                    "Optional input text. Used for {{text}} templates or appended to quick prompts."
                })}
                autoSize={{ minRows: 3, maxRows: 8 }}
                data-testid="prompts-local-quick-test-input"
              />
            </div>

            {localQuickTestOutput && (
              <div
                className="rounded border border-border bg-bg p-3"
                data-testid="prompts-local-quick-test-output"
              >
                <div className="mb-1 text-xs text-text-muted">
                  {localQuickTestRunInfo
                    ? t("managePrompts.quickTest.outputMeta", {
                        defaultValue: "Result ({{provider}} / {{model}})",
                        provider:
                          localQuickTestRunInfo.provider ||
                          t("managePrompts.quickTest.defaultProvider", {
                            defaultValue: "default provider"
                          }),
                        model: localQuickTestRunInfo.model
                      })
                    : t("managePrompts.quickTest.outputTitle", {
                        defaultValue: "Result"
                      })}
                </div>
                <pre className="whitespace-pre-wrap break-words text-sm text-text">
                  {localQuickTestOutput}
                </pre>
              </div>
            )}
          </div>
        )}
      </Modal>

      <Modal
        title={t("managePrompts.collections.create", {
          defaultValue: "New collection"
        })}
        open={collections.createCollectionModalOpen}
        onCancel={() => {
          collections.setCreateCollectionModalOpen(false)
          collections.setNewCollectionName("")
          collections.setNewCollectionDescription("")
        }}
        onOk={() =>
          collections.createPromptCollectionMutation({
            name: collections.newCollectionName,
            description: collections.newCollectionDescription
          })
        }
        okText={t("common:create", { defaultValue: "Create" })}
        cancelText={t("common:cancel", { defaultValue: "Cancel" })}
        okButtonProps={{
          loading: collections.isCreatingPromptCollection,
          disabled: collections.newCollectionName.trim().length === 0
        }}
        data-testid="prompts-collection-create-modal"
      >
        <div className="space-y-3">
          <Input
            value={collections.newCollectionName}
            onChange={(event) => collections.setNewCollectionName(event.target.value)}
            placeholder={t("managePrompts.collections.namePlaceholder", {
              defaultValue: "Collection name"
            })}
            data-testid="prompts-collection-name-input"
          />
          <Input.TextArea
            value={collections.newCollectionDescription}
            onChange={(event) => collections.setNewCollectionDescription(event.target.value)}
            placeholder={t("managePrompts.collections.descriptionPlaceholder", {
              defaultValue: "Description (optional)"
            })}
            autoSize={{ minRows: 2, maxRows: 4 }}
            data-testid="prompts-collection-description-input"
          />
        </div>
      </Modal>

      <Modal
        title={t("managePrompts.shortcuts.title", {
          defaultValue: "Keyboard shortcuts"
        })}
        open={shortcutsHelpOpen}
        onCancel={() => setShortcutsHelpOpen(false)}
        footer={null}
        data-testid="prompts-shortcuts-modal"
      >
        <p className="text-sm text-text-muted">
          {t("managePrompts.shortcuts.description", {
            defaultValue:
              "Shortcuts are available when focus is not inside an input field."
          })}
        </p>
        <div className="mt-3 space-y-2 text-sm">
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.newPrompt", {
                defaultValue: "Create new prompt"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">N</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.focusSearch", {
                defaultValue: "Focus search"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">/</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.inspectPrompt", {
                defaultValue: "Inspect focused prompt row"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">Enter</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.toggleSelectRow", {
                defaultValue: "Select / deselect focused row"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">Space</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.editFocusedRow", {
                defaultValue: "Edit focused prompt row"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">E</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.saveEditor", {
                defaultValue: "Save in prompt editor"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">Cmd/Ctrl + S</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.studioSubTabs", {
                defaultValue: "Switch Prompt Studio sub-tabs"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">Cmd/Ctrl + 1–5</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.closeDrawer", {
                defaultValue: "Close drawer / modal"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">Esc</kbd>
          </div>
          <div className="flex items-center justify-between rounded border border-border p-2">
            <span>
              {t("managePrompts.shortcuts.openHelp", {
                defaultValue: "Open shortcut help"
              })}
            </span>
            <kbd className="rounded border border-border px-1.5 py-0.5 text-xs">?</kbd>
          </div>
        </div>
      </Modal>

      <Modal
        title={t("option:promptInsert.confirmTitle", {
          defaultValue: "Use prompt in chat?"
        })}
        open={!!insertPrompt}
        onCancel={() => {
          setInsertPrompt(null)
          interactions.setInsertVariableValues({})
        }}
        footer={null}
        width={560}>
        {(() => {
          const detectedVars = insertPrompt
            ? Array.from(
                new Set([
                  ...extractTemplateVariables(insertPrompt.systemText || ""),
                  ...extractTemplateVariables(insertPrompt.userText || "")
                ])
              )
            : []
          const previewSubstitute = (text?: string) => {
            if (!text) return text
            return text.replace(
              /\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}/g,
              (match, key: string) => {
                const val = interactions.insertVariableValues[key]
                return val && val.trim().length > 0 ? val : match
              }
            )
          }
          const resolvedSystemPreview = previewSubstitute(insertPrompt?.systemText)
          const resolvedUserPreview = previewSubstitute(insertPrompt?.userText)
          return (
            <div className="space-y-3">
              {detectedVars.length > 0 && (
                <div
                  className="space-y-2 rounded-lg border border-border bg-surface2 p-3"
                  data-testid="prompt-insert-variables"
                >
                  <div className="text-xs font-semibold uppercase tracking-wide text-text-muted">
                    {t("option:promptInsert.fillVariablesTitle", {
                      defaultValue: "Fill template variables (optional)"
                    })}
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {detectedVars.map((varName) => (
                      <div key={varName} className="space-y-1">
                        <label
                          htmlFor={`prompt-insert-var-${varName}`}
                          className="block font-mono text-xs text-text-muted"
                        >
                          {`{{${varName}}}`}
                        </label>
                        <Input
                          id={`prompt-insert-var-${varName}`}
                          size="small"
                          value={interactions.insertVariableValues[varName] || ""}
                          onChange={(event) =>
                            interactions.setInsertVariableValues((prev) => ({
                              ...prev,
                              [varName]: event.target.value
                            }))
                          }
                          placeholder={t("option:promptInsert.variablePlaceholder", {
                            defaultValue: "Value for {{name}}",
                            name: varName
                          })}
                          data-testid={`prompt-insert-var-${varName}`}
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* System option */}
              {insertPrompt?.systemText && (
                <button
                  type="button"
                  onClick={() => {
                    void handleInsertChoice("system")
                  }}
                  data-testid="prompt-insert-system"
                  className="w-full rounded-lg border border-border p-4 text-left transition-colors hover:border-primary hover:bg-primary/5">
                  <div className="mb-2 flex items-center gap-2">
                    <Computer className="size-5 text-warn" />
                    <span className="font-medium">
                      {t("option:promptInsert.useAsSystem", {
                        defaultValue: "Use as System Instruction"
                      })}
                    </span>
                  </div>
                  <p className="mb-2 text-xs text-text-muted">
                    {t("option:promptInsert.systemDescription", {
                      defaultValue: "Sets the AI's behavior and persona for the conversation."
                    })}
                  </p>
                  <div className="line-clamp-3 rounded bg-surface2 p-2 font-mono text-xs text-text-muted">
                    {resolvedSystemPreview}
                  </div>
                </button>
              )}

              {/* Quick/User option */}
              {insertPrompt?.userText && (
                <button
                  type="button"
                  onClick={() => {
                    void handleInsertChoice("quick")
                  }}
                  data-testid="prompt-insert-quick"
                  className="w-full rounded-lg border border-border p-4 text-left transition-colors hover:border-primary hover:bg-primary/5">
                  <div className="mb-2 flex items-center gap-2">
                    <Zap className="size-5 text-primary" />
                    <span className="font-medium">
                      {t("option:promptInsert.useAsTemplate", {
                        defaultValue: "Insert as Message Template"
                      })}
                    </span>
                  </div>
                  <p className="mb-2 text-xs text-text-muted">
                    {t("option:promptInsert.templateDescription", {
                      defaultValue: "Adds this text to your message composer."
                    })}
                  </p>
                  <div className="line-clamp-3 rounded bg-surface2 p-2 font-mono text-xs text-text-muted">
                    {resolvedUserPreview}
                  </div>
                </button>
              )}

              {/* Use Both option - shown when prompt has both system and user */}
              {insertPrompt?.systemText && insertPrompt?.userText && (
                <button
                  type="button"
                  onClick={() => {
                    void handleInsertChoice("both")
                  }}
                  data-testid="prompt-insert-both"
                  className="w-full rounded-lg border-2 border-primary/50 bg-primary/5 p-4 text-left transition-colors hover:border-primary hover:bg-primary/10">
                  <div className="mb-2 flex items-center gap-2">
                    <Layers className="size-5 text-primary" />
                    <span className="font-medium text-primary-text">
                      {t("option:promptInsert.useBoth", {
                        defaultValue: "Use Both (Recommended)"
                      })}
                    </span>
                  </div>
                  <p className="mb-2 text-xs text-text-muted">
                    {t("option:promptInsert.bothDescription", {
                      defaultValue: "Sets the system instruction AND inserts the message template. Best for prompts designed to work together."
                    })}
                  </p>
                </button>
              )}
            </div>
          )
        })()}
      </Modal>

      {/* Project Selector for Push to Server */}
      {renderProjectSelector()}

      {renderConflictResolutionModal()}
    </div>
  )
}
