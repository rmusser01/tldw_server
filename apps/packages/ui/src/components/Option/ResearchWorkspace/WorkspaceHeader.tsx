import { useStartTutorial } from "@/hooks/useStartTutorial"
import React from "react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { SafeRouterLink as Link } from "./SafeRouterLink"
import {
  Tooltip,
  Popover,
  Input,
  Dropdown,
  Modal,
  Button,
  message,
  type MenuProps
} from "antd"
import {
  FlaskConical,
  PanelLeftOpen,
  PanelRightOpen,
  Command,
  Pencil,
  Check,
  X,
  ChevronDown,
  Plus,
  BarChart3,
  Trash2,
  MessageSquare,
  FolderOpen,
  Copy,
  Archive,
  RotateCcw,
  Download,
  Upload,
  MoreHorizontal,
  Settings,
  Star,
  Share2,
  CircleHelp,
  Bot,
  History,
  ShieldAlert,
  Search
} from "lucide-react"
import type {
  EffectiveWorkspaceAssistantDefault,
  GeneratedArtifact,
  SavedWorkspace,
  WorkspaceAssistantDefaults,
  WorkspaceBannerImage,
  WorkspaceCollection,
  WorkspacePersonaMemoryMode
} from "@/types/workspace"
import {
  tldwClient,
  type PersonaProfileSummary
} from "@/services/tldw/TldwApiClient"
import type { WorkspaceApiResponse } from "@/services/tldw/domains/workspace-api"
import { useWorkspaceStore } from "@/store/workspace"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import { loadWorkspaceArtifacts, persistWorkspaceArtifact, rememberCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence"
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import { mapServerArtifactToLocal } from "@/store/workspace-api"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { useConnectionStore } from "@/store/connection"
import { DESIGN_SYSTEM_STATES, getDesignSystemState } from "@/design-system"
import { deriveConnectionUxState } from "@/types/connection"
import {
  buildResearchWorkspaceConfusionDashboardSnapshot,
  buildResearchWorkspaceTelemetryEventsCsv,
  getResearchWorkspaceTelemetryState,
  queryResearchWorkspaceTelemetryEvents,
  resetResearchWorkspaceTelemetryState,
  trackResearchWorkspaceTelemetry,
  RESEARCH_WORKSPACE_CONFUSION_EVENT_TYPES,
  type ResearchWorkspaceTelemetryEventType,
  type ResearchWorkspaceTelemetryState
} from "@/utils/research-workspace-telemetry"
import {
  createWorkspaceExportFilename,
  createWorkspaceExportZipBlob,
  createWorkspaceExportZipFilename,
  parseWorkspaceImportFile
} from "@/store/workspace-bundle"
import {
  WORKSPACE_TEMPLATE_PRESETS,
  buildWorkspaceBibtex,
  buildWorkspaceTemplateNoteContent,
  createWorkspaceBibtexFilename,
  filterSavedWorkspaces,
  formatWorkspaceLastAccessed,
  groupWorkspacesByCollection
} from "./workspace-header.utils"
import { ShareDialog } from "./ShareDialog"
import {
  normalizeWorkspaceBannerImage,
  WorkspaceBannerImageNormalizationError
} from "./workspace-banner-image"
import {
  WORKSPACE_UNDO_WINDOW_MS,
  scheduleWorkspaceUndoAction,
  undoWorkspaceAction,
  clearAllPendingUndoActions
} from "./undo-manager"
import {
  FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS,
  FEATURE_ROLLOUT_SUBJECT_ID_STORAGE_KEY,
  createRolloutSubjectId,
  normalizeRolloutPercentage
} from "@/utils/feature-rollout"
import {
  WORKSPACE_PANE_SHORTCUTS,
  WorkspaceShortcutsModal
} from "./WorkspaceShortcutsModal"
import {
  WorkspaceAgentTaskHandoffModal,
  type WorkspaceAgentTaskPrefill
} from "./WorkspaceAgentTaskHandoffModal"
import {
  WorkspaceACPHistoryModal,
  type WorkspaceACPRunArtifactSaveInput
} from "./WorkspaceACPHistoryModal"
import { WorkspaceSandboxDiagnosticsPanel } from "./WorkspaceSandboxDiagnosticsPanel"
import { WORKSPACES_PATH } from "@/routes/route-paths"
import { useActiveWorkspaceContext } from "@/services/workspace-context"
import { renderWorkspaceMessageActionContent } from "./workspace-message-content"
import { useOwnedWorkspaceRename } from "./hooks/useOwnedWorkspaceRename"
import { useOwnedWorkspaceAssistant } from "./hooks/useOwnedWorkspaceAssistant"
import { useOwnedWorkspaceBanner } from "./hooks/useOwnedWorkspaceBanner"
import { useOwnedWorkspaceArchive } from "./hooks/useOwnedWorkspaceArchive"
import { Alert as DsAlert } from "@/components/ui/primitives"

interface WorkspaceHeaderProps {
  leftPaneOpen: boolean
  rightPaneOpen: boolean
  leftDrawerOpen?: boolean
  rightDrawerOpen?: boolean
  sourcesCount?: number
  outputsCount?: number
  onToggleLeftPane: () => void
  onToggleRightPane: () => void
  onOpenSearch?: () => void
  onOpenShortcuts?: () => void
  onOpenSplitWorkspace?: () => void
  /** Hide pane toggle buttons (for mobile layout) */
  hideToggles?: boolean
  /** Approximate persisted workspace payload bytes in local storage */
  storageUsedBytes?: number
  /** Estimated available local storage budget for workspace payload data */
  storageQuotaBytes?: number
  /** Rollout gate for provenance surfaces (retrieval transparency, telemetry tools). */
  provenanceEnabled?: boolean
  /** Rollout gate for status/guardrails surfaces (connectivity/quota/conflict state). */
  statusGuardrailsEnabled?: boolean
  /** Increment when page-level workspace reconciliation has fresh server context. */
  serverContextRefreshVersion?: number
  /** Increment to open the agent-task modal from a route or extension handoff. */
  agentTaskHandoffOpenSignal?: number
  /** Optional title/description for the next agent-task modal open. */
  agentTaskPrefill?: WorkspaceAgentTaskPrefill | null
}

const TELEMETRY_EVENT_ORDER: ResearchWorkspaceTelemetryEventType[] = [
  "status_viewed",
  "citation_provenance_opened",
  "token_cost_rendered",
  "diagnostics_toggled",
  "quota_warning_seen",
  "conflict_modal_opened",
  "undo_triggered",
  "operation_cancelled",
  "artifact_rehydrated_failed",
  "source_status_polled",
  "source_status_ready",
  "connectivity_state_changed",
  "confusion_retry_burst",
  "confusion_refresh_loop",
  "confusion_duplicate_submission"
]

type WorkspaceRolloutControlKey =
  keyof typeof FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS
type WorkspaceHeaderConnectionTelemetryStatus =
  | "connected"
  | "degraded"
  | "disconnected"

const WORKSPACE_ROLLOUT_CONTROL_ORDER: WorkspaceRolloutControlKey[] = [
  "research_workspace_provenance_v1",
  "research_workspace_status_guardrails_v1"
]
const WORKSPACE_ROLLOUT_PRESET_PERCENTAGES = [0, 10, 50, 100] as const
const WORKSPACE_IMPORT_ACCEPT = ".json,.workspace.json,.zip,.workspace.zip"

const isSupportedWorkspaceImportFile = (file: File): boolean => {
  const name = file.name.toLowerCase()
  return (
    name.endsWith(".json") ||
    name.endsWith(".workspace.json") ||
    name.endsWith(".zip") ||
    name.endsWith(".workspace.zip")
  )
}

const getServerWorkspaceContextStatusCopy = (
  context: ReturnType<typeof useActiveWorkspaceContext>["context"],
  loading: boolean
): { key: string; fallback: string } => {
  if (loading) {
    return {
      key: "playground:workspace.serverContextLoading",
      fallback: "Server context loading"
    }
  }
  if (
    context.attentionState === "archived" ||
    context.workspace?.archived ||
    context.recovery.reasonCode === "workspace_archived"
  ) {
    return {
      key: "playground:workspace.serverContextArchived",
      fallback: "Server context archived"
    }
  }
  const state = context.state
  if (state === "partial") {
    return {
      key: "playground:workspace.serverContextPartial",
      fallback: "Server context partial"
    }
  }
  if (state === "error") {
    return {
      key: "playground:workspace.serverContextUnavailable",
      fallback: "Server context unavailable"
    }
  }
  if (state === "missing") {
    return {
      key: "playground:workspace.serverContextMissing",
      fallback: "Server context missing"
    }
  }
  if (state === "none") {
    return {
      key: "playground:workspace.noServerContext",
      fallback: "No server context"
    }
  }
  return {
    key: "playground:workspace.serverContextReady",
    fallback: "Server context ready"
  }
}

const getDefaultAssistantDegradedReasonCopy = (
  reason: string | null | undefined
) => {
  switch (reason) {
    case "persona_deleted":
      return {
        key: "playground:workspace.defaultAssistantDegraded.personaDeleted",
        fallback: "Persona deleted"
      }
    case "persona_unavailable":
      return {
        key: "playground:workspace.defaultAssistantDegraded.personaUnavailable",
        fallback: "Persona unavailable"
      }
    case "persona_feature_disabled":
      return {
        key: "playground:workspace.defaultAssistantDegraded.personaFeatureDisabled",
        fallback: "Persona feature disabled"
      }
    case "permission_denied":
      return {
        key: "playground:workspace.defaultAssistantDegraded.permissionDenied",
        fallback: getDesignSystemState("permission_denied").label
      }
    case "invalid_default":
      return {
        key: "playground:workspace.defaultAssistantDegraded.invalidDefault",
        fallback: "Invalid default"
      }
    case "unsupported_assistant_kind":
      return {
        key: "playground:workspace.defaultAssistantDegraded.unsupportedAssistantKind",
        fallback: "Unsupported assistant kind"
      }
    default:
      return {
        key: "playground:workspace.defaultAssistantDegraded.unavailable",
        fallback: getDesignSystemState("unavailable").label
      }
  }
}

const getPersonaProfileLabel = (
  profile: Pick<PersonaProfileSummary, "id" | "name">
) => profile.name?.trim() || profile.id

export const WorkspaceHeader: React.FC<WorkspaceHeaderProps> = ({
  leftPaneOpen,
  rightPaneOpen,
  leftDrawerOpen = false,
  rightDrawerOpen = false,
  sourcesCount = 0,
  outputsCount = 0,
  onToggleLeftPane,
  onToggleRightPane,
  onOpenSearch,
  onOpenShortcuts,
  onOpenSplitWorkspace,
  hideToggles = false,
  storageUsedBytes,
  storageQuotaBytes,
  provenanceEnabled = true,
  statusGuardrailsEnabled = true,
  serverContextRefreshVersion,
  agentTaskHandoffOpenSignal = 0,
  agentTaskPrefill = null
}) => {
  const { t } = useTranslation(["playground", "option", "common"])
  const navigate = useNavigate()
  const startTutorial = useStartTutorial()
  const [messageApi, messageContextHolder] = message.useMessage()
  const handleStartWorkspaceTour = React.useCallback(() => {
    if (!startTutorial("research-workspace-basics")) return
    messageApi.info(
      t(
        "playground:workspace.tourStarted",
        "Tour started. Follow the highlighted steps."
      )
    )
  }, [messageApi, startTutorial, t])
  const [legacyIsEditing, setIsEditing] = React.useState(false)
  const [legacyEditName, setEditName] = React.useState("")
  const ownedRename = useOwnedWorkspaceRename()
  const ownedArchive = useOwnedWorkspaceArchive()
  const isEditing = ownedRename.enabled ? !!ownedRename.draft : legacyIsEditing
  const editName = ownedRename.enabled
    ? ownedRename.draft?.name ?? ""
    : legacyEditName
  const [workspaceBrowserOpen, setWorkspaceBrowserOpen] = React.useState(false)
  const [workspaceSwitcherOpen, setWorkspaceSwitcherOpen] = React.useState(false)
  const [workspaceSettingsOpen, setWorkspaceSettingsOpen] = React.useState(false)
  const [shortcutsModalOpen, setShortcutsModalOpen] = React.useState(false)
  const [agentTaskModalOpen, setAgentTaskModalOpen] = React.useState(false)
  const [agentTaskModalPrefill, setAgentTaskModalPrefill] =
    React.useState<WorkspaceAgentTaskPrefill | null>(null)
  const lastAgentTaskHandoffSignalRef = React.useRef(0)
  const [acpHistoryModalOpen, setAcpHistoryModalOpen] = React.useState(false)
  const [sandboxDiagnosticsOpen, setSandboxDiagnosticsOpen] = React.useState(false)
  const [deleteConfirmOpen, setDeleteConfirmOpen] = React.useState(false)
  const [deleteConfirmInput, setDeleteConfirmInput] = React.useState("")
  const [deleteTargetWorkspace, setDeleteTargetWorkspace] = React.useState<{
    id: string
    name: string
    sourceCount: number
  } | null>(null)
  const [telemetrySummaryOpen, setTelemetrySummaryOpen] = React.useState(false)
  const [telemetryLoading, setTelemetryLoading] = React.useState(false)
  const [telemetryResetting, setTelemetryResetting] = React.useState(false)
  const [telemetrySummary, setTelemetrySummary] =
    React.useState<ResearchWorkspaceTelemetryState | null>(null)
  const [rolloutSubjectId, setRolloutSubjectId] = React.useState("")
  const [rolloutPercentages, setRolloutPercentages] = React.useState<
    Record<WorkspaceRolloutControlKey, number>
  >({
    research_workspace_provenance_v1: 100,
    research_workspace_status_guardrails_v1: 100,
    watchlists_ia_reduced_nav_v1: 100
  })
  const [workspaceSearchQuery, setWorkspaceSearchQuery] = React.useState("")
  const [workspaceCollectionDraft, setWorkspaceCollectionDraft] = React.useState("")
  const [workspaceCollectionFilter, setWorkspaceCollectionFilter] =
    React.useState("all")
  const PINNED_STORAGE_KEY = "tldw:research-workspace:pinned-workspaces:v1"
  const [pinnedWorkspaceIds, setPinnedWorkspaceIds] = React.useState<Set<string>>(() => {
    try {
      const raw = window.localStorage.getItem(PINNED_STORAGE_KEY)
      if (raw) return new Set(JSON.parse(raw) as string[])
    } catch { /* ignore */ }
    return new Set()
  })
  const togglePinWorkspace = React.useCallback((id: string) => {
    setPinnedWorkspaceIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      try {
        window.localStorage.setItem(PINNED_STORAGE_KEY, JSON.stringify([...next]))
      } catch { /* ignore */ }
      return next
    })
  }, [])
  const [shareDialogOpen, setShareDialogOpen] = React.useState(false)
  const [importDialogOpen, setImportDialogOpen] = React.useState(false)
  const ownedBanner = useOwnedWorkspaceBanner()
  const bannerOrigin = useWorkspaceStore((s) => s.activeWorkspaceOrigin)
  const bannerWorkspaceId = useWorkspaceStore((s) => s.workspaceId)
  const bannerAttempt = useWorkspaceStore((s) => s.ownedWorkspaceAttempt)
  const legacyBannerLifetime = React.useMemo(
    () => ({
      origin: bannerOrigin,
      workspaceId: bannerWorkspaceId,
      attempt: bannerAttempt,
      active: true,
      editor: 0,
      upload: 0
    }),
    [bannerOrigin, bannerWorkspaceId, bannerAttempt]
  )
  const [legacyBannerModalOpen, setBannerModalOpen] = React.useState(false)
  const [legacyBannerTitleDraft, setBannerTitleDraft] = React.useState("")
  const [legacyBannerSubtitleDraft, setBannerSubtitleDraft] = React.useState("")
  const [legacyBannerImageDraft, setBannerImageDraft] =
    React.useState<WorkspaceBannerImage | null>(null)
  const [bannerImageUploading, setBannerImageUploading] = React.useState(false)
  const [legacyBannerModalError, setBannerModalError] =
    React.useState<string | null>(null)
  React.useEffect(() => {
    legacyBannerLifetime.active = true
    setBannerModalOpen(false)
    setBannerImageUploading(false)
    setBannerModalError(null)
    return () => {
      legacyBannerLifetime.active = false
      legacyBannerLifetime.editor += 1
      legacyBannerLifetime.upload += 1
    }
  }, [legacyBannerLifetime])
  const legacyBannerCurrent = (editor: number, upload?: number) => {
    const state = useWorkspaceStore.getState()
    return (
      legacyBannerLifetime.active &&
      legacyBannerLifetime.editor === editor &&
      (upload === undefined || legacyBannerLifetime.upload === upload) &&
      state.activeWorkspaceOrigin?.kind !== "server-owned" &&
      state.activeWorkspaceOrigin === legacyBannerLifetime.origin &&
      state.workspaceId === legacyBannerLifetime.workspaceId &&
      state.ownedWorkspaceAttempt === legacyBannerLifetime.attempt
    )
  }
  const bannerModalOpen = ownedBanner.enabled
    ? ownedBanner.isOpen
    : legacyBannerModalOpen
  const bannerTitleDraft = ownedBanner.enabled
    ? ownedBanner.draft?.title ?? ""
    : legacyBannerTitleDraft
  const bannerSubtitleDraft = ownedBanner.enabled
    ? ownedBanner.draft?.subtitle ?? ""
    : legacyBannerSubtitleDraft
  const bannerImageDraft = ownedBanner.enabled ? null : legacyBannerImageDraft
  const bannerModalError = ownedBanner.enabled
    ? ownedBanner.error &&
      t(`playground:workspace.ownedBanner.${ownedBanner.error}`)
    : legacyBannerModalError
  const bannerImagesUnavailableId = React.useId()
  const ownedAssistant = useOwnedWorkspaceAssistant()
  const [legacyDefaultAssistantModalOpen, setDefaultAssistantModalOpen] =
    React.useState(false)
  const [legacyDefaultAssistantLoading, setDefaultAssistantLoading] =
    React.useState(false)
  const [legacyDefaultAssistantSaving, setDefaultAssistantSaving] =
    React.useState(false)
  const [legacyDefaultAssistantError, setDefaultAssistantError] =
    React.useState<string | null>(null)
  const [legacyDefaultAssistantWorkspace, setDefaultAssistantWorkspace] =
    React.useState<WorkspaceApiResponse | null>(null)

  React.useEffect(() => {
    if (agentTaskHandoffOpenSignal <= 0) return
    if (lastAgentTaskHandoffSignalRef.current === agentTaskHandoffOpenSignal) return
    lastAgentTaskHandoffSignalRef.current = agentTaskHandoffOpenSignal
    setAgentTaskModalPrefill(agentTaskPrefill)
    setAgentTaskModalOpen(true)
  }, [agentTaskHandoffOpenSignal, agentTaskPrefill])
  const [legacyPersonaProfiles, setPersonaProfiles] = React.useState<
    PersonaProfileSummary[]
  >([])
  const [legacyDefaultAssistantPersonaId, setDefaultAssistantPersonaId] =
    React.useState("")
  const [legacyDefaultAssistantMemoryMode, setDefaultAssistantMemoryMode] =
    React.useState<WorkspacePersonaMemoryMode>("read_only")
  const [
    legacyDefaultAssistantConfirmReadWrite,
    setDefaultAssistantConfirmReadWrite
  ] = React.useState(false)
  const defaultAssistantModalOpen = ownedAssistant.enabled
    ? ownedAssistant.isOpen
    : legacyDefaultAssistantModalOpen
  const defaultAssistantLoading = ownedAssistant.enabled
    ? ownedAssistant.loading
    : legacyDefaultAssistantLoading
  const defaultAssistantSaving = ownedAssistant.enabled
    ? ownedAssistant.saving
    : legacyDefaultAssistantSaving
  const defaultAssistantError = ownedAssistant.enabled
    ? ownedAssistant.error &&
      t(`playground:workspace.ownedAssistant.${ownedAssistant.error}`)
    : legacyDefaultAssistantError
  const defaultAssistantWorkspace = ownedAssistant.enabled
    ? ownedAssistant.workspace
    : legacyDefaultAssistantWorkspace
  const personaProfiles = ownedAssistant.enabled
    ? ownedAssistant.personas
    : legacyPersonaProfiles
  const defaultAssistantPersonaId = ownedAssistant.enabled
    ? ownedAssistant.draft?.assistantId ?? ""
    : legacyDefaultAssistantPersonaId
  const defaultAssistantMemoryMode = ownedAssistant.enabled
    ? ownedAssistant.draft?.personaMemoryMode ?? "read_only"
    : legacyDefaultAssistantMemoryMode
  const defaultAssistantConfirmReadWrite = ownedAssistant.enabled
    ? ownedAssistant.confirmed
    : legacyDefaultAssistantConfirmReadWrite
  const defaultAssistantRequestIdRef = React.useRef(0)
  const lastConnectivityStatusRef = React.useRef<string | null>(null)
  const bannerFileInputRef = React.useRef<HTMLInputElement | null>(null)
  // ADR-145: Internal telemetry SQL formulas & rollout % controls are hidden from end users
  // unless explicit developer diagnostics mode is enabled.
  const devToolsEnabled = React.useMemo(() => {
    if (typeof window === "undefined") return false
    try {
      return window.localStorage.getItem("tldw_dev_tools") === "true"
    } catch {
      return false
    }
  }, [])
  const telemetrySummaryEnabled =
    devToolsEnabled && (provenanceEnabled || statusGuardrailsEnabled)
  const shortcutModifierLabel = React.useMemo(() => {
    if (typeof navigator === "undefined") return "Cmd/Ctrl"
    return /mac|iphone|ipad|ipod/i.test(navigator.platform) ? "Cmd" : "Ctrl"
  }, [])
  const connectionState = useConnectionStore((s) => s.state)
  const connectionIndicator = React.useMemo(() => {
    const uxState = deriveConnectionUxState(connectionState)
    if (uxState === "connected_ok") {
      return {
        telemetryStatus:
          "connected" satisfies WorkspaceHeaderConnectionTelemetryStatus,
        dotClass: "bg-success",
        label: t("playground:workspace.syncStatusSynced", "Synced")
      }
    }
    if (
      uxState === "testing" ||
      uxState === "connected_degraded" ||
      uxState === "demo_mode"
    ) {
      return {
        telemetryStatus:
          "degraded" satisfies WorkspaceHeaderConnectionTelemetryStatus,
        dotClass: "bg-warning",
        label: getDesignSystemState("degraded")?.label ?? DESIGN_SYSTEM_STATES.degraded.label
      }
    }
    return {
      telemetryStatus:
        "disconnected" satisfies WorkspaceHeaderConnectionTelemetryStatus,
      dotClass: "bg-error",
      label: t("playground:workspace.syncStatusOffline", "Offline")
    }
  }, [connectionState, t])

  const workspaceName = useWorkspaceStore((s) => s.workspaceName)
  const workspaceId = useWorkspaceStore((s) => s.workspaceId)
  const workspaceTag = useWorkspaceStore((s) => s.workspaceTag)
  const {
    context: serverWorkspaceContext,
    loading: serverWorkspaceContextLoading
  } = useActiveWorkspaceContext({
    workspaceId,
    refreshKey: serverContextRefreshVersion
  })
  const workspaceBanner = useWorkspaceStore((s) => s.workspaceBanner) || {
    title: "",
    subtitle: "",
    image: null
  }
  const sources = useWorkspaceStore((s) => s.sources)
  const setWorkspaceName = useWorkspaceStore((s) => s.setWorkspaceName)
  const setWorkspaceBanner =
    useWorkspaceStore((s) => s.setWorkspaceBanner) || (() => undefined)
  const clearWorkspaceBannerImage =
    useWorkspaceStore((s) => s.clearWorkspaceBannerImage) || (() => undefined)
  const resetWorkspaceBanner =
    useWorkspaceStore((s) => s.resetWorkspaceBanner) || (() => undefined)
  const currentNote = useWorkspaceStore((s) => s.currentNote)
  const setCurrentNote = useWorkspaceStore((s) => s.setCurrentNote)
  const savedWorkspaces = useWorkspaceStore((s) => s.savedWorkspaces)
  const archivedWorkspaces = useWorkspaceStore((s) => s.archivedWorkspaces)
  const workspaceCollections = useWorkspaceStore((s) => s.workspaceCollections)
  const createNewWorkspace = useWorkspaceStore((s) => s.createNewWorkspace)
  const createWorkspaceCollection = useWorkspaceStore(
    (s) => s.createWorkspaceCollection
  )
  const deleteWorkspaceCollection = useWorkspaceStore(
    (s) => s.deleteWorkspaceCollection
  )
  const assignWorkspaceToCollection = useWorkspaceStore(
    (s) => s.assignWorkspaceToCollection
  )
  const exportWorkspaceBundle = useWorkspaceStore((s) => s.exportWorkspaceBundle)
  const importWorkspaceBundle = useWorkspaceStore((s) => s.importWorkspaceBundle)
  const switchWorkspace = useWorkspaceStore((s) => s.switchWorkspace)
  const duplicateWorkspace = useWorkspaceStore((s) => s.duplicateWorkspace)
  const archiveWorkspace = useWorkspaceStore((s) => s.archiveWorkspace)
  const restoreArchivedWorkspace = useWorkspaceStore(
    (s) => s.restoreArchivedWorkspace
  )
  const deleteWorkspace = useWorkspaceStore((s) => s.deleteWorkspace)
  const restoreArtifact = useWorkspaceStore((s) => s.restoreArtifact)
  const pendingAcpDrafts = React.useRef(new Map<string, { draft: GeneratedArtifact; intent: string }>())
  React.useLayoutEffect(() => {
    pendingAcpDrafts.current.clear()
    return watchChatAccountChanges((invalidated) => {
      if (invalidated) pendingAcpDrafts.current.clear()
    })
  }, [workspaceId])
  const captureUndoSnapshot = useWorkspaceStore((s) => s.captureUndoSnapshot)
  const restoreUndoSnapshot = useWorkspaceStore((s) => s.restoreUndoSnapshot)
  const saveCurrentWorkspace = useWorkspaceStore((s) => s.saveCurrentWorkspace)

  React.useEffect(() => {
    if (!statusGuardrailsEnabled) {
      lastConnectivityStatusRef.current = null
      return
    }
    const nextStatus = connectionIndicator.telemetryStatus
    const previousStatus = lastConnectivityStatusRef.current
    if (previousStatus === nextStatus) return

    void trackResearchWorkspaceTelemetry({
      type: "connectivity_state_changed",
      workspace_id: workspaceId || null,
      from: previousStatus,
      to: nextStatus
    })

    lastConnectivityStatusRef.current = nextStatus
  }, [connectionIndicator.telemetryStatus, statusGuardrailsEnabled, workspaceId])

  const handleStartEdit = () => {
    if (ownedRename.enabled) {
      ownedRename.start()
      return
    }
    setEditName(workspaceName || "New Research")
    setIsEditing(true)
  }

  const handleSaveEdit = () => {
    if (ownedRename.enabled) {
      void ownedRename.save()
      return
    }
    if (editName.trim()) {
      setWorkspaceName(editName.trim())
    }
    setIsEditing(false)
  }

  const handleCancelEdit = () => {
    if (ownedRename.enabled) {
      ownedRename.cancel()
      return
    }
    setIsEditing(false)
    setEditName("")
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") {
      handleSaveEdit()
    } else if (e.key === "Escape") {
      handleCancelEdit()
    }
  }

  const handleGoToSimpleChat = () => {
    // Save current workspace before navigating to Simple Chat
    saveCurrentWorkspace()
    navigate("/chat")
  }

  const handleOpenChatWorkspace = () => {
    saveCurrentWorkspace()
    navigate("/chat-workspace")
  }

  const handleOpenWorkspacesManager = () => {
    saveCurrentWorkspace()
    navigate(WORKSPACES_PATH)
  }

  const handleOpenAgentTaskModal = () => {
    setAgentTaskModalPrefill(null)
    setAgentTaskModalOpen(true)
  }

  const handleCloseAgentTaskModal = () => {
    setAgentTaskModalOpen(false)
    setAgentTaskModalPrefill(null)
  }

  const handleOpenAcpHistoryModal = () => {
    setAcpHistoryModalOpen(true)
  }

  const handleCloseAcpHistoryModal = () => {
    setAcpHistoryModalOpen(false)
  }

  const handleSaveAcpRunArtifact = React.useCallback(
    async (input: WorkspaceACPRunArtifactSaveInput) => {
      const isCurrent = () => input.isCurrent() && !input.scope.scopeSignal.aborted &&
        !input.scope.scopeInvalidatedSignal.aborted &&
        useWorkspaceStore.getState().workspaceId === input.workspaceId
      const assertCurrent = () => {
        if (!isCurrent()) throw createServicePromptScopeChangedError()
      }
      assertCurrent()
      const deadline = performance.now() + 15000
      const key = JSON.stringify([input.scope.scopeKey, input.workspaceId, input.runId])
      const intent = JSON.stringify([input.projectId, input.projectName, input.taskId,
        input.taskTitle, input.runId, input.status, input.resultPreview, input.sessionId,
        input.agentType, input.startedAt, input.completedAt, input.links, input.history])
      const pending = pendingAcpDrafts.current.get(key)
      if (pending && pending.intent !== intent) {
        pendingAcpDrafts.current.delete(key)
        throw new Error("The run result changed. Save again to save the currently displayed result as a new version.")
      }
      let draft = pending?.draft
      if (!draft) {
        const rows = await loadWorkspaceArtifacts(input.workspaceId, {
          ...requestScopeFields(input.scope.requestScope),
          abortSignal: AbortSignal.any([input.scope.scopeSignal, input.scope.scopeInvalidatedSignal, AbortSignal.timeout(15000)]),
          timeoutMs: Math.max(1, Math.ceil(deadline - performance.now()))
        })
        assertCurrent()
        if (!Array.isArray(rows) || rows.some(row => row.workspace_id !== input.workspaceId))
          throw new Error("Saved artifacts belong to another workspace.")
        rememberCanonicalArtifactWorkspace(input.workspaceId, input.scope.scopeKey)
        const rootArtifactId = `acp-run-${input.runId}`
        const versionIdPrefix = `${rootArtifactId}-v`
        const currentArtifacts = rows.map(mapServerArtifactToLocal)
        const priorVersions = currentArtifacts.filter(
          (artifact: GeneratedArtifact) =>
            artifact.rootArtifactId === rootArtifactId ||
            artifact.artifactVersionId?.startsWith(versionIdPrefix)
        )
        const getArtifactVersion = (artifact: GeneratedArtifact): number => {
          const suffix = artifact.artifactVersionId?.startsWith(versionIdPrefix)
            ? artifact.artifactVersionId.slice(versionIdPrefix.length)
            : ""
          return suffix && /^\d+$/.test(suffix) ? Number(suffix) : artifact.version ?? 0
        }
        const previousArtifact = priorVersions.reduce<GeneratedArtifact | null>(
          (latest, artifact) => {
            if (!latest) return artifact
            return getArtifactVersion(artifact) > getArtifactVersion(latest)
              ? artifact
              : latest
          },
          null
        )
        const version = (previousArtifact ? getArtifactVersion(previousArtifact) : 0) + 1
        const artifactVersionId = `${rootArtifactId}-v${version}`
        const savedAt = new Date()
        const parsedCompletedAt = input.completedAt
          ? new Date(input.completedAt)
          : savedAt
        const completedAt = Number.isNaN(parsedCompletedAt.getTime())
          ? savedAt
          : parsedCompletedAt

        draft = bindWorkspaceArtifactOrigin({
          id: artifactVersionId, createdAt: savedAt,
          type: "report",
          status: "completed",
          title: t(
            "playground:workspace.savedAgentResultTitle",
            "Agent result: {{taskTitle}}",
            { taskTitle: input.taskTitle }
          ),
          content: input.resultPreview,
          previewText: input.resultPreview,
          summary: input.resultPreview,
          version,
          artifactVersionId,
          rootArtifactId,
          previousVersionId: previousArtifact?.artifactVersionId,
          projectId: String(input.projectId),
          taskId: String(input.taskId),
          ownerScope: "research_workspace",
          ownerId: input.workspaceId,
          producerMetadata: {
            producerType: "acp_agent_task",
            producerId: String(input.taskId),
            runId: String(input.runId),
            sessionId: input.sessionId || undefined,
            taskId: String(input.taskId),
            projectId: String(input.projectId),
            agentType: input.agentType || undefined,
            links: input.links
          },
          versionMetadata: {
            revisionReason: "Saved from ACP run history",
            versionLabel: `v${version}`
          },
          data: {
            acpRun: {
              runId: input.runId,
              sessionId: input.sessionId,
              status: input.status,
              agentType: input.agentType,
              startedAt: input.startedAt,
              completedAt: input.completedAt,
              savedAt: savedAt.toISOString(),
              artifactCount: input.history?.artifact_count ?? 0,
              diagnosticCount: input.history?.diagnostic_count ?? 0,
              auditEventCount: input.history?.audit_event_count ?? 0,
              eventCount: input.history?.event_count ?? 0
            }
          },
          completedAt
        }, input.scope.scopeKey, input.workspaceId)
        pendingAcpDrafts.current.set(key, { draft, intent })
      }
      let saved: GeneratedArtifact
      try {
        saved = await persistWorkspaceArtifact(draft, {
          workspaceId: input.workspaceId, scope: input.scope,
          isCurrent: () => isCurrent() && pendingAcpDrafts.current.get(key)?.draft === draft,
          deadline
        })
      } catch (error) {
        if ((error as { status?: number })?.status === 409 ||
          (error instanceof Error && error.message === "This saved draft changed. Reload it before saving another revision."))
          pendingAcpDrafts.current.delete(key)
        throw error
      }
      assertCurrent()
      restoreArtifact({ ...saved, completedAt: saved.completedAt ?? draft.completedAt }, { index: 0 })
      pendingAcpDrafts.current.delete(key)
      messageApi.success(
        t(
          "playground:workspace.acpRunSavedToStudio",
          "Agent result saved to Studio outputs."
        )
      )
      saveCurrentWorkspace()
    },
    [restoreArtifact, messageApi, saveCurrentWorkspace, t]
  )

  const applyDefaultAssistantWorkspaceState = (
    workspace: WorkspaceApiResponse
  ) => {
    setDefaultAssistantWorkspace(workspace)
    setDefaultAssistantPersonaId(workspace.assistantDefaults?.assistantId ?? "")
    setDefaultAssistantMemoryMode(
      workspace.assistantDefaults?.personaMemoryMode ?? "read_only"
    )
    setDefaultAssistantConfirmReadWrite(false)
  }

  const resetDefaultAssistantModalState = () => {
    setDefaultAssistantWorkspace(null)
    setPersonaProfiles([])
    setDefaultAssistantPersonaId("")
    setDefaultAssistantMemoryMode("read_only")
    setDefaultAssistantConfirmReadWrite(false)
  }

  const syncDefaultAssistantWorkspaceState = (
    workspace: WorkspaceApiResponse
  ) => {
    useWorkspaceStore.setState((state) => {
      if (state.workspaceId !== workspace.id) return {}
      return {
        assistantDefaults: workspace.assistantDefaults ?? null,
        effectiveAssistantDefault: workspace.effectiveAssistantDefault ?? null
      }
    })

    const currentState = useWorkspaceStore.getState()
    if (currentState.workspaceId === workspace.id) {
      currentState.saveCurrentWorkspace()
    }
  }

  const handleOpenDefaultAssistantModal = async () => {
    if (ownedAssistant.enabled) {
      await ownedAssistant.open()
      return
    }
    if (!workspaceId) return
    const requestId = ++defaultAssistantRequestIdRef.current

    setDefaultAssistantModalOpen(true)
    setDefaultAssistantLoading(true)
    setDefaultAssistantError(null)
    resetDefaultAssistantModalState()
    try {
      const [workspace, personas] = await Promise.all([
        tldwClient.getWorkspace(workspaceId),
        tldwClient.listPersonaProfiles()
      ])
      if (requestId !== defaultAssistantRequestIdRef.current) return
      applyDefaultAssistantWorkspaceState(workspace)
      setPersonaProfiles(personas)
    } catch {
      if (requestId !== defaultAssistantRequestIdRef.current) return
      resetDefaultAssistantModalState()
      setDefaultAssistantError(
        t(
          "playground:workspace.defaultAssistantLoadError",
          "Could not load default assistant settings."
        )
      )
    } finally {
      if (requestId === defaultAssistantRequestIdRef.current) {
        setDefaultAssistantLoading(false)
      }
    }
  }

  const handleCloseDefaultAssistantModal = () => {
    if (ownedAssistant.enabled) {
      ownedAssistant.cancel()
      return
    }
    defaultAssistantRequestIdRef.current += 1
    setDefaultAssistantModalOpen(false)
    setDefaultAssistantLoading(false)
    setDefaultAssistantError(null)
    setDefaultAssistantSaving(false)
    resetDefaultAssistantModalState()
  }

  const handleDefaultAssistantMemoryModeChange = (
    event: React.ChangeEvent<HTMLSelectElement>
  ) => {
    const nextMode = event.target.value as WorkspacePersonaMemoryMode
    if (ownedAssistant.enabled) {
      ownedAssistant.changeMode(nextMode)
      return
    }
    setDefaultAssistantMemoryMode(nextMode)
    if (nextMode !== "read_write") {
      setDefaultAssistantConfirmReadWrite(false)
    }
  }

  const buildDefaultAssistantPayload = (): WorkspaceAssistantDefaults => ({
    assistantKind: "persona",
    assistantId: defaultAssistantPersonaId.trim(),
    personaMemoryMode: defaultAssistantMemoryMode,
    voice: null,
    style: null,
    toolPolicyProfileId: null
  })

  const handleSaveDefaultAssistant = async () => {
    if (ownedAssistant.enabled) {
      await ownedAssistant.save()
      return
    }
    if (!defaultAssistantWorkspace) return
    const loadedWorkspaceId = defaultAssistantWorkspace.id?.trim()
    if (!loadedWorkspaceId) return
    if (!defaultAssistantPersonaId.trim()) {
      setDefaultAssistantError(
        t(
          "playground:workspace.defaultAssistantSelectRequired",
          "Select a Persona before saving."
        )
      )
      return
    }
    if (
      defaultAssistantMemoryMode === "read_write" &&
      !defaultAssistantConfirmReadWrite
    ) {
      setDefaultAssistantError(
        t(
          "playground:workspace.defaultAssistantReadWriteConfirmRequired",
          "Confirm read-write memory access before saving."
        )
      )
      return
    }

    setDefaultAssistantSaving(true)
    setDefaultAssistantError(null)
    try {
      const updatedWorkspace = await tldwClient.patchWorkspace(loadedWorkspaceId, {
        version: defaultAssistantWorkspace.version,
        assistantDefaults: buildDefaultAssistantPayload(),
        ...(defaultAssistantMemoryMode === "read_write"
          ? { confirmReadWriteAssistantDefault: true }
          : {})
      })
      applyDefaultAssistantWorkspaceState(updatedWorkspace)
      syncDefaultAssistantWorkspaceState(updatedWorkspace)
      setDefaultAssistantModalOpen(false)
      messageApi.success(
        t(
          "playground:workspace.defaultAssistantSaved",
          "Default assistant updated"
        )
      )
    } catch {
      setDefaultAssistantError(
        t(
          "playground:workspace.defaultAssistantSaveError",
          "Could not save default assistant settings."
        )
      )
    } finally {
      setDefaultAssistantSaving(false)
    }
  }

  const handleClearDefaultAssistant = async () => {
    if (ownedAssistant.enabled) {
      await ownedAssistant.save(true)
      return
    }
    if (!defaultAssistantWorkspace) return
    const loadedWorkspaceId = defaultAssistantWorkspace.id?.trim()
    if (!loadedWorkspaceId) return

    setDefaultAssistantSaving(true)
    setDefaultAssistantError(null)
    try {
      const updatedWorkspace = await tldwClient.patchWorkspace(loadedWorkspaceId, {
        version: defaultAssistantWorkspace.version,
        assistantDefaults: null
      })
      applyDefaultAssistantWorkspaceState(updatedWorkspace)
      syncDefaultAssistantWorkspaceState(updatedWorkspace)
      setDefaultAssistantModalOpen(false)
      messageApi.success(
        t(
          "playground:workspace.defaultAssistantCleared",
          "Default assistant cleared"
        )
      )
    } catch {
      setDefaultAssistantError(
        t(
          "playground:workspace.defaultAssistantClearError",
          "Could not clear default assistant settings."
        )
      )
    } finally {
      setDefaultAssistantSaving(false)
    }
  }

  const handleOpenAgentTasksPage = () => {
    setAgentTaskModalOpen(false)
    setAgentTaskModalPrefill(null)
    setAcpHistoryModalOpen(false)
    const canonicalWorkspaceId = workspaceId?.trim()
    if (!canonicalWorkspaceId) {
      navigate("/agent-tasks")
      return
    }
    const params = new URLSearchParams({ workspace: canonicalWorkspaceId })
    navigate(`/agent-tasks?${params.toString()}`)
  }

  const handleCreateNewWorkspace = () => {
    createNewWorkspace()
  }

  const handleCreateWorkspaceFromTemplate = (templateId: string) => {
    const template = WORKSPACE_TEMPLATE_PRESETS.find(
      (candidate) => candidate.id === templateId
    )
    if (!template) return

    createNewWorkspace(template.workspaceName)
    setCurrentNote({
      id: undefined,
      title: template.noteTitle,
      content: buildWorkspaceTemplateNoteContent(template),
      keywords: Array.from(new Set([...template.keywords, "template"])),
      version: undefined,
      isDirty: true
    })

    const templateMessageKey = `workspace-template-${template.id}`
    const content = t(
      "playground:workspace.templateAppliedDetailed",
      "{{template}} template applied. Added outline, source checklist, suggested prompts, and Studio recommendations.",
      { template: template.label }
    )
    const maybeOpen = (messageApi as { open?: (config: unknown) => void }).open
    const messageConfig = {
      key: templateMessageKey,
      type: "success",
      duration: 8,
      content: renderWorkspaceMessageActionContent(
        content,
        <Button
          type="link"
          size="small"
          onClick={() => {
            createNewWorkspace()
            messageApi.destroy(templateMessageKey)
          }}
        >
          {t("playground:workspace.startOver", "Start over")}
        </Button>
      )
    }
    if (typeof maybeOpen === "function") {
      maybeOpen(messageConfig)
    } else {
      messageApi.success(content)
    }
  }

  const handleSwitchWorkspace = (id: string) => {
    // Finalize and discard pending undo actions to prevent cross-workspace undo
    clearAllPendingUndoActions()
    if (currentNote?.isDirty) {
      const confirmModal = Modal.confirm({
        title: t(
          "playground:workspace.unsavedNoteTitle",
          "Unsaved note changes"
        ),
        content: t(
          "playground:workspace.unsavedNoteMessage",
          "You have unsaved changes in your note. What would you like to do?"
        ),
        okText: t("playground:workspace.saveAndSwitch", "Save & Switch"),
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => {
          saveCurrentWorkspace()
          switchWorkspace(id)
        },
        footer: (_, { OkBtn, CancelBtn }) => (
          <>
            <CancelBtn />
            <Button
              onClick={() => {
                confirmModal.destroy()
                switchWorkspace(id)
              }}
            >
              {t("playground:workspace.discardAndSwitch", "Discard & Switch")}
            </Button>
            <OkBtn />
          </>
        )
      })
      return
    }
    switchWorkspace(id)
  }

  const handleOpenWorkspaceBrowser = () => {
    setWorkspaceSearchQuery("")
    setWorkspaceBrowserOpen(true)
  }

  const handleCloseWorkspaceBrowser = () => {
    setWorkspaceBrowserOpen(false)
    setWorkspaceSearchQuery("")
  }

  const handleOpenShortcutsModal = () => {
    setShortcutsModalOpen(true)
  }

  const handleCloseShortcutsModal = () => {
    setShortcutsModalOpen(false)
  }

  const handleOpenCustomizeBannerModal = () => {
    if (ownedBanner.enabled) {
      void ownedBanner.open()
      return
    }
    if (!legacyBannerCurrent(legacyBannerLifetime.editor)) return
    legacyBannerLifetime.editor += 1
    legacyBannerLifetime.upload += 1
    setBannerImageUploading(false)
    setBannerTitleDraft(workspaceBanner.title || "")
    setBannerSubtitleDraft(workspaceBanner.subtitle || "")
    setBannerImageDraft(workspaceBanner.image || null)
    setBannerModalError(null)
    setBannerModalOpen(true)
  }

  const handleCloseCustomizeBannerModal = () => {
    if (ownedBanner.enabled) {
      ownedBanner.cancel()
      return
    }
    if (!legacyBannerCurrent(legacyBannerLifetime.editor)) return
    legacyBannerLifetime.editor += 1
    legacyBannerLifetime.upload += 1
    setBannerModalOpen(false)
    setBannerModalError(null)
    setBannerImageUploading(false)
  }

  const handleSaveCustomizeBanner = () => {
    if (ownedBanner.enabled) {
      void ownedBanner.save()
      return
    }
    if (!legacyBannerCurrent(legacyBannerLifetime.editor)) return
    if (workspaceBanner.image && !bannerImageDraft) {
      clearWorkspaceBannerImage()
    }
    setWorkspaceBanner({
      title: bannerTitleDraft,
      subtitle: bannerSubtitleDraft,
      image: bannerImageDraft
    })
    legacyBannerLifetime.editor += 1
    legacyBannerLifetime.upload += 1
    setBannerModalOpen(false)
    setBannerModalError(null)
    messageApi.success(
      t("playground:workspace.customizeBannerSaved", "Banner updated")
    )
  }

  const handleResetCustomizeBanner = () => {
    if (ownedBanner.enabled && !ownedBanner.canSave) return
    const editor = legacyBannerLifetime.editor
    // This closure retains the exact owned modal, not a callback read after confirmation.
    const resetOwnedBanner = ownedBanner.enabled ? ownedBanner.save : null
    Modal.confirm({
      title: t("playground:workspace.customizeBannerResetTitle", "Reset banner?"),
      content: ownedBanner.enabled
        ? t("playground:workspace.ownedBanner.resetMessage")
        : t(
            "playground:workspace.customizeBannerResetMessage",
            "This clears title, subtitle, and image for this workspace banner."
          ),
      okText: t("playground:workspace.customizeBannerReset", "Reset banner"),
      okButtonProps: { danger: true },
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => {
        if (resetOwnedBanner) return resetOwnedBanner(true)
        if (!legacyBannerCurrent(editor)) return
        resetWorkspaceBanner()
        legacyBannerLifetime.editor += 1
        legacyBannerLifetime.upload += 1
        setBannerTitleDraft("")
        setBannerSubtitleDraft("")
        setBannerImageDraft(null)
        setBannerModalOpen(false)
        setBannerModalError(null)
      },
      centered: true,
      mask: { closable: false }
    })
  }

  const handleBannerImageFileChange = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0]
    event.target.value = ""
    const editor = legacyBannerLifetime.editor
    if (!file || !legacyBannerModalOpen || !legacyBannerCurrent(editor)) return
    const upload = ++legacyBannerLifetime.upload

    setBannerImageUploading(true)
    setBannerModalError(null)
    try {
      const normalizedImage = await normalizeWorkspaceBannerImage(file)
      if (!legacyBannerCurrent(editor, upload)) return
      setBannerImageDraft(normalizedImage)
    } catch (error) {
      if (!legacyBannerCurrent(editor, upload)) return
      if (error instanceof WorkspaceBannerImageNormalizationError) {
        if (error.code === "unsupported_mime_type") {
          setBannerModalError(
            t(
              "playground:workspace.customizeBannerUnsupportedType",
              "Upload a JPG, PNG, or WebP image."
            )
          )
        } else if (error.code === "image_too_large") {
          setBannerModalError(
            t(
              "playground:workspace.customizeBannerTooLarge",
              "Image is too large after processing. Try a smaller image."
            )
          )
        } else {
          setBannerModalError(
            t(
              "playground:workspace.customizeBannerProcessingError",
              "Could not process that image. Try another file."
            )
          )
        }
      } else {
        setBannerModalError(
          t(
            "playground:workspace.customizeBannerProcessingError",
            "Could not process that image. Try another file."
          )
        )
      }
      return
    } finally {
      if (legacyBannerCurrent(editor, upload)) setBannerImageUploading(false)
    }
  }

  const handlePromptBannerImageUpload = () => {
    if (!legacyBannerCurrent(legacyBannerLifetime.editor)) return
    bannerFileInputRef.current?.click()
  }

  const handleRemoveBannerImage = () => {
    if (!legacyBannerCurrent(legacyBannerLifetime.editor)) return
    legacyBannerLifetime.upload += 1
    setBannerImageUploading(false)
    setBannerImageDraft(null)
    setBannerModalError(null)
  }

  const loadTelemetrySummary = React.useCallback(async () => {
    setTelemetryLoading(true)
    try {
      const snapshot = await getResearchWorkspaceTelemetryState()
      setTelemetrySummary(snapshot)
    } finally {
      setTelemetryLoading(false)
    }
  }, [])

  const loadRolloutControls = React.useCallback(() => {
    if (typeof window === "undefined") return

    try {
      const storedSubjectId = window.localStorage.getItem(
        FEATURE_ROLLOUT_SUBJECT_ID_STORAGE_KEY
      )
      setRolloutSubjectId(storedSubjectId?.trim() || "")
      setRolloutPercentages({
        research_workspace_provenance_v1: normalizeRolloutPercentage(
          window.localStorage.getItem(
            FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS.research_workspace_provenance_v1
          ),
          100
        ),
        research_workspace_status_guardrails_v1: normalizeRolloutPercentage(
          window.localStorage.getItem(
            FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS
              .research_workspace_status_guardrails_v1
          ),
          100
        ),
        watchlists_ia_reduced_nav_v1: normalizeRolloutPercentage(
          window.localStorage.getItem(
            FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS.watchlists_ia_reduced_nav_v1
          ),
          100
        )
      })
    } catch {
      setRolloutSubjectId("")
      setRolloutPercentages({
        research_workspace_provenance_v1: 100,
        research_workspace_status_guardrails_v1: 100,
        watchlists_ia_reduced_nav_v1: 100
      })
    }
  }, [])

  const handleOpenTelemetrySummary = () => {
    setTelemetrySummaryOpen(true)
    loadRolloutControls()
    void loadTelemetrySummary()
  }

  const handleCloseTelemetrySummary = () => {
    setTelemetrySummaryOpen(false)
  }

  const handleResetTelemetrySummary = async () => {
    setTelemetryResetting(true)
    try {
      await resetResearchWorkspaceTelemetryState()
      await loadTelemetrySummary()
      messageApi.success(
        t(
          "playground:workspace.telemetrySummaryResetSuccess",
          "Telemetry summary reset."
        )
      )
    } catch {
      messageApi.error(
        t(
          "playground:workspace.telemetrySummaryResetError",
          "Unable to reset telemetry summary."
        )
      )
    } finally {
      setTelemetryResetting(false)
    }
  }

  const telemetryCounters = React.useMemo(
    () =>
      TELEMETRY_EVENT_ORDER.map((eventType) => ({
        eventType,
        count: telemetrySummary?.counters?.[eventType] || 0
      })),
    [telemetrySummary]
  )

  const recentTelemetryEvents = React.useMemo(
    () => (telemetrySummary?.recent_events || []).slice(-12).reverse(),
    [telemetrySummary]
  )
  const confusionDashboard = React.useMemo(
    () => buildResearchWorkspaceConfusionDashboardSnapshot(telemetrySummary),
    [telemetrySummary]
  )
  const confusionEventsForExport = React.useMemo(
    () =>
      queryResearchWorkspaceTelemetryEvents(telemetrySummary, {
        eventTypes: RESEARCH_WORKSPACE_CONFUSION_EVENT_TYPES
      }),
    [telemetrySummary]
  )
  const handleSetRolloutPercentage = React.useCallback(
    (flag: WorkspaceRolloutControlKey, percentage: number) => {
      const normalizedPercentage = normalizeRolloutPercentage(percentage, 100)
      setRolloutPercentages((previousState) => ({
        ...previousState,
        [flag]: normalizedPercentage
      }))
      if (typeof window === "undefined") return

      try {
        window.localStorage.setItem(
          FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS[flag],
          String(normalizedPercentage)
        )
        messageApi.success(
          t(
            "playground:workspace.rolloutControlUpdated",
            "Rollout control updated."
          )
        )
      } catch {
        messageApi.error(
          t(
            "playground:workspace.rolloutControlUpdateError",
            "Unable to update rollout control."
          )
        )
      }
    },
    [messageApi, t]
  )
  const handleRegenerateRolloutSubject = React.useCallback(() => {
    const nextSubjectId = createRolloutSubjectId()
    setRolloutSubjectId(nextSubjectId)
    if (typeof window === "undefined") return

    try {
      window.localStorage.setItem(
        FEATURE_ROLLOUT_SUBJECT_ID_STORAGE_KEY,
        nextSubjectId
      )
      messageApi.success(
        t(
          "playground:workspace.rolloutSubjectRegenerated",
          "Rollout subject regenerated."
        )
      )
    } catch {
      messageApi.error(
        t(
          "playground:workspace.rolloutSubjectRegenerateError",
          "Unable to regenerate rollout subject."
        )
      )
    }
  }, [messageApi, t])
  const handleResetRolloutControls = React.useCallback(() => {
    const resetValue = 100
    setRolloutPercentages({
      research_workspace_provenance_v1: resetValue,
      research_workspace_status_guardrails_v1: resetValue,
      watchlists_ia_reduced_nav_v1: resetValue
    })
    if (typeof window === "undefined") return

    try {
      for (const flag of WORKSPACE_ROLLOUT_CONTROL_ORDER) {
        window.localStorage.setItem(
          FEATURE_ROLLOUT_PERCENTAGE_STORAGE_KEYS[flag],
          String(resetValue)
        )
      }
      messageApi.success(
        t(
          "playground:workspace.rolloutControlReset",
          "Rollout controls reset to 100%."
        )
      )
    } catch {
      messageApi.error(
        t(
          "playground:workspace.rolloutControlResetError",
          "Unable to reset rollout controls."
        )
      )
    }
  }, [messageApi, t])

  const formatTelemetryEventLabel = React.useCallback(
    (eventType: ResearchWorkspaceTelemetryEventType) =>
      eventType
        .split("_")
        .map((segment) => segment[0]?.toUpperCase() + segment.slice(1))
        .join(" "),
    []
  )

  const formatTelemetryTimestamp = React.useCallback((value: number) => {
    const date = new Date(value)
    if (Number.isNaN(date.getTime())) return "Unknown"
    return date.toLocaleString()
  }, [])
  const formatTelemetryRate = React.useCallback((value: number) => {
    if (!Number.isFinite(value) || value <= 0) return "0%"
    return `${(value * 100).toFixed(1)}%`
  }, [])
  const createTelemetryExportTimestamp = React.useCallback(() => {
    return new Date().toISOString().replace(/[:.]/g, "-")
  }, [])

  const handleDeleteWorkspace = (id: string, e: React.MouseEvent) => {
    e.stopPropagation()
    const target = savedWorkspaces.find((w) => w.id === id)
    setDeleteTargetWorkspace(
      target
        ? { id: target.id, name: target.name, sourceCount: target.sourceCount }
        : { id, name: workspaceName || "Untitled", sourceCount: sources.length }
    )
    setDeleteConfirmInput("")
    setDeleteConfirmOpen(true)
  }

  const executeDeleteWorkspace = () => {
    if (!deleteTargetWorkspace) return
    const { id } = deleteTargetWorkspace
    setDeleteConfirmOpen(false)
    setDeleteTargetWorkspace(null)
    setDeleteConfirmInput("")

    const undoSnapshot = captureUndoSnapshot()
    const undoHandle = scheduleWorkspaceUndoAction({
      apply: () => {
        deleteWorkspace(id)
      },
      undo: () => {
        restoreUndoSnapshot(undoSnapshot)
      },
      finalize: () => {
        // ADR-145: Propagate workspace deletion to server once undo window closes.
        if (typeof tldwClient.deleteWorkspace === "function") {
          void tldwClient.deleteWorkspace(id).catch((err) => {
            console.warn("WorkspaceHeader: failed to delete workspace on server", err)
          })
        }
      }
    })

    const undoMessageKey = `workspace-delete-undo-${undoHandle.id}`
    const maybeOpen = (messageApi as { open?: (config: unknown) => void })
      .open
    const deletedContent = t(
      "playground:workspace.deleted",
      "Workspace deleted."
    )
    const messageConfig = {
      key: undoMessageKey,
      type: "warning",
      duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
      content: renderWorkspaceMessageActionContent(
        deletedContent,
        <button
          type="button"
          className="rounded border border-border px-2 py-0.5 text-xs font-medium hover:bg-surface2"
          onClick={() => {
            if (undoWorkspaceAction(undoHandle.id)) {
              messageApi.success(
                t(
                  "playground:workspace.restored",
                  "Workspace restored"
                )
              )
            }
            messageApi.destroy(undoMessageKey)
          }}
        >
          {t("common:undo.action", "Undo")}
        </button>
      )
    }
    if (typeof maybeOpen === "function") {
      maybeOpen(messageConfig)
    } else {
      const maybeWarning = (
        messageApi as { warning?: (content: string) => void }
      ).warning
      if (typeof maybeWarning === "function") {
        maybeWarning(deletedContent)
      }
    }
  }

  const handleDuplicateCurrentWorkspace = () => {
    if (!workspaceId) return
    const originalWorkspaceId = workspaceId
    const originalWorkspaceName =
      workspaceName?.trim() ||
      t("playground:workspace.currentWorkspace", "current workspace")
    const duplicatedWorkspaceId = duplicateWorkspace(originalWorkspaceId)
    if (!duplicatedWorkspaceId) {
      messageApi.warning(
        t(
          "playground:workspace.duplicateFailed",
          "Workspace could not be duplicated."
        )
      )
      return
    }

    const messageKey = `workspace-duplicate-${duplicatedWorkspaceId}`
    const content = t(
      "playground:workspace.duplicateSuccessNamed",
      "Duplicated {{name}}. You are editing the new copy.",
      { name: originalWorkspaceName }
    )
    const maybeOpen = (messageApi as { open?: (config: unknown) => void }).open
    const messageConfig = {
      key: messageKey,
      type: "success",
      duration: 6,
      content: renderWorkspaceMessageActionContent(
        content,
        <button
          type="button"
          className="rounded border border-border px-2 py-0.5 text-xs font-medium hover:bg-surface2"
          onClick={() => {
            switchWorkspace(originalWorkspaceId)
            messageApi.destroy(messageKey)
          }}
        >
          {t("playground:workspace.openOriginal", "Open original")}
        </button>
      )
    }
    if (typeof maybeOpen === "function") {
      maybeOpen(messageConfig)
    } else {
      messageApi.success(content)
    }
  }

  const handleArchiveCurrentWorkspace = () => {
    if (!workspaceId) return
    if (ownedArchive.enabled) {
      ownedArchive.open()
      return
    }

    Modal.confirm({
      title: t("playground:workspace.archiveTitle", "Archive current workspace?"),
      content: t(
        "playground:workspace.archiveMessage",
        "You can restore archived workspaces later from this menu."
      ),
      okText: t("playground:workspace.archive", "Archive"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => {
        const undoSnapshot = captureUndoSnapshot()
        const undoHandle = scheduleWorkspaceUndoAction({
          apply: () => {
            archiveWorkspace(workspaceId)
          },
          undo: () => {
            restoreUndoSnapshot(undoSnapshot)
          }
        })

        const undoMessageKey = `workspace-archive-undo-${undoHandle.id}`
        const maybeOpen = (messageApi as { open?: (config: unknown) => void })
          .open
        const archiveContent = t(
          "playground:workspace.archived",
          "Workspace archived."
        )
        const messageConfig = {
          key: undoMessageKey,
          type: "warning",
          duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
          content: renderWorkspaceMessageActionContent(
            archiveContent,
            <Button
              size="small"
              type="link"
              onClick={() => {
                if (undoWorkspaceAction(undoHandle.id)) {
                  messageApi.success(
                    t("playground:workspace.archiveRestored", "Workspace restored")
                  )
                }
                messageApi.destroy(undoMessageKey)
              }}
            >
              {t("common:undo.action", "Undo")}
            </Button>
          )
        }
        if (typeof maybeOpen === "function") {
          maybeOpen(messageConfig)
        } else {
          const maybeWarning = (
            messageApi as { warning?: (content: string) => void }
          ).warning
          if (typeof maybeWarning === "function") {
            maybeWarning(archiveContent)
          }
        }
      },
      centered: true,
      mask: { closable: true }
    })
  }

  const handleRestoreWorkspace = (id: string) => {
    restoreArchivedWorkspace(id)
    handleSwitchWorkspace(id)
  }

  const triggerFileDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement("a")
    anchor.href = url
    anchor.download = filename
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const handleExportTelemetrySummaryJson = () => {
    if (!telemetrySummary) {
      messageApi.info(
        t(
          "playground:workspace.telemetrySummaryNoData",
          "No telemetry data available to export."
        )
      )
      return
    }

    const payload = {
      exported_at: new Date().toISOString(),
      source: "research-workspace-telemetry",
      telemetry: telemetrySummary
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8"
    })
    triggerFileDownload(
      blob,
      `workspace-telemetry-summary-${createTelemetryExportTimestamp()}.json`
    )
    messageApi.success(
      t(
        "playground:workspace.telemetrySummaryExported",
        "Telemetry summary exported."
      )
    )
  }

  const handleExportConfusionCsv = () => {
    if (confusionEventsForExport.length === 0) {
      messageApi.info(
        t(
          "playground:workspace.telemetryConfusionNoData",
          "No confusion indicator events available for export."
        )
      )
      return
    }

    const csv = buildResearchWorkspaceTelemetryEventsCsv(confusionEventsForExport)
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" })
    triggerFileDownload(
      blob,
      `workspace-telemetry-confusion-${createTelemetryExportTimestamp()}.csv`
    )
    messageApi.success(
      t(
        "playground:workspace.telemetryConfusionExported",
        "Confusion indicators exported (CSV)."
      )
    )
  }

  const handleExportCurrentWorkspace = async () => {
    if (!workspaceId) return
    const bundle = exportWorkspaceBundle(workspaceId)
    if (!bundle) {
      messageApi.error(
        t(
          "playground:workspace.exportFailed",
          "Unable to export this workspace."
        )
      )
      return
    }

    const filename = createWorkspaceExportFilename(
      bundle.workspace.name,
      bundle.exportedAt
    )
    try {
      const zipBlob = await createWorkspaceExportZipBlob(bundle)
      const zipFilename = createWorkspaceExportZipFilename(
        bundle.workspace.name,
        bundle.exportedAt
      )
      triggerFileDownload(zipBlob, zipFilename)
      messageApi.success(
        t(
          "playground:workspace.exportSuccessNamed",
          "Workspace exported: {{filename}}",
          { filename: zipFilename }
        )
      )
      return
    } catch {
      const jsonBlob = new Blob([JSON.stringify(bundle, null, 2)], {
        type: "application/json;charset=utf-8"
      })
      triggerFileDownload(jsonBlob, filename)
      messageApi.info(
        t(
          "playground:workspace.exportZipFallback",
          "ZIP export unavailable. Downloaded JSON bundle instead."
        )
      )
      messageApi.success(
        t(
          "playground:workspace.exportSuccessNamed",
          "Workspace exported: {{filename}}",
          { filename }
        )
      )
    }
  }

  const handleOpenImportWorkspace = () => {
    setImportDialogOpen(true)
  }

  const handleExportWorkspaceCitations = () => {
    if (sources.length === 0) {
      messageApi.error(
        t(
          "playground:workspace.exportCitationsEmpty",
          "Add at least one source before exporting citations."
        )
      )
      return
    }

    const bibtex = buildWorkspaceBibtex(sources, { workspaceTag })
    if (!bibtex.trim()) {
      messageApi.error(
        t(
          "playground:workspace.exportCitationsFailed",
          "Unable to build citations for this workspace."
        )
      )
      return
    }

    const filename = createWorkspaceBibtexFilename(
      workspaceName || "workspace"
    )
    const blob = new Blob([bibtex], { type: "text/plain;charset=utf-8" })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement("a")
    anchor.href = url
    anchor.download = filename
    anchor.click()
    URL.revokeObjectURL(url)

    messageApi.success(
      t(
        "playground:workspace.exportCitationsSuccess",
        "Citations exported: {{filename}}",
        { filename }
      )
    )
  }

  const handleImportWorkspaceFile = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0]
    event.target.value = ""
    if (!file) return
    if (!isSupportedWorkspaceImportFile(file)) {
      messageApi.error(
        t(
          "playground:workspace.importUnsupportedFile",
          "Choose a .workspace.zip or workspace JSON export."
        )
      )
      return
    }

    try {
      const parsed = await parseWorkspaceImportFile(file)
      const importedWorkspaceId = importWorkspaceBundle(parsed)
      if (!importedWorkspaceId) {
        throw new Error("import-failed")
      }

      const importedName =
        typeof parsed.workspace?.name === "string" && parsed.workspace.name.trim()
          ? parsed.workspace.name.trim()
          : t(
              "playground:workspace.importedWorkspaceFallback",
              "Imported workspace"
            )
      messageApi.success(
        t(
          "playground:workspace.importSuccessNamed",
          "Workspace imported: {{name}}",
          { name: importedName }
        )
      )
      setImportDialogOpen(false)
    } catch {
      messageApi.error(
        t(
          "playground:workspace.importFailed",
          "Unable to import this workspace file."
        )
      )
    }
  }

  const savedCountLabel = (workspace: SavedWorkspace) =>
    `${workspace.sourceCount} ${
      workspace.sourceCount === 1 ? "source" : "sources"
    }`

  const savedRelativeLabel = (workspace: SavedWorkspace) =>
    formatWorkspaceLastAccessed(new Date(workspace.lastAccessedAt))

  const filteredWorkspaceBrowserItems = React.useMemo(() => {
    const searchFiltered = filterSavedWorkspaces(
      savedWorkspaces,
      workspaceSearchQuery
    ).sort((a, b) => {
      const aPinned = pinnedWorkspaceIds.has(a.id) ? 0 : 1
      const bPinned = pinnedWorkspaceIds.has(b.id) ? 0 : 1
      return aPinned - bPinned
    })

    if (workspaceCollectionFilter === "all") {
      return searchFiltered
    }

    if (workspaceCollectionFilter === "unassigned") {
      return searchFiltered.filter((workspace) => workspace.collectionId === null)
    }

    return searchFiltered.filter(
      (workspace) => workspace.collectionId === workspaceCollectionFilter
    )
  }, [
    pinnedWorkspaceIds,
    savedWorkspaces,
    workspaceCollectionFilter,
    workspaceSearchQuery
  ])

  const visibleWorkspaceGroups = React.useMemo(
    () =>
      groupWorkspacesByCollection(
        workspaceCollections,
        filteredWorkspaceBrowserItems
      ).filter(
        (group) =>
          group.workspaces.length > 0 ||
          (workspaceSearchQuery.trim().length === 0 &&
            workspaceCollectionFilter === "all")
      ),
    [
      filteredWorkspaceBrowserItems,
      workspaceCollectionFilter,
      workspaceCollections,
      workspaceSearchQuery
    ]
  )

  const handleCreateWorkspaceCollection = () => {
    const nextName = workspaceCollectionDraft.trim()
    if (!nextName) return
    createWorkspaceCollection(nextName, null)
    setWorkspaceCollectionDraft("")
  }

  const handleDeleteWorkspaceCollection = (collectionId: string) => {
    deleteWorkspaceCollection(collectionId)
    if (workspaceCollectionFilter === collectionId) {
      setWorkspaceCollectionFilter("all")
    }
  }

  const handleWorkspaceCollectionAssignment = (
    workspaceIdToAssign: string,
    nextCollectionId: string
  ) => {
    assignWorkspaceToCollection(
      workspaceIdToAssign,
      nextCollectionId ? nextCollectionId : null
    )
  }

  const workspaceCollectionOptions = React.useMemo<
    Array<Pick<WorkspaceCollection, "id" | "name">>
  >(
    () =>
      workspaceCollections.map((collection) => ({
        id: collection.id,
        name: collection.name
      })),
    [workspaceCollections]
  )
  const serverWorkspaceContextStatusCopy = getServerWorkspaceContextStatusCopy(
    serverWorkspaceContext,
    serverWorkspaceContextLoading
  )
  const serverWorkspaceContextLabel =
    serverWorkspaceContext.workspace?.label ||
    workspaceId ||
    t("playground:workspace.noServerWorkspace", "No server Workspace")
  const serverWorkspaceRecovery = serverWorkspaceContext.recovery
  const showServerWorkspaceRecovery =
    !serverWorkspaceContextLoading &&
    serverWorkspaceRecovery.reasonCode !== "allowed" &&
    Boolean(serverWorkspaceRecovery.message)

  // ── Workspace Switcher dropdown: recent/pinned workspaces + navigation ──
  const workspaceSwitcherItems: MenuProps["items"] = [
    // Recent workspaces section
    ...(savedWorkspaces.length > 0
      ? [
          {
            key: "recent-header",
            type: "group" as const,
            label: t("playground:workspace.recentWorkspaces", "Recent Workspaces")
          },
          ...savedWorkspaces
            .filter((w) => w.id !== workspaceId) // Don't show current workspace
            .slice(0, 5) // Show max 5 recent
            .map((workspace) => ({
              key: workspace.id,
              label: (
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-1 items-center gap-2">
                    <FolderOpen className="h-4 w-4 shrink-0 text-text-muted" />
                    <div className="min-w-0">
                      <div className="truncate">{workspace.name}</div>
                      <div className="text-xs text-text-muted">
                        {savedCountLabel(workspace)} • {savedRelativeLabel(workspace)}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => handleDeleteWorkspace(workspace.id, e)}
                    className="shrink-0 rounded p-1 text-text-muted opacity-60 transition hover:bg-error/10 hover:text-error hover:opacity-100 focus-visible:opacity-100 sm:opacity-0 sm:group-hover:opacity-100 [.ant-dropdown-menu-item:hover_&]:opacity-100"
                    title={t("common:delete", "Delete")}
                    aria-label={t("playground:workspace.deleteNamed", "Delete {{name}}", {
                      name: workspace.name
                    })}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ),
              onClick: () => handleSwitchWorkspace(workspace.id)
            })),
          { type: "divider" as const, key: "divider-1" }
        ]
      : []),
    ...(!ownedArchive.enabled && archivedWorkspaces.length > 0
      ? [
          {
            key: "archived-header",
            type: "group" as const,
            label: t("playground:workspace.archivedWorkspaces", "Archived Workspaces")
          },
          ...archivedWorkspaces.slice(0, 5).map((workspace) => ({
            key: `archived-${workspace.id}`,
            icon: <RotateCcw className="h-4 w-4" />,
            label: (
              <div className="flex min-w-0 items-center gap-2">
                <span className="truncate">{workspace.name}</span>
                <span className="shrink-0 text-xs text-text-muted">
                  ({workspace.sourceCount} {workspace.sourceCount === 1 ? "source" : "sources"})
                </span>
              </div>
            ),
            onClick: () => handleRestoreWorkspace(workspace.id)
          })),
          { type: "divider" as const, key: "divider-archived" }
        ]
      : []),
    ...(savedWorkspaces.length > 0 || ownedArchive.enabled
      ? [
          {
            key: "view-all-workspaces",
            icon: <FolderOpen className="h-4 w-4" />,
            label: t(
              "playground:workspace.viewAll",
              "View all workspaces"
            ),
            onClick: handleOpenWorkspaceBrowser
          },
          {
            key: "manage-server-workspaces",
            icon: <Settings className="h-4 w-4" />,
            label: t(
              "playground:workspace.manageServerWorkspaces",
              "Manage server Workspaces"
            ),
            onClick: handleOpenWorkspacesManager
          },
          { type: "divider" as const, key: "divider-view-all" }
        ]
      : []),
    {
      key: "new",
      icon: <Plus className="h-4 w-4" />,
      label: t("playground:workspace.newWorkspace", "New Workspace"),
      onClick: handleCreateNewWorkspace
    }
  ]

  // ── Settings kebab menu (ADR-145): concise top-level research actions + collapsed submenus ──
  const workspaceSettingsItems: MenuProps["items"] = [
    ...(workspaceId
      ? [
          {
            key: "duplicate-current",
            icon: <Copy className="h-4 w-4" />,
            label: t(
              "playground:workspace.duplicateCurrent",
              "Duplicate workspace"
            ),
            onClick: handleDuplicateCurrentWorkspace
          },
          ...(onOpenSplitWorkspace
            ? [
                {
                  key: "split-workspace",
                  icon: <PanelLeftOpen className="h-4 w-4" />,
                  label: t(
                    "playground:workspace.splitWorkspace",
                    "Split workspace"
                  ),
                  onClick: onOpenSplitWorkspace
                }
              ]
            : []),
          {
            key: "archive-current",
            icon: <Archive className="h-4 w-4" />,
            label: t(
              "playground:workspace.archiveCurrent",
              "Archive workspace"
            ),
            onClick: handleArchiveCurrentWorkspace
          },
          {
            key: "customize-banner",
            icon: <Pencil className="h-4 w-4" />,
            label: t(
              "playground:workspace.customizeBanner",
              "Customize banner"
            ),
            onClick: handleOpenCustomizeBannerModal
          },
          { type: "divider" as const, key: "divider-workspace-core" }
        ]
      : []),
    {
      key: "export-import-submenu",
      icon: <Download className="h-4 w-4" />,
      label: t("playground:workspace.exportImportGroup", "Export & Import"),
      children: [
        ...(workspaceId
          ? [
              {
                key: "export-workspace",
                icon: <Download className="h-4 w-4" />,
                label: t(
                  "playground:workspace.exportWorkspace",
                  "Export Workspace"
                ),
                onClick: handleExportCurrentWorkspace
              },
              {
                key: "export-citations-bibtex",
                icon: <Download className="h-4 w-4" />,
                label: t(
                  "playground:workspace.exportCitationsBibtex",
                  "Export Citations (BibTeX)"
                ),
                onClick: handleExportWorkspaceCitations
              }
            ]
          : []),
        {
          key: "import-workspace",
          icon: <Upload className="h-4 w-4" />,
          label: t("playground:workspace.importWorkspace", "Import Workspace"),
          onClick: handleOpenImportWorkspace
        }
      ]
    },
    {
      key: "templates-submenu",
      icon: <Plus className="h-4 w-4" />,
      label: t("playground:workspace.templatesHeader", "Start from Template"),
      children: WORKSPACE_TEMPLATE_PRESETS.map((template) => ({
        key: `workspace-template-${template.id}`,
        icon: <Plus className="h-4 w-4" />,
        label: template.label,
        onClick: () => handleCreateWorkspaceFromTemplate(template.id)
      }))
    },
    ...(workspaceId
      ? [
          {
            key: "agent-runtime-submenu",
            icon: <Bot className="h-4 w-4" />,
            label: t(
              "playground:workspace.agentRuntimeMenu",
              "Agent & Runtime"
            ),
            children: [
              {
                key: "create-agent-task",
                icon: <Bot className="h-4 w-4" />,
                label: t(
                  "playground:workspace.createAgentTask",
                  "Create agent task"
                ),
                onClick: handleOpenAgentTaskModal
              },
              {
                key: "acp-run-history",
                icon: <History className="h-4 w-4" />,
                label: t(
                  "playground:workspace.acpRunHistory",
                  "ACP run history"
                ),
                onClick: handleOpenAcpHistoryModal
              },
              {
                key: "sandbox-diagnostics",
                icon: <ShieldAlert className="h-4 w-4" />,
                label: t(
                  "playground:workspace.sandboxDiagnostics",
                  "Sandbox diagnostics"
                ),
                onClick: () => setSandboxDiagnosticsOpen(true)
              },
              {
                key: "default-assistant",
                icon: <Settings className="h-4 w-4" />,
                label: t(
                  "playground:workspace.defaultAssistant",
                  "Default assistant"
                ),
                onClick: () => {
                  void handleOpenDefaultAssistantModal()
                }
              },
              { type: "divider" as const, key: "divider-agent-chat-workspace" },
              {
                key: "open-chat-workspace",
                icon: <MessageSquare className="h-4 w-4" />,
                label: t(
                  "playground:workspace.openInChatWorkspace",
                  "Open in Chat Workspace"
                ),
                onClick: handleOpenChatWorkspace
              }
            ]
          }
        ]
      : []),
    { type: "divider" as const, key: "divider-tools" },
    {
      key: "keyboard-shortcuts",
      icon: <Command className="h-4 w-4" />,
      label: t("playground:workspace.keyboardShortcuts", "Keyboard Shortcuts"),
      onClick: () => {
        if (onOpenShortcuts) {
          setWorkspaceSettingsOpen(false)
          onOpenShortcuts()
        } else {
          handleOpenShortcutsModal()
        }
      }
    },
    ...(telemetrySummaryEnabled
      ? [
          {
            key: "telemetry-summary",
            icon: <BarChart3 className="h-4 w-4" />,
            label: t("playground:workspace.telemetrySummary", "Telemetry summary"),
            onClick: handleOpenTelemetrySummary
          }
        ]
      : []),
    {
      key: "simple-chat",
      icon: <MessageSquare className="h-4 w-4" />,
      label: t("playground:workspace.goToSimpleChat", "Simple Chat"),
      onClick: handleGoToSimpleChat
    }
  ]

  const effectiveDefaultAssistant: EffectiveWorkspaceAssistantDefault | null =
    defaultAssistantWorkspace?.effectiveAssistantDefault ?? null
  const storedDefaultAssistant = defaultAssistantWorkspace?.assistantDefaults ?? null
  const redactedDefaultAssistantId =
    effectiveDefaultAssistant?.status === "unavailable"
      ? storedDefaultAssistant?.assistantId ?? null
      : null
  const selectedDefaultAssistantIsRedacted =
    Boolean(redactedDefaultAssistantId) &&
    redactedDefaultAssistantId === defaultAssistantPersonaId
  const personaProfileOptions = redactedDefaultAssistantId
    ? personaProfiles.filter((profile) => profile.id !== redactedDefaultAssistantId)
    : personaProfiles
  const selectedDefaultAssistantProfile = personaProfiles.find(
    (profile) =>
      !selectedDefaultAssistantIsRedacted &&
      profile.id === defaultAssistantPersonaId
  )
  const selectedDefaultAssistantAvailable =
    !defaultAssistantPersonaId || Boolean(selectedDefaultAssistantProfile)
  const defaultAssistantStatusTitle =
    effectiveDefaultAssistant?.status === "available"
      ? effectiveDefaultAssistant.label ||
        selectedDefaultAssistantProfile?.name ||
        t(
          "playground:workspace.defaultAssistantPersonaDefault",
          "Persona default"
        )
      : effectiveDefaultAssistant?.status === "unavailable"
        ? t(
            "playground:workspace.defaultAssistantUnavailable",
            "Default unavailable"
          )
        : t(
            "playground:workspace.defaultAssistantNone",
            "No default assistant"
          )
  const defaultAssistantDegradedReasonCopy =
    getDefaultAssistantDegradedReasonCopy(
      effectiveDefaultAssistant?.degradedReason
    )
  const defaultAssistantStatusDetail =
    effectiveDefaultAssistant?.status === "available"
      ? t(
          "playground:workspace.defaultAssistantAvailableDetail",
          "New workspace chats can inherit this Persona when no assistant is selected."
        )
      : effectiveDefaultAssistant?.status === "unavailable"
        ? t(
            defaultAssistantDegradedReasonCopy.key,
            defaultAssistantDegradedReasonCopy.fallback
          )
        : t(
            "playground:workspace.defaultAssistantNoneDetail",
            "New workspace chats start without a default Persona."
          )
  const defaultAssistantSaveDisabled =
    (ownedAssistant.enabled && !ownedAssistant.canSave) ||
    defaultAssistantLoading ||
    defaultAssistantSaving ||
    !defaultAssistantWorkspace ||
    !defaultAssistantPersonaId.trim() ||
    !selectedDefaultAssistantAvailable ||
    (defaultAssistantMemoryMode === "read_write" &&
      !defaultAssistantConfirmReadWrite)

  const syncPillDotClass =
    connectionIndicator.telemetryStatus === "disconnected" ||
    serverWorkspaceContext.state === "error" ||
    serverWorkspaceContext.state === "missing"
      ? "bg-danger"
      : connectionIndicator.telemetryStatus === "degraded" ||
          serverWorkspaceContext.state === "partial" ||
          serverWorkspaceContext.attentionState === "archived"
        ? "bg-warn"
        : "bg-success"
  const syncPillLabel =
    connectionIndicator.telemetryStatus === "disconnected"
      ? t("playground:workspace.syncStatusOffline", "Offline")
      : serverWorkspaceContextLoading
        ? t("playground:workspace.syncStatusSyncing", "Syncing")
        : serverWorkspaceContext.state === "ready"
          ? t("playground:workspace.syncStatusSynced", "Synced")
          : showServerWorkspaceRecovery
            ? t("playground:workspace.syncStatusAttention", "Sync")
            : connectionIndicator.label

  const syncPopoverContent = (
    <div
      data-testid="workspace-sync-popover"
      className="w-72 space-y-2 text-xs text-text"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-text">
          {t("playground:workspace.syncPopoverTitle", "Workspace sync")}
        </span>
        <span className="rounded bg-surface2 px-1.5 py-0.5 text-[11px] text-text-muted">
          {t(
            serverWorkspaceContextStatusCopy.key,
            serverWorkspaceContextStatusCopy.fallback
          )}
        </span>
      </div>
      {showServerWorkspaceRecovery && serverWorkspaceRecovery.message && (
        <p className="text-text-muted">{serverWorkspaceRecovery.message}</p>
      )}
      {showServerWorkspaceRecovery &&
        serverWorkspaceRecovery.nextStepHref &&
        serverWorkspaceRecovery.nextStepLabel && (
          <Link
            to={serverWorkspaceRecovery.nextStepHref}
            className="inline-block font-medium text-primary hover:underline"
          >
            {serverWorkspaceRecovery.nextStepLabel}
          </Link>
        )}
      <details className="rounded border border-border/70 bg-surface2/50 px-2 py-1.5">
        <summary className="cursor-pointer font-medium text-text-muted">
          {t("playground:workspace.syncTechnicalDetails", "Sync & cache details")}
        </summary>
        <div className="mt-1.5 space-y-1 text-[11px] text-text-muted">
          <div className="truncate">
            <span className="font-medium text-text">
              {t("playground:workspace.serverWorkspace", "Server Workspace")}:
            </span>{" "}
            {serverWorkspaceContextLabel}
          </div>
          {typeof storageUsedBytes === "number" &&
            typeof storageQuotaBytes === "number" &&
            storageQuotaBytes > 0 && (
              <div>
                {t("playground:workspace.localCacheFootprint", "Offline browser cache")}:{" "}
                {(storageUsedBytes / (1024 * 1024)).toFixed(1)} /{" "}
                {Math.round(storageQuotaBytes / (1024 * 1024))} MB
              </div>
            )}
        </div>
      </details>
    </div>
  )

  return (
    <header
      data-testid="workspace-header"
      data-workspace-blocking-recovery={
        ownedArchive.isOpen && ownedArchive.completionBlocked
          ? workspaceId
          : undefined
      }
      className="flex h-12 min-w-0 shrink-0 items-center justify-between gap-2 border-b border-border/70 bg-surface px-3"
    >
      {messageContextHolder}
      <Modal
        title={t("playground:workspace.archiveTitle", "Archive current workspace?")}
        open={ownedArchive.isOpen}
        onCancel={ownedArchive.cancel}
        closable={!ownedArchive.completionBlocked}
        maskClosable={!ownedArchive.completionBlocked}
        keyboard={!ownedArchive.completionBlocked}
        footer={
          <div className="flex flex-wrap justify-end gap-2">
            {!ownedArchive.completionBlocked && (
              <Button onClick={ownedArchive.cancel}>
                {t("common:cancel", "Cancel")}
              </Button>
            )}
            {ownedArchive.completionBlocked ? (
              <Button
                key="finish"
                type="primary"
                onClick={ownedArchive.finish}
                disabled={ownedArchive.pending}
              >
                {t("playground:workspace.ownedArchive.finish")}
              </Button>
            ) : ownedArchive.needsReview ? (
              <Button
                key="check-status"
                aria-label={t("playground:workspace.ownedArchive.checkStatus")}
                onClick={() => void ownedArchive.checkStatus()}
                loading={ownedArchive.pending}
              >
                {t("playground:workspace.ownedArchive.checkStatus")}
              </Button>
            ) : (
              <Button
                key="archive"
                aria-label={t("playground:workspace.archive", "Archive")}
                type="primary"
                icon={<Archive className="h-4 w-4" />}
                onClick={() => void ownedArchive.confirm()}
                disabled={!ownedArchive.canConfirm}
                loading={ownedArchive.pending}
              >
                {t("playground:workspace.archive", "Archive")}
              </Button>
            )}
          </div>
        }
      >
        <div className="space-y-3">
          <p>{t("playground:workspace.ownedArchive.confirmMessage")}</p>
          {ownedArchive.remote && (
            <p role="status" className="break-words">
              {t("playground:workspace.ownedArchive.reviewed", {
                name: ownedArchive.remote.name
              })}
            </p>
          )}
          {ownedArchive.error && (
            <DsAlert
              variant="warning"
              role="alert"
              title={t(`playground:workspace.ownedArchive.${ownedArchive.error}`)}
            />
          )}
        </div>
      </Modal>
      <div className="flex min-w-0 flex-1 items-center gap-2">
        <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-primary/25 bg-primary/10">
          <FlaskConical className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
        </span>
        <div className="flex min-w-0 items-center gap-1">
          {isEditing ? (
            <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1">
              <Input
                aria-label={t(
                  "playground:workspace.nameInputLabel",
                  "Workspace name"
                )}
                value={editName}
                onChange={(e) =>
                  ownedRename.enabled
                    ? ownedRename.change(e.target.value)
                    : setEditName(e.target.value)
                }
                onKeyDown={handleKeyDown}
                autoFocus
                size="small"
                className="w-40 sm:w-48"
                placeholder={t(
                  "playground:workspace.namePlaceholder",
                  "Workspace name"
                )}
              />
              <button
                type="button"
                onClick={handleSaveEdit}
                disabled={ownedRename.enabled && !ownedRename.canSave}
                className="rounded p-1 text-primary hover:bg-primary/10 disabled:cursor-not-allowed disabled:opacity-40"
                aria-label={t("common:save", "Save")}
              >
                <Check className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={handleCancelEdit}
                className="rounded p-1 text-text-muted hover:bg-surface2 hover:text-text"
                aria-label={t("common:cancel", "Cancel")}
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <div className="flex min-w-0 items-center gap-1">
              <h1 className="truncate text-sm font-semibold text-text sm:text-base">
                {workspaceName || t("playground:workspace.title", "Research Workspace")}
              </h1>
              <Tooltip title={t("playground:workspace.rename", "Rename workspace")}>
                <button
                  type="button"
                  onClick={handleStartEdit}
                  className="hidden h-7 w-7 shrink-0 items-center justify-center rounded text-text-muted opacity-50 transition hover:bg-surface2 hover:text-text hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus sm:flex"
                  aria-label={t("playground:workspace.rename", "Rename workspace")}
                >
                  <Pencil className="h-3.5 w-3.5" />
                </button>
              </Tooltip>
            </div>
          )}
          {ownedRename.enabled && isEditing && (
            <div className="max-w-sm space-y-1 break-words text-xs text-text-muted">
              {ownedRename.pending && (
                <p role="status">
                  {t("playground:workspace.ownedRename.pending")}
                </p>
              )}
              {ownedRename.storageUnavailable && (
                <p role="status">
                  {t("playground:workspace.ownedRename.storageUnavailable")}
                </p>
              )}
              {ownedRename.error && (
                <p role="alert">
                  {t(`playground:workspace.ownedRename.${ownedRename.error}`)}
                </p>
              )}
              {ownedRename.remote ? (
                <>
                  <p>
                    {t("playground:workspace.ownedRename.latestName", {
                      name: ownedRename.remote.name
                    })}
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      disabled={ownedRename.pending}
                      onClick={ownedRename.useServer}
                      className="text-primary underline disabled:opacity-40"
                    >
                      {t("playground:workspace.ownedRename.useServer")}
                    </button>
                    <button
                      type="button"
                      disabled={ownedRename.pending}
                      onClick={ownedRename.keepMine}
                      className="text-primary underline disabled:opacity-40"
                    >
                      {t("playground:workspace.ownedRename.keepMine")}
                    </button>
                  </div>
                </>
              ) : (
                ownedRename.error && ownedRename.error !== "accountChanged" && (
                  <button
                    type="button"
                    disabled={ownedRename.pending}
                    onClick={() => void ownedRename.review()}
                    className="text-primary underline disabled:opacity-40"
                  >
                    {t("playground:workspace.ownedRename.review")}
                  </button>
                )
              )}
            </div>
          )}
        </div>
        <Popover
          content={syncPopoverContent}
          trigger="click"
          placement="bottomLeft"
        >
          <button
            type="button"
            data-testid="workspace-server-context-indicator"
            className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-full border border-border bg-surface2/70 px-2 text-xs text-text-muted transition hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            aria-label={t(
              serverWorkspaceContextStatusCopy.key,
              serverWorkspaceContextStatusCopy.fallback
            )}
          >
            <span className={`inline-block h-2 w-2 rounded-full ${syncPillDotClass}`} />
            <span className="hidden sm:inline">{syncPillLabel}</span>
          </button>
        </Popover>
      </div>

      <div
        data-testid="workspace-header-actions"
        className="flex shrink-0 items-center gap-1.5"
      >
        {/* Tablet (768–1023px) drawer toggles — always reachable when 3-pane desktop is hidden */}
        {!hideToggles && (
          <>
            <button
              type="button"
              data-testid="workspace-tablet-sources-toggle"
              onClick={onToggleLeftPane}
              aria-pressed={leftDrawerOpen}
              className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition lg:hidden ${
                leftDrawerOpen
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : "border-border bg-surface text-text hover:bg-surface2"
              }`}
              aria-label={t("playground:workspace.toggleSourcesDrawer", "Toggle sources drawer")}
            >
              <PanelLeftOpen className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t("playground:sources.title", "Sources")}</span>
              {sourcesCount > 0 && (
                <span className="rounded-full bg-surface2 px-1.5 text-[10px] text-text-muted">
                  {sourcesCount}
                </span>
              )}
            </button>
            <button
              type="button"
              data-testid="workspace-tablet-studio-toggle"
              onClick={onToggleRightPane}
              aria-pressed={rightDrawerOpen}
              className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition lg:hidden ${
                rightDrawerOpen
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : "border-border bg-surface text-text hover:bg-surface2"
              }`}
              aria-label={t("playground:workspace.toggleStudioDrawer", "Toggle studio drawer")}
            >
              <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t("playground:studio.title", "Studio")}</span>
              {outputsCount > 0 && (
                <span className="rounded-full bg-surface2 px-1.5 text-[10px] text-text-muted">
                  {outputsCount}
                </span>
              )}
            </button>
          </>
        )}

        {/* Desktop collapsed-pane expand buttons (using canonical Alt+Shift+1/3 shortcuts) */}
        {!hideToggles && !leftPaneOpen && (
          <Tooltip
            title={t(
              "playground:workspace.showSourcesShortcut",
              `Show sources (${WORKSPACE_PANE_SHORTCUTS.sources})`
            )}
          >
            <button
              type="button"
              onClick={onToggleLeftPane}
              className="hidden h-8 items-center gap-1.5 rounded-md bg-primary/10 px-2 text-xs font-medium text-primary transition-colors hover:bg-primary/20 lg:inline-flex"
              aria-label={t(
                "playground:workspace.showSourcesShortcut",
                `Show sources (${WORKSPACE_PANE_SHORTCUTS.sources})`
              )}
            >
              <PanelLeftOpen className="h-3.5 w-3.5" />
              <kbd className="rounded bg-primary/15 px-1 py-0.5 text-[10px] font-medium leading-none text-primary">
                {WORKSPACE_PANE_SHORTCUTS.sources}
              </kbd>
            </button>
          </Tooltip>
        )}

        {!hideToggles && !rightPaneOpen && (
          <Tooltip
            title={t(
              "playground:workspace.showStudioShortcut",
              `Show studio (${WORKSPACE_PANE_SHORTCUTS.studio})`
            )}
          >
            <button
              type="button"
              onClick={onToggleRightPane}
              className="hidden h-8 items-center gap-1.5 rounded-md bg-primary/10 px-2 text-xs font-medium text-primary transition-colors hover:bg-primary/20 lg:inline-flex"
              aria-label={t(
                "playground:workspace.showStudioShortcut",
                `Show studio (${WORKSPACE_PANE_SHORTCUTS.studio})`
              )}
            >
              <PanelRightOpen className="h-3.5 w-3.5" />
              <kbd className="rounded bg-primary/15 px-1 py-0.5 text-[10px] font-medium leading-none text-primary">
                {WORKSPACE_PANE_SHORTCUTS.studio}
              </kbd>
            </button>
          </Tooltip>
        )}

        {onOpenSearch && (
          <Tooltip
            title={t(
              "playground:workspace.openSearchShortcut",
              `Search workspace (${shortcutModifierLabel}+K)`
            )}
          >
            <button
              type="button"
              data-testid="workspace-search-button"
              onClick={onOpenSearch}
              className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md border border-border bg-surface px-2 text-xs font-medium text-text transition hover:bg-surface2"
              aria-label={t(
                "playground:workspace.openSearchShortcut",
                `Search workspace (${shortcutModifierLabel}+K)`
              )}
            >
              <Search className="h-3.5 w-3.5 text-text-muted" />
              <span className="hidden xl:inline">
                {t("playground:workspace.search", "Search")}
              </span>
              <kbd className="hidden rounded bg-surface2 px-1 py-0.5 text-[10px] font-semibold leading-none text-text-muted sm:inline">
                {shortcutModifierLabel}+K
              </kbd>
            </button>
          </Tooltip>
        )}

        {/* Workspace Switcher Dropdown */}
        <Dropdown
          menu={{ items: workspaceSwitcherItems }}
          trigger={["click"]}
          placement="bottomRight"
          destroyOnHidden
          open={workspaceSwitcherOpen}
          styles={workspaceSwitcherOpen ? undefined : { root: { display: "none" } }}
          onOpenChange={(open) => {
            setWorkspaceSwitcherOpen(open)
            if (open) setWorkspaceSettingsOpen(false)
          }}
        >
          <button
            type="button"
            data-testid="workspace-workspaces-button"
            className="inline-flex h-8 shrink-0 items-center gap-1 rounded-md border border-border bg-surface px-2.5 text-xs font-medium text-text transition hover:bg-surface2"
          >
            <span className="truncate">
              {t("playground:workspace.workspaces", "Workspaces")}
            </span>
            <ChevronDown className="h-3.5 w-3.5 text-text-muted" />
          </button>
        </Dropdown>

        {/* Share Button */}
        <Tooltip title={t("playground:workspace.share", "Share workspace")}>
          <button
            type="button"
            data-testid="workspace-share-button"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-text-muted transition hover:bg-surface2 hover:text-text"
            aria-label={t("playground:workspace.share", "Share workspace")}
            onClick={() => setShareDialogOpen(true)}
          >
            <Share2 className="h-4 w-4" />
          </button>
        </Tooltip>

        {/* Help / Tour Button */}
        <Tooltip title={t("playground:workspace.takeTour", "Take a tour")}>
          <button
            type="button"
            data-testid="workspace-help-tour-button"
            onClick={handleStartWorkspaceTour}
            className="hidden h-8 w-8 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-text-muted transition-colors hover:bg-surface2 hover:text-text sm:inline-flex"
            aria-label={t("playground:workspace.takeTour", "Take a tour of the workspace")}
          >
            <CircleHelp className="h-4 w-4" />
          </button>
        </Tooltip>

        {/* Settings Kebab Menu */}
        <Dropdown
          menu={{ items: workspaceSettingsItems }}
          trigger={["click"]}
          placement="bottomRight"
          destroyOnHidden
          open={workspaceSettingsOpen}
          styles={workspaceSettingsOpen ? undefined : { root: { display: "none" } }}
          onOpenChange={(open) => {
            setWorkspaceSettingsOpen(open)
            if (open) setWorkspaceSwitcherOpen(false)
          }}
        >
          <Tooltip title={t("playground:workspace.workspaceSettings", "Workspace settings")}>
            <button
              type="button"
              data-testid="workspace-settings-button"
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-text-muted transition hover:bg-surface2 hover:text-text"
              aria-label={t("playground:workspace.workspaceSettings", "Workspace settings")}
            >
              <MoreHorizontal className="h-4 w-4" />
            </button>
          </Tooltip>
        </Dropdown>
      </div>

      <WorkspaceAgentTaskHandoffModal
        open={agentTaskModalOpen}
        workspaceId={workspaceId}
        workspaceName={workspaceName}
        workspaceTag={workspaceTag}
        prefill={agentTaskModalPrefill}
        onBeforeSubmit={saveCurrentWorkspace}
        onCancel={handleCloseAgentTaskModal}
        onOpenAgentTasks={handleOpenAgentTasksPage}
      />

      <WorkspaceACPHistoryModal
        open={acpHistoryModalOpen}
        workspaceId={workspaceId}
        workspaceName={workspaceName}
        onCancel={handleCloseAcpHistoryModal}
        onOpenAgentTasks={handleOpenAgentTasksPage}
        onSaveRunArtifact={handleSaveAcpRunArtifact}
      />

      <Modal
        title={t("playground:workspace.sandboxDiagnostics", "Sandbox diagnostics")}
        open={sandboxDiagnosticsOpen}
        onCancel={() => setSandboxDiagnosticsOpen(false)}
        footer={null}
        width={720}
        destroyOnHidden
      >
        {workspaceId ? (
          <WorkspaceSandboxDiagnosticsPanel workspaceId={workspaceId} />
        ) : (
          <p className="text-sm text-text-muted">
            {t(
              "playground:workspace.sandboxDiagnosticsNoWorkspace",
              "Select or save a workspace before loading sandbox diagnostics."
            )}
          </p>
        )}
      </Modal>

      <Modal
        title={t(
          "playground:workspace.defaultAssistantTitle",
          "Default assistant"
        )}
        open={defaultAssistantModalOpen}
        onCancel={handleCloseDefaultAssistantModal}
        width={620}
        destroyOnHidden
        footer={[
          <Button
            key="clear-default-assistant"
            danger
            disabled={
              defaultAssistantLoading ||
              defaultAssistantSaving ||
              (ownedAssistant.enabled && !ownedAssistant.canClear) ||
              !defaultAssistantWorkspace ||
              !storedDefaultAssistant
            }
            onClick={() => void handleClearDefaultAssistant()}
          >
            {t(
              "playground:workspace.defaultAssistantClear",
              "Clear default"
            )}
          </Button>,
          <Button
            key="cancel-default-assistant"
            onClick={handleCloseDefaultAssistantModal}
          >
            {t("common:cancel", "Cancel")}
          </Button>,
          <Button
            key="save-default-assistant"
            type="primary"
            loading={defaultAssistantSaving}
            disabled={defaultAssistantSaveDisabled}
            onClick={() => void handleSaveDefaultAssistant()}
          >
            {t("playground:workspace.defaultAssistantSave", "Save default")}
          </Button>
        ]}
      >
        <div
          data-testid="workspace-default-assistant-modal"
          className="space-y-4"
        >
          <div className="rounded-lg border border-border bg-surface2 px-3 py-2">
            <p className="text-xs font-semibold uppercase text-text-muted">
              {t(
                "playground:workspace.defaultAssistantCurrent",
                "Current default"
              )}
            </p>
            <p className="mt-1 text-sm font-medium text-text">
              {defaultAssistantStatusTitle}
            </p>
            <p className="mt-1 text-xs text-text-muted">
              {defaultAssistantLoading
                ? t(
                    "playground:workspace.defaultAssistantLoading",
                    "Loading default assistant settings..."
                  )
                : defaultAssistantStatusDetail}
            </p>
          </div>

          <label className="block space-y-1 text-sm text-text">
            <span className="font-medium">
              {t("playground:workspace.defaultAssistantPersona", "Persona")}
            </span>
            <select
              data-testid="workspace-default-assistant-select"
              value={defaultAssistantPersonaId}
              disabled={
                defaultAssistantLoading ||
                defaultAssistantSaving ||
                (ownedAssistant.enabled &&
                  (ownedAssistant.catalogError ||
                    !ownedAssistant.workspace ||
                    ownedAssistant.error === "accountChanged"))
              }
              onChange={(event) =>
                ownedAssistant.enabled
                  ? ownedAssistant.changePersona(event.target.value)
                  : setDefaultAssistantPersonaId(event.target.value)
              }
              className="w-full rounded-md border border-border bg-surface px-3 py-2 text-sm text-text"
            >
              <option value="">
                {t(
                  "playground:workspace.defaultAssistantSelectPersona",
                  "Select a Persona"
                )}
              </option>
              {defaultAssistantPersonaId && !selectedDefaultAssistantAvailable && (
                <option value={defaultAssistantPersonaId}>
                  {t(
                    "playground:workspace.defaultAssistantUnavailablePersona",
                    "Unavailable Persona"
                  )}
                </option>
              )}
              {personaProfileOptions.map((profile) => (
                <option key={profile.id} value={profile.id}>
                  {getPersonaProfileLabel(profile)}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1 text-sm text-text">
            <span className="font-medium">
              {t(
                "playground:workspace.defaultAssistantMemoryMode",
                "Memory access"
              )}
            </span>
            <select
              data-testid="workspace-default-assistant-memory-mode"
              value={defaultAssistantMemoryMode}
              disabled={defaultAssistantLoading || defaultAssistantSaving}
              onChange={handleDefaultAssistantMemoryModeChange}
              className="w-full rounded-md border border-border bg-surface px-3 py-2 text-sm text-text"
            >
              <option value="read_only">
                {t(
                  "playground:workspace.defaultAssistantReadOnly",
                  "Read only"
                )}
              </option>
              <option value="read_write">
                {t(
                  "playground:workspace.defaultAssistantReadWrite",
                  "Read and write"
                )}
              </option>
            </select>
          </label>

          {defaultAssistantMemoryMode === "read_write" && (
            <label className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-text">
              <input
                data-testid="workspace-default-assistant-read-write-confirm"
                type="checkbox"
                checked={defaultAssistantConfirmReadWrite}
                disabled={
                  defaultAssistantSaving ||
                  (ownedAssistant.enabled &&
                    (ownedAssistant.loading ||
                      !!ownedAssistant.remote ||
                      !!ownedAssistant.error ||
                      ownedAssistant.catalogError))
                }
                onChange={(event) =>
                  ownedAssistant.enabled
                    ? ownedAssistant.confirm(event.target.checked)
                    : setDefaultAssistantConfirmReadWrite(event.target.checked)
                }
                className="mt-0.5"
              />
              <span>
                {t(
                  "playground:workspace.defaultAssistantReadWriteConfirm",
                  "Allow this Persona default to write memory in this workspace."
                )}
              </span>
            </label>
          )}

          {defaultAssistantError && (
            <p
              role="alert"
              className="rounded border border-error/40 bg-error/10 px-3 py-2 text-sm text-error"
            >
              {defaultAssistantError}
            </p>
          )}
          {ownedAssistant.enabled && (
            <div className="space-y-2 text-sm" aria-live="polite">
              {ownedAssistant.catalogError && (
                <p role="alert" className="text-error">
                  {t("playground:workspace.ownedAssistant.catalogFailed")}
                </p>
              )}
              {ownedAssistant.storageUnavailable && (
                <p role="status">
                  {t("playground:workspace.ownedAssistant.storageUnavailable")}
                </p>
              )}
              {ownedAssistant.remote ? (
                <div
                  data-testid="owned-assistant-review"
                  className="space-y-2 break-words border-t border-border pt-3"
                >
                  <p className="font-medium">
                    {t("playground:workspace.ownedAssistant.latestDefault")}
                  </p>
                  <p>
                    {!ownedAssistant.remote.assistantDefaults
                      ? t(
                          "playground:workspace.defaultAssistantNone",
                          "No default assistant"
                        )
                      : ownedAssistant.remote.effectiveAssistantDefault?.status === "unavailable"
                        ? t(
                            "playground:workspace.defaultAssistantUnavailablePersona",
                            "Unavailable Persona"
                          )
                        : ownedAssistant.personas.find(
                            (persona) => persona.id === ownedAssistant.remote?.assistantDefaults?.assistantId
                          )?.name ||
                          t(
                            "playground:workspace.defaultAssistantUnavailablePersona",
                            "Unavailable Persona"
                          )}
                  </p>
                  {ownedAssistant.remote.assistantDefaults && (
                    <p>
                      {ownedAssistant.remote.assistantDefaults.personaMemoryMode === "read_write"
                        ? t("playground:workspace.defaultAssistantReadWrite", "Read and write")
                        : t("playground:workspace.defaultAssistantReadOnly", "Read only")}
                    </p>
                  )}
                  <div className="flex flex-wrap gap-2">
                    <Button
                      disabled={ownedAssistant.pending}
                      onClick={ownedAssistant.useServer}
                    >
                      {t("playground:workspace.ownedAssistant.useServer")}
                    </Button>
                    <Button
                      disabled={ownedAssistant.pending}
                      onClick={ownedAssistant.keepMine}
                    >
                      {t("playground:workspace.ownedAssistant.keepMine")}
                    </Button>
                  </div>
                </div>
              ) : (
                (ownedAssistant.error || ownedAssistant.catalogError) &&
                ownedAssistant.error !== "accountChanged" && (
                  <Button
                    disabled={ownedAssistant.pending}
                    onClick={() => void ownedAssistant.review()}
                  >
                    {t("playground:workspace.ownedAssistant.review")}
                  </Button>
                )
              )}
            </div>
          )}
        </div>
      </Modal>

      <Modal
        title={t("playground:workspace.importWorkspace", "Import Workspace")}
        open={importDialogOpen}
        onCancel={() => setImportDialogOpen(false)}
        footer={null}
        destroyOnHidden
      >
        <div className="space-y-3">
          <p className="text-sm text-text-muted">
            {t(
              "playground:workspace.importWorkspaceHelp",
              "Choose a Research Workspace JSON or .workspace.zip export to import."
            )}
          </p>
          <label
            htmlFor="workspace-import-visible-input"
            className="block text-sm font-medium text-text"
          >
            {t(
              "playground:workspace.importWorkspaceFileLabel",
              "Workspace bundle file"
            )}
          </label>
          <input
            id="workspace-import-visible-input"
            data-testid="workspace-import-input"
            type="file"
            accept={WORKSPACE_IMPORT_ACCEPT}
            className="block w-full rounded border border-border bg-surface px-3 py-2 text-sm text-text"
            aria-label={t(
              "playground:workspace.importWorkspaceFileLabel",
              "Workspace bundle file"
            )}
            onChange={(event) => {
              void handleImportWorkspaceFile(event)
            }}
          />
        </div>
      </Modal>

      <input
        ref={bannerFileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        data-testid="workspace-banner-upload-input"
        disabled={ownedBanner.enabled}
        aria-label={t("playground:workspace.customizeBannerUpload", "Upload image")}
        onChange={(event) => {
          void handleBannerImageFileChange(event)
        }}
      />

      <Modal
        title={t("playground:workspace.customizeBanner", "Customize banner")}
        open={bannerModalOpen}
        onCancel={handleCloseCustomizeBannerModal}
        onOk={handleSaveCustomizeBanner}
        okText={t("common:save", "Save")}
        cancelText={t("common:cancel", "Cancel")}
        width={560}
        destroyOnHidden
        footer={[
          <Button
            key="reset-banner"
            danger
            type="default"
            onClick={handleResetCustomizeBanner}
            disabled={ownedBanner.enabled && !ownedBanner.canSave}
          >
            {t("playground:workspace.customizeBannerReset", "Reset banner")}
          </Button>,
          <Button key="cancel-banner" onClick={handleCloseCustomizeBannerModal}>
            {t("common:cancel", "Cancel")}
          </Button>,
          <Button
            key="save-banner"
            type="primary"
            onClick={handleSaveCustomizeBanner}
            disabled={ownedBanner.enabled && !ownedBanner.canSave}
            loading={ownedBanner.enabled && ownedBanner.saving}
          >
            {t("common:save", "Save")}
          </Button>
        ]}
      >
        <div className="space-y-3">
          <Input
            aria-label={t(
              "playground:workspace.bannerTitleLabel",
              "Banner title"
            )}
            value={bannerTitleDraft}
            onChange={(event) =>
              ownedBanner.enabled
                ? ownedBanner.changeTitle(event.target.value)
                : setBannerTitleDraft(event.target.value)
            }
            disabled={
              ownedBanner.enabled &&
              (!ownedBanner.draft || ownedBanner.error === "accountChanged")
            }
            placeholder={t(
              "playground:workspace.customizeBannerTitlePlaceholder",
              "Banner title"
            )}
            maxLength={80}
            data-testid="workspace-banner-title-input"
          />
          <Input.TextArea
            aria-label={t(
              "playground:workspace.bannerSubtitleLabel",
              "Banner subtitle"
            )}
            value={bannerSubtitleDraft}
            onChange={(event) =>
              ownedBanner.enabled
                ? ownedBanner.changeSubtitle(event.target.value)
                : setBannerSubtitleDraft(event.target.value)
            }
            disabled={
              ownedBanner.enabled &&
              (!ownedBanner.draft || ownedBanner.error === "accountChanged")
            }
            placeholder={t(
              "playground:workspace.customizeBannerSubtitlePlaceholder",
              "Banner subtitle"
            )}
            maxLength={180}
            rows={3}
            data-testid="workspace-banner-subtitle-input"
          />
          <div
            data-testid="workspace-banner-preview"
            className="overflow-hidden rounded-xl border border-border/70"
            style={{
              backgroundImage: bannerImageDraft?.dataUrl
                ? `linear-gradient(125deg, rgba(8, 12, 18, 0.68) 0%, rgba(8, 12, 18, 0.2) 100%), url(${bannerImageDraft.dataUrl})`
                : "linear-gradient(125deg, color-mix(in oklab, var(--primary) 24%, transparent) 0%, color-mix(in oklab, var(--surface-2) 76%, transparent) 100%)",
              backgroundPosition: "center",
              backgroundSize: "cover"
            }}
          >
            <div className="min-h-[132px] space-y-1 px-4 py-3 text-white">
              <p className="line-clamp-2 text-lg font-semibold">
                {bannerTitleDraft.trim() || workspaceName || "Research Workspace"}
              </p>
              {bannerSubtitleDraft.trim().length > 0 && (
                <p className="line-clamp-2 text-sm text-white/90">
                  {bannerSubtitleDraft.trim()}
                </p>
              )}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              onClick={handlePromptBannerImageUpload}
              loading={bannerImageUploading}
              disabled={ownedBanner.enabled}
              aria-describedby={
                ownedBanner.enabled ? bannerImagesUnavailableId : undefined
              }
              data-testid="workspace-banner-upload-trigger"
            >
              {t("playground:workspace.customizeBannerUpload", "Upload image")}
            </Button>
            {(ownedBanner.enabled || bannerImageDraft) && (
              <Button
                danger
                onClick={handleRemoveBannerImage}
                disabled={ownedBanner.enabled}
                aria-describedby={
                  ownedBanner.enabled ? bannerImagesUnavailableId : undefined
                }
                data-testid="workspace-banner-remove-image"
              >
                {t("playground:workspace.customizeBannerRemoveImage", "Remove image")}
              </Button>
            )}
          </div>
          {ownedBanner.enabled && (
            <div className="space-y-3 text-sm">
              <p id={bannerImagesUnavailableId} className="text-text-muted">
                {t("playground:workspace.ownedBanner.imagesUnavailable")}
              </p>
              {ownedBanner.loading && (
                <p role="status">{t("playground:workspace.ownedBanner.loading")}</p>
              )}
              {ownedBanner.storageUnavailable && (
                <p role="status">
                  {t("playground:workspace.ownedBanner.storageUnavailable")}
                </p>
              )}
              {ownedBanner.remote ? (
                <div data-testid="owned-banner-review" className="space-y-2">
                  <p className="font-medium">
                    {t("playground:workspace.ownedBanner.latestText")}
                  </p>
                  <dl className="space-y-1 break-words">
                    <dt className="text-text-muted">
                      {t("playground:workspace.bannerTitleLabel", "Banner title")}
                    </dt>
                    <dd className="whitespace-pre-wrap">
                      {ownedBanner.remote.banner_title ||
                        t("playground:workspace.ownedBanner.emptyText")}
                    </dd>
                    <dt className="text-text-muted">
                      {t("playground:workspace.bannerSubtitleLabel", "Banner subtitle")}
                    </dt>
                    <dd className="whitespace-pre-wrap">
                      {ownedBanner.remote.banner_subtitle ||
                        t("playground:workspace.ownedBanner.emptyText")}
                    </dd>
                  </dl>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      disabled={ownedBanner.pending}
                      onClick={ownedBanner.useServer}
                    >
                      {t("playground:workspace.ownedBanner.useServer")}
                    </Button>
                    <Button
                      disabled={ownedBanner.pending}
                      onClick={ownedBanner.keepMine}
                    >
                      {t("playground:workspace.ownedBanner.keepMine")}
                    </Button>
                  </div>
                </div>
              ) : (
                ownedBanner.error && ownedBanner.error !== "accountChanged" && (
                  <Button
                    disabled={ownedBanner.pending}
                    onClick={() => void ownedBanner.review()}
                  >
                    {t("playground:workspace.ownedBanner.review")}
                  </Button>
                )
              )}
            </div>
          )}
          {bannerModalError && (
            <p
              data-testid="workspace-banner-modal-error"
              role="alert"
              className="rounded border border-error/40 bg-error/10 px-3 py-2 text-sm text-error"
            >
              {bannerModalError}
            </p>
          )}
        </div>
      </Modal>

      <Modal
        title={t("playground:workspace.allWorkspaces", "All Workspaces")}
        open={workspaceBrowserOpen}
        onCancel={handleCloseWorkspaceBrowser}
        footer={null}
        width={680}
        destroyOnHidden
      >
        <div className="space-y-3">
          <Input
            aria-label={t(
              "playground:workspace.searchWorkspacesLabel",
              "Search workspaces"
            )}
            value={workspaceSearchQuery}
            onChange={(event) => setWorkspaceSearchQuery(event.target.value)}
            placeholder={t(
              "playground:workspace.searchPlaceholder",
              "Search workspaces by name or tag"
            )}
            allowClear
          />

          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-2 text-sm text-text-muted">
              <span>{t("playground:workspace.collectionFilter", "Collection")}</span>
              <select
                aria-label={t(
                  "playground:workspace.collectionFilterLabel",
                  "Filter by collection"
                )}
                value={workspaceCollectionFilter}
                onChange={(event) =>
                  setWorkspaceCollectionFilter(event.target.value)
                }
                className="rounded-md border border-border bg-surface px-2 py-1 text-sm text-text"
              >
                <option value="all">
                  {t("playground:workspace.collectionFilterAll", "All collections")}
                </option>
                <option value="unassigned">
                  {t(
                    "playground:workspace.collectionFilterUnassigned",
                    "Unassigned"
                  )}
                </option>
                {workspaceCollectionOptions.map((collection) => (
                  <option key={collection.id} value={collection.id}>
                    {collection.name}
                  </option>
                ))}
              </select>
            </label>

            <div className="flex min-w-[240px] flex-1 items-center gap-2">
              <Input
                aria-label={t(
                  "playground:workspace.collectionCreateLabel",
                  "New collection name"
                )}
                value={workspaceCollectionDraft}
                onChange={(event) =>
                  setWorkspaceCollectionDraft(event.target.value)
                }
                placeholder={t(
                  "playground:workspace.collectionCreatePlaceholder",
                  "New collection name"
                )}
              />
              <Button type="default" onClick={handleCreateWorkspaceCollection}>
                {t("playground:workspace.collectionCreate", "Add collection")}
              </Button>
            </div>
          </div>

          <div className="custom-scrollbar max-h-[360px] space-y-1 overflow-y-auto rounded-lg border border-border p-1">
            {visibleWorkspaceGroups.map((group) => (
              <div key={group.id} className="space-y-1">
                <div className="flex items-center justify-between px-2 pt-2 text-xs font-semibold uppercase tracking-[0.08em] text-text-muted">
                  <span
                    aria-label={t(
                      "playground:workspace.collectionGroupLabel",
                      `Collection group ${group.name}`
                    )}
                  >
                    {group.name}
                  </span>
                  <div className="flex items-center gap-2">
                    <span>{group.workspaces.length}</span>
                    {group.collection && (
                      <button
                        type="button"
                        onClick={() =>
                          handleDeleteWorkspaceCollection(group.collection.id)
                        }
                        className="rounded p-1 text-text-muted transition hover:bg-error/10 hover:text-error"
                        aria-label={t(
                          "playground:workspace.collectionDeleteLabel",
                          `Delete collection ${group.name}`
                        )}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {group.workspaces.map((workspace) => {
                  const isCurrent = workspace.id === workspaceId
                  const isPinned = pinnedWorkspaceIds.has(workspace.id)
                  return (
                    <div
                      key={workspace.id}
                      className={`flex w-full items-center gap-2 rounded-md border px-3 py-2 transition ${
                        isCurrent
                          ? "cursor-default border-primary/30 bg-primary/10"
                          : "border-border hover:bg-surface2"
                      }`}
                    >
                      <button
                        type="button"
                        disabled={isCurrent}
                        onClick={() => {
                          handleCloseWorkspaceBrowser()
                          handleSwitchWorkspace(workspace.id)
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex items-center justify-between gap-3">
                          <div className="min-w-0">
                            <div className="truncate font-medium text-text">
                              {workspace.name}
                            </div>
                            <div className="truncate text-xs text-text-muted">
                              {workspace.tag}
                            </div>
                          </div>
                          <div className="shrink-0 text-right text-xs text-text-muted">
                            <div>{savedCountLabel(workspace)}</div>
                            <div>
                              {t("playground:workspace.lastAccessed", "Last accessed")}{" "}
                              {savedRelativeLabel(workspace)}
                            </div>
                          </div>
                        </div>
                      </button>

                      <select
                        aria-label={t(
                          "playground:workspace.collectionAssignmentLabel",
                          `Collection for ${workspace.name}`
                        )}
                        value={workspace.collectionId || ""}
                        onChange={(event) =>
                          handleWorkspaceCollectionAssignment(
                            workspace.id,
                            event.target.value
                          )
                        }
                        className="max-w-[150px] rounded-md border border-border bg-surface px-2 py-1 text-xs text-text"
                      >
                        <option value="">
                          {t(
                            "playground:workspace.collectionUnassigned",
                            "Unassigned"
                          )}
                        </option>
                        {workspaceCollectionOptions.map((collection) => (
                          <option key={collection.id} value={collection.id}>
                            {collection.name}
                          </option>
                        ))}
                      </select>

                      <Tooltip
                        title={
                          isPinned
                            ? t("playground:workspace.unpin", "Unpin")
                            : t("playground:workspace.pin", "Pin to top")
                        }
                      >
                        <button
                          type="button"
                          data-testid={`pin-workspace-${workspace.id}`}
                          aria-label={
                            isPinned
                              ? t("playground:workspace.unpinNamed", "Unpin {{name}}", {
                                  name: workspace.name
                                })
                              : t("playground:workspace.pinNamed", "Pin {{name}}", {
                                  name: workspace.name
                                })
                          }
                          onClick={(e) => {
                            e.stopPropagation()
                            togglePinWorkspace(workspace.id)
                          }}
                          className={`shrink-0 rounded p-1 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                            isPinned
                              ? "text-warning"
                              : "text-text-muted hover:text-warning"
                          }`}
                        >
                          <Star
                            className={`h-3.5 w-3.5 ${
                              isPinned ? "fill-current" : ""
                            }`}
                          />
                        </button>
                      </Tooltip>
                    </div>
                  )
                })}
              </div>
            ))}

            {filteredWorkspaceBrowserItems.length === 0 && (
              <div className="px-3 py-6 text-center text-sm text-text-muted">
                {t(
                  "playground:workspace.noMatches",
                  "No workspaces match your search."
                )}
              </div>
            )}
          </div>
        </div>
      </Modal>

      {!onOpenShortcuts && (
        <WorkspaceShortcutsModal
          open={shortcutsModalOpen}
          onClose={handleCloseShortcutsModal}
        />
      )}

      <Modal
        title={t("playground:workspace.telemetrySummary", "Telemetry summary")}
        open={telemetrySummaryEnabled && telemetrySummaryOpen}
        onCancel={handleCloseTelemetrySummary}
        width={720}
        destroyOnHidden
        footer={[
          <Button key="export-json" onClick={handleExportTelemetrySummaryJson}>
            {t(
              "playground:workspace.telemetrySummaryExportJson",
              "Export JSON"
            )}
          </Button>,
          <Button key="export-csv" onClick={handleExportConfusionCsv}>
            {t(
              "playground:workspace.telemetrySummaryExportCsv",
              "Export confusion CSV"
            )}
          </Button>,
          <Button key="refresh" onClick={() => void loadTelemetrySummary()}>
            {t("playground:workspace.telemetrySummaryRefresh", "Refresh")}
          </Button>,
          <Button
            key="reset"
            danger
            loading={telemetryResetting}
            onClick={() => void handleResetTelemetrySummary()}
          >
            {t("playground:workspace.telemetrySummaryReset", "Reset")}
          </Button>,
          <Button key="close" type="primary" onClick={handleCloseTelemetrySummary}>
            {t("common:close", "Close")}
          </Button>
        ]}
      >
        <div
          data-testid="workspace-telemetry-summary-modal"
          className="space-y-4"
          aria-live="polite"
        >
          {telemetryLoading ? (
            <div className="rounded border border-border bg-surface2 px-3 py-2 text-sm text-text-muted">
              {t(
                "playground:workspace.telemetrySummaryLoading",
                "Loading telemetry summary..."
              )}
            </div>
          ) : (
            <>
              <div className="grid gap-2 text-xs text-text-muted sm:grid-cols-2">
                <div className="rounded border border-border bg-surface2 px-3 py-2">
                  {t("playground:workspace.telemetrySummaryEvents", "Tracked events")}:{" "}
                  <span className="font-semibold text-text">
                    {telemetryCounters.reduce((total, item) => total + item.count, 0)}
                  </span>
                </div>
                <div className="rounded border border-border bg-surface2 px-3 py-2">
                  {t(
                    "playground:workspace.telemetrySummaryLastEvent",
                    "Last event"
                  )}
                  :{" "}
                  <span className="font-semibold text-text">
                    {telemetrySummary?.last_event_at
                      ? formatTelemetryTimestamp(telemetrySummary.last_event_at)
                      : t(
                          "playground:workspace.telemetrySummaryNoEvents",
                          "No events yet"
                        )}
                  </span>
                </div>
              </div>

              <div>
                <h3 className="mb-2 text-sm font-semibold text-text">
                  {t(
                    "playground:workspace.telemetryConfusionDashboard",
                    "Confusion Indicators Dashboard"
                  )}
                </h3>
                <div className="grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-3">
                  <div className="rounded border border-border bg-surface2 px-3 py-2">
                    <p className="text-text-muted">
                      {t(
                        "playground:workspace.telemetryConfusionRetryBurst",
                        "Retry bursts"
                      )}
                    </p>
                    <p className="text-sm font-semibold text-text">
                      {confusionDashboard.counters.retryBurst}
                    </p>
                    <p className="text-text-muted">
                      {formatTelemetryRate(confusionDashboard.rates.retryPerStatusView)}{" "}
                      {t(
                        "playground:workspace.telemetryConfusionPerStatusView",
                        "per status view"
                      )}
                    </p>
                  </div>
                  <div className="rounded border border-border bg-surface2 px-3 py-2">
                    <p className="text-text-muted">
                      {t(
                        "playground:workspace.telemetryConfusionRefreshLoop",
                        "Refresh loops"
                      )}
                    </p>
                    <p className="text-sm font-semibold text-text">
                      {confusionDashboard.counters.refreshLoop}
                    </p>
                    <p className="text-text-muted">
                      {formatTelemetryRate(confusionDashboard.rates.refreshPerConflict)}{" "}
                      {t(
                        "playground:workspace.telemetryConfusionPerConflict",
                        "per conflict modal"
                      )}
                    </p>
                  </div>
                  <div className="rounded border border-border bg-surface2 px-3 py-2">
                    <p className="text-text-muted">
                      {t(
                        "playground:workspace.telemetryConfusionDuplicate",
                        "Duplicate submissions"
                      )}
                    </p>
                    <p className="text-sm font-semibold text-text">
                      {confusionDashboard.counters.duplicateSubmission}
                    </p>
                    <p className="text-text-muted">
                      {formatTelemetryRate(
                        confusionDashboard.rates.duplicatePerStatusView
                      )}{" "}
                      {t(
                        "playground:workspace.telemetryConfusionPerStatusView",
                        "per status view"
                      )}
                    </p>
                  </div>
                </div>
                <div className="mt-2 grid gap-2 text-xs text-text-muted sm:grid-cols-2">
                  <div className="rounded border border-border bg-surface2 px-3 py-2">
                    {t("playground:workspace.telemetryConfusion24h", "Confusion events (24h)")}:{" "}
                    <span className="font-semibold text-text">
                      {confusionDashboard.windowedCounts.last24h}
                    </span>
                  </div>
                  <div className="rounded border border-border bg-surface2 px-3 py-2">
                    {t("playground:workspace.telemetryConfusion7d", "Confusion events (7d)")}:{" "}
                    <span className="font-semibold text-text">
                      {confusionDashboard.windowedCounts.last7d}
                    </span>
                  </div>
                </div>
                <div className="mt-2 rounded border border-border bg-surface2 px-3 py-2 text-[11px] text-text-muted">
                  <p className="font-medium text-text-subtle">
                    {t(
                      "playground:workspace.telemetryDashboardQueries",
                      "Dashboard query formulas"
                    )}
                  </p>
                  <p>
                    <code>
                      sessions_with_confusion_retry_burst / active_sessions
                    </code>
                  </p>
                  <p>
                    <code>
                      sessions_with_confusion_refresh_loop / sessions_with_conflicts
                    </code>
                  </p>
                  <p>
                    <code>
                      sessions_with_confusion_duplicate_submission / active_sessions
                    </code>
                  </p>
                </div>
              </div>

              <div>
                <h3 className="mb-2 text-sm font-semibold text-text">
                  {t(
                    "playground:workspace.telemetrySummaryCounters",
                    "Event counters"
                  )}
                </h3>
                <div className="mb-2 rounded border border-border bg-surface2 px-3 py-2 text-[11px] text-text-muted">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-text-subtle">
                      {t(
                        "playground:workspace.rolloutExecutionControls",
                        "Rollout execution controls"
                      )}
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      <Button
                        size="small"
                        onClick={loadRolloutControls}
                        data-testid="workspace-rollout-refresh"
                      >
                        {t("playground:workspace.rolloutRefresh", "Refresh")}
                      </Button>
                      <Button
                        size="small"
                        onClick={handleRegenerateRolloutSubject}
                        data-testid="workspace-rollout-regenerate-subject"
                      >
                        {t(
                          "playground:workspace.rolloutRegenerateSubject",
                          "Regenerate subject"
                        )}
                      </Button>
                      <Button
                        size="small"
                        onClick={handleResetRolloutControls}
                        data-testid="workspace-rollout-reset"
                      >
                        {t("playground:workspace.rolloutReset", "Reset to 100%")}
                      </Button>
                    </div>
                  </div>
                  <p className="mt-1">
                    {t(
                      "playground:workspace.rolloutSubject",
                      "Subject ID"
                    )}
                    :{" "}
                    <code
                      className="rounded bg-surface px-1 py-0.5 text-text"
                      data-testid="workspace-rollout-subject-id"
                    >
                      {rolloutSubjectId || t("common:unknown", "Unknown")}
                    </code>
                  </p>
                  <div className="mt-2 space-y-2">
                    {WORKSPACE_ROLLOUT_CONTROL_ORDER.map((flag) => {
                      const currentPercentage = rolloutPercentages[flag] ?? 100
                      const isSurfaceEnabled =
                        flag === "research_workspace_provenance_v1"
                          ? provenanceEnabled
                          : statusGuardrailsEnabled
                      const label =
                        flag === "research_workspace_provenance_v1"
                          ? t(
                              "playground:workspace.rolloutProvenanceLabel",
                              "Provenance indicators"
                            )
                          : t(
                              "playground:workspace.rolloutStatusLabel",
                              "Status guardrail surfaces"
                            )

                      return (
                        <div
                          key={flag}
                          className="rounded border border-border bg-surface px-2 py-1.5"
                          data-testid={`workspace-rollout-control-${flag}`}
                        >
                          <p className="text-xs font-medium text-text">{label}</p>
                          <p
                            className="text-[11px] text-text-muted"
                            data-testid={`workspace-rollout-percentage-${flag}`}
                          >
                            {`${t(
                              "playground:workspace.rolloutCurrentOverride",
                              "Override"
                            )}: ${currentPercentage}%`}{" "}
                            ·{" "}
                            {isSurfaceEnabled
                              ? t(
                                  "playground:workspace.rolloutSurfaceEnabled",
                                  "enabled for this subject"
                                )
                              : t(
                                  "playground:workspace.rolloutSurfaceDisabled",
                                  "disabled for this subject"
                                )}
                          </p>
                          <div className="mt-1 flex flex-wrap gap-1.5">
                            {WORKSPACE_ROLLOUT_PRESET_PERCENTAGES.map((percentage) => (
                              <Button
                                key={`${flag}-${percentage}`}
                                size="small"
                                type={
                                  currentPercentage === percentage
                                    ? "primary"
                                    : "default"
                                }
                                onClick={() =>
                                  handleSetRolloutPercentage(flag, percentage)
                                }
                              >
                                {percentage}%
                              </Button>
                            ))}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {telemetryCounters.map(({ eventType, count }) => (
                    <div
                      key={eventType}
                      data-testid={`workspace-telemetry-counter-${eventType}`}
                      className="flex items-center justify-between rounded border border-border px-3 py-2 text-xs"
                    >
                      <span className="text-text-muted">
                        {formatTelemetryEventLabel(eventType)}
                      </span>
                      <span className="font-semibold text-text">{count}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h3 className="mb-2 text-sm font-semibold text-text">
                  {t(
                    "playground:workspace.telemetrySummaryRecent",
                    "Recent events"
                  )}
                </h3>
                <div className="max-h-52 space-y-2 overflow-y-auto rounded border border-border bg-surface2 p-2">
                  {recentTelemetryEvents.length > 0 ? (
                    recentTelemetryEvents.map((event, index) => (
                      <div
                        key={`${event.type}-${event.at}-${index}`}
                        className="rounded border border-border bg-surface px-2 py-1.5"
                      >
                        <div className="flex items-center justify-between gap-3 text-xs">
                          <span className="font-medium text-text">
                            {formatTelemetryEventLabel(event.type)}
                          </span>
                          <span className="text-text-muted">
                            {formatTelemetryTimestamp(event.at)}
                          </span>
                        </div>
                        {Object.keys(event.details).length > 0 && (
                          <pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-[11px] text-text-muted">
                            {JSON.stringify(event.details)}
                          </pre>
                        )}
                      </div>
                    ))
                  ) : (
                    <div className="px-2 py-4 text-center text-xs text-text-muted">
                      {t(
                        "playground:workspace.telemetrySummaryNoEvents",
                        "No events yet"
                      )}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      </Modal>

      {/* Share Dialog */}
      {workspaceId && (
        <ShareDialog
          workspaceId={workspaceId}
          open={shareDialogOpen}
          onClose={() => setShareDialogOpen(false)}
        />
      )}

      {/* Delete workspace confirmation modal */}
      <Modal
        open={deleteConfirmOpen}
        title={t("playground:workspace.deleteTitle", "Delete workspace?")}
        okText={t("common:delete", "Delete")}
        okButtonProps={{
          danger: true,
          disabled: deleteTargetWorkspace
            ? deleteConfirmInput !== deleteTargetWorkspace.name
            : true
        }}
        cancelText={t("common:cancel", "Cancel")}
        onOk={executeDeleteWorkspace}
        onCancel={() => {
          setDeleteConfirmOpen(false)
          setDeleteTargetWorkspace(null)
          setDeleteConfirmInput("")
        }}
        centered
        mask={{ closable: false }}
        destroyOnHidden
      >
        {deleteTargetWorkspace && (
          <div className="space-y-3">
            <p className="text-sm text-text">
              {t(
                "playground:workspace.deleteConfirmMessage",
                "This will permanently remove workspace {{name}} and all its data.",
                { name: deleteTargetWorkspace.name }
              )}
            </p>
            <p className="text-sm text-text-muted">
              {t(
                "playground:workspace.deleteConfirmStats",
                "This workspace has {{sourceCount}} source(s). All associated chat sessions and notes will also be removed.",
                { sourceCount: deleteTargetWorkspace.sourceCount }
              )}
            </p>
            <div>
              <p className="mb-1.5 text-sm text-text-muted">
                {t(
                  "playground:workspace.deleteConfirmTypeName",
                  "Type {{name}} to confirm:",
                  { name: deleteTargetWorkspace.name }
                )}
              </p>
              <Input
                aria-label={t(
                  "playground:workspace.deleteConfirmLabel",
                  "Confirm workspace deletion"
                )}
                value={deleteConfirmInput}
                onChange={(e) => setDeleteConfirmInput(e.target.value)}
                placeholder={deleteTargetWorkspace.name}
                autoFocus
                onPressEnter={() => {
                  if (deleteConfirmInput === deleteTargetWorkspace.name) {
                    executeDeleteWorkspace()
                  }
                }}
              />
            </div>
          </div>
        )}
      </Modal>
    </header>
  )
}

export default WorkspaceHeader
