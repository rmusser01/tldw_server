import React, {
  useState,
  useEffect,
  useLayoutEffect,
  useRef,
  useCallback,
  useMemo
} from "react"
import { createPortal } from "react-dom"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { useLocation, useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"
import {
  Search,
  MessageSquare,
  Settings,
  CombineIcon,
  BookText,
  BookOpen,
  NotebookPen,
  StickyNote,
  Layers,
  UploadCloud,
  Globe,
  Eye,
  BrainCircuit,
  Activity,
  Command,
  ArrowRight,
} from "lucide-react"
import {
  useShortcut,
  formatShortcut,
  type ShortcutModifier
} from "@/hooks/useKeyboardShortcuts"
import { comboboxOptionId, hasSuggestionModifier, isComposerComposing, useComposerCombobox } from "@/hooks/useComposerCombobox"
import { useShortcutConfig } from "@/hooks/keyboard/useShortcutConfig"
import type { KeyboardShortcut as ConfiguredKeyboardShortcut } from "@/hooks/keyboard/useKeyboardShortcuts"
import {
  getCommandPaletteTarget,
  getRouteCommandPaletteLabel
} from "@/routes/route-metadata"
import { ADMIN_MODULES } from "@/components/Option/Admin/admin-modules"
import { CHAT_PATH, CLAIMS_REVIEW_PATH, RESEARCH_WORKSPACE_PATH } from "@/routes/route-paths"
import { searchSettings } from "@/data/settings-index"
import { NEW_NOTE_PATH, buildNewNotePath } from "@/routes/hooks/useNotesRouteAddress"
import { cn } from "@/libs/utils"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import {
  capturePaletteFocusRequest,
  type PaletteFocusRequest
} from "./command-palette-focus"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"
import { requestSettingsNavigation } from "@/utils/settings-return"
import { describeCommandPaletteSearchFailures } from "@/utils/server-error-message"
import {
  type CommandPaletteContentProvider,
  useCommandPaletteContentResults
} from "./command-palette-content"

export type { CommandPaletteContentProvider } from "./command-palette-content"

type CommandShortcut = { key: string; modifiers: ShortcutModifier[] }

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect

const buildShortcut = (
  key: string,
  ...modifiers: ShortcutModifier[]
): CommandShortcut => ({
  key,
  modifiers
})

const toCommandShortcut = (
  shortcut: ConfiguredKeyboardShortcut | null | undefined
): CommandShortcut | undefined => {
  if (!shortcut?.key) {
    return undefined
  }
  const modifiers: ShortcutModifier[] = []
  if (shortcut.metaKey) modifiers.push("meta")
  if (shortcut.ctrlKey) modifiers.push("ctrl")
  if (shortcut.altKey) modifiers.push("alt")
  if (shortcut.shiftKey) modifiers.push("shift")
  return buildShortcut(shortcut.key, ...modifiers)
}

export interface CommandItem {
  id: string
  label: string
  description?: string
  icon: React.ReactNode
  shortcut?: CommandShortcut
  action: () => void
  targetPath?: string
  category: "navigation" | "action" | "setting" | "recent" | "prompt" | "chat" | "note"
  keywords?: string[]
}

/** The order groups appear in, which is also the order the arrow keys walk. */
const CATEGORY_ORDER = ["recent", "action", "chat", "note", "prompt", "navigation", "setting"] as const

export interface CommandPaletteProps {
  /** Custom commands to add to the palette */
  additionalCommands?: CommandItem[]
  /** Callbacks for actions */
  onNewChat?: () => void
  onToggleRag?: () => void
  onToggleWebSearch?: () => void
  onIngestPage?: () => void
  onSwitchModel?: () => void
  onToggleSidebar?: () => void
  onSearchHistory?: () => void
  onSwitchChat?: (chatId: string) => void
  sidepanelChats?: { id: string; label: string }[]
  onQueryChange?: (query: string) => void
  scope?: "global" | "sidepanel"
  openSignal?: number
  openRequest?: PaletteFocusRequest
  registerGlobalOpenShortcut?: boolean
  listenForOpenEvents?: boolean
  /** Async result groups (saved chats, notes) searched as the user types (XP-06). */
  contentProviders?: CommandPaletteContentProvider[]
}

export function CommandPalette({
  additionalCommands = [],
  onNewChat,
  onToggleRag,
  onToggleWebSearch,
  onIngestPage,
  onSwitchModel,
  onToggleSidebar,
  onSearchHistory,
  onSwitchChat,
  sidepanelChats,
  onQueryChange,
  scope = "global",
  openSignal,
  openRequest,
  registerGlobalOpenShortcut = true,
  listenForOpenEvents = true,
  contentProviders,
}: CommandPaletteProps) {
  const [open, setOpen] = useState(false)
  const [composing, setComposing] = useState(false)
  if (!open && composing) setComposing(false)
  const [query, setQuery] = useState("")
  const [selectedIndex, setSelectedIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const lastOpenSignalRef = useRef(0)
  const focusReturnRef = useRef<PaletteFocusRequest | null>(null)
  const paletteRootRef = useRef<HTMLDivElement>(null)
  const selection = useHistorySelectionContext()
  const wasOpenRef = useRef(false)
  const location = useLocation()
  const navigate = useNavigate()
  const { t } = useTranslation(["common", "settings"])
  const isSidepanel = scope === "sidepanel"
  const shortcutEnabled = location.pathname !== RESEARCH_WORKSPACE_PATH
  const { shortcuts: configuredShortcuts } = useShortcutConfig()
  // Each surface advertises only its own keys (W5-9). Ctrl+E (chat with the
  // current page) and Alt+W are bound in the side panel alone; on the full
  // page /chat binds Mod+E to Switch model instead.
  const switchModelKeyBound = !isSidepanel && location.pathname === CHAT_PATH

  const rememberFocusBeforeOpen = useCallback(
    (incoming?: PaletteFocusRequest) => {
      if (typeof document === "undefined") return false
      const request = incoming ?? capturePaletteFocusRequest(selection)
      if (request !== focusReturnRef.current) focusReturnRef.current?.dispose()
      focusReturnRef.current = request
      if (!request.isCurrent()) {
        request.dispose()
        return false
      }
      return true
    },
    [selection]
  )

  const openPalette = useCallback(() => {
    if (focusReturnRef.current?.isOpen() && focusReturnRef.current.isCurrent())
      return
    if (rememberFocusBeforeOpen()) setOpen(true)
  }, [rememberFocusBeforeOpen])

  const closePalette = useCallback(() => {
    setOpen(false)
  }, [])

  // Register Cmd/Ctrl+K shortcut to open
  useShortcut({
    key: "k",
    modifiers: ["meta"],
    action: openPalette,
    description: "Open command palette",
    enabled: registerGlobalOpenShortcut && shortcutEnabled,
    allowInInput: true
  })

  useShortcut({
    key: "k",
    modifiers: ["ctrl"],
    action: openPalette,
    description: "Open command palette",
    enabled: registerGlobalOpenShortcut && shortcutEnabled,
    allowInInput: true
  })

  // Also allow Escape to close — but only while the palette is open. useShortcut
  // registers a capture-phase keydown that calls stopPropagation() on a match, so
  // an always-on Escape shortcut would swallow Escape app-wide and prevent antd
  // Drawer/Modal/Select from closing on Escape. Gating on `open` keeps Escape
  // working for every other overlay when the palette is closed.
  useShortcut(
    {
      key: "Escape",
      modifiers: [],
      action: closePalette,
      description: "Close command palette",
      allowInInput: true,
      enabled: open && !composing
    },
    [closePalette, open]
  )

  useIsomorphicLayoutEffect(() => {
    if (!listenForOpenEvents) {
      return
    }
    const handleOpen = () => openPalette()
    window.addEventListener("tldw:open-command-palette", handleOpen)
    return () => {
      window.removeEventListener("tldw:open-command-palette", handleOpen)
    }
  }, [listenForOpenEvents, openPalette])

  useEffect(() => {
    const currentOpenSignal = openSignal ?? 0
    if (currentOpenSignal > lastOpenSignalRef.current) {
      if (openRequest) setOpen(rememberFocusBeforeOpen(openRequest))
      else if (!open && rememberFocusBeforeOpen()) setOpen(true)
    }
    lastOpenSignalRef.current = currentOpenSignal
  }, [open, openSignal, openRequest, rememberFocusBeforeOpen])

  const route = JSON.stringify([
    location.key,
    location.pathname,
    location.search,
    location.hash
  ])
  useIsomorphicLayoutEffect(() => {
    // The lazy host unmounts the palette and retires its request on route changes.
    // Disposing it here would cancel the first open during Strict Mode effect replay.
    if (openRequest) return
    setOpen(false)
    return () => {
      focusReturnRef.current?.dispose()
    }
  }, [route, openRequest])
  useIsomorphicLayoutEffect(() => {
    if (open) focusReturnRef.current?.setRoot(paletteRootRef.current)
  }, [open, openRequest])

  useEffect(() => {
    let timer: number | undefined
    if (wasOpenRef.current && !open) {
      const request = focusReturnRef.current
      timer = window.setTimeout(() => {
        const target = request?.target
        const current =
          request === focusReturnRef.current &&
          request?.isCurrent() &&
          target?.isConnected &&
          !isHiddenBySelfOrAncestor(target) &&
          !target.closest("[inert]") &&
          !target.hasAttribute("disabled") &&
          target.getAttribute("aria-disabled") !== "true" &&
          document.activeElement === document.body
        if (focusReturnRef.current === request) focusReturnRef.current = null
        request?.dispose()
        if (current) target.focus()
      }, 0)
    }
    wasOpenRef.current = open
    return () => {
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [open])

  // Build default commands
  const defaultCommands: CommandItem[] = useMemo(() => {
    const buildRouteCommand = (routePath: string) => {
      const targetPath = getCommandPaletteTarget(routePath)
      return {
        targetPath,
        action: () => {
          navigate(targetPath)
        }
      }
    }
    const chatRouteCommand = buildRouteCommand("/chat")
    const knowledgeRouteCommand = buildRouteCommand("/knowledge")
    const mediaRouteCommand = buildRouteCommand("/media")
    const notesRouteCommand = buildRouteCommand("/notes")
    const promptsRouteCommand = buildRouteCommand("/prompts")
    const flashcardsRouteCommand = buildRouteCommand("/flashcards")
    const documentationRouteCommand = buildRouteCommand("/documentation")
    const settingsRouteCommand = buildRouteCommand("/settings")
    const mcpHubRouteCommand = buildRouteCommand("/mcp-hub")

    const commands: CommandItem[] = [
      // Navigation
      {
        id: "nav-chat",
        label: t("common:commandPalette.goToChat", "Go to Chat"),
        icon: <MessageSquare className="size-4" />,
        ...chatRouteCommand,
        category: "navigation",
        keywords: ["playground", "conversation"],
      },
      ...(!isSidepanel
        ? [
            {
              id: "action-chat-agent-mode",
              label: t("common:commandPalette.openAgentChat", "Open Chat in Agent Mode"),
              description: t(
                "common:commandPalette.openAgentChatDesc",
                "Open /chat with workspace binding, changes, terminal, and fleet workbench"
              ),
              icon: <MessageSquare className="size-4" />,
              action: () => navigate("/chat?mode=agent"),
              category: "action" as const,
              keywords: ["agent", "acp", "workspace", "console", "workbench"],
            },
            {
              id: "action-chat-workbench-terminal",
              label: t("common:commandPalette.openChatTerminal", "Open Workspace Terminal"),
              description: t(
                "common:commandPalette.openChatTerminalDesc",
                "Open persistent User CLI terminal tab in /chat"
              ),
              icon: <MessageSquare className="size-4" />,
              action: () => {
                if (typeof window !== "undefined") {
                  window.dispatchEvent(
                    new CustomEvent("tldw:open-workbench-tab", {
                      detail: { tab: "terminal" },
                    })
                  )
                }
              },
              category: "action" as const,
              keywords: ["terminal", "cli", "pty", "shell"],
            },
            {
              id: "action-chat-workbench-changes",
              label: t("common:commandPalette.openChatChanges", "View agent file changes"),
              description: t(
                "common:commandPalette.openChatChangesDesc",
                "Inspect per-turn file diffs, feedback, and guarded undo"
              ),
              icon: <MessageSquare className="size-4" />,
              action: () => {
                if (typeof window !== "undefined") {
                  window.dispatchEvent(
                    new CustomEvent("tldw:open-workbench-tab", {
                      detail: { tab: "changes" },
                    })
                  )
                }
              },
              category: "action" as const,
              keywords: ["changes", "diff", "undo", "review"],
            },
            {
              id: "action-chat-workbench-fleet",
              label: t("common:commandPalette.openChatFleet", "Open Subagent Fleet & Worktrees"),
              description: t(
                "common:commandPalette.openChatFleetDesc",
                "Inspect parallel subagent runs, spend, and Git worktrees"
              ),
              icon: <MessageSquare className="size-4" />,
              action: () => {
                if (typeof window !== "undefined") {
                  window.dispatchEvent(
                    new CustomEvent("tldw:open-workbench-tab", {
                      detail: { tab: "fleet" },
                    })
                  )
                }
              },
              category: "action" as const,
              keywords: ["fleet", "subagent", "worktree", "parallel"],
            },
          ]
        : []),
      ...(!isSidepanel ? ([
        {
          id: "nav-knowledge",
          label: t("common:commandPalette.goToKnowledge", "Go to Knowledge"),
          icon: <CombineIcon className="size-4" />,
          ...knowledgeRouteCommand,
          category: "navigation" as const,
          keywords: ["knowledge", "qa", "rag", "search"],
        },
        {
          id: "nav-claims-review",
          label: getRouteCommandPaletteLabel(CLAIMS_REVIEW_PATH),
          icon: <BookText className="size-4" />,
          ...buildRouteCommand(CLAIMS_REVIEW_PATH),
          category: "navigation" as const,
          keywords: ["claims", "review", "decisions", "audit"],
        },
        {
          id: "nav-media",
          label: t("common:commandPalette.goToMedia", "Go to Media"),
          icon: <BookText className="size-4" />,
          ...mediaRouteCommand,
          category: "navigation" as const,
          keywords: ["documents", "files", "library"],
        },
        {
          id: "nav-notes",
          label: t("common:commandPalette.goToNotes", "Go to Notes"),
          icon: <StickyNote className="size-4" />,
          ...notesRouteCommand,
          category: "navigation" as const,
          keywords: ["notes", "notebook"],
        },
        {
          id: "nav-prompts",
          label: t("common:commandPalette.goToPrompts", "Go to Prompts"),
          icon: <NotebookPen className="size-4" />,
          ...promptsRouteCommand,
          category: "navigation" as const,
          keywords: ["prompts", "template", "studio"],
        },
        {
          id: "nav-flashcards",
          label: t("common:commandPalette.goToFlashcards", "Go to Flashcards"),
          icon: <Layers className="size-4" />,
          ...flashcardsRouteCommand,
          category: "navigation" as const,
          keywords: ["study", "cards", "learn"],
        },
        {
          id: "nav-documentation",
          label: t(
            "common:commandPalette.goToDocumentation",
            "Go to Documentation"
          ),
          icon: <BookOpen className="size-4" />,
          ...documentationRouteCommand,
          category: "navigation" as const,
          keywords: ["docs", "documentation", "guide", "help", "reference"],
        },
      ] as CommandItem[]) : []),
      {
        id: "nav-settings",
        label: t("common:commandPalette.goToSettings", "Go to Settings"),
        icon: <Settings className="size-4" />,
        ...settingsRouteCommand,
        category: "navigation",
        keywords: ["preferences", "config", "options"],
      },
      {
        id: "nav-mcp-hub",
        label: t("common:commandPalette.goToMcpHub", "Go to MCP Hub"),
        icon: <Settings className="size-4" />,
        ...mcpHubRouteCommand,
        category: "navigation",
        keywords: ["mcp", "hub", "acp", "policy", "server"],
      },
      // Admin modules, derived from the admin registry so the palette and the
      // admin surface can't drift apart (2026-09 UX audit finding S1). Labels
      // come from route metadata to satisfy palette label governance.
      ...(!isSidepanel
        ? ([
            {
              id: "nav-admin",
              label: getRouteCommandPaletteLabel("/admin"),
              description: t(
                "common:commandPalette.adminOverviewDescription",
                "Admin Operations overview"
              ),
              icon: <Settings className="size-4" />,
              ...buildRouteCommand("/admin"),
              category: "navigation" as const,
              keywords: ["admin", "operations", "server management"],
            },
            ...ADMIN_MODULES.map((module) => ({
              id: `nav${module.route.replaceAll("/", "-")}`,
              label: getRouteCommandPaletteLabel(module.route),
              description: module.description,
              icon: <Settings className="size-4" />,
              ...buildRouteCommand(module.route),
              category: "navigation" as const,
              keywords: ["admin", module.label.toLowerCase()],
            })),
          ] as CommandItem[])
        : []),
      ...(!isSidepanel ? ([
        {
          id: "nav-health",
          label: t(
            "common:commandPalette.goToHealth",
            "Go to Health & Diagnostics"
          ),
          icon: <Activity className="size-4" />,
          action: () => navigate("/settings/health"),
          targetPath: "/settings/health",
          category: "navigation" as const,
          keywords: ["status", "connection", "diagnostic"],
        }
      ] as CommandItem[]) : []),
      // Actions
      ...(onNewChat
        ? ([
            {
              id: "action-new-chat",
              label: t("common:commandPalette.newChat", "New Chat"),
              icon: <MessageSquare className="size-4" />,
              shortcut: toCommandShortcut(configuredShortcuts.newChat),
              action: () => {
                onNewChat()
                setOpen(false)
              },
              category: "action",
              keywords: ["create", "start", "conversation"],
            }
          ] as CommandItem[])
        : []),
      // Opens Notes on a new, empty note from anywhere (XP-06).
      ...(!isSidepanel
        ? ([
            {
              id: "action-new-note",
              label: t("common:commandPalette.newNote", "New note"),
              icon: <StickyNote className="size-4" />,
              targetPath: NEW_NOTE_PATH,
              // A fresh address per request: the web router keys locations by address.
              action: () => navigate(buildNewNotePath()),
              category: "action",
              keywords: ["create", "write", "capture", "note"],
            }
          ] as CommandItem[])
        : []),
      ...(onToggleRag
        ? ([
            {
              id: "action-toggle-rag",
              // In the side panel this mode chats with the current page; use the
              // help sheet's and Send menu's term there (XS-08).
              label: isSidepanel
                ? t(
                    "common:commandPalette.toggleChatWithPage",
                    "Toggle chat with current page"
                  )
                : t(
                    "common:commandPalette.toggleKnowledgeSearch",
                    "Toggle Search & Context"
                  ),
              description: isSidepanel
                ? t(
                    "common:commandPalette.toggleChatWithPageDesc",
                    "Answer using the page open in this browser tab"
                  )
                : t(
                    "common:commandPalette.toggleKnowledgeSearchDesc",
                    "Search your knowledge base and context"
                  ),
              icon: isSidepanel ? (
                <Globe className="size-4" />
              ) : (
                <Search className="size-4" />
              ),
              shortcut: isSidepanel
                ? toCommandShortcut(configuredShortcuts.toggleChatMode)
                : undefined,
              action: () => {
                onToggleRag()
                setOpen(false)
              },
              category: "action",
              keywords: isSidepanel
                ? ["page", "website", "tab", "context", "rag"]
                : ["search", "knowledge", "retrieve", "rag"],
            }
          ] as CommandItem[])
        : []),
      ...(onToggleWebSearch
        ? ([
            {
              id: "action-toggle-web",
              label: t(
                "common:commandPalette.toggleWebSearch",
                "Toggle web search"
              ),
              description: t(
                "common:commandPalette.toggleWebDesc",
                "Search the internet"
              ),
              icon: <Globe className="size-4" />,
              shortcut: isSidepanel
                ? toCommandShortcut(configuredShortcuts.toggleWebSearch)
                : undefined,
              action: () => {
                onToggleWebSearch()
                setOpen(false)
              },
              category: "action",
              keywords: ["internet", "online", "browse"],
            }
          ] as CommandItem[])
        : []),
      ...(onIngestPage
        ? ([
            {
              id: "action-ingest",
              label: t("common:commandPalette.ingestPage", "Add files or links"),
              description: t(
                "common:commandPalette.ingestDesc",
                "Open Quick Ingest to choose what to add"
              ),
              icon: <UploadCloud className="size-4" />,
              action: () => {
                onIngestPage()
                setOpen(false)
              },
              category: "action",
              keywords: ["save", "import", "add", "upload", "ingest current page", "knowledge base"],
            }
          ] as CommandItem[])
        : []),
      ...(onSwitchModel
        ? ([
            {
              id: "action-switch-model",
              label: t("common:commandPalette.switchModel", "Switch Model"),
              icon: <BrainCircuit className="size-4" />,
              shortcut: switchModelKeyBound
                ? buildShortcut("e", "meta")
                : undefined,
              action: () => {
                onSwitchModel()
                setOpen(false)
              },
              category: "action",
              keywords: ["model", "ai", "llm", "change"],
            }
          ] as CommandItem[])
        : []),
      ...(onToggleSidebar
        ? ([
            {
              id: "action-toggle-sidebar",
              label: t("common:commandPalette.toggleSidebar", "Toggle Sidebar"),
              description: t(
                "common:commandPalette.toggleSidebarDesc",
                "Show or hide the sidebar"
              ),
              icon: <Eye className="size-4" />,
              shortcut: toCommandShortcut(configuredShortcuts.toggleSidebar),
              action: () => {
                onToggleSidebar()
                setOpen(false)
              },
              category: "action",
              keywords: ["sidebar", "layout", "panel"],
            }
          ] as CommandItem[])
        : []),
      ...(isSidepanel && onSearchHistory
        ? ([
            {
              id: "action-search-history",
              label: t(
                "common:commandPalette.searchHistory",
                "Find chats"
              ),
              description: t(
                "common:commandPalette.searchHistoryDesc",
                "Search chat history"
              ),
              icon: <Search className="size-4" />,
              action: () => {
                onSearchHistory()
                setOpen(false)
              },
              category: "action" as const,
              keywords: ["history", "search", "chats", "sidebar", "find conversations"]
            }
          ] as CommandItem[])
        : []),
      ...(isSidepanel && onSwitchChat && sidepanelChats?.length
        ? sidepanelChats.slice(0, 15).map((chat) => ({
            id: `switch-chat-${chat.id}`,
            label: chat.label || t("common:untitled", "Untitled"),
            icon: <MessageSquare className="size-4" />,
            action: () => {
              onSwitchChat(chat.id)
              setOpen(false)
            },
            category: "recent" as const,
            keywords: ["switch", "chat", "conversation"]
          }))
        : [])
    ]

    return commands
  }, [
    t,
    navigate,
    onNewChat,
    onToggleRag,
    onToggleWebSearch,
    onIngestPage,
    onSwitchModel,
    onToggleSidebar,
    configuredShortcuts,
    onSearchHistory,
    onSwitchChat,
    sidepanelChats,
    isSidepanel,
    switchModelKeyBound
  ])

  // Convert settings to commands
  const settingCommands: CommandItem[] = useMemo(() => {
    if (isSidepanel || !query) return []
    // Create a translation wrapper that matches searchSettings expected signature
    const translateFn = (key: string, defaultValue?: string): string => {
      return t(key, defaultValue ?? key) as string
    }
    const results = searchSettings(query, translateFn)
    return results.slice(0, 5).map((setting) => ({
      id: `setting-${setting.id}`,
      label: t(setting.labelKey, setting.defaultLabel),
      description: setting.descriptionKey
        ? t(setting.descriptionKey, setting.defaultDescription)
        : setting.defaultDescription,
      icon: <Settings className="size-4" />,
      action: () => navigate(setting.route),
      targetPath: setting.route,
      category: "setting" as const,
      keywords: setting.keywords,
    }))
  }, [isSidepanel, query, t, navigate])

  // Combine all commands
  const allCommands = useMemo(() => {
    const buddyCommand: CommandItem = {
      id: "buddy-persona-management",
      label: t("sidepanel:buddyManagement.title", "Avatar settings"),
      icon: <MessageSquare size={18} />,
      category: "action",
      keywords: ["buddy", "persona", "companion", "workspace"],
      action: () => {
        setOpen(false)
        useBuddyManagementStore.getState().show()
      }
    }
    return [
      buddyCommand,
      ...defaultCommands,
      ...additionalCommands,
      ...settingCommands
    ]
  }, [defaultCommands, additionalCommands, settingCommands, t])

  const getCanonicalCommandTargetPath = useCallback((targetPath: string) => {
    if (targetPath === "/settings/mcp-hub") return "/mcp-hub"
    return targetPath
  }, [])

  const dedupeByTargetPath = useCallback((commands: CommandItem[]) => {
    const dedupedCommands: CommandItem[] = []
    const targetPathIndex = new Map<string, number>()

    for (const command of commands) {
      if (!command.targetPath) {
        dedupedCommands.push(command)
        continue
      }

      const canonicalTargetPath = getCanonicalCommandTargetPath(command.targetPath)
      const existingIndex = targetPathIndex.get(canonicalTargetPath)
      if (existingIndex === undefined) {
        targetPathIndex.set(canonicalTargetPath, dedupedCommands.length)
        dedupedCommands.push(command)
        continue
      }

      const existingCommand = dedupedCommands[existingIndex]
      if (existingCommand.category === "setting" && command.category === "setting") {
        dedupedCommands.push(command)
        continue
      }

      if (existingCommand.category === "setting" && command.category !== "setting") {
        dedupedCommands[existingIndex] = command
      }
    }

    return dedupedCommands
  }, [getCanonicalCommandTargetPath])

  const contentResults = useCommandPaletteContentResults(
    query,
    contentProviders,
    open && !isSidepanel
  )

  // Filter commands based on query
  const filteredCommands = useMemo(() => {
    let commands: CommandItem[]

    if (!query) {
      // Show all non-setting commands when no query
      commands = allCommands.filter(c => c.category !== "setting")
      return dedupeByTargetPath(commands)
    }

    const q = query.toLowerCase()
    commands = allCommands.filter((cmd) => {
      const labelMatch = cmd.label.toLowerCase().includes(q)
      const descMatch = cmd.description?.toLowerCase().includes(q)
      const keywordMatch = cmd.keywords?.some((kw) => kw.toLowerCase().includes(q))
      return labelMatch || descMatch || keywordMatch
    })
    // Chats and notes were matched by the server, often in their body text.
    return [...dedupeByTargetPath(commands), ...contentResults.items]
  }, [allCommands, contentResults.items, dedupeByTargetPath, query])

  // Group commands by category
  const groupedCommands = useMemo(() => {
    // "recent" is reserved for future MRU/history commands and may be populated
    // by additionalCommands when that feature is implemented.
    const groups: Record<string, CommandItem[]> = Object.fromEntries(
      CATEGORY_ORDER.map((category) => [category, [] as CommandItem[]])
    )
    for (const cmd of filteredCommands) {
      groups[cmd.category]?.push(cmd)
    }
    return groups
  }, [filteredCommands])

  // Commands in the order shown, so the highlighted row is the one Enter runs.
  const orderedCommands = useMemo(
    () => CATEGORY_ORDER.flatMap((category) => groupedCommands[category] ?? []),
    [groupedCommands]
  )

  const { listboxId, inputProps } = useComposerCombobox({
    open, count: orderedCommands.length, activeIndex: selectedIndex
  })

  // The highlight follows a command, not a row: when chats and notes arrive
  // above it, the command the user saw highlighted is still the one Enter
  // runs. If it is gone, the row index is clamped instead.
  const highlightedIdRef = useRef<string | null>(null)
  const shownIds = useMemo(() => orderedCommands.map((command) => command.id).join("\n"), [orderedCommands])
  const shownIdsRef = useRef(shownIds)
  useIsomorphicLayoutEffect(() => {
    let nextIndex = selectedIndex
    if (shownIdsRef.current !== shownIds && highlightedIdRef.current != null) {
      const keptIndex = orderedCommands.findIndex((command) => command.id === highlightedIdRef.current)
      if (keptIndex >= 0) nextIndex = keptIndex
    }
    shownIdsRef.current = shownIds
    nextIndex =
      orderedCommands.length === 0
        ? 0
        : Math.max(0, Math.min(nextIndex, orderedCommands.length - 1))
    highlightedIdRef.current = orderedCommands[nextIndex]?.id ?? null
    if (nextIndex !== selectedIndex) {
      setSelectedIndex(nextIndex)
    }
  }, [orderedCommands, selectedIndex, shownIds])

  // Reset selection when filtered results change
  useIsomorphicLayoutEffect(() => {
    setSelectedIndex(0)
  }, [query])

  useEffect(() => {
    onQueryChange?.(query)
  }, [onQueryChange, query])

  // A late opening timer must still own the explicit open request.
  useEffect(() => {
    if (!open) return
    setQuery("")
    setSelectedIndex(0)
    const request = focusReturnRef.current
    const timer = window.setTimeout(() => {
      if (request === focusReturnRef.current && request?.isCurrent() && inputRef.current?.isConnected &&
        !isHiddenBySelfOrAncestor(inputRef.current) && !inputRef.current.closest("[inert]")) inputRef.current.focus()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [open, openRequest])

  // Scroll selected item into view
  useIsomorphicLayoutEffect(() => {
    if (!listRef.current) return
    const selected = listRef.current.querySelector('[data-selected="true"]')
    selected?.scrollIntoView?.({ block: "nearest" })
  }, [selectedIndex, shownIds, open])

  const executeCommand = useCallback((command: CommandItem) => {
    if (command.targetPath) {
      const allowed = requestSettingsNavigation(command.targetPath)
      closePalette()
      if (!allowed) return
    }
    command.action()
  }, [closePalette])

  // Handle keyboard navigation
  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.defaultPrevented || isComposerComposing(e, composing)) return
    if (e.key === "Tab") {
      const palette = listRef.current?.parentElement
      if (!palette) return

      const focusableSelectors =
        'a[href], button, textarea, input, select, [tabindex]:not([tabindex="-1"])'
      const focusableElements = Array.from(
        palette.querySelectorAll<HTMLElement>(focusableSelectors)
      ).filter(
        (el) =>
          el.tabIndex >= 0 && !el.hasAttribute("disabled") &&
          el.getAttribute("aria-hidden") !== "true"
      )

      if (focusableElements.length === 0) {
        return
      }

      const currentIndex = focusableElements.indexOf(
        document.activeElement as HTMLElement
      )
      let nextIndex = currentIndex

      if (e.shiftKey) {
        nextIndex =
          currentIndex <= 0
            ? focusableElements.length - 1
            : currentIndex - 1
      } else {
        nextIndex =
          currentIndex === -1 || currentIndex === focusableElements.length - 1
            ? 0
            : currentIndex + 1
      }

      e.preventDefault()
      focusableElements[nextIndex]?.focus()
      return
    }

    if (e.target !== inputRef.current || hasSuggestionModifier(e)) return
    switch (e.key) {
      case "ArrowDown":
        e.preventDefault()
        setSelectedIndex((i) =>
          orderedCommands.length === 0
            ? 0
            : Math.min(i + 1, orderedCommands.length - 1)
        )
        break
      case "ArrowUp":
        e.preventDefault()
        setSelectedIndex((i) =>
          orderedCommands.length === 0 ? 0 : Math.max(i - 1, 0)
        )
        break
      case "Enter":
        e.preventDefault()
        if (orderedCommands[selectedIndex]) {
          executeCommand(orderedCommands[selectedIndex])
        }
        break
      // Escape is handled by useShortcut hook to avoid duplicate handlers
    }
  }, [composing, executeCommand, orderedCommands, selectedIndex])

  if (!open) return null
  if (typeof document === "undefined") return null

  const categories = CATEGORY_ORDER
  const focusRingClasses =
    "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-bg"

  const categoryLabels: Record<string, string> = {
    action: t("common:commandPalette.categoryActions", "Actions"),
    navigation: t("common:commandPalette.categoryNavigation", "Navigation"),
    prompt: t("common:commandPalette.categoryPrompts", "Prompts"),
    setting: t("common:commandPalette.categorySettings", "Settings"),
    recent: t("common:commandPalette.categoryRecent", "Recent"),
    chat: t("common:commandPalette.categoryChats", "Chats"),
    note: t("common:commandPalette.categoryNotes", "Notes"),
  }

  // Keep the recovery status below any results that came back.
  const contentStatus = contentResults.pending
    ? t("common:commandPalette.searchingContent", "Searching chats and notes…")
    : describeCommandPaletteSearchFailures(contentResults.failures, t) || null

  const modalContent = (
    <div ref={paletteRootRef}>
      {/* Backdrop */}
      <div
        className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm"
        onClick={closePalette}
      />

      {/* Palette */}
      <div
        className="fixed left-1/2 top-[15%] sm:top-[20%] z-50 w-[calc(100%-2rem)] sm:w-full max-w-lg -translate-x-1/2 overflow-hidden rounded-xl border border-border bg-surface shadow-modal"
        role="dialog"
        aria-modal="true"
        aria-label={t("common:commandPalette.title", "Search commands")}
        onKeyDown={handleKeyDown}
      >
        {/* Search input */}
        <div className="flex items-center gap-3 border-b border-border px-4 py-3">
          <Search className="size-5 text-text-subtle" />
          <input
            ref={inputRef}
            onCompositionStart={() => setComposing(true)}
            onCompositionEnd={() => setComposing(false)}
            onBlur={() => setComposing(false)}
            role="combobox"
            aria-expanded={orderedCommands.length > 0}
            {...inputProps}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label={t("common:commandPalette.searchCommands", "Search commands")}
            placeholder={t("common:commandPalette.placeholder", "Search commands, settings, and prompts…")}
            className={cn(
              "min-h-8 min-w-0 flex-1 rounded-lg bg-transparent text-base text-text placeholder:text-text-subtle",
              focusRingClasses
            )}
            autoComplete="off"
            autoCorrect="off"
            spellCheck={false}
          />
          <kbd className="hidden items-center gap-1 rounded border border-border bg-surface2 px-1.5 py-0.5 text-xs text-text-subtle sm:flex">
            Esc
          </kbd>
        </div>

        {/* Results */}
        <div
          ref={listRef}
          className="max-h-[60vh] overflow-y-auto p-2"
          id={listboxId}
          role={orderedCommands.length ? "listbox" : undefined}
          aria-label={orderedCommands.length ? t("common:commandPalette.searchCommands", "Search commands") : undefined}
        >
          {orderedCommands.length === 0 ? (
            <div className="px-4 py-8 text-center text-sm text-text-subtle" role="status">
              {contentStatus ?? t("common:commandPalette.noResults", "No results found")}
            </div>
          ) : (
            <>
              {categories.map((category) => {
                const items = groupedCommands[category]
                if (!items?.length) return null

                const categoryStartIndex = categories
                  .slice(0, categories.indexOf(category))
                  .reduce((sum, cat) => sum + (groupedCommands[cat]?.length ?? 0), 0)

                return (
                  <div key={category} role="group" aria-label={categoryLabels[category]} className="mb-2">
                    <div
                      className="px-2 py-1.5 text-xs font-medium text-text-subtle"
                      data-command-group-label
                    >
                      {categoryLabels[category]}
                    </div>
                    {items.map((cmd, idx) => {
                      const currentIndex = categoryStartIndex + idx
                      const isSelected = currentIndex === selectedIndex

                      return (
                        <button
                          key={cmd.id}
                          onClick={() => executeCommand(cmd)}
                          id={comboboxOptionId(listboxId, currentIndex)}
                          tabIndex={-1}
                          onMouseDown={(event) => event.preventDefault()}
                          onMouseMove={() => setSelectedIndex(currentIndex)}
                          data-command-id={cmd.id}
                          data-selected={isSelected}
                          data-target-path={cmd.targetPath}
                          className={cn(
                            "flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors",
                            focusRingClasses,
                            isSelected
                              ? "bg-primary/10 text-text ring-2 ring-inset ring-focus"
                              : "text-text hover:bg-surface2"
                          )}
                          role="option"
                          aria-selected={isSelected}
                        >
                          <span className={`${isSelected ? "text-primary" : "text-text-subtle"}`}>
                            {cmd.icon}
                          </span>
                          <div className="flex-1 min-w-0">
                            <div className="font-medium [overflow-wrap:anywhere] sm:truncate">{cmd.label}</div>
                            {cmd.description && (
                              <div className={cn(
                                "text-xs text-text-subtle",
                                cmd.category === "note" || cmd.category === "chat"
                                  ? "[overflow-wrap:anywhere]"
                                  : "truncate"
                              )}>
                                {cmd.description}
                              </div>
                            )}
                          </div>
                          {cmd.shortcut && (
                            <kbd className="ml-2 flex items-center gap-0.5 rounded border border-border bg-surface2 px-1.5 py-0.5 text-xs text-text-subtle">
                              {formatShortcut(cmd.shortcut)}
                            </kbd>
                          )}
                          {isSelected && (
                            <ArrowRight className="size-4 text-primary" />
                          )}
                        </button>
                      )
                    })}
                  </div>
                )
              })}
            </>
          )}
        </div>

        {orderedCommands.length > 0 && contentStatus ? (
          <div
            className="border-t border-border px-4 py-1.5 text-xs text-text-subtle"
            role="status"
          >
            {contentStatus}
          </div>
        ) : null}

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-4 py-2 text-xs text-text-subtle">
          <div className="flex items-center gap-4">
            <span className="flex items-center gap-1">
              <kbd className="rounded border border-border bg-surface2 px-1">
                ↑
              </kbd>
              <kbd className="rounded border border-border bg-surface2 px-1">
                ↓
              </kbd>
              <span className="ml-1">{t("common:commandPalette.navigate", "navigate")}</span>
            </span>
            <span className="flex items-center gap-1">
              <kbd className="rounded border border-border bg-surface2 px-1">
                ↵
              </kbd>
              <span className="ml-1">{t("common:commandPalette.select", "select")}</span>
            </span>
          </div>
          <span className="flex items-center gap-1">
            <Command className="size-3" />
            <span>K</span>
            <span className="ml-1">{t("common:commandPalette.toOpen", "to open")}</span>
          </span>
        </div>
      </div>
    </div>
  )

  return createPortal(modalContent, document.body)
}

export default CommandPalette
