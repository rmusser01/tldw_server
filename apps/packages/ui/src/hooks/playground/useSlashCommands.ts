import React from "react"
import { useTranslation } from "react-i18next"
import type { SlashCommandItem } from "@/types/slash-command"
import { openModelSelector } from "@/utils/model-selector-events"
import { dispatchOpenPromptSelect } from "@/utils/prompt-select-events"
import {
  buildServerSlashCommands,
  mergeSlashCommands,
  useServerSlashCommandPayload
} from "@/hooks/chat/server-slash-commands"
import { useConnectionStore } from "@/store/connection"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import { useNotesReadable } from "@/hooks/chat/notes-read-access"

/**
 * A parsed composer submission. Resolving one never runs a command: the
 * composer resolves the draft on every keystroke (raw request preview,
 * role-play checks), so commands run only through `executeSlashCommand`
 * when the user actually submits.
 */
export type SlashSubmissionIntent = {
  handled: boolean
  message: string
  imageBackendOverride: string | undefined
  isImageCommand: boolean
  invalidImageCommand: boolean
  imageCommandMissingProvider: boolean
  /** The command a submitted `/command` draft asks to run, if any. */
  slashCommand?: SlashCommandItem
  /** Remainder arguments passed to local Console slash commands (C03). */
  commandArgs?: string
  /** True when the command executes purely locally and must never leak as an LLM prompt. */
  localOnly?: boolean
  /** Populated when the draft begins with an unrecognized `/command` (C03 two-Enter guard). */
  unknownSlashCommand?: string
  /** True on 1st Enter for an unknown `/command` so draft is retained until 2nd unchanged Enter. */
  requiresSecondEnterConfirm?: boolean
}

/** Run the command a submitted draft resolved to. Call only on submit. */
export const executeSlashCommand = (
  intent:
    | {
        slashCommand?: SlashCommandItem & { actionWithArgs?: (args: string) => void }
        commandArgs?: string
      }
    | null
    | undefined
) => {
  if (!intent?.slashCommand) return
  if (typeof intent.slashCommand.actionWithArgs === "function") {
    intent.slashCommand.actionWithArgs(intent.commandArgs || "")
    return
  }
  intent.slashCommand.action?.()
}

export type UseSlashCommandsParams = {
  chatMode: string
  setChatMode: (mode: string) => void
  webSearch: boolean
  setWebSearch: (value: boolean) => void
  handleImageUpload: () => void
  imageBackendDefaultTrimmed: string
  imageBackendLabel: string
  currentMessage: string
  /** `/new`: the header's New chat path (`startSavedChat`). */
  onNewChat: () => void
  /** Drop the open chat's saved draft (a standalone command's own text). */
  clearSourceDraft?: () => void
  onSteer?: (instruction: string) => void
  onRedirect?: (instruction: string) => void
  onStopAgent?: () => void
  onToggleDispatchHold?: () => void
  onRunSkill?: (skillArgs: string) => void
  onOpenMcp?: () => void
  onOpenCli?: (command: string) => void
  onDraftLesson?: (title: string) => void
}

type LocalSlashCommandItem = SlashCommandItem & {
  localOnly?: boolean
  actionWithArgs?: (args: string) => void
}

export function useSlashCommands({
  chatMode,
  setChatMode,
  webSearch,
  setWebSearch,
  handleImageUpload,
  imageBackendDefaultTrimmed,
  imageBackendLabel,
  currentMessage,
  onNewChat,
  clearSourceDraft,
  onSteer,
  onRedirect,
  onStopAgent,
  onToggleDispatchHold,
  onRunSkill,
  onOpenMcp,
  onOpenCli,
  onDraftLesson
}: UseSlashCommandsParams) {
  const { t } = useTranslation(["playground", "common"])
  const serverOnline = useConnectionStore((state) => state.state.isConnected)
  const notesReadable = useNotesReadable()
  // Ask the server for its commands only once the user first opens the
  // slash menu, so loading /chat makes no extra request (CC-11).
  const slashMenuOpen = /^\s*\/[\w-]*$/.test(currentMessage)
  const [slashMenuOpened, setSlashMenuOpened] = React.useState(false)
  if (slashMenuOpen && !slashMenuOpened) setSlashMenuOpened(true)
  const serverPayload = useServerSlashCommandPayload(serverOnline && slashMenuOpened)
  const [pendingUnknownSlashDraft, setPendingUnknownSlashDraft] = React.useState<string | null>(
    null
  )

  React.useEffect(() => {
    if (
      pendingUnknownSlashDraft !== null &&
      currentMessage.trim() !== pendingUnknownSlashDraft
    ) {
      setPendingUnknownSlashDraft(null)
    }
  }, [currentMessage, pendingUnknownSlashDraft])

  const localCommands = React.useMemo<LocalSlashCommandItem[]>(
    () => [
      {
        id: "slash-search",
        command: "search",
        label: t(
          "common:commandPalette.toggleKnowledgeSearch",
          "Toggle Search & Context"
        ),
        description: t(
          "common:commandPalette.toggleKnowledgeSearchDesc",
          "Search your knowledge base and context"
        ),
        keywords: ["rag", "context", "knowledge", "search"],
        action: () => setChatMode(chatMode === "rag" ? "normal" : "rag")
      },
      {
        id: "slash-web",
        command: "web",
        label: t(
          "common:commandPalette.toggleWebSearch",
          "Toggle web search"
        ),
        description: t(
          "common:commandPalette.toggleWebDesc",
          "Search the internet"
        ),
        keywords: ["web", "internet", "browse"],
        action: () => setWebSearch(!webSearch)
      },
      {
        id: "slash-vision",
        command: "vision",
        label: t("playground:actions.upload", "Attach image"),
        description: t(
          "playground:composer.slashVisionDesc",
          "Attach an image for vision"
        ),
        keywords: ["image", "ocr", "vision"],
        action: handleImageUpload
      },
      {
        id: "slash-generate-image",
        command: "generate-image",
        label: t(
          "playground:composer.slashGenerateImage",
          "Generate image"
        ),
        description: imageBackendDefaultTrimmed
          ? t(
              "playground:composer.slashGenerateImageDescDefault",
              "Generate an image (default: {{backend}}). Use /generate-image:<provider> to override.",
              { backend: imageBackendLabel }
            )
          : t(
              "playground:composer.slashGenerateImageDesc",
              "Generate an image. Use /generate-image:<provider> <prompt>."
            ),
        keywords: ["image", "image gen", "flux", "zturbo", "art"],
        insertText: imageBackendDefaultTrimmed
          ? "/generate-image "
          : "/generate-image:"
      },
      {
        id: "slash-model",
        command: "model",
        label: t("common:commandPalette.switchModel", "Switch Model"),
        description: t(
          "playground:composer.slashModelDesc",
          "Choose the model for this chat"
        ),
        keywords: ["llm", "provider", "switch"],
        // The composer's model picker, not the chat settings (AX-01).
        action: () => {
          openModelSelector()
        }
      },
      {
        id: "slash-new",
        command: "new",
        label: t("playground:composer.slashNew", "New chat"),
        description: t(
          "playground:composer.slashNewDesc",
          "Start a new saved chat"
        ),
        keywords: ["clear", "reset", "start"],
        // The header's New chat path (CC-11). The chat changes under the
        // draft, so nothing is sent; text after `/new` moves to the new chat.
        standalone: true,
        action: () => onNewChat()
      },
      {
        id: "slash-prompt",
        command: "prompt",
        label: t("playground:composer.slashPrompt", "Insert saved prompt"),
        description: t(
          "playground:composer.slashPromptDesc",
          "Add a saved prompt to your message"
        ),
        keywords: ["prompts", "template", "insert"],
        // `/prompt weekly` opens the picker searching "weekly"; nothing is sent.
        standalone: true,
        consumesArgument: true,
        action: (search) => {
          dispatchOpenPromptSelect({
            source: "slash-command",
            returnFocusSelector: "#textarea-message",
            ...(search?.trim() ? { search: search.trim() } : {})
          })
        }
      },
      {
        id: "slash-note",
        command: "note",
        label: t("playground:composer.slashNote", "Attach a note"),
        description: t(
          "playground:composer.slashNoteDesc",
          "Search your notes and attach one to this message"
        ),
        keywords: ["notes", "attach", "context"],
        // Leaves "/note " in the composer; the composer's note picker
        // searches the text after it (decision [4], note-mentions.ts).
        insertText: "/note "
      },
      {
        id: "slash-steer",
        command: "steer",
        label: t("playground:composer.slashSteer", "Steer active agent"),
        description: t(
          "playground:composer.slashSteerDesc",
          "Queue guidance for the next safe tool boundary"
        ),
        keywords: ["agent", "steer", "guide"],
        localOnly: true,
        action: () => undefined,
        actionWithArgs: (args) => {
          const text = args.trim()
          if (!text) return
          if (onSteer) {
            onSteer(text)
            return
          }
          const store = useAgentWorkbenchStore.getState()
          if (store.activeSessionId) {
            const run = store.runsBySessionId[store.activeSessionId]
            void browserExecutionHost.steerRun(store.activeSessionId, text, {
              attemptId: run?.attemptId,
              generation: run?.generation,
            })
          }
        },
      },
      {
        id: "slash-redirect",
        command: "redirect",
        label: t("playground:composer.slashRedirect", "Redirect active agent"),
        description: t(
          "playground:composer.slashRedirectDesc",
          "Interrupt current generation and redirect the agent"
        ),
        keywords: ["agent", "redirect", "pivot"],
        localOnly: true,
        action: () => undefined,
        actionWithArgs: (args) => {
          const text = args.trim()
          if (!text) return
          if (onRedirect) {
            onRedirect(text)
            return
          }
          const store = useAgentWorkbenchStore.getState()
          if (store.activeSessionId) {
            const run = store.runsBySessionId[store.activeSessionId]
            void browserExecutionHost.redirectRun(store.activeSessionId, text, {
              attemptId: run?.attemptId,
              generation: run?.generation,
            })
          }
        },
      },
      {
        id: "slash-stop",
        command: "stop",
        label: t("playground:composer.slashStop", "Stop active agent run"),
        description: t(
          "playground:composer.slashStopDesc",
          "Cancel the active attempt and pause queued dispatches"
        ),
        keywords: ["agent", "cancel", "stop", "abort"],
        localOnly: true,
        action: () => {
          if (onStopAgent) {
            onStopAgent()
            return
          }
          const store = useAgentWorkbenchStore.getState()
          if (store.activeSessionId) {
            const run = store.runsBySessionId[store.activeSessionId]
            void browserExecutionHost.cancelAttempt(
              store.activeSessionId,
              run?.attemptId,
              run?.generation
            )
          }
        },
      },
      {
        id: "slash-dispatch-hold",
        command: "dispatch-hold",
        label: t("playground:composer.slashDispatchHold", "Toggle dispatch hold"),
        description: t(
          "playground:composer.slashDispatchHoldDesc",
          "Pause or resume new agent prompt dispatches"
        ),
        keywords: ["agent", "hold", "pause", "queue"],
        localOnly: true,
        action: () => {
          if (onToggleDispatchHold) {
            onToggleDispatchHold()
            return
          }
          const store = useAgentWorkbenchStore.getState()
          if (store.activeSessionId) {
            const run = store.runsBySessionId[store.activeSessionId]
            void browserExecutionHost.setDispatchHold(
              store.activeSessionId,
              !run?.dispatchHeld
            )
          }
        },
      },
      {
        id: "slash-skill",
        command: "skill",
        label: t("playground:composer.slashSkill", "Run managed skill"),
        description: t(
          "playground:composer.slashSkillDesc",
          "Invoke a trusted managed skill by name"
        ),
        keywords: ["skill", "prompt", "workflow"],
        localOnly: true,
        action: () => undefined,
        actionWithArgs: (args) => {
          if (onRunSkill) {
            onRunSkill(args.trim())
            return
          }
          if (typeof window !== "undefined") {
            window.dispatchEvent(
              new CustomEvent("tldw:chat-slash-skill", {
                detail: { args: args.trim() },
              })
            )
          }
        },
      },
      {
        id: "slash-mcp",
        command: "mcp",
        label: t("playground:composer.slashMcp", "Open MCP tools"),
        description: t(
          "playground:composer.slashMcpDesc",
          "Inspect and configure connected MCP servers"
        ),
        keywords: ["mcp", "tools", "servers"],
        localOnly: true,
        action: () => {
          if (onOpenMcp) {
            onOpenMcp()
            return
          }
          if (typeof window !== "undefined") {
            window.dispatchEvent(new CustomEvent("tldw:open-mcp-tools"))
          }
        },
      },
      {
        id: "slash-cli",
        command: "cli",
        label: t("playground:composer.slashCli", "Open workspace terminal"),
        description: t(
          "playground:composer.slashCliDesc",
          "Open the persistent user CLI terminal tab"
        ),
        keywords: ["cli", "terminal", "shell", "pty"],
        localOnly: true,
        action: () => undefined,
        actionWithArgs: (args) => {
          if (onOpenCli) {
            onOpenCli(args.trim())
            return
          }
          if (typeof window !== "undefined") {
            window.dispatchEvent(
              new CustomEvent("tldw:open-workbench-tab", {
                detail: { tab: "terminal", command: args.trim() },
              })
            )
          }
        },
      },
      {
        id: "slash-lesson",
        command: "lesson",
        label: t("playground:composer.slashLesson", "Draft agent lesson"),
        description: t(
          "playground:composer.slashLessonDesc",
          "Create a foreground lesson review card"
        ),
        keywords: ["lesson", "note", "memory", "skill"],
        localOnly: true,
        action: () => undefined,
        actionWithArgs: (args) => {
          if (onDraftLesson) {
            onDraftLesson(args.trim())
            return
          }
          if (typeof window !== "undefined") {
            window.dispatchEvent(
              new CustomEvent("tldw:draft-agent-lesson", {
                detail: { title: args.trim() },
              })
            )
          }
        },
      }
    ],
    [
      chatMode,
      handleImageUpload,
      imageBackendDefaultTrimmed,
      imageBackendLabel,
      onDraftLesson,
      onOpenCli,
      onOpenMcp,
      onRedirect,
      onRunSkill,
      onSteer,
      onStopAgent,
      onToggleDispatchHold,
      setChatMode,
      onNewChat,
      setWebSearch,
      t,
      webSearch
    ]
  )

  // Server commands (CC-11) keep a local command's behaviour when the names
  // match; the rest have no local action and are sent as typed. They follow
  // the local commands, so a list that arrives later does not move the
  // highlighted row.
  const slashCommands = React.useMemo<SlashCommandItem[]>(() => {
    const serverCommands = serverOnline
      ? buildServerSlashCommands(serverPayload, localCommands)
      : []
    return mergeSlashCommands(serverCommands, localCommands, { localFirst: true })
  }, [localCommands, serverOnline, serverPayload])

  const slashCommandLookup = React.useMemo(
    () => new Map(slashCommands.map((command) => [command.command, command])),
    [slashCommands]
  )

  const slashMatch = React.useMemo(
    () => currentMessage.match(/^\s*\/([\w-]*)$/),
    [currentMessage]
  )
  const slashQuery = slashMatch?.[1] ?? ""
  const showSlashMenu = Boolean(slashMatch)
  const [slashActiveIndex, setSlashActiveIndex] = React.useState(0)

  const filteredSlashCommands = React.useMemo(() => {
    // An account refused Notes isn't offered /note (W7-9b); a typed one still resolves.
    const offered = notesReadable ? slashCommands : slashCommands.filter((command) => command.command !== "note")
    if (!slashQuery) return offered
    const q = slashQuery.toLowerCase()
    return offered.filter((command) => {
      if (command.command.startsWith(q)) return true
      if (command.label.toLowerCase().includes(q)) return true
      return (command.keywords || []).some((keyword) =>
        keyword.toLowerCase().includes(q)
      )
    })
  }, [notesReadable, slashCommands, slashQuery])

  React.useEffect(() => {
    if (!showSlashMenu) {
      setSlashActiveIndex(0)
      return
    }
    setSlashActiveIndex((prev) => {
      if (filteredSlashCommands.length === 0) return 0
      return Math.min(prev, filteredSlashCommands.length - 1)
    })
  }, [showSlashMenu, filteredSlashCommands.length, slashQuery])

  const parseSlashInput = React.useCallback((text: string) => {
    const trimmed = text.trimStart()
    // Supports hyphenated Console slash commands (C03)
    const match = trimmed.match(/^\/([a-zA-Z0-9][\w-]*)(?:\s+([\s\S]*))?$/)
    if (!match) return null
    return {
      command: match[1].toLowerCase(),
      remainder: match[2] || ""
    }
  }, [])

  const parseImageSlashCommand = React.useCallback(
    (text: string) => {
      const trimmed = text.trim()
      if (!trimmed.toLowerCase().startsWith("/generate-image")) return null
      const remainder = trimmed.slice("/generate-image".length)
      const colonMatch = remainder.match(
        /^\s*:\s*([^\s]+)(?:\s+([\s\S]*))?$/i
      )
      if (colonMatch) {
        const provider = colonMatch[1]?.trim() || ""
        const prompt = (colonMatch[2] || "").trim()
        const missingProvider = provider.length === 0
        return {
          provider,
          prompt,
          invalid: missingProvider,
          missingProvider
        }
      }

      const prompt = remainder.trim()
      if (imageBackendDefaultTrimmed) {
        return {
          provider: imageBackendDefaultTrimmed,
          prompt,
          invalid: false,
          missingProvider: false
        }
      }

      return {
        provider: "",
        prompt,
        invalid: true,
        missingProvider: true
      }
    },
    [imageBackendDefaultTrimmed]
  )

  const parseSlashCommand = React.useCallback(
    (
      text: string
    ): {
      handled: boolean
      message: string
      command?: LocalSlashCommandItem
      commandArgs?: string
      localOnly?: boolean
      unknownCommand?: string
    } => {
      const parsed = parseSlashInput(text)
      if (!parsed) {
        return { handled: false, message: text }
      }
      const command = slashCommandLookup.get(parsed.command) as
        | LocalSlashCommandItem
        | undefined
      if (!command || (!command.action && !command.actionWithArgs)) {
        // Only commands advertised by this server can pass through without confirmation.
        if (command?.source === "server") {
          return { handled: false, message: text }
        }
        return {
          handled: false,
          message: text,
          unknownCommand: parsed.command,
        }
      }
      if (command.localOnly) {
        return {
          handled: true,
          message: "",
          command,
          commandArgs: parsed.remainder,
          localOnly: true,
        }
      }
      return {
        handled: true,
        message: parsed.remainder,
        command,
        commandArgs: parsed.remainder,
        localOnly: false,
      }
    },
    [parseSlashInput, slashCommandLookup]
  )

  // Pure: parses the draft without running the command (see SlashSubmissionIntent).
  const resolveSubmissionIntent = React.useCallback(
    (rawMessage: string): SlashSubmissionIntent => {
      const imageCommand = parseImageSlashCommand(rawMessage)
      if (imageCommand) {
        return {
          handled: true,
          message: imageCommand.prompt,
          imageBackendOverride: imageCommand.provider,
          isImageCommand: true,
          invalidImageCommand: imageCommand.invalid,
          imageCommandMissingProvider: Boolean(imageCommand.missingProvider)
        }
      }
      const slashResult = parseSlashCommand(rawMessage)
      if (slashResult.unknownCommand) {
        const needsSecondEnter = rawMessage.trim() !== pendingUnknownSlashDraft
        return {
          handled: needsSecondEnter,
          message: rawMessage,
          imageBackendOverride: undefined,
          isImageCommand: false,
          invalidImageCommand: false,
          imageCommandMissingProvider: false,
          unknownSlashCommand: slashResult.unknownCommand,
          requiresSecondEnterConfirm: needsSecondEnter,
        }
      }
      return {
        handled: slashResult.handled,
        message: slashResult.handled ? slashResult.message : rawMessage,
        imageBackendOverride: undefined,
        isImageCommand: false,
        invalidImageCommand: false,
        imageCommandMissingProvider: false,
        ...(slashResult.command ? { slashCommand: slashResult.command } : {}),
        ...(slashResult.commandArgs !== undefined
          ? { commandArgs: slashResult.commandArgs }
          : {}),
        ...(slashResult.localOnly ? { localOnly: true } : {}),
      }
    },
    [parseSlashCommand, parseImageSlashCommand, pendingUnknownSlashDraft]
  )

  /**
   * C03 two-Enter literal send guard for unknown `/foo` commands.
   * 1st Enter retains the draft and asks for confirmation;
   * 2nd unchanged Enter allows sending literally as plain user text.
   */
  const confirmOrRejectUnknownSlash = React.useCallback(
    (
      rawMessage: string
    ): {
      allowLiteralSend: boolean
      unknownCommand?: string
      warningMessage: string | null
    } => {
      const intent = resolveSubmissionIntent(rawMessage)
      if (!intent.unknownSlashCommand) {
        setPendingUnknownSlashDraft(null)
        return { allowLiteralSend: true, warningMessage: null }
      }
      const normalized = rawMessage.trim()
      if (pendingUnknownSlashDraft === normalized) {
        setPendingUnknownSlashDraft(null)
        return {
          allowLiteralSend: true,
          unknownCommand: intent.unknownSlashCommand,
          warningMessage: null,
        }
      }
      setPendingUnknownSlashDraft(normalized)
      return {
        allowLiteralSend: false,
        unknownCommand: intent.unknownSlashCommand,
        warningMessage: t(
          "playground:slash.unknownConfirm",
          'Unknown command "/{{command}}". Press Enter again to send as plain text.',
          { command: intent.unknownSlashCommand }
        ) as string,
      }
    },
    [pendingUnknownSlashDraft, resolveSubmissionIntent, t]
  )

  const activeImageCommand = React.useMemo(
    () => Boolean(parseImageSlashCommand(currentMessage)),
    [currentMessage, parseImageSlashCommand]
  )

  /**
   * Run a standalone command (`/new`, `/prompt`). The open chat's saved draft
   * is cleared first, so the command's own text is not left behind in the
   * chat it leaves; then the text after the command either goes to the
   * command or stays in the composer of wherever the command lands.
   */
  const runStandaloneCommand = React.useCallback(
    (command: SlashCommandItem, argument: string, setMessage: (value: string) => void) => {
      clearSourceDraft?.()
      setMessage("")
      command.action?.(argument)
      setMessage(command.consumesArgument ? "" : argument)
    },
    [clearSourceDraft]
  )

  const handleSlashCommandSelect = React.useCallback(
    (command: SlashCommandItem, formSetFieldValue: (field: string, value: string) => void, textareaRef: React.RefObject<HTMLTextAreaElement | null>) => {
      const parsed = parseSlashInput(currentMessage)
      if (command.insertText) {
        formSetFieldValue("message", command.insertText)
        requestAnimationFrame(() => textareaRef.current?.focus())
        return
      }
      const localCmd = command as LocalSlashCommandItem
      if (!command.action && !localCmd.actionWithArgs) {
        // A server command: leave it in the composer for its arguments.
        formSetFieldValue("message", `/${command.command} `)
        requestAnimationFrame(() => textareaRef.current?.focus())
        return
      }
      const focusBefore = document.activeElement
      if (command.standalone) {
        runStandaloneCommand(command, parsed?.remainder || "", (value) => formSetFieldValue("message", value))
      } else if (localCmd.actionWithArgs) {
        localCmd.actionWithArgs(parsed?.remainder || "")
        formSetFieldValue("message", localCmd.localOnly ? "" : parsed?.remainder || "")
      } else {
        command.action?.()
        formSetFieldValue("message", localCmd.localOnly ? "" : parsed?.remainder || "")
      }
      // A command that moved focus (/model opens the model picker) keeps it.
      if (document.activeElement !== focusBefore) return
      requestAnimationFrame(() => textareaRef.current?.focus())
    },
    [currentMessage, parseSlashInput, runStandaloneCommand]
  )

  return {
    slashCommands,
    slashCommandLookup,
    slashMatch,
    slashQuery,
    showSlashMenu,
    slashActiveIndex,
    setSlashActiveIndex,
    filteredSlashCommands,
    parseSlashInput,
    parseImageSlashCommand,
    parseSlashCommand,
    resolveSubmissionIntent,
    confirmOrRejectUnknownSlash,
    pendingUnknownSlashDraft,
    activeImageCommand,
    handleSlashCommandSelect,
    runStandaloneCommand
  }
}
