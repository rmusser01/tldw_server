import { execFileSync } from "node:child_process"
import { existsSync, readFileSync } from "node:fs"
import { join } from "node:path"

import { toChromeMessageKey } from "../../../extension/scripts/sync-public-locales.js"

const sourceDirectory = "apps/packages/ui/src/assets/locale/en"
const otherPlaygroundSections = new Set(["acp", "modelPlayground", "studio", "workspace"])
const chatAndNotesSections = {
  playground: null,
  settings: [
    "generalSettings.settings.maxToolCallsPerTurn",
    "generalSettings.settings.copilotResumeLastChat",
    "generalSettings.settings.webUIResumeLastChat",
    "generalSettings.settings.restoreLastChatModel",
    "generalSettings.settings.hideCurrentChatModelSettings",
    "generalSettings.settings.hideQuickChatHelper"
  ],
  common: [
    "activeWorkspaceFilters", "removeWorkspaceFilter", "shortcuts", "share", "error", "promptAssist",
    "deleteMessageConfirm", "copyMermaidSource", "mermaidSource", "selectAModel", "noHistory",
    "chatChangedRetryFailed", "serverChatSourceLabel", "serverChatForkedLabel", "serverChatForkedTooltip",
    "serverChatsUnavailableNotConnected", "serverChatsUnavailableServerError", "historiesDeleted",
    "deleteHistoriesError", "sidebarChat", "openSidePanelToChat", "openOptionToChat",
    "timeline", "modelSettings", "modelSelect", "currentChatModelSettings", "markdown", "table",
    "reply", "replyShort", "replyingTo", "clearReply", "replyTargetFallback", "saveToNotes",
    "saveToNotesEmpty", "saveToNotesUnavailable", "savedToNotes", "saveNoteShort", "openNote",
    "compactRows", "commandPalette", "chatSidebar", "chatWithCharacter", "chatWithCurrentPage", "startChat",
    "temporaryChatDiscardConfirmation", "serverChats", "serverChatLoadError",
    "editMessage", "deleteMessage", "regenerateMessage", "continueMessage", "requestError"
  ],
  option: [
    "header", "deleteHistoryConfirmation", "editHistoryTitle",
    "newChat", "temporaryChat", "notes", "notesSearch", "notesEmpty", "notesDock", "quickChatHelper"
  ],
  sidepanel: [
    "chat", "header", "openFullPage", "runtimeChip", "controlRow", "toolbar", "composer",
    "notification", "saveStatus", "errors", "temporaryBadge", "tabs", "multiSelect",
    "contextMenu", "chatWithPage", "characterSelect", "modelParams", "conversationContext",
    "emptyChat", "connectionBanner", "firstRun", "folderPicker", "greetingPicker", "freshness",
    "knowledge", "qaSearch", "fileSearch", "rag", "buddyManagement"
  ]
}

// The October UX review (§10.8) allows expert terms in support copy. Match
// ambiguous synonyms in label forms so "Session expired" and "Turn on audio" pass.
const supportCopy =
  /^(?:tooltip|tooltips|help|details|technicalDetails|learnMore|debug)$|(?:Tooltip|Help|TechnicalDetails|LearnMore)$/
const terminology = [
  [/\b(?:(?:per|next|future|latest|current|previous|earlier|recent|original|your|voice|agent|assistant|undo|the|no) turns?|multi-turn|turn (?:running|completed|changes|attempt))\b/i,
    "Name the message, reply or action instead of a turn."],
  [/^(?:(?:archive|clear|copy|delete|duplicate|export|find|load|move|new|open|recent|rename|restore|save|search|share|start|switch) (?:(?:a|all|another|character|for|in|more|new|the|this|to|your) )*)?(?:conversations?|sessions?|threads?)(?: insights| timeline)?$/i,
    "Use “chat” when naming a chat."],
  [/^(?:temp(?: chats?)?|private chats?(?: is locked)?)$|\btemporary (?:mode|conversations?|threads?|sessions?)\b/i,
    "Use “Temporary chat” for the history mode."],
  [/^(?:(?:change|choose|pick|select) (?:(?:a|the|your) )?)?(?:budd(?:y|ies)|personas?)$/i,
    "Use “character” for who replies."],
  [/\b(?:scopes?|sidechannels?|cockpits?|checkpoints?|tracked sessions?|context stacks?|(?:context|runtime) rails?|provider routes?|apply overlay|OpenUI|MCP|RAG)\b|^(?:ingest (?:the )?current page|fragments|substring|regex|composition|interpretation|overlay|path|route|turn(?: idle| needs review)?)(?:$|:)/i,
    "Use plain language for the label. Explain the technical term in help or a tooltip."]
]
// Restrict ambiguous terms to the UI where they refer to chat history.
const characterChatName = /\bsessions\b|\bcharacter (?:chat )?session\b/i
const chatNames = new Map([
  ["playground.characterChatSessions", characterChatName],
  ["playground.characterRail", characterChatName],
  ["playground.composer", /\bper-model threads?\b/i],
  ["playground.cost", /\bsession statistics\b/i],
  ["option.quickChatHelper", /\bmain thread\b/i]
])
const noteTagLabel = /^(?:(?:add|assign|browse|filter by|manage|remove|search|comma-separated) )?keywords?(?: filter)?$/i
const technicalValues = [
  /\b[0-9a-f]{8}-[0-9a-f]{4}-/i,
  /\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b/i,
  /\bHTTP\s+(?:status\s+)?[1-5]\d{2}\b|\bhttps?:\/\/|\/api\/v\d+\//i,
  // Restrict prefixes so search examples such as tag:work remain valid.
  /\b(?:provider|tldw|ollama|openai|anthropic|openrouter|custom(?:-openai-api(?:-?\d+)?)?|local(?:-?llm)?|llama(?:[.-]?cpp)?|tabby|vllm|mlx):[a-z0-9/]/i,
  /\b(?:cohere|groq|deepseek|google|gemini|huggingface|moonshot|zai|kobold|ooba|tabbyapi|aphrodite|poe|minimax|together|xai|siliconflow|volcengine|tencentcloud|alibabacloud|fireworks|novita|chutes|bedrock):[a-z0-9/]/i,
  // These provider names also identify local model families, e.g. qwen:7b.
  /\b(?:qwen|mistral):(?!(?:latest|instruct|text)\b|v\d)[a-z]/i
]

function* changedStrings(current, previous, path = []) {
  if (current === previous) return
  if (typeof current === "string") {
    yield [path, current]
  } else if (current && typeof current === "object") {
    for (const [key, value] of Object.entries(current)) {
      const oldValue = previous && typeof previous === "object" && Object.hasOwn(previous, key)
        ? previous[key]
        : undefined
      yield* changedStrings(value, oldValue, [...path, key])
    }
  }
}

function copyHint(value, namespace, section) {
  const text = value.replace(/\{\{[^{}]*\}\}/g, "").replace(/\s+/g, " ").trim()
  if (technicalValues.some((pattern) => pattern.test(text))) {
    return "Use plain copy. Put technical identifiers, codes and URLs in Details."
  }
  const label = text.replace(/[.!…]+$/, "")
  if (namespace === "playground" && section === "historySelection" && /\b(?:interpretations?|boundar(?:y|ies))\b/i.test(label)) {
    return "Name the selected messages or where to continue the chat."
  }
  const avatarSettings = (namespace === "sidepanel" && section === "buddyManagement") ||
    (namespace === "playground" && section === "buddyReactions")
  if (avatarSettings && /\b(?:budd(?:y|ies)|personas?)\b/i.test(label)) {
    return "Use “avatar” for the artwork and “character” for who replies."
  }
  const hint = terminology.find(([pattern]) => pattern.test(label))?.[1]
  if (hint) return hint
  // Voice conversation describes an activity. Check the rest of the same string for chat names.
  const objectLabel = label.replace(/\b(?:hands-free|voice) conversation\b/gi, "")
  if (/\bconversations?\b/i.test(objectLabel) || chatNames.get(namespace + "." + section)?.test(objectLabel)) {
    return "Use “chat” when naming a chat."
  }
  if (namespace === "option" && noteTagLabel.test(label)) {
    return "Use “tag” for a note's label."
  }
}

const git = (args, cwd) => execFileSync("git", args, {
  cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"]
})

function resolveBase(baseRef, repo) {
  if (baseRef === "--all") return null
  if (!baseRef) throw new Error("Supply the Git base revision to compare with the working tree.")
  try {
    return git(["rev-parse", "--verify", "--end-of-options", baseRef + "^{commit}"], repo).trim()
  } catch {
    throw new Error("Unable to resolve copy lint base " + JSON.stringify(baseRef))
  }
}

function checkCopy(baseRef, checkMirrors) {
  const repo = git(["rev-parse", "--show-toplevel"]).trim()
  const base = resolveBase(baseRef, repo)
  const baseFiles = base && new Set(git([
    "ls-tree", "-rz", "--name-only", base, "--", sourceDirectory
  ], repo).split("\0"))

  for (const [namespace, sections] of Object.entries(chatAndNotesSections)) {
    const path = sourceDirectory + "/" + namespace + ".json"
    const file = join(repo, path)
    if (!existsSync(file)) {
      if (!base) {
        console.error("Missing English catalog " + path)
        process.exitCode = 1
      }
      continue
    }
    const current = JSON.parse(readFileSync(file, "utf8"))
    const mirrorPath = "apps/packages/ui/src/public/_locales/en/" + namespace + ".json"
    const mirrorFile = join(repo, mirrorPath)
    const mirror = checkMirrors && existsSync(mirrorFile) ? JSON.parse(readFileSync(mirrorFile, "utf8")) : {}
    const previous = baseFiles?.has(path) ? JSON.parse(git(["show", base + ":" + path], repo)) : {}
    for (const [keys, value] of changedStrings(current, previous)) {
      // i18next catalogs use both nested objects and dotted keys.
      const segments = keys.flatMap((key) => key.split("."))
      // Match root i18next plural variants while reporting the original catalog key.
      const section = segments[0].replace(/_(?:zero|one|two|few|many|other)$/, "")
      const keyPath = keys.join(".")
      const inScope = sections
        ? sections.includes(section) || sections.some(prefix => keyPath.startsWith(prefix + "."))
        : !otherPlaygroundSections.has(section)
      if (!inScope) continue
      if (checkMirrors) {
        const messageKey = keys.map(toChromeMessageKey).join("_")
        if (mirror[messageKey]?.message !== value) {
          console.error(mirrorPath + ":" + messageKey + " — Sync from " + path + ":" + keyPath)
          process.exitCode = 1
        }
      }
      if (segments.some((segment, index) =>
        supportCopy.test(segment) || (segment.endsWith("Details") && index < segments.length - 1)
      )) continue
      const hint = copyHint(value, namespace, section)
      if (!hint) continue
      console.error(path + ":" + keyPath + " — " + hint)
      process.exitCode = 1
    }
  }
}

try {
  checkCopy(process.argv[2], process.argv.includes("--check-mirrors"))
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
