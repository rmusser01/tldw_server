import assert from "node:assert/strict"
import { execFileSync, spawnSync } from "node:child_process"
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"
import test from "node:test"

const script = fileURLToPath(new URL("check-chat-notes-copy.mjs", import.meta.url))
const sourceDirectory = "apps/packages/ui/src/assets/locale/en"
const mirrorDirectory = "apps/packages/ui/src/public/_locales/en"

function setup(t, catalogs = {}) {
  const cwd = mkdtempSync(join(tmpdir(), "tldw-copy-lint-"))
  t.after(() => rmSync(cwd, { recursive: true, force: true }))
  const env = { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" }
  for (const key of ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"]) delete env[key]
  const git = (...args) => execFileSync("git", [
    "-c", "user.name=Copy Lint Test", "-c", "user.email=copy-lint@example.test", ...args
  ], { cwd, env, encoding: "utf8" })
  const writeCatalog = (name, values, directory = sourceDirectory) => {
    const path = join(cwd, directory, name + ".json")
    mkdirSync(dirname(path), { recursive: true })
    writeFileSync(path, JSON.stringify(values))
  }
  const commit = (message) => {
    git("add", ".")
    git("commit", "--quiet", "--allow-empty", "-m", message)
  }
  git("init", "--quiet", "--template=", "--initial-branch=dev")
  for (const [name, values] of Object.entries(catalogs)) writeCatalog(name, values)
  commit("Add base catalogs")
  const base = git("rev-parse", "HEAD").trim()
  const lint = (revision = base, ...options) => spawnSync(process.execPath, [script, revision, ...options], {
    cwd, env, encoding: "utf8"
  })
  return { writeCatalog, lint, git, commit }
}

test("uses request preview language for the panel and its disclosure", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", { cockpit: {
    preview: "Next message composition", action: "Show composition details",
    title: "Request preview", help: "Message composition"
  } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /cockpit\.preview .*Use plain language/)
  assert.match(result.stderr, /cockpit\.action .*Use plain language/)
  assert.doesNotMatch(result.stderr, /cockpit\.title|cockpit\.help/)
})

test("checks character chat choices and reply styles without merging distinct profile types", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("option", { assistant: {
    action: "Use a persona prompt overlay", waiting: "Loading models before tracked chat selection.",
    available: "Choose a character or persona", help: "Apply an overlay"
  } })
  writeCatalog("playground", { characterRail: {
    start: "Start tracked character chat", mode: "Overlay personality", picker: "Choose reply style"
  } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of ["assistant.action", "assistant.waiting", "characterRail.start", "characterRail.mode"]) {
    assert.ok(result.stderr.includes(key), result.stderr)
  }
  assert.doesNotMatch(result.stderr, /assistant\.available|assistant\.help|characterRail\.picker/)
})

test("checks scope jargon within labels while leaving help and interpolations alone", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", { chatSidebar: { cached: "Chat scope unknown", help: "Chat scope" } })
  writeCatalog("option", { notesSearch: { graph: "Graph scope", selection: "Show {{scope}}" } })
  writeCatalog("playground", { sharedWorkspace: { count: "{{count}} sources in scope" } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /chatSidebar\.cached .*Use plain language/)
  assert.match(result.stderr, /notesSearch\.graph .*Use plain language/)
  assert.match(result.stderr, /sharedWorkspace\.count .*Use plain language/)
  assert.doesNotMatch(result.stderr, /chatSidebar\.help|notesSearch\.selection/)
})

test("reports changed and newly added English copy at the source key", (t) => {
  const { writeCatalog, lint } = setup(t, {
    common: { chatSidebar: { recent: "Recent chats" } },
    option: { newChat: "New Chat" }
  })
  writeCatalog("common", { chatSidebar: { recent: "Recent conversations" } })
  writeCatalog("sidepanel", { composer: { mode: "Private chat is locked", character: "Persona" } })
  writeCatalog("option", {
    newChat: "New conversation",
    notesSearch: { "filters.tags": "Filter by keyword" },
    "notesSearch.keywordFilter": "Keyword filter"
  })
  writeCatalog("playground", {
    header: {
      search: "Search in this thread…",
      panel: "Context rail",
      insights: "Session insights",
      provider: "Provider route"
    },
    composer: {
      tools: "MCP tools",
      review: "Turn needs review",
      apply: "Apply overlay",
      changed: "request_config_scope_changed",
      id: "Open 64f3176b-d97b-4389-8cb3-64a494010520",
      failure: "HTTP 412",
      endpoint: "Open /api/v1/chats/2",
      model: "tldw:gemma3:1b",
      alternateModel: "openrouter:openai/gpt-4o-mini"
    }
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const finding of [
    /common\.json:chatSidebar\.recent .*Use “chat”/,
    /sidepanel\.json:composer\.mode .*Use “Temporary chat”/,
    /sidepanel\.json:composer\.character .*Use “character”/,
    /option\.json:newChat .*Use “chat”/,
    /option\.json:notesSearch\.filters\.tags .*Use “tag”/,
    /option\.json:notesSearch\.keywordFilter .*Use “tag”/,
    /playground\.json:header\.search .*Use “chat”/,
    /playground\.json:header\.panel .*plain language/,
    /playground\.json:header\.insights .*Use “chat”/,
    /playground\.json:header\.provider .*plain language/,
    /playground\.json:composer\.tools .*plain language/,
    /playground\.json:composer\.review .*plain language/,
    /playground\.json:composer\.apply .*plain language/,
    /playground\.json:composer\.changed .*Details/,
    /playground\.json:composer\.id .*Details/,
    /playground\.json:composer\.failure .*Details/,
    /playground\.json:composer\.endpoint .*Details/,
    /playground\.json:composer\.model .*Details/,
    /playground\.json:composer\.alternateModel .*Details/
  ]) assert.match(result.stderr, finding)
})

test("rejects shortened UUIDs and provider IDs without matching times or ordinary labels", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("option", {
    notesDock: {
      missing: "Note A1B2C3D4-1234-… was not found",
      partial: "Open 64f3176b-d97b-4389",
      reminder: "Due at 12:30",
      example: "Try tag:work",
      details: { id: "Note A1B2C3D4-1234-…" }
    }
  })
  writeCatalog("common", { modelSettings: {
    label: "Provider:model default",
    custom: "custom-openai-api-3:my-model",
    model: "gemini:gemini-2.5-flash",
    localRoute: "llamacpp:/models/gemma.gguf",
    info: "Model: {{model_name}}",
    localModel: "qwen:7b or mistral:latest",
    modelTooltip: "gemini:gemini-2.5-flash"
  } })
  writeCatalog("playground", { cockpit: { settingsDefault: "Applies to future turns." } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of ["notesDock.missing", "notesDock.partial", "modelSettings.label", "modelSettings.custom", "modelSettings.model", "modelSettings.localRoute"]) {
    assert.ok(result.stderr.includes(":" + key + " — Use plain copy."), result.stderr)
  }
  assert.match(result.stderr, /cockpit\.settingsDefault .*Name the message/)
  assert.doesNotMatch(result.stderr, /reminder|example|details\.id|modelSettings\.(info|localModel|modelTooltip)/)
})

test("keeps history selection instructions free of internal model terms", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", {
    historySelection: {
      pendingMessage: "Check before creating another interpretation.",
      changedMessage: "Choose a new boundary.",
      details: "The original interpretation is preserved."
    },
    composer: { suggestion: "Offer a different interpretation of the poem." }
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /historySelection\.pendingMessage/)
  assert.match(result.stderr, /historySelection\.changedMessage/)
  assert.doesNotMatch(result.stderr, /historySelection\.details|composer\.suggestion/)
})

test("flags internal turns in Chat labels and recovery but keeps ordinary verbs", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", {
    composer: {
      limit: "Compare {{limit}} models per turn.",
      next: "Active models next turn: {{label}}",
      recovery: "Check the latest turn before sending again.",
      controls: "Turn model tools off",
      hint: "Turns off after you send",
      limitTooltip: "Each turn has a limit."
    },
    cockpit: { idle: "No turn is running.", status: "Turn running" },
    compaction: {
      count: "{{count}} earlier turns",
      keep: "Keep recent turns verbatim",
      hint: "Original turns remain visible."
    },
    turnChanges: { undo: "Undo turn", conflict: "A file changed since the turn completed." }
  })
  writeCatalog("common", { requestError: {
    warning: "This voice turn may be missing.", retry: "If your turn doesn't send, type it in Chat.",
    help: "Turn on the microphone."
  } })
  writeCatalog("sidepanel", { rag: { synthesis: "Multi-turn Synthesis" } })
  writeCatalog("settings", { generalSettings: { settings: {
    maxToolCallsPerTurn: { label: "Max tool calls per turn" },
    unrelated: { label: "Conversation" }
  } } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of [
    "composer.limit", "composer.next", "composer.recovery", "cockpit.idle", "cockpit.status",
    "turnChanges.undo", "turnChanges.conflict", "requestError.warning", "requestError.retry", "rag.synthesis",
    "maxToolCallsPerTurn.label", "compaction.count", "compaction.keep", "compaction.hint"
  ]) assert.ok(result.stderr.includes(key + " — "), result.stderr)
  assert.doesNotMatch(result.stderr, /composer\.(controls|hint|limitTooltip)|requestError\.help|unrelated/)
})

test("keeps Temporary chat consistent in confirmation titles and sentences", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", { temporaryChatDiscardConfirmation: "Discard this Temporary conversation?" })
  writeCatalog("sidepanel", { composer: {
    title: "Disable temporary mode?",
    description: "This clears the temporary session.",
    hint: "Start a Temporary chat.",
    help: "Temporary mode was renamed."
  } })
  writeCatalog("playground", { composer: { notice: "Temporary threads are locked." } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of ["temporaryChatDiscardConfirmation", "composer.title", "composer.description", "composer.notice"]) {
    assert.ok(result.stderr.includes(key + " — Use “Temporary chat”"), result.stderr)
  }
  assert.doesNotMatch(result.stderr, /composer\.(hint|help)/)
})

test("checks shared workspace controls and history plurals in both modes", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    activeWorkspaceFilters: "MCP tools",
    removeWorkspaceFilter: "Remove filter {{filter_name}}",
    shortcuts: { searchThread: "Search this thread", toolsHelp: "RAG" },
    historiesDeleted_one: "Deleted a conversation.",
    historiesDeleted_other: "Deleted {{count}} conversations.",
    historiesDeleted_unrelated: "RAG",
    serverChatsUnavailableNotConnected: "request_config_scope_changed",
    share: { modal: { title: "Share conversation" } },
    error: { imageArtifactsUnsupportedHint: "Update tldw_server2" }
  })
  writeCatalog("option", { "header.renameChat": "Rename conversation", header: { activeSessions: "Active sessions" } })
  writeCatalog("playground", {})
  writeCatalog("sidepanel", {})
  writeCatalog("settings", {})
  for (const result of [lint(), lint("--all")]) {
    assert.equal(result.status, 1, result.stderr)
    for (const key of [
      "activeWorkspaceFilters", "shortcuts.searchThread", "historiesDeleted_one", "historiesDeleted_other",
      "serverChatsUnavailableNotConnected", "share.modal.title", "error.imageArtifactsUnsupportedHint", "header.renameChat"
    ]) assert.ok(result.stderr.includes(":" + key + " — "), result.stderr)
    assert.doesNotMatch(result.stderr, /unrelated|toolsHelp|removeWorkspaceFilter|activeSessions/)
  }
})

test("checks command palette labels and preserves technical help", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    commandPalette: { searchHistory: "Find conversations", ingestPage: "Ingest current page", toolsTooltip: "RAG" },
    "commandPalette.tools": "MCP tools"
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /commandPalette\.searchHistory .*Use “chat”/)
  assert.match(result.stderr, /commandPalette\.ingestPage .*plain language/)
  assert.match(result.stderr, /commandPalette\.tools .*plain language/)
  assert.doesNotMatch(result.stderr, /toolsTooltip/)
})

test("allows existing drift, support copy, interpolation and words with other meanings", (t) => {
  const legacy = { title: "Recent conversations", deleted: "New thread" }
  const { writeCatalog, lint } = setup(t, { playground: { composer: legacy } })
  writeCatalog("playground", {
    composer: {
      title: legacy.title,
      session: "Session expired. Sign in again.",
      threads: "Thread count",
      formatting: "Turn on text-to-speech",
      account: "Private network",
      welcome: "Hi {{character_name}}",
      button: "Find chats",
      operations: "Try again",
      toolsTooltip: "Uses MCP tools",
      selectionHelp: "Path and scope are shown in Details",
      requestDetails: { code: "request_config_scope_changed" },
      "failure.details.raw": "request_config_scope_changed"
    },
    workspace: { ragSettings: "RAG settings" }
  })
  writeCatalog("common", { help: { glossary: { title: "Persona" } } })
  writeCatalog("option", {
    notesSearch: { body: "Find a keyword in note text", tagLabel: "Filter by tag" },
    mcpHub: { heading: "MCP" }
  })
  writeCatalog("sidepanel", { personaGarden: { title: "Persona" } })
  writeCatalog("playground", { composer_title: { message: "New session" } }, mirrorDirectory)
  const result = lint()
  assert.equal(result.status, 0, result.stderr)
})

test("compares a merged PR checkout with the exact base checked into the merge", (t) => {
  const { writeCatalog, lint, git, commit } = setup(t)
  git("switch", "--quiet", "-c", "proposed-copy")
  writeCatalog("option", { notesSearch: { filter: "Keyword filter" } })
  commit("Propose Notes copy")
  git("switch", "--quiet", "dev")
  writeCatalog("playground", { header: { search: "Search this thread" } })
  commit("Advance the base with pre-existing drift")
  git("merge", "--quiet", "--no-ff", "--no-edit", "proposed-copy")

  const result = lint("HEAD^1")
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /option\.json:notesSearch\.filter .*Use “tag”/)
  assert.doesNotMatch(result.stderr, /playground\.json:header\.search/)
})

test("checks changed request recovery copy shared by Chat and Notes", (t) => {
  const { writeCatalog, lint } = setup(t, {
    common: { requestError: { scopeChanged: "The server or account changed.", existing: "HTTP 500" } }
  })
  writeCatalog("common", {
    requestError: {
      scopeChanged: "request_config_scope_changed",
      existing: "HTTP 500",
      attachmentCheckFailed: "Could not check this attachment.",
      requestDetails: { code: "HTTP 412" }
    },
    "requestError.rateLimited": "HTTP 429. Wait a moment and try again."
  })

  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /common\.json:requestError\.scopeChanged .*Details/)
  assert.match(result.stderr, /common\.json:requestError\.rateLimited .*Details/)
  assert.doesNotMatch(result.stderr, /existing|attachmentCheckFailed|requestDetails/)
})

test("fails when the supplied base is unavailable", (t) => {
  const result = setup(t).lint("unknown-base")
  assert.equal(result.status, 1)
  assert.match(result.stderr, /Unable to resolve copy lint base/)
})

test("checks context settings, Quick Chat, Notes Dock and side panel labels", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    modelSettings: { form: { numCtx: { label: "Context (num_ctx)", help: "Sets num_ctx" } } },
    modelSelect: { button: "Provider route" }
  })
  writeCatalog("option", { quickChatHelper: { new: "New session" }, notesDock: { tags: "Keywords" } })
  writeCatalog("sidepanel", {
    conversationContext: { title: "Context rail" },
    modelParams: { label: "num_predict" },
    characterSelect: { menu: "Select a buddy" },
    folderPicker: { title: "Move conversation" },
    emptyChat: { action: "Start a thread" },
    connectionBanner: { error: "HTTP 429" }
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of [
    "modelSettings.form.numCtx.label", "modelSelect.button", "quickChatHelper.new", "notesDock.tags",
    "conversationContext.title", "modelParams.label", "characterSelect.menu", "folderPicker.title",
    "emptyChat.action", "connectionBanner.error"
  ]) assert.ok(result.stderr.includes(".json:" + key + " "), result.stderr)
  assert.doesNotMatch(result.stderr, /numCtx.help/)
})

test("uses chat in history selection controls and recovery messages", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", {
    historySelection: { review: "Review conversation history", help: "Conversation history" },
    "historySelection.changed": "This conversation changed. Reload to continue."
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /historySelection\.review .*Use “chat”/)
  assert.match(result.stderr, /historySelection\.changed .*Use “chat”/)
  assert.doesNotMatch(result.stderr, /historySelection\.help/)
})

test("names chat objects consistently without flagging voice conversation as an activity", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", {
    search: { placeholder: "Search messages in this conversation" },
    "regions.viewToolbar": "Conversation view",
    characterChatSessions: { empty: "No character conversations yet." },
    tour: { voiceContent: "Start a hands-free voice conversation." },
    composer: { hint: "Start a voice conversation in this conversation." },
    empty: { voice: "Hands-free conversation with audio responses" }
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /search\.placeholder .*Use “chat”/)
  assert.match(result.stderr, /regions\.viewToolbar .*Use “chat”/)
  assert.match(result.stderr, /characterChatSessions\.empty .*Use “chat”/)
  assert.match(result.stderr, /composer\.hint .*Use “chat”/)
  assert.doesNotMatch(result.stderr, /tour\.voiceContent|empty\.voice/)
})

test("checks chat names in shared recovery, Notes links and side panel notices", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    editMessage: { failed: "Reload this conversation before saving again." },
    "deleteMessage.changed": "Review the conversation.",
    requestError: { retry: "Check the conversation for a reply." },
    unrelated: { label: "Conversation history" }
  })
  writeCatalog("option", { notesSearch: { linked: "Linked to conversation" } })
  writeCatalog("sidepanel", { notification: { clip: "Your current conversation is kept." } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /editMessage\.failed .*Use “chat”/)
  assert.match(result.stderr, /deleteMessage\.changed .*Use “chat”/)
  assert.match(result.stderr, /requestError\.retry .*Use “chat”/)
  assert.match(result.stderr, /notesSearch\.linked .*Use “chat”/)
  assert.match(result.stderr, /notification\.clip .*Use “chat”/)
  assert.doesNotMatch(result.stderr, /unrelated\.label/)
})

test("uses chat for saved character chats, Compare and Quick Chat but preserves technical terms", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("playground", {
    characterChatSessions: { recent: "Recent sessions for {{name}}" },
    "characterRail.retry": "Retry character sessions",
    "characterRail.auth": "Session expired.",
    composer: { compareThreadLabel: "Per-model thread" },
    cost: { sessionStats: "Session Statistics" },
    stt: { title: "Current session transcript" },
    tts: { status: "Saved only for this session." }
  })
  writeCatalog("option", { quickChatHelper: { emptyState: "Keep your main thread clean." } })
  writeCatalog("common", { modelSettings: { label: "Num Thread" } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  for (const key of ["characterChatSessions.recent", "characterRail.retry", "composer.compareThreadLabel", "cost.sessionStats", "quickChatHelper.emptyState"]) {
    assert.ok(result.stderr.includes(":" + key + " — Use “chat”"), result.stderr)
  }
  assert.doesNotMatch(result.stderr, /stt\.title|tts\.status|modelSettings\.label|characterRail\.auth/)
})

test("checks Chat timeline labels while allowing technical search help", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    timeline: { title: "Conversation Timeline", searchMode: { substring: "Substring" }, searchHelp: "Regex" },
    "timeline.searchMode.fragments": "Fragments"
  })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /timeline\.title .*Use “chat”/)
  assert.match(result.stderr, /timeline\.searchMode\.substring .*plain language/)
  assert.match(result.stderr, /timeline\.searchMode\.fragments .*plain language/)
  assert.doesNotMatch(result.stderr, /searchHelp/)
})

test("checks unchanged labels and requires each English catalog in a full scan", (t) => {
  const { lint } = setup(t, {
    common: { chatSidebar: { recent: "Recent conversations" } },
    playground: { cockpit: { tools: "MCP tools" } },
    option: {}
  })
  assert.equal(lint().status, 0)
  const result = lint("--all")
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /common\.json:chatSidebar\.recent .*Use “chat”/)
  assert.match(result.stderr, /playground\.json:cockpit\.tools .*plain language/)
  assert.match(result.stderr, /sidepanel\.json/)
})

test("checks extension copy for scoped keys, including nested, dotted and plural messages", t => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("common", {
    historiesDeleted_one: "Deleted one chat.",
    "chatSidebar.search-label": "Find chats",
    requestError: { retryHelp: "Try again." },
    unrelated: { missing: "Outside the scope" }
  })
  const mirror = {
    historiesDeleted_one: { message: "Deleted one chat." },
    chatSidebar_search_label: { message: "Find chats" },
    requestError_retryHelp: { message: "Try again." },
    extensionOnly: { message: "Keep me" }
  }
  const check = () => lint(undefined, "--check-mirrors")
  const missing = check()
  assert.equal(missing.status, 1)
  assert.match(missing.stderr, /public\/_locales\/en\/common\.json:historiesDeleted_one/)
  assert.doesNotMatch(missing.stderr, /unrelated/)
  writeCatalog("common", { ...mirror, chatSidebar_search_label: { message: "Old label" } }, mirrorDirectory)
  const stale = check()
  assert.equal(stale.status, 1)
  assert.match(stale.stderr, /common\.json:chatSidebar_search_label/)
  assert.doesNotMatch(stale.stderr, /historiesDeleted_one|requestError_retryHelp|extensionOnly/)
  writeCatalog("common", mirror, mirrorDirectory)
  const synced = check()
  assert.equal(synced.status, 0, synced.stderr)
})

test("the complete English Chat and Notes catalogs follow the glossary and match extension copy", () => {
  const result = spawnSync(process.execPath, [script, "--all", "--check-mirrors"], {
    cwd: dirname(script), encoding: "utf8"
  })
  assert.equal(result.status, 0, result.stderr)
})

test("checks avatar controls and errors but keeps pack help and unrelated settings out of scope", (t) => {
  const { writeCatalog, lint } = setup(t)
  writeCatalog("sidepanel", {
    buddyManagement: {
      scope: "Scope", replyTarget: "Reply to conversation", loadFailed: "request_config_scope_changed",
      identity: "Default Persona for new chats", importAvatarHelp: "Choose a .tldw-persona-vpack file."
    },
    "buddyManagement.moreConversations": "Load more conversations",
    unrelated: { scope: "Scope" }
  })
  writeCatalog("playground", { buddyReactions: { link: "Link Persona" } })
  const result = lint()
  assert.equal(result.status, 1, result.stderr)
  assert.match(result.stderr, /playground\.json:buddyReactions\.link /)
  for (const key of ["scope", "replyTarget", "moreConversations", "loadFailed", "identity"]) {
    assert.ok(result.stderr.includes("sidepanel.json:buddyManagement." + key + " "), result.stderr)
  }
  assert.doesNotMatch(result.stderr, /importAvatarHelp|unrelated/)
})
