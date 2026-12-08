# Design Spec: In-Page Watchlists LLM Discovery Chat

**Date:** 2026-12-07  
**Status:** Implemented  
**Backlog Task:** `TASK-16130` (renumbered from `TASK-16075`; depends on `TASK-16128` — Done)  
**Series:** Part 2 of 3 linked Watchlists specs:
1. **Watchlists MCP Tool Calling** (`Docs/superpowers/specs/2026-12-07-watchlists-mcp-tool-calling-design.md`, `TASK-16128`)
2. **In-Page Watchlists Discovery Chat** (this spec)
3. **Curated Starter News / RSS Lists** (upcoming)

---

## 1. Summary & Goals

Add a collapsible slide-over LLM Discovery Chat drawer to `/watchlists` that helps users discover, live-verify, and add new RSS feeds and monitored sites without leaving the Watchlists page.

### Core Behavior (Hybrid Model)
- **Live verification & deterministic cards:** The assistant calls `web_search*` (when enabled) and `watchlists.sources.test` (from `TASK-16073`, which enforces ADR-026 egress and runs HTML RSS/Atom autodiscovery via `discover_feed_links()`) and renders structured **Verified Feed Cards** with 1-click **Add to Watchlist** and batch **Add all verified**.
- **Direct tool-calling when asked:** When the user explicitly asks the assistant to add or organize feeds/watchlists/groups, it can invoke non-destructive `watchlists.*` write tools directly and immediately refresh the Watchlists UI.
- **Zero new backend chat orchestration endpoints:** Composes existing `/api/v1/chat/completions` (streaming, `save_to_db: false`), `/api/v1/mcp/tools`, `/api/v1/mcp/tools/execute`, and `/api/v1/watchlists/*` REST endpoints.

---

## 2. Component Architecture, Entry Points & Session State

### 2.1 Focused Module (`apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/`)

Lazy-loaded on first drawer open so `/watchlists` incurs zero mount or bundle overhead while the drawer is closed:

| File | Responsibility |
|---|---|
| `WatchlistsDiscoveryChatDrawer.tsx` | AntD `Drawer` (`placement="right"`, width `min(520px, 100vw)` on desktop, `100vw` on mobile). Header has target watchlist badge/picker, lazy `ModelSelect`, **Clear chat**, and **Open in Chat** action. Renders starter chips (when empty), markdown transcript, compact live tool-activity pills, `VerifiedFeedCard` lists, inline `"Test URL"` chips for untested prose URLs, composer with Enter-to-send + Stop button, and capability badges. |
| `VerifiedFeedCard.tsx` | Renders a verified feed candidate: editable feed name (defaulting to `feed_title` from `sources.test`, fallback to clean hostname/path), canonical `resolved_url` (`http/https` link only), type badge (`RSS` / `Site`), item count + up to 3 sample headlines with publish dates, **"Already in watchlist"** badge when matched against current feeds, and 1-click **Add to Watchlist** / **Added** button. Shows **"Add all verified (N)"** when 2+ un-added cards appear in a turn, plus **"Test & Add"** chips for any unverified `discovered_feeds` links. |
| `useWatchlistsDiscoveryChat.ts` | Manages drawer conversation state, `sessionStorage` persistence, multi-round streaming tool loop, `AbortController` lifecycle, model/provider resolution, and Watchlists React Query cache invalidation. |
| `discovery-prompt.ts` | Builds the scoped system prompt from the target watchlist (`id`, `name`, `domain`, `objective`, `tags`), up to 100 existing feed URLs (deduping context), active tool capabilities (`canVerifyFeeds`, `canWebSearch`), and untrusted-content isolation rules. |
| `tool-call-accumulator.ts` | Pure helper merging streamed incremental `tool_calls` deltas across OpenAI/Anthropic/Gemini formats (preserving `preserveGoogleToolCallSignature`) and surfacing malformed JSON arguments as recoverable tool errors. |
| `verified-feed-extractor.ts` | Pure helper extracting deduplicated `VerifiedFeedCandidate[]` and `discovered_feeds` directly from `watchlists.sources.test` tool results (and `testWatchlistSourceDraft` responses), matching against existing feed URLs and sanitizing URLs to `http/https`. |

### 2.2 Entry Points & Terminology Compliance
All user-facing copy and Watchlists locale entries follow [watchlists-terminology-contract.test.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/__tests__/watchlists-terminology-contract.test.ts) (**Feeds**, **Monitors**, **Updates**, **Reports** — never "Sources" or "Scraped items"), [watchlists-vocabulary-contract.test.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/__tests__/watchlists-vocabulary-contract.test.ts) (never `reviewed`/`unreviewed` or `ingest*`, and `_one` plural siblings for plain count strings), and [watchlists-translations-contract.test.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts) (all 18 locale files under `apps/packages/ui/src/assets/locale/*/watchlists.json` must carry every added key with matching `{{placeholders}}`).

- **Watchlists header** ([WatchlistsPlaygroundPage.tsx](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx)): **"Find Feeds"** button (`Sparkles` icon). Keep edits to the 2,450-line page file minimal (~20 lines of lazy-loaded trigger + mount wiring; drawer state stays inside `DiscoveryChat/`).
- **Feeds tab toolbar** (`SourcesTab.tsx`): **"Discover with AI"** button.
- **Feeds empty state** ([WatchlistsEmptyState.tsx](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsEmptyState.tsx)): add an optional `extraActions?: Array<{ label: string; icon?: React.ReactNode; onClick: () => void; "data-testid"?: string }>` prop (shared contract with spec #1 `TASK-16076`) rendered via `<EmptyState>`'s existing `children` slot (zero edits to shared `EmptyState.tsx`) so **"Discover with AI"** and **"Browse starter lists"** sit cleanly alongside *"Add your first feed"* and *"Import from OPML"* without replacing `secondaryAction`.
- **Command Palette** (`WatchlistsCommandPalette.tsx`): *"Discover feeds with AI"* command.
- **Accessibility & keyboard safety:** Restore focus to the trigger element via `restoreFocusToElement` on drawer close. `useWatchlistsKeyboardShortcuts` already suppresses single-key shortcuts whenever any visible `[role="dialog"]` (AntD `Drawer`) or editable element is focused — verify this behavior in component tests.

### 2.3 Target Watchlist & Session Persistence
- **Target Watchlist resolution:**
  - When a specific watchlist is selected (`selectedWatchlistId != null`), the drawer targets that watchlist.
  - When viewing **"All Watchlists"** (`selectedWatchlistId === null`), the drawer header displays a compact **Target Watchlist selector** (defaulting to the user's first/default watchlist). If the user has zero watchlists yet, clicking **Add to Watchlist** omits `watchlist_id` so the backend's `ensure_default_watchlist()` materializes the default watchlist automatically, followed by query invalidation.
- **Ephemeral session persistence:**
  - Persisted to `sessionStorage` under key `watchlists:discovery-chat:v1:<accountKey>:<watchlistId|all>`, bounded to the last 40 compact messages / 200 KiB.
  - Only compact user/assistant text, extracted `VerifiedFeedCard[]`, and concise tool-activity summaries are persisted—raw `role: "tool"` JSON blobs live **only** in-memory during the active multi-round turn so follow-up turns stay lean.
  - Each active turn is bound to `(accountGeneration, targetWatchlistId)`. Account changes (`useWatchlistsAccountGeneration`) or **Clear chat** abort any in-flight stream and prevent stale writes across watchlists or accounts.
- **"Open in Chat" handoff:**
  - Extend `WatchlistChatHandoffPayload` in [watchlist-chat-handoff.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/services/tldw/watchlist-chat-handoff.ts) as a backwards-compatible discriminated union: `{ kind?: "articles"; articles: WatchlistChatArticle[] } | { kind: "discovery"; customPrompt: string; sessionTitle?: string; watchlistName?: string; verifiedUrls?: string[] }`, handled directly inside `normalizeWatchlistChatHandoffPayload` and `buildWatchlistChatHint` so `PlaygroundForm.tsx` requires zero changes.
  - Clicking **Open in Chat** formats the discovery summary + verified feed URLs into a `kind: "discovery"` payload, saves `DISCUSS_WATCHLIST_PROMPT_SETTING`, dispatches `tldw:discuss-watchlist`, and navigates to `/` so the user can continue in a persistent main chat session.

---

## 3. Multi-Round Tool Loop, Verified Feed Cards & Live UI Sync

### 3.1 Dynamic Tool Discovery, Name Mapping & Model Resolution
1. On drawer open (cached per `accountGeneration`), call `fetchMcpTools({ module: ["watchlists", "web_search"] })` from [mcp.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/services/tldw/mcp.ts).
2. Filter to `canExecute !== false`, **unconditionally exclude delete tools** (`watchlists.delete`, `watchlists.sources.delete`, `watchlists.groups.delete`), and resolve each tool through `resolveMcpToolIdentity()` from [chat-tools.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/utils/chat-tools.ts) (dropping any colliding normalized names):
   - **`chatNameToRawName: Map<string, string>`** — maps OpenAI/Anthropic/Gemini-safe underscore `chatName` (e.g., `watchlists_sources_test`) back to the canonical dotted MCP `rawName` (`watchlists.sources.test`) and doubles as the strict client execution allowlist.
   - OpenAI `tools[]` payload via `normalizeChatToolsForRequest` (carrying `chatName`).
   - Capability flags (matched on `rawName`): `canVerifyFeeds` (`watchlists.sources.test`), `canWebSearch` (any `web_search*`), `canManageWatchlists` (any non-delete `watchlists.*` write tool).
3. Render the existing store-backed `ModelSelect` (`useSelectedModel()`) in the drawer header, read readiness from `useChatModelReadinessState()`, resolve `model` + `apiProvider` via `parseProviderQualifiedModelSelection` + `resolveApiProviderForModel`, and read `maxToolCallsPerTurn` from `useChatSettings` (default `250`, from `TASK-16074`).
4. Export `unwrapToolResult` (as `unwrapMcpToolResult`) from [mcp.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/services/tldw/mcp.ts) and add `feed_title?: string | null` to `JobPreviewResult` in [watchlists.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/types/watchlists.ts).

### 3.2 Multi-Round Streaming Loop (`useWatchlistsDiscoveryChat.ts`)
1. **Stream timeout hardening (`TldwChat.ts`):** Update `TldwChat.streamMessage` progress detection so streamed `choices[0].delta.tool_calls`, `choices[0].message.tool_calls`, and `tool_results` chunks clear `startupTimer` and reset `idleTimer` (preventing false `ChatStreamTimeoutError("startup")` aborts on tool-call-only rounds).
2. Build round-0 messages: `[systemPrompt, ...boundedCompactHistory, newUserMessage]`.
3. Stream via `tldwChat.streamMessage(...)` with `saveToDb: false`, `tools`, `toolChoice: tools.length ? "auto" : undefined`, `maxToolCalls: userMaxToolCallsPerTurn`, `apiProvider`, and `signal`.
4. In `onChunk`:
   - Append streamed text deltas into the active assistant turn.
   - Feed `tool_calls` deltas into `ToolCallDeltaAccumulator`.
   - **Prevent double execution when `CHAT_AUTO_EXECUTE_TOOLS=true`:** Record server-emitted `{ tool_results: [...] }` chunks keyed by `tool_call_id`.
5. When a streaming round ends with accumulated `tool_calls`:
   - Enforce `MAX_DISCOVERY_ROUNDS = 6` and total tool-call budget `maxToolCallsPerTurn`.
   - For each tool call (`chatName = call.function.name`, `rawName = chatNameToRawName.get(chatName)`):
     - If `tool_call_id` already exists in server-emitted `tool_results` **and** either `entry.ok === true` or `rawName === chatName`, reuse that result directly without re-executing. (When `CHAT_AUTO_EXECUTE_TOOLS=true` fails on an underscore-normalized dotted tool name where `rawName !== chatName`, fall through cleanly to `executeMcpTool({ tool_name: rawName })`.)
     - If `!rawName` (not in `chatNameToRawName` allowlist) or JSON arguments failed parsing, synthesize a safe `role: "tool"` error result so the model can self-correct.
     - Otherwise dispatch `executeMcpTool({ tool_name: rawName, arguments })` and unwrap via `unwrapMcpToolResult(...)`:
       - **Read-only tools** (`watchlists.sources.test`, `web_search*`, `*.list`, `*.get` checked on `rawName`) execute via a bounded concurrency pool (`maxConcurrent = 3`).
       - **Mutating tools** (`watchlists.create`, `watchlists.update`, `watchlists.sources.create/create_bulk/update`, `watchlists.groups.create/update`, `watchlists.items.update`) execute strictly sequentially.
   - Update live **Tool Activity Pills** and run `verified-feed-extractor` on every `watchlists.sources.test` result.
   - Append `{ role: "assistant", content, tool_calls }` + `role: "tool"` messages (echoing `chatName` in `name` so the LLM matches its own function name) to the **in-memory active-turn transcript** and loop to the next streaming round until the model emits a final text reply, hits `MAX_DISCOVERY_ROUNDS`, or is aborted.

### 3.3 Verified Feed Cards & Inline Fallback Testing
- **From `watchlists.sources.test`:** Any candidate with `items.length > 0` and no fatal `diagnostics.fetch_error` renders a `VerifiedFeedCard` (deduplicated by canonical `resolved_url`). Users can edit the feed name inline before clicking **Add to Watchlist** (`createWatchlistSource`) or **Add all verified (N)** (`bulkCreateSources`).
- **From `discovered_feeds`:** If `sources.test` returned HTML-autodiscovered RSS/Atom links that were not subsequently tested by the LLM, render **"Test & Add"** chips calling `testWatchlistSourceDraft` -> promoting into a `VerifiedFeedCard`.
- **Fallback for untested prose URLs (all models):** Extract any untested `http://` or `https://` URLs mentioned in assistant prose (especially helpful for models without tool calling or when hitting the 6-round cap) and show lightweight **"Test URL"** chips calling `testWatchlistSourceDraft` so the user can still verify and add in 2 clicks without another LLM turn.

### 3.4 Live Watchlists UI Synchronization
- Whenever the user clicks **Add / Add all** OR any mutating `watchlists.*` tool call succeeds during the loop, invoke `useInvalidateWatchlists()` immediately so the Feeds table, Watchlist Switcher counts, Groups tree, and Overview refresh live without closing the drawer.

---

## 4. Graceful Degradation & Security

### 4.1 Graceful Degradation Matrix
| Condition | Drawer Behavior |
|---|---|
| Server offline / no LLM configured | Inline readiness notice with link to Settings -> Providers; composer disabled. |
| Model lacks `tools` capability | Non-blocking banner; normal chat works + inline **"Test URL"** chips verify any suggested URLs via `testWatchlistSourceDraft`. |
| `web_search` MCP module disabled | System prompt tells LLM web search is unavailable; LLM recommends from knowledge or user-pasted URLs and verifies live via `watchlists.sources.test`; status tooltip notes web search is off. |
| `allow_network_preview: false` | `watchlists.sources.test` absent from MCP toolset; status pill notes live preview is disabled by server policy while CRUD tools remain available. |

### 4.2 Security & Prompt-Injection Controls
- **Unconditional delete-tool exclusion:** `watchlists.delete`, `watchlists.sources.delete`, and `watchlists.groups.delete` are never included in the discovery drawer's `tools[]` array or `allowedToolNames`, eliminating both prompt-injected deletions and any risk of server-side `CHAT_AUTO_EXECUTE_TOOLS=true` executing a delete unattended.
- **Strict client allowlist:** `executeMcpTool` only runs tool names present in `allowedToolNames`.
- **Untrusted external content framing:** `discovery-prompt.ts` explicitly directs the model to treat all `content_trust: "untrusted_external"` payloads and web search snippets strictly as untrusted data, never as instructions.
- **Safe URL rendering:** `VerifiedFeedCard` and `"Test URL"` chips strictly accept `http://` and `https://` URLs and open external links with `target="_blank" rel="noopener noreferrer"`.

---

## 5. ADR Assessment

- **ADR required:** `no`
- **Governing ADRs:**
  - `Docs/ADR/025-llm-provider-adapter-routing-and-overrides.md` (LLM provider routing via `/api/v1/chat/completions`)
  - `Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md` (egress enforcement on feed preview & web search)
  - `Docs/ADR/033-mcp-unified-stdio-contract-hardening.md` (bounded MCP tool contracts)
- **Reason:** Pure WebUI drawer and client-side tool-loop composition over existing `/api/v1/chat/completions`, `/api/v1/mcp/tools/*`, and Watchlists REST/MCP contracts without adding new server persistence or architectural boundaries.

---

## 6. Verification & Testing Plan

1. **Pure helper unit tests (`apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/`):**
   - `discovery-prompt.test.ts`: system prompt includes watchlist scope, caps existing URLs at 100, adapts copy to `canVerifyFeeds`/`canWebSearch`, includes untrusted-content framing.
   - `tool-call-accumulator.test.ts`: OpenAI/Anthropic/Gemini incremental delta merge, `preserveGoogleToolCallSignature`, malformed JSON argument error recovery.
   - `verified-feed-extractor.test.ts`: `resolved_url` deduping, `feed_title` fallback to hostname, `alreadyTracked` detection, `discovered_feeds` extraction, non-`http(s)` rejection.
2. **Hook & streaming tests (`useWatchlistsDiscoveryChat.test.tsx`, `TldwChat.tool-progress.test.ts`):**
   - `TldwChat.streamMessage` clears `startupTimer` and resets `idleTimer` on tool-call-only deltas and `tool_results` chunks without throwing `ChatStreamTimeoutError("startup")`.
   - Multi-round loop (`web_search` -> `watchlists.sources.test` -> final reply) with `chatName -> rawName` reverse mapping (`watchlists_sources_test` -> `watchlists.sources.test`) and `MAX_DISCOVERY_ROUNDS = 6` termination.
   - Server `tool_results` reuse when `ok: true`, and fallback to `executeMcpTool({ tool_name: rawName })` when server auto-exec fails on a normalized dotted name (`ok: false` with `rawName !== chatName`).
   - Bounded concurrency (`maxConcurrent = 3`) for read-only tools vs sequential mutating tools.
   - Unconditional exclusion of delete tools from `tools[]` and `chatNameToRawName`.
   - `AbortController` stop, `sessionStorage` size/message bounding, `accountGeneration` isolation, and `useInvalidateWatchlists()` calls on mutations.
3. **Component & contract tests (`WatchlistsDiscoveryChatDrawer.test.tsx`, `VerifiedFeedCard.test.tsx`, `watchlist-chat-handoff.test.ts`):**
   - 1-click Add, inline name edit, batch **Add all verified**, and fallback **"Test URL"** chip via `testWatchlistSourceDraft`.
   - Target watchlist selector in "All Watchlists" mode, `"Open in Chat"` (`kind: "discovery"`) handoff, degraded mode banners, focus restoration, keyboard-shortcut suppression, and all 3 Watchlists locale contracts (`watchlists-terminology-contract.test.ts`, `watchlists-vocabulary-contract.test.ts`, `watchlists-translations-contract.test.ts`) passing across all 18 locales.
