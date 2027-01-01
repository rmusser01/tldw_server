# In-Page Watchlists LLM Discovery Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lazy-loaded, collapsible LLM Discovery Chat drawer to `/watchlists` that discovers, live-verifies (via `watchlists.sources.test` and `web_search*`), and adds RSS feeds and monitored sites with 1-click Verified Feed Cards and direct non-destructive `watchlists.*` tool calling.

**Architecture:** Harden client streaming progress for tool-call-only rounds in `TldwChat.ts`, export `unwrapMcpToolResult` in `mcp.ts`, add `feed_title` to `JobPreviewResult`, extend `watchlist-chat-handoff.ts` with a backwards-compatible `kind: "discovery"` union, and build a focused, lazy-loaded `DiscoveryChat/` module under `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/` driven by pure helpers (`discovery-prompt.ts`, `tool-call-accumulator.ts`, `verified-feed-extractor.ts`), a multi-round streaming hook (`useWatchlistsDiscoveryChat.ts`), and AntD drawer/card UI components wired into `/watchlists` via `useWatchlistsStore`.

**Tech Stack:** TypeScript, React 18, Ant Design (`Drawer`, `Select`, `Tag`, `Button`, `Tooltip`), Zustand (`useWatchlistsStore`), React Query (`useInvalidateWatchlists`), `i18next` (18 locales), `vitest`, `@testing-library/react`.

**Spec:** `Docs/superpowers/specs/2026-12-07-watchlists-discovery-chat-design.md` (`TASK-16075`, depends on `TASK-16073` — Done)

## Global Constraints

- **Tool name normalization (`chatName <-> rawName`):** OpenAI/Anthropic/Gemini disallow `.` in function names; `normalizeChatToolsForRequest()` rewrites `watchlists.sources.test` to `watchlists_sources_test`. Always resolve MCP tools via `resolveMcpToolIdentity()`, maintain `chatNameToRawName: Map<string, string>` (dropping collisions), send `chatName` in `tools[]` and `role: "tool"` messages, and dispatch `executeMcpTool({ tool_name: rawName, arguments })`.
- **Unconditional delete-tool exclusion:** Never include `watchlists.delete`, `watchlists.sources.delete`, or `watchlists.groups.delete` in `tools[]` or `chatNameToRawName`.
- **Server auto-exec compatibility:** When `CHAT_AUTO_EXECUTE_TOOLS=true`, reuse server-emitted `{ tool_results: [...] }` entries by `tool_call_id` **only** when `entry.ok === true` or `rawName === chatName`; when server auto-exec fails on a normalized dotted tool name (`ok: false` and `rawName !== chatName`), fall through cleanly to `executeMcpTool({ tool_name: rawName })`.
- **Stream timeout safety:** `TldwChat.streamMessage` must treat streamed `tool_calls` deltas and `tool_results` chunks as valid stream progress (clearing `startupTimer` and resetting `idleTimer`).
- **Safe URL & untrusted-content hygiene:** Only accept `http://` and `https://` URLs in `VerifiedFeedCard` and `"Test URL"` chips (render links with `target="_blank" rel="noopener noreferrer"`). Frame `content_trust: "untrusted_external"` payloads strictly as untrusted data in `discovery-prompt.ts`.
- **Bounded work & ephemeral state:** `MAX_DISCOVERY_ROUNDS = 6`; read-only tool concurrency `<= 3`; mutating tools strictly sequential; `sessionStorage` capped at last 40 compact messages / 200 KiB under `watchlists:discovery-chat:v1:<accountKey>:<watchlistId|all>` (raw `role: "tool"` payloads kept in-memory only during the active turn); bind turns to `(accountGeneration, targetWatchlistId)`.
- **Locale & terminology contracts:** Every added `watchlists:*` key must exist in **all 18** `apps/packages/ui/src/assets/locale/*/watchlists.json` files with identical `{{placeholders}}`. Use canonical Watchlists terms (**Feeds**, **Monitors**, **Updates**, **Reports**), never `reviewed`/`unreviewed` or `ingest*`, and provide `_one` plural siblings for any plain count keys.
- **Minimal blast radius on `WatchlistsPlaygroundPage.tsx`:** Keep page edits to ~20 lines (lazy import + header button + command palette wiring + drawer mount); keep `EmptyState.tsx` and `PlaygroundForm.tsx` untouched.

---

## File Structure Map

- **Modify (Foundations):**
  - `apps/packages/ui/src/services/tldw/TldwChat.ts` — treat `tool_calls` deltas & `tool_results` chunks as stream progress.
  - `apps/packages/ui/src/services/tldw/mcp.ts` — export `unwrapMcpToolResult`.
  - `apps/packages/ui/src/types/watchlists.ts` — add `feed_title?: string | null` to `JobPreviewResult`.
  - `apps/packages/ui/src/services/tldw/watchlist-chat-handoff.ts` — extend `WatchlistChatHandoffPayload` with discriminated `kind: "discovery"` branch.
  - `apps/packages/ui/src/store/watchlists.tsx` — add `discoveryChatOpen`, `openDiscoveryChat`, `closeDiscoveryChat`.
- **Create (DiscoveryChat module — `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/`):**
  - `types.ts` — shared TypeScript types for compact messages, tool activity pills, verified feed candidates, and session state.
  - `discovery-prompt.ts` — scoped system prompt builder + MCP tool filtering / `chatName <-> rawName` resolver.
  - `tool-call-accumulator.ts` — OpenAI/Anthropic/Gemini streamed `tool_calls` delta accumulator preserving `preserveGoogleToolCallSignature`.
  - `verified-feed-extractor.ts` — deduplicated `VerifiedFeedCandidate[]`, `discovered_feeds`, and prose URL extractor with `http`/`https` sanitization.
  - `useWatchlistsDiscoveryChat.ts` — multi-round streaming loop, concurrency pool, `sessionStorage` persistence, `AbortController`, `accountGeneration` guard, React Query invalidation.
  - `VerifiedFeedCard.tsx` — editable feed name, verified preview card, 1-click Add, batch **Add all verified (N)**, **Test & Add** chips.
  - `WatchlistsDiscoveryChatDrawer.tsx` — lazy-loaded AntD `Drawer` shell, target watchlist picker, `ModelSelect`, degraded banners, transcript, tool pills, cards, prose `"Test URL"` chips, composer, Clear chat, Open in Chat.
  - `index.ts` — barrel exports.
- **Modify (Entry Points & Locales):**
  - `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsEmptyState.tsx` — add optional `extraActions` rendered via `<EmptyState>` `children`.
  - `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsCommandPalette.tsx` — add optional `openDiscoveryChat` command (*"Discover feeds with AI"*).
  - `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx` — add **"Discover with AI"** button in toolbar and initial empty state.
  - `apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx` — add header **"Find Feeds"** button, command palette action, and lazy `<Suspense>` mount for `WatchlistsDiscoveryChatDrawer`.
  - `apps/packages/ui/src/assets/locale/*/watchlists.json` (all 18 locales) — add Discovery Chat copy keys.
- **Create / Update Tests:**
  - `apps/packages/ui/src/services/tldw/__tests__/TldwChat.tool-progress.test.ts`
  - `apps/packages/ui/src/services/tldw/__tests__/watchlist-chat-handoff.test.ts` (create or extend existing)
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/discovery-prompt.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/tool-call-accumulator.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/verified-feed-extractor.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/useWatchlistsDiscoveryChat.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/VerifiedFeedCard.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/WatchlistsDiscoveryChatDrawer.test.tsx`

---

### Task 1: Streaming, MCP, Preview Type, Handoff & Store Foundations

**Files:**
- Modify: `apps/packages/ui/src/services/tldw/TldwChat.ts`
- Modify: `apps/packages/ui/src/services/tldw/mcp.ts`
- Modify: `apps/packages/ui/src/types/watchlists.ts`
- Modify: `apps/packages/ui/src/services/tldw/watchlist-chat-handoff.ts`
- Modify: `apps/packages/ui/src/store/watchlists.tsx`
- Create: `apps/packages/ui/src/services/tldw/__tests__/TldwChat.tool-progress.test.ts`
- Create/Modify: `apps/packages/ui/src/services/tldw/__tests__/watchlist-chat-handoff.test.ts`

**Interfaces:**
- Produces:
  - `TldwChat.ts`: `hasStreamActivityProgress(chunk)` (covers visible text tokens + `choices[0].delta.tool_calls` + `choices[0].message.tool_calls` + `tool_results` arrays) used to clear `startupTimer` and reset `idleTimer`.
  - `mcp.ts`: exported `unwrapMcpToolResult(payload)`.
  - `types/watchlists.ts`: `JobPreviewResult.feed_title?: string | null`.
  - `watchlist-chat-handoff.ts`: discriminated union `WatchlistChatHandoffPayload` supporting existing `{ kind?: "articles"; articles }` AND `{ kind: "discovery"; customPrompt: string; sessionTitle?: string; watchlistName?: string; verifiedUrls?: string[] }`, handled by `normalizeWatchlistChatHandoffPayload` and `buildWatchlistChatHint`.
  - `store/watchlists.tsx`: `discoveryChatOpen: boolean`, `openDiscoveryChat: () => void`, `closeDiscoveryChat: () => void` (reset in `resetStore()`).

- [ ] **Step 1: Write failing unit tests for `TldwChat` tool-call progress & `watchlist-chat-handoff` discovery union**
  - Create `apps/packages/ui/src/services/tldw/__tests__/TldwChat.tool-progress.test.ts` testing with fake timers that `tldwChat.streamMessage(...)` receiving ONLY `choices: [{ delta: { tool_calls: [...] } }]` chunks (spaced across `startupTimeoutMs` without emitting text) clears the startup timer and completes without throwing `ChatStreamTimeoutError("startup")`, and similarly for `{ tool_results: [...] }` chunks.
  - Create (or extend) `apps/packages/ui/src/services/tldw/__tests__/watchlist-chat-handoff.test.ts` verifying:
    - Legacy `{ articles: [...] }` payloads normalize and format identically.
    - New `{ kind: "discovery", customPrompt: "...", watchlistName: "AI News", verifiedUrls: ["https://example.com/rss.xml"] }` payloads normalize cleanly (rejecting empty `customPrompt`) and format into a clear prompt hint via `buildWatchlistChatHint`.
  - Run: `cd apps/packages/ui && npx vitest run src/services/tldw/__tests__/TldwChat.tool-progress.test.ts src/services/tldw/__tests__/watchlist-chat-handoff.test.ts`
  - Expected: FAIL (`ChatStreamTimeoutError` / `undefined` from `normalizeWatchlistChatHandoffPayload`).

- [ ] **Step 2: Implement the 5 targeted foundation edits**
  1. In `TldwChat.ts`: add `hasToolCallProgress(chunk)` checking `choices[0]?.delta?.tool_calls`, `choices[0]?.message?.tool_calls`, and `Array.isArray(record.tool_results)` (non-empty); in `streamMessage`, clear `startupTimer` and reset `idleTimer` when `hasVisibleAssistantProgress(chunk) || hasToolCallProgress(chunk)`.
  2. In `mcp.ts`: export `unwrapToolResult` as `unwrapMcpToolResult` (keeping internal calls working).
  3. In `types/watchlists.ts`: add `feed_title?: string | null` to `JobPreviewResult`.
  4. In `watchlist-chat-handoff.ts`: extend `WatchlistChatHandoffPayload` as a discriminated union (`WatchlistArticlesHandoffPayload | WatchlistDiscoveryHandoffPayload`), update `normalizeWatchlistChatHandoffPayload`, `buildWatchlistChatHint`, and `getWatchlistChatTotalChars` safely for both variants.
  5. In `store/watchlists.tsx`: add `discoveryChatOpen: false`, `openDiscoveryChat: () => set({ discoveryChatOpen: true })`, `closeDiscoveryChat: () => set({ discoveryChatOpen: false })`, and reset in `resetStore()`.

- [ ] **Step 3: Run foundation + existing regression tests**
  - Run: `cd apps/packages/ui && npx vitest run src/services/tldw/__tests__/TldwChat.tool-progress.test.ts src/services/tldw/__tests__/watchlist-chat-handoff.test.ts src/services/tldw/__tests__/TldwChat.test.ts` (adjust existing `TldwChat` test path as found).
  - Expected: All PASS.

- [ ] **Step 4: Commit**
  - Commit strictly the Task 1 files with `feat(watchlists-ui): add streaming tool-progress, MCP unwrap, feed_title type, and discovery chat handoff (TASK-16075)`.

---

### Task 2: Pure Discovery Chat Helpers (`types.ts`, `discovery-prompt.ts`, `tool-call-accumulator.ts`, `verified-feed-extractor.ts`)

**Files:**
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/types.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/discovery-prompt.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/tool-call-accumulator.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/verified-feed-extractor.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/discovery-prompt.test.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/tool-call-accumulator.test.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/verified-feed-extractor.test.ts`

**Interfaces:**
- Consumes: `resolveMcpToolIdentity`, `normalizeChatToolsForRequest`, `preserveGoogleToolCallSignature` from `@/utils/chat-tools`; `unwrapMcpToolResult` from `@/services/tldw/mcp`; `JobPreviewResult` / `Watchlist` types from `@/types/watchlists`.
- Produces:
  - `resolveDiscoveryToolset(rawTools: McpToolDefinition[])`: filters `canExecute !== false`, excludes `watchlists.delete`, `watchlists.sources.delete`, `watchlists.groups.delete`, resolves identities via `resolveMcpToolIdentity`, drops colliding `chatName`s, and returns `{ requestTools, chatNameToRawName, rawNameToChatName, capabilities: { canVerifyFeeds, canWebSearch, canManageWatchlists } }`.
  - `isReadOnlyDiscoveryTool(rawName: string): boolean` and `isMutatingWatchlistsTool(rawName: string): boolean`.
  - `buildDiscoverySystemPrompt({ targetWatchlist, existingFeedUrls, capabilities, toolNames })`: scopes to target watchlist (`id`, `name`, `domain`, `objective`, `tags`), caps `existingFeedUrls` at 100, references active tool capabilities (`canVerifyFeeds`, `canWebSearch`, `canManageWatchlists`), and includes explicit untrusted-external-content prompt-injection isolation rules.
  - `ToolCallDeltaAccumulator`: merges OpenAI/Anthropic/Gemini `tool_calls` deltas (`index` / `id` / `function.name` / `function.arguments`), calls `preserveGoogleToolCallSignature`, and `finalize()` returns parsed entries surfacing invalid JSON as structured parse errors.
  - `extractVerifiedFeedsFromToolResult(payload, existingUrls)` & `extractVerifiedFeedsFromDraftPreview(url, sourceType, preview, existingUrls)`: extracts deduplicated `VerifiedFeedCandidate[]` (only `items.length > 0` and no fatal `fetch_error`, `http`/`https` URLs only, `feed_title` fallback to clean hostname/path, up to 3 headlines, `alreadyTracked` check) + unverified `discovered_feeds`.
  - `extractUntestedProseUrls(markdownText, alreadyTestedOrTrackedUrls)`: extracts safe `http`/`https` URLs (stripping trailing punctuation) not already verified/tracked.

- [ ] **Step 1: Write failing unit tests for all 3 pure helper modules**
  - `discovery-prompt.test.ts`: delete-tool exclusion (`watchlists.delete`, `watchlists.sources.delete`, `watchlists.groups.delete`), `chatName -> rawName` mapping (`watchlists_sources_test -> watchlists.sources.test`), collision dropping, 100-URL cap, capability-adaptive prompt copy, untrusted-content framing.
  - `tool-call-accumulator.test.ts`: OpenAI incremental chunks, multi-tool parallel deltas by `index`, Anthropic/Gemini complete tool calls + `thought_signature` preservation (`preserveGoogleToolCallSignature`), malformed JSON arguments error recovery.
  - `verified-feed-extractor.test.ts`: `watchlists.sources.test` payload + `testWatchlistSourceDraft` payload extraction, `resolved_url` deduping, `feed_title` -> clean hostname/path fallback, `alreadyTracked` normalization, `discovered_feeds` extraction, non-`http(s)` (`javascript:`, `file:`) rejection, prose URL extraction with trailing punctuation cleanup.
  - Run vitest and confirm RED.

- [ ] **Step 2: Implement `types.ts`, `discovery-prompt.ts`, `tool-call-accumulator.ts`, and `verified-feed-extractor.ts`**
  - Keep every helper pure, side-effect-free, and strictly typed.

- [ ] **Step 3: Run unit tests to verify GREEN**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/DiscoveryChat/__tests__/discovery-prompt.test.ts src/components/Option/Watchlists/DiscoveryChat/__tests__/tool-call-accumulator.test.ts src/components/Option/Watchlists/DiscoveryChat/__tests__/verified-feed-extractor.test.ts`
  - Expected: All PASS.

- [ ] **Step 4: Commit**
  - Commit strictly Task 2 files with `feat(watchlists-ui): add pure Discovery Chat prompt, tool-call accumulator, and verified feed helpers (TASK-16075)`.

---

### Task 3: `useWatchlistsDiscoveryChat` Multi-Round Streaming Hook

**Files:**
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/useWatchlistsDiscoveryChat.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/useWatchlistsDiscoveryChat.test.tsx`

**Interfaces:**
- Consumes: `tldwChat.streamMessage`, `fetchMcpTools`, `executeMcpTool`, `unwrapMcpToolResult`, `testWatchlistSourceDraft`, `createWatchlistSource`, `bulkCreateSources`, `useWatchlistsAccountGeneration`, `useInvalidateWatchlists`, `useSelectedModel`, `useChatSettings`, `useChatModelReadinessState`, `parseProviderQualifiedModelSelection`, `resolveApiProviderForModel`, and Task 2 helpers.
- Produces: `useWatchlistsDiscoveryChat({ open, targetWatchlist, watchlists, existingSources })` returning:
  - `messages: DiscoveryChatMessage[]`, `isStreaming: boolean`, `error: string | null`, `capabilities`, `toolsLoaded: boolean`, `modelReadiness`, `activeModel`, `modelSupportsTools: boolean`
  - `sendMessage(text: string): Promise<void>`
  - `stopStreaming(): void`
  - `clearChat(): void`
  - `addVerifiedFeed(candidate: VerifiedFeedCandidate, customName?: string): Promise<boolean>`
  - `addAllVerifiedFeeds(candidates: VerifiedFeedCandidate[], nameOverrides?: Record<string, string>): Promise<{ created: number; existing: number; failed: number }>`
  - `testUrlInline(url: string, messageId: string): Promise<void>`
  - `buildOpenInChatPayload(): WatchlistDiscoveryHandoffPayload`

- [ ] **Step 1: Write failing hook tests (`useWatchlistsDiscoveryChat.test.tsx`)**
  - Multi-round loop (`web_search` -> `watchlists.sources.test` -> final reply) verifying `chatName -> rawName` dispatch (`watchlists_sources_test -> watchlists.sources.test`), `role: "tool"` message echoes `chatName`, `VerifiedFeedCandidate[]` attached to assistant message, and `MAX_DISCOVERY_ROUNDS = 6` termination.
  - Server `tool_results` reuse when `ok: true` (zero double execution) AND fallback to `executeMcpTool({ tool_name: rawName })` when server auto-exec returns `ok: false` for a normalized dotted tool name (`rawName !== chatName`).
  - Bounded concurrency (`maxConcurrent = 3`) for parallel read-only tools vs strictly sequential execution for mutating `watchlists.*` tools.
  - Unconditional exclusion of delete tools from `tools[]` and rejection if a model hallucinates a delete call (synthesizes safe `role: "tool"` error).
  - `AbortController` stop aborts active stream cleanly; `accountGeneration` change aborts in-flight turn and isolates `sessionStorage` keys; `sessionStorage` enforces 40-message / 200 KiB cap and omits raw `role: "tool"` blobs.
  - `useInvalidateWatchlists()` is called when a mutating MCP tool succeeds OR when `addVerifiedFeed` / `addAllVerifiedFeeds` succeeds.
  - `addVerifiedFeed` omits `watchlist_id` when user has zero watchlists (`targetWatchlist == null`).
  - Run vitest and confirm RED.

- [ ] **Step 2: Implement `useWatchlistsDiscoveryChat.ts`**
  - Implement bounded concurrency pool helper (`runWithConcurrencyLimit(tasks, 3)`), session storage serialization/truncation (`watchlists:discovery-chat:v1:<accountKey>:<watchlistId|all>`), strict `(accountGeneration, targetWatchlistId)` staleness guards, and live Watchlists cache invalidation.

- [ ] **Step 3: Run hook tests to verify GREEN**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/DiscoveryChat/__tests__/useWatchlistsDiscoveryChat.test.tsx`
  - Expected: All PASS.

- [ ] **Step 4: Commit**
  - Commit strictly Task 3 files with `feat(watchlists-ui): implement useWatchlistsDiscoveryChat multi-round tool-calling hook (TASK-16075)`.

---

### Task 4: `VerifiedFeedCard` & `WatchlistsDiscoveryChatDrawer` UI Components

**Files:**
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/VerifiedFeedCard.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/WatchlistsDiscoveryChatDrawer.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/index.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/VerifiedFeedCard.test.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/DiscoveryChat/__tests__/WatchlistsDiscoveryChatDrawer.test.tsx`

**Interfaces:**
- Consumes: `useWatchlistsDiscoveryChat`, `ModelSelect`, `DISCUSS_WATCHLIST_PROMPT_SETTING`, `setSetting`, `restoreFocusToElement`, `safeExternalUrl`, `useTranslation(["watchlists", "common"])`.
- Produces:
  - `VerifiedFeedCard` & `VerifiedFeedCardList`: editable feed name input, canonical `http/https` external link (`rel="noopener noreferrer"`), RSS/Site badge, item count + up to 3 sample headlines with dates, **"Already in watchlist"** badge, 1-click **Add to Watchlist** / **Added** button, **"Add all verified (N)"** button when 2+ un-added cards appear in a turn, and **"Test & Add"** chips for unverified `discovered_feeds`.
  - `WatchlistsDiscoveryChatDrawer`: AntD `Drawer` (`placement="right"`, `width="min(520px, 100vw)"`), header with target watchlist badge (or compact Target Watchlist `Select` when in "All Watchlists" mode), lazy `ModelSelect`, **Clear chat**, and **Open in Chat** button; capability status pills (`web_search` off, `allow_network_preview` off, model lacks tools); offline/no-LLM readiness notice with link to Settings -> Providers; starter prompt chips when empty; markdown assistant transcript; compact live tool-activity pills; `VerifiedFeedCardList`; inline `"Test URL"` chips for untested prose URLs; composer with Enter-to-send + Shift+Enter newline + Stop button; focus restoration via `restoreFocusToElement` on close.

- [ ] **Step 1: Write failing component tests (`VerifiedFeedCard.test.tsx`, `WatchlistsDiscoveryChatDrawer.test.tsx`)**
  - `VerifiedFeedCard.test.tsx`: renders `feed_title`, editable name passed to `onAdd`, `Already in watchlist` state disables Add, **Add all verified (N)** appears for 2+ un-added cards, **Test & Add** chip invokes `onTestDiscoveredFeed`, non-`http(s)` links are never rendered as clickable `href`s.
  - `WatchlistsDiscoveryChatDrawer.test.tsx`: renders header Target Watchlist picker in "All Watchlists" mode vs badge when watchlist selected; renders starter chips when empty and clicking a chip sends it; renders inline **"Test URL"** chips for untested prose URLs; clicking **Open in Chat** persists `kind: "discovery"` to `DISCUSS_WATCHLIST_PROMPT_SETTING`, dispatches `tldw:discuss-watchlist`, and navigates to `/`; renders degraded banners for server offline / model lacks tools / web search disabled / preview disabled; restores focus to trigger element on close; suppresses `useWatchlistsKeyboardShortcuts` single-key shortcuts while drawer is open.
  - Run vitest and confirm RED.

- [ ] **Step 2: Implement `VerifiedFeedCard.tsx`, `WatchlistsDiscoveryChatDrawer.tsx`, and `index.ts`**
  - Use only canonical Watchlists terminology (`Feeds`, `Watchlist`, `Updates` — never `Sources` or `Scraped items` in UI copy) and clean `watchlists:discoveryChat.*` i18n keys.

- [ ] **Step 3: Run component tests to verify GREEN**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/DiscoveryChat/__tests__/VerifiedFeedCard.test.tsx src/components/Option/Watchlists/DiscoveryChat/__tests__/WatchlistsDiscoveryChatDrawer.test.tsx`
  - Expected: All PASS.

- [ ] **Step 4: Commit**
  - Commit strictly Task 4 files with `feat(watchlists-ui): add VerifiedFeedCard and WatchlistsDiscoveryChatDrawer UI components (TASK-16075)`.

---

### Task 5: Watchlists Page Entry Points & All-18-Locale i18n Wiring

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsEmptyState.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsCommandPalette.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx`
- Modify: `apps/packages/ui/src/assets/locale/*/watchlists.json` (all 18 locales: `ar`, `da`, `de`, `en`, `es`, `fa`, `fr`, `it`, `ja-JP`, `ko`, `ml`, `no`, `pt-BR`, `ru`, `sv`, `uk`, `zh`, `zh-TW`)
- Update Tests:
  - `apps/packages/ui/src/components/Option/Watchlists/shared/__tests__/WatchlistsEmptyState.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx`

**Interfaces:**
- Consumes: `useWatchlistsStore` (`discoveryChatOpen`, `openDiscoveryChat`, `closeDiscoveryChat`), lazy-imported `WatchlistsDiscoveryChatDrawer`, `getFocusableActiveElement`.
- Produces:
  - `WatchlistsEmptyState.tsx`: optional `extraActions?: Array<{ label: string; icon?: React.ReactNode; onClick: () => void; "data-testid"?: string }>` rendered inside `<EmptyState>`'s `children` slot.
  - `WatchlistsCommandPalette.tsx`: optional `openDiscoveryChat?: () => void` on `useWatchlistsCommands` registering `action-discover-feeds` (*"Discover feeds with AI"*).
  - `SourcesTab.tsx`: **"Discover with AI"** button in toolbar and in the initial empty-state action row (calling `openDiscoveryChat()`).
  - `WatchlistsPlaygroundPage.tsx`: header **"Find Feeds"** button (`Sparkles` icon, capturing active focus trigger), `openDiscoveryChat` wired into `commandPaletteActions`, and lazy `<Suspense fallback={null}><WatchlistsDiscoveryChatDrawer ... /></Suspense>` mounted only once opened (zero bundle cost while closed).
  - All 18 `watchlists.json` locale files synchronized with identical keys and `{{placeholders}}`, passing terminology, vocabulary, and translations contracts.

- [ ] **Step 1: Add failing tests for `WatchlistsEmptyState.extraActions` and `WatchlistsCommandPalette` discovery command**
  - Update `WatchlistsEmptyState.test.tsx` and `WatchlistsCommandPalette.commands.test.tsx` and run vitest to confirm RED.

- [ ] **Step 2: Wire entry points and synchronize all 18 locale files**
  - Edit `WatchlistsEmptyState.tsx`, `WatchlistsCommandPalette.tsx`, `SourcesTab.tsx`, and `WatchlistsPlaygroundPage.tsx` (keep `WatchlistsPlaygroundPage.tsx` diff minimal ~20 lines).
  - Add all new `watchlists:discoveryChat.*` and `watchlists:commandPalette.commands.discoverFeeds` keys to `en/watchlists.json` and propagate cleanly across all other 17 locale `watchlists.json` files (preserving exact `{{placeholders}}`, `_one` plural siblings for any count strings, and avoiding `reviewed`/`unreviewed`/`ingest*`).

- [ ] **Step 3: Run entry-point + all 3 Watchlists locale/terminology contract tests**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/shared/__tests__/WatchlistsEmptyState.test.tsx src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx src/components/Option/Watchlists/__tests__/watchlists-terminology-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-vocabulary-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts`
  - Expected: All PASS across all 18 locales.

- [ ] **Step 4: Commit**
  - Commit strictly Task 5 files with `feat(watchlists-ui): wire Discovery Chat entry points and synchronize 18 locales (TASK-16075)`.

---

### Task 6: Full WebUI Verification, Static Type Guard & Backlog Closeout

**Files:**
- Modify: `backlog/tasks/task-16075 - Add-in-page-Watchlists-LLM-Discovery-Chat-drawer.md` (via `backlog-py`)

- [ ] **Step 1: Run full Discovery Chat + Watchlists UI regression + static guard suites**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/DiscoveryChat/ src/services/tldw/__tests__/TldwChat.tool-progress.test.ts src/services/tldw/__tests__/watchlist-chat-handoff.test.ts src/components/Option/Watchlists/__tests__/watchlists-terminology-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-vocabulary-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-static-guard.typecheck.test.ts src/components/Option/Watchlists/shared/__tests__/WatchlistsEmptyState.test.tsx src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx src/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.health.test.tsx src/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.first-class.test.tsx`
  - Expected: All PASS with zero regressions or TypeScript errors.

- [ ] **Step 2: Mark `TASK-16075` `Done` via `backlog-py` and commit**
  - Run: `source .venv/bin/activate && PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd /Users/macbook-dev/Documents/GitHub/tldw_server2 task edit TASK-16075 -s "Done" --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 --final-summary "..."`
  - Commit strictly `backlog/tasks/task-16075 - Add-in-page-Watchlists-LLM-Discovery-Chat-drawer.md`.
