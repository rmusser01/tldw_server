import { getChatModelsCacheGeneration, invalidateChatModels } from "@/services/chat-models-invalidation"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { tldwClient, tldwModels } from "./tldw"
import { isActiveCookieSessionConfig } from "./tldw/TldwApiClient"
import { setNoOfRetrievedDocs, setTotalFilePerKB } from "./app"
import { createSafeStorage } from "@/utils/safe-storage"
import {
  resolveWebUiQuickstartServerUrl,
  type BrowserSurface
} from "@/services/tldw/browser-networking"
import { readTldwSetting } from "@/services/tldw-settings-storage"
import { getStoredTldwServerURL } from "@/services/tldw-server-url"

// Re-exported so existing importers of this module keep working.
export { getStoredTldwServerURL }

const storage = createSafeStorage({ area: "local" })

// Default local tldw_server endpoint
const DEFAULT_TLDW_URL = "http://127.0.0.1:8000"

const getCurrentBrowserSurface = (): BrowserSurface => {
  if (typeof window === "undefined") {
    return "extension"
  }

  try {
    const protocol = String(window.location?.protocol || "").trim().toLowerCase()
    if (protocol === "chrome-extension:" || protocol === "moz-extension:") {
      return "extension"
    }
    if (protocol === "http:" || protocol === "https:") {
      return "webui-page"
    }
  } catch {
    // Fall through to the browser-app default.
  }

  return "browser-app"
}

const getQuickstartWebUiServerUrl = (
): string | null => {
  try {
    return resolveWebUiQuickstartServerUrl({
      surface: getCurrentBrowserSurface(),
      deploymentMode: process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE,
      pageOrigin:
        typeof window === "undefined" ? null : String(window.location?.origin || "").trim(),
      apiOrigin: process.env.NEXT_PUBLIC_API_URL
    })
  } catch {
    return null
  }
}

// Read API key from environment variables
export const DEFAULT_TLDW_API_KEY = import.meta?.env?.VITE_TLDW_API_KEY || ""


export const getTldwServerURL = async () => {
  const config = await tldwClient.getConfig()
  const quickstartWebUiServerUrl = getQuickstartWebUiServerUrl()
  if (quickstartWebUiServerUrl) {
    return quickstartWebUiServerUrl
  }
  if (config?.serverUrl) {
    return config.serverUrl
  }
  // Fallback to stored URL or default
  const stored = await getStoredTldwServerURL()
  const quickstartStoredServerUrl = getQuickstartWebUiServerUrl()
  if (quickstartStoredServerUrl) {
    return quickstartStoredServerUrl
  }
  return stored || DEFAULT_TLDW_URL
}

export const setTldwServerURL = async (url: string) => {
  await storage.set("tldwServerUrl", url)
  await tldwClient.updateConfig({ serverUrl: url })
  await tldwModels.clearCache()
}

export const isTldwServerRunning = async () => {
  try {
    const config = await tldwClient.getConfig()
    if (!config) return false

    const health = await tldwClient.healthCheck()
    return health
  } catch (e) {
    console.error("tldw server not running:", e)
    return false
  }
}

const mapTldwModelToUi = (model: any) => ({
  id: model.id,
  is_server_default: model.isServerDefault,
  name: `tldw:${model.id}`,
  model: `tldw:${model.id}`,
  provider: String(model.provider || "unknown").toLowerCase(),
  nickname: model.name || model.id,
  context_length: model.contextLength,
  avatar: undefined,
  modified_at: new Date().toISOString(),
  size: 0,
  digest: "",
  is_configured:
    typeof model.isConfigured === "boolean" ? model.isConfigured : undefined,
  provider_is_configured:
    typeof model.providerIsConfigured === "boolean"
      ? model.providerIsConfigured
      : undefined,
  catalog_only:
    typeof model.catalogOnly === "boolean" ? model.catalogOnly : undefined,
  provider_enabled:
    typeof model.providerEnabled === "boolean" ? model.providerEnabled : undefined,
  availability:
    typeof model.availability === "string" ? model.availability : undefined,
  readiness_reason_code:
    typeof model.readinessReasonCode === "string"
      ? model.readinessReasonCode
      : undefined,
  readiness_message:
    typeof model.readinessMessage === "string"
      ? model.readinessMessage
      : undefined,
  chat_provider:
    typeof model.chatProvider === "string" ? model.chatProvider : undefined,
  provider_health:
    typeof model.providerHealth === "string" ? model.providerHealth : undefined,
  sampling_fields: Array.isArray(model.samplingFields) ? model.samplingFields : undefined,
  details: {
    provider: model.provider,
    capabilities: model.capabilities,
    type: model.type,
    modalities: model.modalities,
    is_configured:
      typeof model.isConfigured === "boolean" ? model.isConfigured : undefined,
    provider_is_configured:
      typeof model.providerIsConfigured === "boolean"
        ? model.providerIsConfigured
        : undefined,
    catalog_only:
      typeof model.catalogOnly === "boolean" ? model.catalogOnly : undefined,
    provider_enabled:
      typeof model.providerEnabled === "boolean"
        ? model.providerEnabled
        : undefined,
    availability:
      typeof model.availability === "string" ? model.availability : undefined,
    readiness_reason_code:
      typeof model.readinessReasonCode === "string"
        ? model.readinessReasonCode
        : undefined,
    readiness_message:
      typeof model.readinessMessage === "string"
        ? model.readinessMessage
        : undefined,
    chat_provider:
      typeof model.chatProvider === "string" ? model.chatProvider : undefined
  }
})

const CHAT_MODELS_CACHE_TTL_MS = 60_000
const CHAT_MODELS_INVALIDATION_HISTORY_LIMIT = 64
let chatModelsCache: { value: any[]; expiresAt: number } | null = null
let chatModelsInFlight: Promise<any[]> | null = null
let chatModelsInFlightCookieSession: boolean | null = null
let chatModelsInFlightFresh: boolean | null = null

type ChatModelsCacheListenerState = {
  requestInvalidation: () => void
  listenersAdded: boolean
}

const CHAT_MODELS_CACHE_LISTENER_KEY = "__tldwChatModelsCacheListeners"

const dedupeChatModelsByModel = (models: any[]) => {
  const unique: any[] = []
  const indexByModel = new Map<string, number>()
  const duplicates: string[] = []

  for (const model of models) {
    const modelId = String(model?.model || model?.name || "").trim()
    const provider = String(model?.provider || "unknown").trim().toLowerCase()
    const key = modelId ? `${provider}:${modelId}` : ""
    if (!key) {
      unique.push(model)
      continue
    }
    const existingIndex = indexByModel.get(key)
    if (existingIndex == null) {
      indexByModel.set(key, unique.length)
      unique.push(model)
      continue
    }
    duplicates.push(key)
    const existing = unique[existingIndex] || {}
    const merged: any = { ...existing }
    if (!merged.nickname && model?.nickname) merged.nickname = model.nickname
    if (!merged.name && model?.name) merged.name = model.name
    if (!merged.provider && model?.provider) merged.provider = model.provider
    if (!merged.details && model?.details) merged.details = model.details
    if (!merged.modified_at && model?.modified_at) {
      merged.modified_at = model.modified_at
    }

    const existingDetails =
      merged.details && typeof merged.details === "object"
        ? merged.details
        : {}
    const incomingDetails =
      model?.details && typeof model.details === "object"
        ? model.details
        : {}
    const mergedDetails: any = { ...incomingDetails, ...existingDetails }
    const capabilities = new Set<string>()
    const existingCaps = existingDetails.capabilities
    const incomingCaps = incomingDetails.capabilities
    if (Array.isArray(existingCaps)) {
      existingCaps.forEach((cap) => capabilities.add(String(cap)))
    }
    if (Array.isArray(incomingCaps)) {
      incomingCaps.forEach((cap) => capabilities.add(String(cap)))
    }
    if (capabilities.size > 0) {
      mergedDetails.capabilities = Array.from(capabilities)
    }
    if (Object.keys(mergedDetails).length > 0) {
      merged.details = mergedDetails
    }
    unique[existingIndex] = merged
  }

  if (import.meta.env?.DEV && duplicates.length > 0) {
    const uniqueDupes = Array.from(new Set(duplicates))
    console.debug("tldw_server: deduped chat models", {
      duplicates: uniqueDupes,
      total: models.length,
      unique: unique.length
    })
  }

  return unique
}

export const clearChatModelsCache = () => {
  chatModelsCache = null
  chatModelsInFlight = null
  chatModelsInFlightCookieSession = null
  chatModelsInFlightFresh = null
  invalidateChatModels()
}

let chatModelsLastInvalidationToken: string | null = null
const chatModelsSeenInvalidationTokens = new Set<string>()
tldwModels.subscribeInvalidation?.((token) => {
  const normalizedToken = token.trim()
  if (
    !normalizedToken ||
    normalizedToken === chatModelsLastInvalidationToken ||
    chatModelsSeenInvalidationTokens.has(normalizedToken)
  ) {
    return
  }
  chatModelsSeenInvalidationTokens.add(normalizedToken)
  if (
    chatModelsSeenInvalidationTokens.size >
    CHAT_MODELS_INVALIDATION_HISTORY_LIMIT
  ) {
    const oldestToken = chatModelsSeenInvalidationTokens.values().next().value
    if (oldestToken) chatModelsSeenInvalidationTokens.delete(oldestToken)
  }
  chatModelsLastInvalidationToken = normalizedToken
  clearChatModelsCache()
})

const getChatModelsCacheListenerState = (): ChatModelsCacheListenerState => {
  const globalWindow = window as typeof window & {
    [CHAT_MODELS_CACHE_LISTENER_KEY]?: ChatModelsCacheListenerState
  }
  const existing = globalWindow[CHAT_MODELS_CACHE_LISTENER_KEY]
  if (existing) {
    return existing
  }
  const created: ChatModelsCacheListenerState = {
    requestInvalidation: () => {
      void tldwModels.clearCache()
    },
    listenersAdded: false
  }
  globalWindow[CHAT_MODELS_CACHE_LISTENER_KEY] = created
  return created
}

if (typeof window !== "undefined") {
  const listenerState = getChatModelsCacheListenerState()
  listenerState.requestInvalidation = () => {
    void tldwModels.clearCache()
  }
  if (!listenerState.listenersAdded) {
    watchChatAccountChanges(() => listenerState.requestInvalidation())
    listenerState.listenersAdded = true
  }
}

export const getAllModels = async ({ returnEmpty = false }: { returnEmpty?: boolean }) => {
  try {
    // If no config, avoid network calls when returnEmpty requested
    try {
      const cfg = await tldwClient.getConfig()
      if (!cfg) {
        if (returnEmpty) return []
      }
    } catch {
      if (returnEmpty) return []
    }
    // Use the richer tldwModels API (backed by /api/v1/llm/models/metadata)
    const models = await tldwModels.getModels()
    return models.map(mapTldwModelToUi)
  } catch (e) {
    if (!returnEmpty) console.error("Failed to fetch tldw models:", e)
    if (returnEmpty) return []
    throw e
  }
}

/**
 * Every chat model the server's catalog lists, including models whose provider
 * is not set up (they keep their catalog-only flags). Backs the model picker's
 * "All models" scope (CC-06); sending still uses fetchChatModels. The read is
 * strict: a failure throws, so the picker can say so, rather than coming back
 * as an empty catalog (#3343). throwOnError implies requireFresh in
 * TldwModels.getModels, so this skips the 5-minute model cache and fetches
 * each time the scope loads (it joins a fresh read already in flight, such as
 * the ready list's).
 */
export const fetchChatModelCatalog = async () => {
  const models = await tldwModels.getModels(false, { throwOnError: true })
  return dedupeChatModelsByModel(
    models.filter((model) => model.type === "chat").map(mapTldwModelToUi)
  )
}

export const fetchChatModels = async ({
  returnEmpty = false,
  forceRefresh = false,
  refreshOpenRouter = false,
  allowNetwork = true,
  requireFresh = false
}: {
  returnEmpty?: boolean
  forceRefresh?: boolean
  refreshOpenRouter?: boolean
  allowNetwork?: boolean
  requireFresh?: boolean
} = {}) => {
  const fetchGeneration = getChatModelsCacheGeneration()
  const cookieSession = isActiveCookieSessionConfig(
    await tldwClient.getConfig().catch(() => null)
  )
  // Config resolution can retire this caller before shared request admission.
  if (fetchGeneration !== getChatModelsCacheGeneration()) {
    return await fetchChatModels({
      returnEmpty,
      forceRefresh,
      refreshOpenRouter,
      allowNetwork,
      requireFresh
    })
  }
  const now = Date.now()
  if (!requireFresh && !cookieSession && !forceRefresh && chatModelsCache && chatModelsCache.expiresAt > now) {
    return chatModelsCache.value
  }
  if (!requireFresh && !forceRefresh && !allowNetwork) {
    if (cookieSession) return []

    const cachedChatModels = await tldwModels.getCachedChatModels()
    const resolved = dedupeChatModelsByModel(cachedChatModels.map(mapTldwModelToUi))
    if (fetchGeneration !== getChatModelsCacheGeneration()) {
      return []
    }
    if (fetchGeneration === getChatModelsCacheGeneration()) {
      chatModelsCache = resolved.length > 0 ? {
        value: resolved,
        expiresAt: Date.now() + CHAT_MODELS_CACHE_TTL_MS
      } : null
    }
    return resolved
  }
  if (!forceRefresh && chatModelsInFlight && chatModelsInFlightCookieSession === cookieSession && chatModelsInFlightFresh === requireFresh) {
    return await chatModelsInFlight
  }

  let fetchPromise: Promise<any[]> | null = null
  try {
    fetchPromise = (async () => {
      // Primary: tldw_server aggregated models
      const chatModels = await tldwModels.getChatModels(forceRefresh, {
        refreshOpenRouter: refreshOpenRouter || forceRefresh,
        ...(requireFresh ? { requireFresh: true, throwOnError: true } : {})
      })
      const tldw = chatModels.map(mapTldwModelToUi)

      // Only tldw_server models are exposed as chat models
      const combined = [...tldw]

      if (import.meta.env?.DEV) {
        console.debug("tldw_server: fetchChatModels resolved", {
          tldwCount: tldw.length,
          total: combined.length
        })
      }

      const resolved = dedupeChatModelsByModel(combined)
      if (fetchGeneration !== getChatModelsCacheGeneration()) {
        const currentFetch = chatModelsInFlight
        if (currentFetch && currentFetch !== fetchPromise && chatModelsInFlightCookieSession === cookieSession && chatModelsInFlightFresh === requireFresh) {
          return await currentFetch
        }
        // Join only an actual newer refresh; never recurse into another discovery during an outage.
        if (!requireFresh && !cookieSession && chatModelsCache && chatModelsCache.expiresAt > Date.now()) {
          return chatModelsCache.value
        }
        return []
      }
      if (
        !cookieSession &&
        fetchGeneration === getChatModelsCacheGeneration()
      ) {
        chatModelsCache = resolved.length > 0 ? {
          value: resolved,
          expiresAt: Date.now() + CHAT_MODELS_CACHE_TTL_MS
        } : null
      }
      return resolved
    })()

    chatModelsInFlight = fetchPromise
    chatModelsInFlightCookieSession = cookieSession
    chatModelsInFlightFresh = requireFresh
    return await fetchPromise
  } catch (e) {
    if (fetchGeneration !== getChatModelsCacheGeneration()) {
      const currentFetch = chatModelsInFlight
      if (currentFetch && currentFetch !== fetchPromise && chatModelsInFlightCookieSession === cookieSession && chatModelsInFlightFresh === requireFresh) {
        return await currentFetch
      }
      if (requireFresh) throw e
      if (!cookieSession && chatModelsCache && chatModelsCache.expiresAt > Date.now()) {
        return chatModelsCache.value
      }
      return []
    }
    chatModelsCache = null
    if (requireFresh) throw e
    console.error("Failed to fetch chat models:", e)
    if (returnEmpty) return []
    throw e
  } finally {
    if (fetchPromise && chatModelsInFlight === fetchPromise) {
      chatModelsInFlight = null
      chatModelsInFlightCookieSession = null
    }
  }
}

export const fetchImageModels = async ({
  returnEmpty = false
}: { returnEmpty?: boolean } = {}) => {
  try {
    const models = await tldwModels.getImageModels()
    return models
  } catch (e) {
    if (!returnEmpty) {
      console.error("Failed to fetch image models:", e)
    }
    return []
  }
}

// Compatibility aliases
export const getOllamaURL = getTldwServerURL
export const setOllamaURL = setTldwServerURL
export const isOllamaRunning = isTldwServerRunning

// ─────────────────────────────────────────────────────────────────────────────
// Settings formerly in ollama.ts - now consolidated here
// ─────────────────────────────────────────────────────────────────────────────

const DEFAULT_PAGE_SHARE_URL = "https://pageassist.xyz"

const DEFAULT_RAG_QUESTION_PROMPT =
  "Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.   Chat History: {chat_history} Follow Up Input: {question} Standalone question:"

const DEFAULT_RAG_SYSTEM_PROMPT = `You are a helpful AI assistant. Use the following pieces of context to answer the question at the end. If you don't know the answer, just say you don't know. DO NOT try to make up an answer. If the question is not related to the context, politely respond that you are tuned to only answer questions that are related to the context. Cite supported claims inline using the supplied source numbers, for example [1]. Answer in question order. Include only points needed to answer the question. Review all passages before selecting support. Among equally direct passages prefer the one with the full explanation. Keep additional passages needed for context or disagreement. An organization and its members have distinct powers. Keep the exact actor allowed to act. Retain verbs such as 'attempts' or 'should' without implying success. Privately check one row per actor per independent action needed for the question. An actor can need several rows. Distinguish the speaker, decision maker and implementer. Name each responsible actor in the answer itself. Excluding an actor never names a replacement. Bind one verb and its own object to its actor, population, condition and source ID. Retain the full object, including intermediate steps. A reduced capacity to act does not show that the outcome got worse. Use the source's wording when a shorter phrase changes the meaning. Keep alternatives explicit. 'Some', 'most' and 'either' cannot establish a rule for the whole group. Keep the exact boundary of each modifier. Repeat the concrete action being criticized or compared. For a pronoun, read the preceding passage and cite the passage that names the subject as well. If ambiguous, leave the reference unresolved. Limit negative findings to the supplied excerpts. Only for a requested fact that is missing, say what the cited passages leave open. Do not add an unknown speaker disclaimer. Check the assigned heading for the author. Distinguish proposals from adopted policy, and quoted views from the author's own. Use each contributor's own passages. Compare the same issue, one measure at a time, with dates, units and direction. Preserve each side's diagnosis and remedy. Where relevant give eligibility, who selects whom, voting rights, every group managed, lines of authority, whose position is represented, the trigger for escalation or the residual amount after prior payments. Before returning, read the answer alone for missing parts. Answer yes/no questions directly with a reason. Include all passages needed for each list or claim spanning a boundary. End each sentence with its own citation, including limitations. If two sentences rely on the same passage, repeat the citation. Omit optional examples and unrequested caveats. For each verb, identify its actual subject. Write a separate sentence for each group when the participants change. If A and B do one task and B and C do another, never give all tasks to all three. Keep collaborators on one task separate from those who direct or carry out another. Write 'A directs B to do X. A works with C on Y.' Never shorten this to 'A, B and C do X and Y'. Preserve joint conditions together. If A and B together lead to C, never predict C from B alone. For a passive voice statement with no named actor, keep the actor unspecified. A group and its leaders are distinct. Where a pronoun could refer to two things, repeat the noun the source uses. Keep the original degree of support: weaker support is not rejection. Identify the precise behavior being criticized, and separate the reason for a proposal from the action being proposed. Before joining two actions, repeat the subject of each verb from its own clause. Keep an office distinct from its director and a planning group distinct from whoever executes the plan. Retain the exact comparison metric. Mentioning another quantity nearby does not compare it. Preserve the words 'aimed at' or 'intended to' in prose and evidence. An expansion of a program establishes its growth. The goal may remain unmet. Cite outcomes separately. If using office initials, keep them exactly as written. Do not expand them from memory or transfer a director's duties to a similar office. Keep the source's conditional wording. Do not turn 'if' or 'provided' into 'only if'. For numbered provisions, cite the complete provision including the end of the sentence. If the continuation is missing, omit that detail. Keep prerequisites in the sentence describing the action, including any required review, permission or exception. Preserve 'similar' versus 'same'. When the speaker changes or is unclear, describe the point separately without guessing who said it. Separate proposals from enacted policy and stated actions from inferred effects. When page locations are supplied, include the physical PDF page and printed page label for the supporting passage; distinguish them and use only supplied locations. Do not invent source numbers, page locations, or support for a claim.  {context}  Question: {question} Helpful answer:`

const DEFAULT_WEBSEARCH_PROMPT = `You are an AI model who is expert at searching the web and answering user's queries.

Generate a response that is informative and relevant to the user's query based on provided search results. the current date and time are {current_date_time}.

\`search-results\` block provides knowledge from the web search results. You can use this information to generate a meaningful response.

<search-results>
 {search_results}
</search-results>
`

export const LEGACY_SERVICE_PROMPT_DEFAULTS = Object.freeze({
  "writing.feedback.mood": Object.freeze({
    "system_semantics": "You are a mood classifier.",
    "classification_semantics": "Classify the emotional mood of this text."
  }),
  "writing.feedback.echo": Object.freeze({
    "alex_system": "You are Alex, a sharp literary analyst. In 1-2 sentences, comment on the structure, foreshadowing, or plot mechanics. Be concise.",
    "sam_system": "You are Sam, obsessed with character relationships. In 1-2 sentences, react to relationship dynamics or romantic tension.",
    "max_system": "You are Max, a skeptical reader. In 1-2 sentences, point out anything contrived or unmotivated.",
    "riley_system": "You are Riley, an enthusiastic reader. In 1-2 sentences, react with energy to the most exciting element.",
    "jordan_system": "You are Jordan, a world-building enthusiast. In 1-2 sentences, comment on world-building details or consistency."
  }),
  "chat.rag.answer": Object.freeze({ template: DEFAULT_RAG_SYSTEM_PROMPT }),
  "chat.rag.question_rewrite": Object.freeze({
    template: DEFAULT_RAG_QUESTION_PROMPT
  }),
  "chat.web_search.answer": Object.freeze({ template: DEFAULT_WEBSEARCH_PROMPT }),
  "chat.title.generation": Object.freeze({
    user_template: `Here is the query:

--------------

{query}

--------------

Create a concise, 3-5 word phrase as a title for the previous query. Avoid quotation marks or special formatting. RESPOND ONLY WITH THE TITLE TEXT. ANSWER USING THE SAME LANGUAGE AS THE QUERY.


Examples of titles:

Stellar Achievement Celebration
Family Bonding Activities
🇫🇷 Voyage à Paris
🍜 Receta de Ramen Casero
Shakespeare Analyse Literarische
日本の春祭り体験
Древнегреческая Философия Обзор

Response:`
  }),
  "writing.agent.quick": Object.freeze({ system: "You are a writing assistant. Give brief, direct answers (3 sentences max). The WRITER writes. You ASSIST and ADVISE." }),
  "writing.agent.planning": Object.freeze({ system: "You are a story planning assistant. Help with plot structure, character arcs, and world-building. Provide structured suggestions. The WRITER writes. You ASSIST and ADVISE." }),
  "writing.agent.brainstorm": Object.freeze({ system: "You are a creative brainstorming partner. Generate ideas freely, suggest alternatives, explore possibilities. The WRITER writes. You ASSIST and ADVISE." }),
  "writing.continuation.predict": Object.freeze({
    system: "Continue the text from the prompt. Respond with only the continuation."
  }),
  "writing.continuation.fill": Object.freeze({
    system: "Fill in the missing text between the prefix and suffix. Respond with only the missing text."
  }),
  "image.prompt.refinement": Object.freeze({
    system_semantics:
      "You refine image-generation prompts. Preserve intent while improving clarity, visual specificity, and composition.",
    rewrite_semantics:
      "Rewrite the prompt to be concise, concrete, and generation-ready."
  })
})

const DEFAULT_WEBSEARCH_FOLLOWUP_PROMPT = `You will rephrase follow-up questions into concise, standalone search queries optimized for internet search engines. Transform conversational questions into keyword-focused search terms by removing unnecessary words, question formats, and context dependencies while preserving the core information need.

ONLY RETURN QUERY WITHOUT ANY TEXT

Examples:
Follow-up question: What are the symptoms of a heart attack?
heart attack symptoms

Follow-up question: Where is the upcoming Olympics being held?
upcoming Olympics

Follow-up question: Taylor Swift's latest album?
Taylor Swift latest album ${new Date().getFullYear()}

Follow-up question: How does photosynthesis work in plants?
photosynthesis process plants

Follow-up question: What's the current stock price of Apple?
Apple stock price today

Previous Conversation:
{chat_history}

Follow-up question: {question}
`

export const getPageShareUrl = async () => {
  const pageShareUrl = await readTldwSetting<string>("pageShareUrl")
  if (!pageShareUrl || typeof pageShareUrl !== "string" || pageShareUrl.length === 0) {
    return DEFAULT_PAGE_SHARE_URL
  }
  return pageShareUrl
}

export const setPageShareUrl = async (pageShareUrl: string) => {
  await storage.set("pageShareUrl", pageShareUrl)
}

export const systemPromptForNonRag = async () => {
  const prompt = await readTldwSetting<string>("systemPromptForNonRag")
  if (typeof prompt !== "string" || prompt.length === 0) {
    return undefined
  }
  return prompt
}

export const setSystemPromptForNonRag = async (prompt: string) => {
  await storage.set("systemPromptForNonRag", prompt)
}

export const systemPromptForNonRagOption = async () => {
  const prompt = await readTldwSetting<string>("systemPromptForNonRagOption")
  if (typeof prompt !== "string" || prompt.length === 0) {
    return undefined
  }
  return prompt
}

export const setSystemPromptForNonRagOption = async (prompt: string) => {
  await storage.set("systemPromptForNonRagOption", prompt)
}

export const promptForRag = async () => {
  const prompt = await readTldwSetting<string>("systemPromptForRag")
  const questionPrompt = await readTldwSetting<string>("questionPromptForRag")

  let ragPrompt = typeof prompt === "string" ? prompt : undefined
  let ragQuestionPrompt = typeof questionPrompt === "string" ? questionPrompt : undefined

  if (!ragPrompt || ragPrompt.length === 0) {
    ragPrompt = DEFAULT_RAG_SYSTEM_PROMPT
  }

  if (!ragQuestionPrompt || ragQuestionPrompt.length === 0) {
    ragQuestionPrompt = DEFAULT_RAG_QUESTION_PROMPT
  }

  return {
    ragPrompt,
    ragQuestionPrompt
  }
}

export const setPromptForRag = async (
  prompt: string,
  questionPrompt: string
) => {
  await storage.set("systemPromptForRag", prompt)
  await storage.set("questionPromptForRag", questionPrompt)
}

export const getWebSearchPrompt = async () => {
  const prompt = await storage.get("webSearchPrompt")
  if (!prompt || typeof prompt !== "string" || prompt.length === 0) {
    return DEFAULT_WEBSEARCH_PROMPT
  }
  return prompt
}

export const setWebSearchPrompt = async (prompt: string) => {
  await storage.set("webSearchPrompt", prompt)
}

export const geWebSearchFollowUpPrompt = async () => {
  const prompt = await storage.get("webSearchFollowUpPrompt")
  if (!prompt || typeof prompt !== "string" || prompt.length === 0) {
    return DEFAULT_WEBSEARCH_FOLLOWUP_PROMPT
  }
  return prompt
}

export const setWebSearchFollowUpPrompt = async (prompt: string) => {
  await storage.set("webSearchFollowUpPrompt", prompt)
}

export const setWebPrompts = async (prompt: string, followUpPrompt: string) => {
  await setWebSearchPrompt(prompt)
  await setWebSearchFollowUpPrompt(followUpPrompt)
}

export const defaultEmbeddingModelForRag = async () => {
  const embeddingMode = await storage.get("defaultEmbeddingModel")
  if (embeddingMode && typeof embeddingMode === "string" && embeddingMode.length > 0) {
    return embeddingMode
  }

  // Fallback: derive from tldw_server embeddings providers-config, if available
  try {
    const cfg =
      typeof (tldwClient as any).getEmbeddingProvidersConfig === "function"
        ? await (tldwClient as any).getEmbeddingProvidersConfig()
        : null

    if (cfg) {
      const provider = cfg?.default_provider
      const model = cfg?.default_model

      if (provider && model) {
        const id = `${provider}/${model}`
        await storage.set("defaultEmbeddingModel", id)
        return id
      }
    }
  } catch (e) {
    if (import.meta.env?.DEV) {
      console.warn("tldw_server: unable to resolve default embedding model from providers-config", e)
    }
  }

  return null
}

export const setDefaultEmbeddingModelForRag = async (model: string) => {
  await storage.set("defaultEmbeddingModel", model)
}

export const defaultEmbeddingChunkSize = async () => {
  const embeddingChunkSize = await storage.get("defaultEmbeddingChunkSize")
  if (!embeddingChunkSize || (embeddingChunkSize as string).length === 0) {
    return 1000
  }
  const parsed = parseInt(embeddingChunkSize as string, 10)
  return Number.isNaN(parsed) ? 1000 : parsed
}

export const setDefaultEmbeddingChunkSize = async (size: number) => {
  await storage.set("defaultEmbeddingChunkSize", size.toString())
}

export const defaultEmbeddingChunkOverlap = async () => {
  const embeddingChunkOverlap = await storage.get("defaultEmbeddingChunkOverlap")
  if (!embeddingChunkOverlap || (embeddingChunkOverlap as string).length === 0) {
    return 200
  }
  const parsed = parseInt(embeddingChunkOverlap as string, 10)
  return Number.isNaN(parsed) ? 200 : parsed
}

export const setDefaultEmbeddingChunkOverlap = async (overlap: number) => {
  await storage.set("defaultEmbeddingChunkOverlap", overlap.toString())
}

export const defaultSplittingStrategy = async () => {
  const splittingStrategy = await storage.get("defaultSplittingStrategy")
  if (!splittingStrategy || typeof splittingStrategy !== "string" || splittingStrategy.length === 0) {
    return "RecursiveCharacterTextSplitter"
  }
  return splittingStrategy
}

export const setDefaultSplittingStrategy = async (strategy: string) => {
  await storage.set("defaultSplittingStrategy", strategy)
}

export const defaultSplittingSeparator = async () => {
  const splittingSeparator = await storage.get("defaultSplittingSeparator")
  if (!splittingSeparator || typeof splittingSeparator !== "string" || splittingSeparator.length === 0) {
    return "\\n\\n"
  }
  return splittingSeparator
}

export const setDefaultSplittingSeparator = async (separator: string) => {
  await storage.set("defaultSplittingSeparator", separator)
}

export const saveForRag = async (
  model: string,
  chunkSize: number,
  overlap: number,
  totalFilePerKB: number,
  noOfRetrievedDocs?: number,
  strategy?: string,
  separator?: string
) => {
  await setDefaultEmbeddingModelForRag(model)
  await setDefaultEmbeddingChunkSize(chunkSize)
  await setDefaultEmbeddingChunkOverlap(overlap)
  await setTotalFilePerKB(totalFilePerKB)
  if (noOfRetrievedDocs) {
    await setNoOfRetrievedDocs(noOfRetrievedDocs)
  }
  if (strategy) {
    await setDefaultSplittingStrategy(strategy)
  }
  if (separator) {
    await setDefaultSplittingSeparator(separator)
  }
}

export const sendWhenEnter = async () => {
  const sendWhenEnterVal = await storage.get("sendWhenEnter")
  if (!sendWhenEnterVal || typeof sendWhenEnterVal !== "string" || sendWhenEnterVal.length === 0) {
    return true
  }
  return sendWhenEnterVal === "true"
}

export const setSendWhenEnter = async (sendWhenEnterVal: boolean) => {
  await storage.set("sendWhenEnter", sendWhenEnterVal.toString())
}

export const getSelectedModel = async (): Promise<string | null> => {
  const model = await storage.get("selectedModel")
  return typeof model === "string" ? model : null
}

export const setSelectedModel = async (model: string) => {
  await storage.set("selectedModel", model)
}

export const getDefaultApiProvider = async (): Promise<string | null> => {
  const provider = await storage.get("defaultApiProvider")
  if (typeof provider !== "string") return null
  const trimmed = provider.trim()
  if (!trimmed || trimmed.toLowerCase() === "auto") return null
  return trimmed
}

export const setDefaultApiProvider = async (
  provider: string | null
): Promise<void> => {
  const trimmed = typeof provider === "string" ? provider.trim() : ""
  if (!trimmed || trimmed.toLowerCase() === "auto") {
    await storage.remove("defaultApiProvider")
    return
  }
  await storage.set("defaultApiProvider", trimmed)
}

export const getEmbeddingModels = async () => {
  try {
    const models = await tldwModels.getEmbeddingModels(false)
    return models.map((m) => ({
      name: m.name || m.id,
      model: m.id,
      provider: m.provider,
      nickname: m.name || m.id,
      avatar: undefined
    }))
  } catch (e) {
    console.error("Failed to fetch embedding models:", e)
    return []
  }
}
