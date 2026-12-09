/**
 * R01 Roleplay Persona Continuity & Impersonation Scoping (ADR-138).
 *
 * Ensures character/persona impersonation and tracked persona continuity stay
 * strictly scoped to explicit roleplay conversations and never contaminate
 * ordinary neutral chats.
 */

import type { AssistantSelection } from "@/types/assistant-selection"

export type RoleplayImpersonationMode =
  | "user"
  | "impersonate_character"
  | "custom_persona"

export type RoleplayImpersonationConfig = {
  mode: RoleplayImpersonationMode
  speakerName?: string | null
  personaId?: string | null
  systemHint?: string | null
}

export type RoleplayTurnIdentity = {
  mode: RoleplayImpersonationMode
  senderName: string
  impersonated: boolean
  personaId: string | null
}

/**
 * Return true only when impersonation/persona continuity is permitted for the
 * active conversation (explicit roleplay/character chat, never ordinary neutral chat).
 */
export const isRoleplayImpersonationScopedToConversation = (
  config: RoleplayImpersonationConfig | null | undefined,
  context: {
    isRoleplayChat: boolean
    characterId?: string | number | null
    assistantKind?: "character" | "persona" | null
  }
): boolean => {
  if (!config || config.mode === "user") return false
  if (!context.isRoleplayChat) return false
  return Boolean(
    context.characterId != null ||
      context.assistantKind === "character" ||
      context.assistantKind === "persona"
  )
}

/**
 * Resolve the effective sender identity for a turn. Ordinary neutral chats
 * always resolve to the default user identity regardless of stale drawer state.
 */
export const resolveRoleplayTurnSender = (
  config: RoleplayImpersonationConfig | null | undefined,
  context: {
    isRoleplayChat: boolean
    defaultUserName?: string
    characterName?: string | null
    characterId?: string | number | null
    assistantKind?: "character" | "persona" | null
  }
): RoleplayTurnIdentity => {
  const fallbackUser = (context.defaultUserName || "User").trim() || "User"
  if (!isRoleplayImpersonationScopedToConversation(config, context)) {
    return {
      mode: "user",
      senderName: fallbackUser,
      impersonated: false,
      personaId: null
    }
  }
  if (config?.mode === "impersonate_character") {
    const charName =
      (config.speakerName || context.characterName || "Character").trim() ||
      "Character"
    return {
      mode: "impersonate_character",
      senderName: charName,
      impersonated: true,
      personaId: config.personaId ?? null
    }
  }
  const personaName = (config?.speakerName || fallbackUser).trim() || fallbackUser
  return {
    mode: "custom_persona",
    senderName: personaName,
    impersonated: true,
    personaId: config?.personaId ?? null
  }
}

/**
 * Determine whether a tracked persona/character selection can resume continuity
 * on a saved conversation without falling back to an untrusted global default.
 */
export const canResumeTrackedPersonaContinuity = (
  selection: AssistantSelection | null | undefined,
  options: { isSavedConversation: boolean; hasExplicitBinding: boolean }
): boolean => {
  if (!selection) return false
  if (selection.kind === "character") return true
  if (selection.kind === "persona") {
    if (!options.isSavedConversation) return true
    return options.hasExplicitBinding || selection.metadata?.selectionMode === "overlay"
  }
  return false
}
