export type PinnedPersonaConfig = {
  personaId: string
  roleLabel?: string
}

export type CompanionRosterConfig = {
  globalDefaultPersonaId: string | null
  pinnedPersonas: PinnedPersonaConfig[]
}

export type CatalogPersonaSummary = {
  id: string
  name: string
  description?: string | null
  avatar_url?: string | null
  slug?: string | null
}

export type WorkspacePersonaBinding = {
  workspaceId: string
  workspaceName: string
  personaId: string
}

export type HomeCompanionEntry = {
  id: string
  name: string
  description: string | null
  avatarUrl: string | null
  isGlobalDefault: boolean
  isPinned: boolean
  roleLabel: string | null
  boundWorkspaces: Array<{ id: string; name: string }>
  isFloatingBuddy: boolean
  buddyProfileId: string | null
  nudgeCount: number
}

export type OrderedCompanionRoster = {
  allEntries: HomeCompanionEntry[]
  visibleEntries: HomeCompanionEntry[]
  totalCount: number
  overflowCount: number
  globalDefault: HomeCompanionEntry | null
  floatingBuddyEntry: HomeCompanionEntry | null
}

export const MAX_VISIBLE_HOME_COMPANIONS = 4

const STORAGE_KEY_PREFIX = "tldw:companion-roster:"

const DEFAULT_CONFIG: CompanionRosterConfig = {
  globalDefaultPersonaId: null,
  pinnedPersonas: []
}

const getStorageKey = (scope?: string | null): string =>
  `${STORAGE_KEY_PREFIX}${scope?.trim() || "default"}`

const sanitizeConfig = (value: unknown): CompanionRosterConfig => {
  if (!value || typeof value !== "object") {
    return { ...DEFAULT_CONFIG, pinnedPersonas: [] }
  }
  const record = value as Partial<CompanionRosterConfig>
  const globalDefaultPersonaId =
    typeof record.globalDefaultPersonaId === "string" &&
    record.globalDefaultPersonaId.trim().length > 0
      ? record.globalDefaultPersonaId.trim()
      : null
  const seen = new Set<string>()
  const pinnedPersonas: PinnedPersonaConfig[] = []
  if (Array.isArray(record.pinnedPersonas)) {
    for (const entry of record.pinnedPersonas) {
      if (!entry || typeof entry !== "object") continue
      const personaId =
        typeof entry.personaId === "string" ? entry.personaId.trim() : ""
      if (!personaId || seen.has(personaId)) continue
      seen.add(personaId)
      const roleLabel =
        typeof entry.roleLabel === "string" && entry.roleLabel.trim().length > 0
          ? entry.roleLabel.trim()
          : undefined
      pinnedPersonas.push(roleLabel ? { personaId, roleLabel } : { personaId })
    }
  }
  return { globalDefaultPersonaId, pinnedPersonas }
}

export const loadCompanionRosterConfig = (
  scope?: string | null
): CompanionRosterConfig => {
  if (typeof window === "undefined") {
    return { ...DEFAULT_CONFIG, pinnedPersonas: [] }
  }
  try {
    const raw = window.localStorage.getItem(getStorageKey(scope))
    return sanitizeConfig(raw ? JSON.parse(raw) : null)
  } catch {
    return { ...DEFAULT_CONFIG, pinnedPersonas: [] }
  }
}

export const saveCompanionRosterConfig = (
  scope: string | null | undefined,
  config: CompanionRosterConfig
): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(
      getStorageKey(scope),
      JSON.stringify(sanitizeConfig(config))
    )
  } catch {
    // Best-effort local persistence
  }
}

export const setGlobalDefaultPersona = (
  config: CompanionRosterConfig,
  personaId: string
): CompanionRosterConfig => ({
  ...config,
  globalDefaultPersonaId: personaId.trim() || null
})

export const togglePinnedPersona = (
  config: CompanionRosterConfig,
  personaId: string,
  roleLabel?: string
): CompanionRosterConfig => {
  const normalized = personaId.trim()
  if (!normalized) return config
  const exists = config.pinnedPersonas.some((p) => p.personaId === normalized)
  if (exists) {
    return {
      ...config,
      pinnedPersonas: config.pinnedPersonas.filter((p) => p.personaId !== normalized)
    }
  }
  return {
    ...config,
    pinnedPersonas: [
      ...config.pinnedPersonas,
      roleLabel?.trim()
        ? { personaId: normalized, roleLabel: roleLabel.trim() }
        : { personaId: normalized }
    ]
  }
}

export const resolveOrderedCompanionRoster = (args: {
  catalog: CatalogPersonaSummary[]
  workspaceBindings: WorkspacePersonaBinding[]
  config: CompanionRosterConfig
  activeFloatingBuddyPersonaId: string | null
  buddyProfileByPersonaId?: Record<string, string>
  nudgeCountsByPersonaId?: Record<string, number>
  maxVisible?: number
}): OrderedCompanionRoster => {
  const {
    catalog,
    workspaceBindings,
    config,
    activeFloatingBuddyPersonaId,
    buddyProfileByPersonaId = {},
    nudgeCountsByPersonaId = {},
    maxVisible = MAX_VISIBLE_HOME_COMPANIONS
  } = args

  const bindingsByPersona = new Map<string, Array<{ id: string; name: string }>>()
  for (const binding of workspaceBindings) {
    const list = bindingsByPersona.get(binding.personaId) ?? []
    if (!list.some((w) => w.id === binding.workspaceId)) {
      list.push({ id: binding.workspaceId, name: binding.workspaceName })
    }
    bindingsByPersona.set(binding.personaId, list)
  }

  const pinnedMap = new Map<string, { index: number; roleLabel: string | null }>()
  config.pinnedPersonas.forEach((p, index) => {
    pinnedMap.set(p.personaId, { index, roleLabel: p.roleLabel ?? null })
  })

  const effectiveDefaultId =
    (config.globalDefaultPersonaId &&
      catalog.some((p) => p.id === config.globalDefaultPersonaId)
      ? config.globalDefaultPersonaId
      : catalog[0]?.id) ?? null

  const entries: HomeCompanionEntry[] = catalog.map((persona) => {
    const pinnedInfo = pinnedMap.get(persona.id)
    const boundWorkspaces = bindingsByPersona.get(persona.id) ?? []
    return {
      id: persona.id,
      name: persona.name || persona.id,
      description: persona.description?.trim() || null,
      avatarUrl: persona.avatar_url ?? null,
      isGlobalDefault: persona.id === effectiveDefaultId,
      isPinned: Boolean(pinnedInfo),
      roleLabel: pinnedInfo?.roleLabel ?? null,
      boundWorkspaces,
      isFloatingBuddy:
        Boolean(activeFloatingBuddyPersonaId) &&
        persona.id === activeFloatingBuddyPersonaId,
      buddyProfileId: buddyProfileByPersonaId[persona.id] ?? null,
      nudgeCount: nudgeCountsByPersonaId[persona.id] ?? 0
    }
  })

  const rankOf = (entry: HomeCompanionEntry): number => {
    if (entry.isGlobalDefault) return 0
    if (entry.isFloatingBuddy) return 1
    if (entry.isPinned) return 2
    if (entry.boundWorkspaces.length > 0) return 3
    return 4
  }

  const ordered = [...entries].sort((a, b) => {
    const rankDelta = rankOf(a) - rankOf(b)
    if (rankDelta !== 0) return rankDelta
    if (a.isPinned && b.isPinned) {
      return (
        (pinnedMap.get(a.id)?.index ?? 0) - (pinnedMap.get(b.id)?.index ?? 0)
      )
    }
    return a.name.localeCompare(b.name)
  })

  const visibleEntries = ordered.slice(0, maxVisible)
  return {
    allEntries: ordered,
    visibleEntries,
    totalCount: ordered.length,
    overflowCount: Math.max(0, ordered.length - visibleEntries.length),
    globalDefault: ordered.find((entry) => entry.isGlobalDefault) ?? null,
    floatingBuddyEntry: ordered.find((entry) => entry.isFloatingBuddy) ?? null
  }
}
