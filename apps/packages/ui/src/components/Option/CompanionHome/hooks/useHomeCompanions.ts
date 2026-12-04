import React from "react"

import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  detachBuddy,
  getBuddyAttachment,
  listBuddies,
  putBuddyAttachment,
  type BuddyAttachmentState,
  type BuddyProfile
} from "@/services/buddies"
import { useBuddyManagementStore } from "@/store/buddy-management"
import {
  loadCompanionRosterConfig,
  resolveOrderedCompanionRoster,
  saveCompanionRosterConfig,
  setGlobalDefaultPersona,
  togglePinnedPersona,
  type CatalogPersonaSummary,
  type CompanionRosterConfig,
  type HomeCompanionEntry,
  type WorkspacePersonaBinding
} from "@/store/companion-roster"

type UseHomeCompanionsArgs = {
  enabled: boolean
  scope?: string | null
  nudgeCountsByPersonaId?: Record<string, number>
}

export function useHomeCompanions({
  enabled,
  scope,
  nudgeCountsByPersonaId = {}
}: UseHomeCompanionsArgs) {
  const [catalog, setCatalog] = React.useState<CatalogPersonaSummary[]>([])
  const [workspaceBindings, setWorkspaceBindings] = React.useState<
    WorkspacePersonaBinding[]
  >([])
  const [buddies, setBuddies] = React.useState<BuddyProfile[]>([])
  const [attachmentState, setAttachmentState] =
    React.useState<BuddyAttachmentState | null>(null)
  const [loading, setLoading] = React.useState(false)
  const [busyPersonaId, setBusyPersonaId] = React.useState<string | null>(null)
  const [error, setError] = React.useState<string | null>(null)
  const [statusMessage, setStatusMessage] = React.useState<string | null>(null)
  const [refreshToken, setRefreshToken] = React.useState(0)

  const [config, setConfig] = React.useState<CompanionRosterConfig>(() =>
    loadCompanionRosterConfig(scope)
  )

  React.useEffect(() => {
    setConfig(loadCompanionRosterConfig(scope))
  }, [scope])

  React.useEffect(() => {
    if (!enabled) {
      setCatalog([])
      setWorkspaceBindings([])
      setBuddies([])
      setAttachmentState(null)
      setLoading(false)
      return
    }

    let cancelled = false
    setLoading(true)

    const load = async () => {
      const [catalogRes, workspacesRes, buddiesRes, attachmentRes] =
        await Promise.allSettled([
          typeof tldwClient.fetchWithAuth === "function"
            ? tldwClient
                .fetchWithAuth("/api/v1/persona/catalog", {
                  method: "GET",
                  suppressBackendUnavailableEvent: true
                })
                .then(async (res) => (res?.ok ? res.json() : []))
            : Promise.resolve([]),
          typeof tldwClient.listWorkspaces === "function"
            ? tldwClient.listWorkspaces()
            : Promise.resolve({ items: [] }),
          listBuddies(
            { limit: 50 },
            { suppressBackendUnavailableEvent: true }
          ),
          getBuddyAttachment({ suppressBackendUnavailableEvent: true })
        ])

      if (cancelled) return

      if (catalogRes.status === "fulfilled" && Array.isArray(catalogRes.value)) {
        const mapped: CatalogPersonaSummary[] = catalogRes.value
          .filter(
            (entry: unknown): entry is Record<string, unknown> =>
              Boolean(entry) && typeof entry === "object"
          )
          .map((entry) => ({
            id: String(entry.id ?? entry.slug ?? ""),
            name: String(entry.name ?? entry.title ?? entry.id ?? ""),
            description:
              typeof entry.description === "string" ? entry.description : null,
            avatar_url:
              typeof entry.avatar_url === "string" ? entry.avatar_url : null,
            slug: typeof entry.slug === "string" ? entry.slug : null
          }))
          .filter((entry) => entry.id.length > 0)
        setCatalog(mapped)
      }

      if (workspacesRes.status === "fulfilled" && workspacesRes.value) {
        const rawItems = Array.isArray(workspacesRes.value)
          ? workspacesRes.value
          : Array.isArray((workspacesRes.value as { items?: unknown[] }).items)
            ? (workspacesRes.value as { items: unknown[] }).items
            : []
        const bindings: WorkspacePersonaBinding[] = []
        for (const ws of rawItems) {
          if (!ws || typeof ws !== "object") continue
          const rec = ws as Record<string, unknown>
          const wsId = typeof rec.id === "string" ? rec.id : ""
          const wsName =
            typeof rec.name === "string" && rec.name.trim()
              ? rec.name.trim()
              : wsId
          const defaults = (rec.assistant_defaults ??
            rec.assistantDefaults ??
            rec.effective_assistant_default ??
            rec.effectiveAssistantDefault) as Record<string, unknown> | null | undefined
          const personaId =
            defaults &&
            (defaults.assistant_kind === "persona" ||
              defaults.assistantKind === "persona" ||
              defaults.kind === "persona")
              ? String(
                  defaults.assistant_id ??
                    defaults.assistantId ??
                    defaults.id ??
                    ""
                )
              : ""
          if (wsId && personaId) {
            bindings.push({
              workspaceId: wsId,
              workspaceName: wsName,
              personaId
            })
          }
        }
        setWorkspaceBindings(bindings)
      }

      if (buddiesRes.status === "fulfilled" && Array.isArray(buddiesRes.value?.buddies)) {
        setBuddies(buddiesRes.value.buddies)
      }

      if (attachmentRes.status === "fulfilled" && attachmentRes.value) {
        setAttachmentState(attachmentRes.value)
        useBuddyManagementStore
          .getState()
          .setAttached(Boolean(attachmentRes.value.attachment))
      }

      setLoading(false)
    }

    void load()
    return () => {
      cancelled = true
    }
  }, [enabled, refreshToken])

  const buddyProfileByPersonaId = React.useMemo(() => {
    const map: Record<string, string> = {}
    for (const buddy of buddies) {
      if (buddy.optional_persona_id && !map[buddy.optional_persona_id]) {
        map[buddy.optional_persona_id] = buddy.id
      }
    }
    return map
  }, [buddies])

  const activeBuddyProfile = React.useMemo(() => {
    const attachedId = attachmentState?.attachment?.buddy_id
    if (!attachedId) return null
    return buddies.find((b) => b.id === attachedId) ?? null
  }, [attachmentState?.attachment?.buddy_id, buddies])

  const activeFloatingBuddyPersonaId =
    activeBuddyProfile?.optional_persona_id ?? null

  const roster = React.useMemo(
    () =>
      resolveOrderedCompanionRoster({
        catalog,
        workspaceBindings,
        config,
        activeFloatingBuddyPersonaId,
        buddyProfileByPersonaId,
        nudgeCountsByPersonaId
      }),
    [
      activeFloatingBuddyPersonaId,
      buddyProfileByPersonaId,
      catalog,
      config,
      nudgeCountsByPersonaId,
      workspaceBindings
    ]
  )

  const setGlobalDefault = React.useCallback(
    (personaId: string) => {
      setError(null)
      const next = setGlobalDefaultPersona(config, personaId)
      setConfig(next)
      saveCompanionRosterConfig(scope, next)
      const matched = catalog.find((p) => p.id === personaId)
      setStatusMessage(
        matched
          ? `${matched.name} set as your global default Persona.`
          : "Updated global default Persona."
      )
    },
    [catalog, config, scope]
  )

  const togglePinned = React.useCallback(
    (personaId: string, roleLabel?: string) => {
      setError(null)
      const next = togglePinnedPersona(config, personaId, roleLabel)
      setConfig(next)
      saveCompanionRosterConfig(scope, next)
    },
    [config, scope]
  )

  const openBuddyManager = React.useCallback(() => {
    useBuddyManagementStore.getState().show()
  }, [])

  const toggleFloatingBuddy = React.useCallback(
    async (entry: HomeCompanionEntry) => {
      setError(null)
      setStatusMessage(null)
      setBusyPersonaId(entry.id)
      try {
        const currentVersion = attachmentState?.version ?? 0
        if (entry.isFloatingBuddy) {
          const nextState = await detachBuddy(currentVersion)
          setAttachmentState(nextState)
          useBuddyManagementStore.getState().setAttached(false)
          setStatusMessage(`Unpinned ${entry.name} from the floating Buddy slot.`)
          return
        }

        // Decision #2: Enforce max 1 active floating shell Buddy at a time via
        // the single "default" client_slot. If no Buddy profile exists yet for
        // this Persona, open the Buddy Management modal for artwork selection.
        const matchingBuddy =
          buddies.find((b) => b.optional_persona_id === entry.id) ?? null
        if (!matchingBuddy) {
          useBuddyManagementStore.getState().show(
            entry.boundWorkspaces[0]
              ? {
                  scope_type: "workspace",
                  scope_id: entry.boundWorkspaces[0].id
                }
              : null
          )
          setStatusMessage(
            `Select artwork in Buddy Manager to pin ${entry.name} as your floating Buddy.`
          )
          return
        }

        const scopeId =
          entry.boundWorkspaces[0]?.id ??
          attachmentState?.attachment?.scope_id ??
          "default"
        const nextState = await putBuddyAttachment({
          buddy_id: matchingBuddy.id,
          scope_type: "workspace",
          scope_id: scopeId,
          expected_version: currentVersion
        })
        setAttachmentState(nextState)
        useBuddyManagementStore.getState().setAttached(Boolean(nextState.attachment))
        setStatusMessage(
          `Pinned ${entry.name} as your active floating Buddy.`
        )
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not update floating Buddy assignment."
        )
      } finally {
        setBusyPersonaId(null)
      }
    },
    [attachmentState, buddies]
  )

  const refresh = React.useCallback(() => {
    setRefreshToken((v) => v + 1)
  }, [])

  return {
    roster,
    loading,
    busyPersonaId,
    error,
    clearError: () => setError(null),
    statusMessage,
    clearStatusMessage: () => setStatusMessage(null),
    activeBuddyName: activeBuddyProfile?.name ?? null,
    setGlobalDefault,
    togglePinned,
    toggleFloatingBuddy,
    openBuddyManager,
    refresh
  }
}
