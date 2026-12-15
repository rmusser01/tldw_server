import React from "react"
import {
  tldwClient,
  type PersonalContextProposalItem,
  type PersonalContextSnapshotResponse,
  type WorkspaceInstructionsResponse
} from "@/services/tldw/TldwApiClient"

export interface UsePersonalContextInspectorOptions {
  enabled: boolean
  workspaceId?: string | null
}

export interface UsePersonalContextInspectorResult {
  snapshot: PersonalContextSnapshotResponse | null
  proposals: PersonalContextProposalItem[]
  workspaceInstructions: WorkspaceInstructionsResponse | null
  loading: boolean
  error: string | null
  refresh: () => Promise<void>
  toggleRuntime: (enabled: boolean) => Promise<void>
  reviewProposal: (
    proposalId: string,
    action: "accept" | "reject",
    editedPayload?: Record<string, unknown>
  ) => Promise<void>
}

export function usePersonalContextInspector({
  enabled,
  workspaceId
}: UsePersonalContextInspectorOptions): UsePersonalContextInspectorResult {
  const [snapshot, setSnapshot] =
    React.useState<PersonalContextSnapshotResponse | null>(null)
  const [proposals, setProposals] = React.useState<
    PersonalContextProposalItem[]
  >([])
  const [workspaceInstructions, setWorkspaceInstructions] =
    React.useState<WorkspaceInstructionsResponse | null>(null)
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)

  const normalizedWorkspaceId =
    typeof workspaceId === "string" && workspaceId.trim().length > 0
      ? workspaceId.trim()
      : null

  const refresh = React.useCallback(async () => {
    if (!enabled) return
    setLoading(true)
    setError(null)
    try {
      const [snapshotResult, proposalsResult, instructionsResult] =
        await Promise.allSettled([
          tldwClient.getPersonalContextSnapshot({
            workspaceId: normalizedWorkspaceId,
            limit: 20
          }),
          tldwClient.listPersonalContextProposals({
            state: "pending",
            limit: 20
          }),
          normalizedWorkspaceId
            ? tldwClient.getWorkspaceInstructions(normalizedWorkspaceId)
            : Promise.resolve(null)
        ])

      if (snapshotResult.status === "fulfilled") {
        setSnapshot(snapshotResult.value)
      } else {
        setSnapshot(null)
      }

      if (proposalsResult.status === "fulfilled") {
        setProposals(
          Array.isArray(proposalsResult.value?.items)
            ? proposalsResult.value.items
            : []
        )
      } else {
        setProposals([])
      }

      if (instructionsResult.status === "fulfilled") {
        setWorkspaceInstructions(instructionsResult.value)
      } else {
        setWorkspaceInstructions(null)
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load Personal Context"
      )
    } finally {
      setLoading(false)
    }
  }, [enabled, normalizedWorkspaceId])

  React.useEffect(() => {
    if (!enabled) return
    void refresh()
  }, [enabled, refresh])

  const toggleRuntime = React.useCallback(
    async (nextEnabled: boolean) => {
      setError(null)
      try {
        await tldwClient.updatePersonalContextRuntime(nextEnabled)
        await refresh()
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to update Personal Context runtime"
        )
      }
    },
    [refresh]
  )

  const reviewProposal = React.useCallback(
    async (
      proposalId: string,
      action: "accept" | "reject",
      editedPayload?: Record<string, unknown>
    ) => {
      setError(null)
      try {
        await tldwClient.reviewPersonalContextProposal(proposalId, {
          action,
          ...(editedPayload ? { payload: editedPayload } : {})
        })
        await refresh()
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to review Personal Context proposal"
        )
      }
    },
    [refresh]
  )

  return {
    snapshot,
    proposals,
    workspaceInstructions,
    loading,
    error,
    refresh,
    toggleRuntime,
    reviewProposal
  }
}
