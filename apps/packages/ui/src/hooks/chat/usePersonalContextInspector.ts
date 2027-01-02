import React from "react"
import { useTranslation } from "react-i18next"
import {
  describePersonalContextFailure,
  type PersonalContextFailure
} from "@/utils/server-error-message"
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
  ) => Promise<boolean>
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
  const { t } = useTranslation("common")
  const [failure, setFailure] = React.useState<PersonalContextFailure | null>(null)

  const normalizedWorkspaceId =
    typeof workspaceId === "string" && workspaceId.trim().length > 0
      ? workspaceId.trim()
      : null

  const refresh = React.useCallback(async () => {
    if (!enabled) return
    setLoading(true)
    setFailure(null)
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

      const errors = [snapshotResult, proposalsResult, instructionsResult]
        .filter((result): result is PromiseRejectedResult => result.status === "rejected")
        .map(result => result.reason)
      if (errors.length) setFailure({ action: "personalContextLoadFailed", errors })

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
      setFailure({ action: "personalContextLoadFailed", errors: [err] })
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
      setFailure(null)
      try {
        await tldwClient.updatePersonalContextRuntime(nextEnabled)
        await refresh()
      } catch (err) {
        setFailure({ action: "personalContextSettingUnconfirmed", errors: [err] })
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
      setFailure(null)
      try {
        await tldwClient.reviewPersonalContextProposal(proposalId, {
          action,
          ...(editedPayload ? { payload: editedPayload } : {})
        })
        await refresh()
        return true
      } catch (err) {
        setFailure({ action: "personalContextReviewUnconfirmed", errors: [err] })
        return false
      }
    },
    [refresh]
  )

  return {
    snapshot,
    proposals,
    workspaceInstructions,
    loading,
    error: failure ? describePersonalContextFailure(failure, t) : null,
    refresh,
    toggleRuntime,
    reviewProposal
  }
}
