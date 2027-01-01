import React from "react"
import { useIsConnected } from "@/hooks/useConnectionState"
import { usePersonalContextInspector } from "@/hooks/chat/usePersonalContextInspector"
import { useWorkspaceStore } from "@/store/workspace"
import { ContextStagingCard } from "@/components/Option/ChatWorkspace/ContextStagingCard"
import {
  formatStagedSourceInsertText,
  getReadyStagedMediaIds,
  stageWorkspaceSources
} from "@/components/Option/ChatWorkspace/staging"
import { PersonalContextInspectorSection } from "./PersonalContextInspectorSection"

export interface PlaygroundInspectorContextAddonsProps {
  active: boolean
  onApplyStagedMediaIds?: (mediaIds: number[]) => void
}

export const PlaygroundInspectorContextAddons: React.FC<
  PlaygroundInspectorContextAddonsProps
> = ({ active, onApplyStagedMediaIds }) => {
  const isConnected = useIsConnected()
  const workspaceId = useWorkspaceStore((state) => state.workspaceId)
  const workspaceName = useWorkspaceStore((state) => state.workspaceName)
  const sources = useWorkspaceStore((state) => state.sources)
  const selectedSourceIds = useWorkspaceStore((state) => state.selectedSourceIds)
  const setSelectedSourceIds = useWorkspaceStore(
    (state) => state.setSelectedSourceIds
  )

  const personalContext = usePersonalContextInspector({
    enabled: active && isConnected,
    workspaceId: workspaceId || null
  })

  const stagedSources = React.useMemo(() => {
    if (!Array.isArray(selectedSourceIds) || selectedSourceIds.length === 0) {
      return []
    }
    const selectedSet = new Set(selectedSourceIds)
    const selected = (sources || []).filter((src) => selectedSet.has(src.id))
    if (selected.length === 0) return []
    return stageWorkspaceSources(
      [],
      selected,
      workspaceName?.trim() || "Workspace"
    )
  }, [selectedSourceIds, sources, workspaceName])

  const handleClearStaged = React.useCallback(() => {
    setSelectedSourceIds([])
  }, [setSelectedSourceIds])

  const handleRemoveStaged = React.useCallback(
    (sourceId: string) => {
      setSelectedSourceIds(
        (selectedSourceIds || []).filter((id) => id !== sourceId)
      )
    },
    [selectedSourceIds, setSelectedSourceIds]
  )

  const handleInsertStaged = React.useCallback(() => {
    const text = formatStagedSourceInsertText(stagedSources)
    if (!text) return
    window.dispatchEvent(
      new CustomEvent("tldw:set-composer-message", {
        detail: { message: text, append: true, focus: true }
      })
    )
  }, [stagedSources])

  const handleSendStaged = React.useCallback(() => {
    const readyMediaIds = getReadyStagedMediaIds(stagedSources)
    if (readyMediaIds.length > 0 && onApplyStagedMediaIds) {
      onApplyStagedMediaIds(readyMediaIds)
    }
    handleInsertStaged()
  }, [handleInsertStaged, onApplyStagedMediaIds, stagedSources])

  return (
    <div className="space-y-3">
      {isConnected ? (
        <PersonalContextInspectorSection
          snapshot={personalContext.snapshot}
          proposals={personalContext.proposals}
          workspaceInstructions={personalContext.workspaceInstructions}
          loading={personalContext.loading}
          error={personalContext.error}
          onToggleRuntime={personalContext.toggleRuntime}
          onReviewProposal={personalContext.reviewProposal}
        />
      ) : null}

      {stagedSources.length > 0 ? (
        <ContextStagingCard
          sources={stagedSources}
          onClear={handleClearStaged}
          onInsert={handleInsertStaged}
          onSend={handleSendStaged}
          onRemoveSource={handleRemoveStaged}
        />
      ) : null}
    </div>
  )
}
