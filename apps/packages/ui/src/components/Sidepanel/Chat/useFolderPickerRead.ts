import React from "react"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import type { FolderOperation, useFolderStore } from "@/store/folder"

/** A picker cannot retry a snapshot that was refused for its captured account. */
export const useFolderPickerRead = ({ open, operation, isCurrent, refreshFromServer }: {
  open: boolean
  operation?: FolderOperation
  isCurrent: () => boolean
  refreshFromServer: ReturnType<typeof useFolderStore.getState>["refreshFromServer"]
}) => {
  const [refusal, setRefusal] = React.useState<{ operation: FolderOperation; error: Error } | null>(null)
  const scopeRefusal = refusal && refusal.operation === operation ? refusal.error : null
  const refresh = React.useCallback(async () => {
    if (!open || !isCurrent() || scopeRefusal) return
    const result = await refreshFromServer(operation)
    if (result === "scope-changed" && operation && isCurrent()) {
      setRefusal({ operation, error: createServicePromptScopeChangedError() })
    }
  }, [open, operation, isCurrent, refreshFromServer, scopeRefusal])

  React.useEffect(() => { void refresh() }, [refresh])
  return { refresh, scopeRefusal }
}
