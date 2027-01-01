import React from "react"
import { cancelChatMacroRun } from "@/services/chat-macros"
import {
  MacroStatusCard,
  type ChatMacroStatusMetadata
} from "@/components/Option/ChatWorkspace/MacroStatusCard"
import { MacroRunDetailDrawer } from "@/components/Option/ChatWorkspace/MacroRunDetailDrawer"

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const optionalString = (value: unknown): string | null =>
  typeof value === "string" && value.trim().length > 0 ? value.trim() : null

const optionalNumber = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null

export const extractChatMacroMetadata = (
  metadataExtra: unknown
): ChatMacroStatusMetadata | null => {
  if (!isRecord(metadataExtra) || !isRecord(metadataExtra.chat_macro)) {
    return null
  }
  const raw = metadataExtra.chat_macro
  const runId = optionalString(raw.run_id)
  const status = optionalString(raw.status)
  if (!runId || !status) return null
  return {
    run_id: runId,
    name: optionalString(raw.name),
    command: optionalString(raw.command),
    status,
    detail_url: optionalString(raw.detail_url),
    output_profile: optionalString(raw.output_profile),
    branch_count: optionalNumber(raw.branch_count)
  }
}

export interface PlaygroundMessageMacroAddonProps {
  metadataExtra?: unknown
  onOpenDetail: (runId: string) => void
}

export const PlaygroundMessageMacroAddon: React.FC<
  PlaygroundMessageMacroAddonProps
> = ({ metadataExtra, onOpenDetail }) => {
  const metadata = React.useMemo(
    () => extractChatMacroMetadata(metadataExtra),
    [metadataExtra]
  )
  const [cancelledStatus, setCancelledStatus] = React.useState<string | null>(
    null
  )

  if (!metadata) return null

  const effectiveMetadata = cancelledStatus
    ? { ...metadata, status: cancelledStatus }
    : metadata

  return (
    <div className="mt-2 px-1" data-testid={`playground-macro-card-${metadata.run_id}`}>
      <MacroStatusCard
        metadata={effectiveMetadata}
        onOpenDetail={onOpenDetail}
        onCancel={(runId) => {
          void cancelChatMacroRun(runId)
            .then((res) => {
              if (res.ok) setCancelledStatus("cancelled")
            })
            .catch(() => null)
        }}
      />
    </div>
  )
}

export { MacroRunDetailDrawer }
