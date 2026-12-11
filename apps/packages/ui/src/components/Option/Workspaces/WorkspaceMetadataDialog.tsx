import React from "react"
import { Button } from "@/components/Common/Button"
import type { WorkspacePatchRequest } from "@/services/tldw/domains/workspace-api"
import { WorkspaceMetadataFields } from "./WorkspaceMetadataFields"
import type { WorkspaceManagerItem } from "./workspace-manager-models"

type WorkspaceMetadataDialogProps = {
  item: WorkspaceManagerItem | null
  descriptionDraft?: string
  submitting?: boolean
  error?: string | null
  onClose: () => void
  onSubmit: (
    item: WorkspaceManagerItem,
    changes: Pick<WorkspacePatchRequest, "name" | "description">
  ) => Promise<void> | void
}

export const WorkspaceMetadataDialog = ({
  item,
  descriptionDraft,
  submitting = false,
  error,
  onClose,
  onSubmit
}: WorkspaceMetadataDialogProps) => {
  const [name, setName] = React.useState("")
  const [description, setDescription] = React.useState("")

  React.useEffect(() => {
    setName(item?.name ?? "")
    setDescription(descriptionDraft ?? item?.description ?? "")
  }, [item, descriptionDraft])

  if (!item) return null

  const submittedName = name === item.name ? name : name.trim()
  const changes = {
    ...(submittedName !== item.name && { name: submittedName }),
    ...(description !== (item.description ?? "") && { description })
  }
  const canSave = Boolean(submittedName) && Object.keys(changes).length > 0

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="workspace-metadata-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
    >
      <form
        className="w-full max-w-md rounded-lg border border-border bg-bg p-4 shadow-xl"
        onSubmit={(event) => {
          event.preventDefault()
          if (!canSave || submitting) return
          void onSubmit(item, changes)
        }}
      >
        <h2 id="workspace-metadata-title" className="text-base font-semibold text-text">
          Edit Workspace
        </h2>

        <WorkspaceMetadataFields
          idPrefix="workspace-metadata"
          name={name}
          description={description}
          disabled={submitting}
          onNameChange={setName}
          onDescriptionChange={setDescription}
        />

        {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}

        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose} disabled={submitting}>
            Cancel
          </Button>
          <Button
            variant="primary"
            htmlType="submit"
            disabled={!canSave}
            loading={submitting}
          >
            Save metadata
          </Button>
        </div>
      </form>
    </div>
  )
}
