import React from "react"
import { Button } from "@/components/Common/Button"
import type { WorkspaceProfile } from "@/services/tldw/domains/workspace-api"
import { WorkspaceMetadataFields } from "./WorkspaceMetadataFields"

type WorkspaceCreateDialogProps = {
  open: boolean
  profile: WorkspaceProfile
  submitting?: boolean
  error?: string | null
  onClose: () => void
  onSubmit: (
    name: string,
    profile: WorkspaceProfile,
    description: string
  ) => Promise<void> | void
}

const profileTitle: Record<WorkspaceProfile, string> = {
  research: "New Research Workspace",
  project: "New Project Workspace"
}

const profileDescription: Record<WorkspaceProfile, string> = {
  research: "Create a server-backed research workspace for sources, notes, and grounded QA.",
  project: "Create a Project Workspace shell. Root setup happens from the project panel."
}

export const WorkspaceCreateDialog = ({
  open,
  profile,
  submitting = false,
  error,
  onClose,
  onSubmit
}: WorkspaceCreateDialogProps) => {
  const [name, setName] = React.useState("")
  const [description, setDescription] = React.useState("")

  React.useEffect(() => {
    if (open) {
      setName("")
      setDescription("")
    }
  }, [open, profile])

  if (!open) return null

  const trimmedName = name.trim()

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="workspace-create-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
    >
      <form
        className="w-full max-w-md rounded-lg border border-border bg-bg p-4 shadow-xl"
        onSubmit={(event) => {
          event.preventDefault()
          if (!trimmedName || submitting) return
          void onSubmit(trimmedName, profile, description)
        }}
      >
        <div className="space-y-1">
          <h2 id="workspace-create-title" className="text-base font-semibold text-text">
            {profileTitle[profile]}
          </h2>
          <p className="text-sm text-text-muted">{profileDescription[profile]}</p>
        </div>

        <WorkspaceMetadataFields
          idPrefix="workspace-create"
          name={name}
          description={description}
          onNameChange={setName}
          onDescriptionChange={setDescription}
        />

        {error && <p className="mt-3 text-sm text-danger">{error}</p>}

        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose} disabled={submitting}>
            Cancel
          </Button>
          <Button
            variant="primary"
            htmlType="submit"
            disabled={!trimmedName}
            loading={submitting}
          >
            Create Workspace
          </Button>
        </div>
      </form>
    </div>
  )
}
