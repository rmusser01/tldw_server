import React from "react"

type WorkspaceMetadataFieldsProps = {
  idPrefix: string
  name: string
  description: string
  disabled: boolean
  onNameChange: (value: string) => void
  onDescriptionChange: (value: string) => void
}

const fieldClass = [
  "mt-1 w-full rounded-md border border-border bg-surface",
  "px-3 py-2 text-sm text-text outline-none",
  "focus:border-primary focus:ring-2 focus:ring-primary/20"
].join(" ")

export const WorkspaceMetadataFields = ({
  idPrefix,
  name,
  description,
  disabled,
  onNameChange,
  onDescriptionChange
}: WorkspaceMetadataFieldsProps) => (
  <>
    <label className="mt-4 block text-sm font-medium text-text" htmlFor={`${idPrefix}-name`}>
      Workspace name
    </label>
    <input
      id={`${idPrefix}-name`}
      className={fieldClass}
      value={name}
      disabled={disabled}
      onChange={(event) => onNameChange(event.target.value)}
      autoFocus
    />
    <label className="mt-4 block text-sm font-medium text-text" htmlFor={`${idPrefix}-description`}>
      Description (optional)
    </label>
    <textarea
      id={`${idPrefix}-description`}
      className={fieldClass}
      rows={3}
      value={description}
      disabled={disabled}
      onChange={(event) => onDescriptionChange(event.target.value)}
    />
  </>
)
