import React from "react"

export interface SourceFolderMembershipOption {
  id: string
  name: string
  depth: number
}

interface SourceFolderMembershipMenuProps {
  sourceTitle: string
  folderOptions: SourceFolderMembershipOption[]
  selectedFolderIds: string[]
  onChange: (folderIds: string[]) => void
}

export const SourceFolderMembershipMenu: React.FC<
  SourceFolderMembershipMenuProps
> = ({ sourceTitle, folderOptions, selectedFolderIds, onChange }) => {
  const [open, setOpen] = React.useState(false)
  const containerRef = React.useRef<HTMLDivElement>(null)
  const triggerRef = React.useRef<HTMLButtonElement>(null)

  React.useEffect(() => {
    if (!open) return
    const handlePointerDown = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false)
      }
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        setOpen(false)
        triggerRef.current?.focus()
      }
    }
    document.addEventListener("mousedown", handlePointerDown)
    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("mousedown", handlePointerDown)
      document.removeEventListener("keydown", handleKeyDown)
    }
  }, [open])

  if (folderOptions.length === 0) {
    return null
  }

  return (
    <div ref={containerRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Add ${sourceTitle} to folders`}
        className="rounded border border-border bg-surface px-2 py-1 text-[11px] text-text-muted transition hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        onClick={() => setOpen((current) => !current)}
      >
        Folders
      </button>

      {open && (
        <div
          role="menu"
          aria-label={`Folders for ${sourceTitle}`}
          className="absolute right-0 z-20 mt-1 min-w-[180px] rounded-md border border-border bg-surface p-2 shadow-lg"
        >
          <div className="space-y-1">
            {folderOptions.map((folder) => {
              const isSelected = selectedFolderIds.includes(folder.id)
              return (
                <button
                  key={folder.id}
                  type="button"
                  role="menuitemcheckbox"
                  aria-checked={isSelected}
                  onClick={() => {
                    const nextFolderIds = isSelected
                      ? selectedFolderIds.filter((folderId) => folderId !== folder.id)
                      : [...selectedFolderIds, folder.id]
                    onChange(nextFolderIds)
                  }}
                  className="flex w-full items-center gap-2 rounded px-2 py-1 text-left text-xs text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  style={{ paddingLeft: `${folder.depth * 12 + 8}px` }}
                >
                  <span
                    aria-hidden="true"
                    className={`inline-flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded border text-[10px] ${
                      isSelected
                        ? "border-primary bg-primary text-white"
                        : "border-border bg-surface"
                    }`}
                  >
                    {isSelected ? "✓" : ""}
                  </span>
                  <span className="truncate">{folder.name}</span>
                </button>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
