import { useId, useRef } from "react"
import { Pagination } from "@/components/Media/Pagination"
import type { RepoTreeNode } from "../providers/types"

const FILES_PER_PAGE = 50

type FileTreeProps = {
  disabled?: boolean
  files: RepoTreeNode[]
  page: number
  onPageChange: (page: number) => void
  selectedPaths: Set<string>
  onTogglePath: (path: string) => void
}

export function FileTree({
  files,
  page,
  onPageChange,
  selectedPaths,
  onTogglePath,
  disabled
}: FileTreeProps) {
  const listRef = useRef<HTMLUListElement>(null)
  const headingId = useId()
  if (files.length === 0) {
    return <p className="text-sm text-text-subtle">No files loaded.</p>
  }
  const start = (page - 1) * FILES_PER_PAGE
  const visibleFiles = files.slice(start, start + FILES_PER_PAGE)

  return (
    <section className="space-y-2">
      <h3 id={headingId} className="text-sm font-semibold">
        File Tree
      </h3>
      {files.length > FILES_PER_PAGE && (
        <Pagination
          currentPage={page}
          totalPages={Math.ceil(files.length / FILES_PER_PAGE)}
          totalItems={files.length}
          itemsPerPage={FILES_PER_PAGE}
          currentItemsCount={visibleFiles.length}
          onPageChange={(nextPage) => {
            onPageChange(nextPage)
            const list = listRef.current
            if (list) {
              list.scrollTop = 0
              list.focus()
            }
          }}
        />
      )}
      <ul
        ref={listRef}
        tabIndex={-1}
        aria-labelledby={headingId}
        className="max-h-64 space-y-1 overflow-auto rounded border p-2"
      >
        {visibleFiles.map((node) => (
          <li key={node.path} className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              disabled={disabled}
              checked={selectedPaths.has(node.path)}
              onChange={() => onTogglePath(node.path)}
              aria-label={`Select ${node.path}`}
            />
            <span className="truncate">{node.path}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}
