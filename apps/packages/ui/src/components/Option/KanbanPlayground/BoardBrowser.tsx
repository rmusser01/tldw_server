import { useEffect, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Button } from "antd"
import { readHttpStatus } from "@/services/notification-lifecycle"
import type { BoardListResponse } from "@/types/kanban"
import { useKanbanScope } from "./KanbanScope"

export function useBoardPage(list: "active" | "archived" = "active", enabled = true) {
  const archive = list === "archived"
  const { api, key } = useKanbanScope()
  const [offset, setOffset] = useState(0)
  const [name, setName] = useState("")
  const [previous, setPrevious] = useState<BoardListResponse>()
  const limit = archive ? 50 : 100
  const listKey = archive ? "kanban-boards-archived" : "kanban-boards"
  const query = useQuery({
    queryKey: key(listKey, offset, name),
    queryFn: () =>
      api.listBoards({ offset, limit, name, includeArchived: archive, archivedOnly: archive }),
    enabled,
    staleTime: archive ? 15_000 : 60_000,
    retry: false
  })
  const status = readHttpStatus(query.error)
  const denied = status === 401 || status === 403
  const page = denied ? undefined : (query.data ?? previous)
  const pagination = page?.pagination
  const total = query.data?.pagination?.total

  // Restoring, archiving or deleting the last item can remove the current page.
  useEffect(() => {
    if (enabled && !denied && offset > 0 && total !== undefined && offset >= total) {
      setPrevious(undefined)
      setOffset(Math.max(0, Math.floor((total - 1) / limit) * limit))
    }
  }, [denied, enabled, limit, offset, total])

  function goTo(next: number) {
    setPrevious(page)
    setOffset(next)
  }

  function search(value: string) {
    setPrevious(undefined)
    setName(value.trim())
    setOffset(0)
  }

  return {
    archive,
    page,
    name,
    search,
    denied,
    error: query.error,
    loading: query.isLoading && !page,
    refetch: query.refetch,
    pagination,
    busy: query.isFetching,
    previousPage: () => goTo(Math.max(0, (pagination?.offset ?? 0) - limit)),
    nextPage: () => goTo((pagination?.offset ?? 0) + limit)
  }
}

export function BoardPageControls({ browser }: { browser: ReturnType<typeof useBoardPage> }) {
  const { archive, pagination, page, busy, previousPage, nextPage } = browser
  if (!pagination || pagination.total <= pagination.limit || !page?.boards.length) return null
  const label = archive ? "archived board" : "board"
  return (
    <nav
      aria-label={archive ? "Archived board pages" : "Board pages"}
      className="mb-3 flex flex-wrap items-center gap-2"
    >
      <span className="text-sm text-text-muted" role="status">
        {archive ? "Archived boards" : "Boards"} {pagination.offset + 1}–
        {pagination.offset + page.boards.length} of {pagination.total}
      </span>
      <Button
        size="small"
        aria-label={`Previous ${label} page`}
        disabled={busy || !pagination.offset}
        onClick={previousPage}
      >
        Previous
      </Button>
      <Button
        size="small"
        aria-label={`Next ${label} page`}
        disabled={busy || !pagination.has_more}
        onClick={nextPage}
      >
        Next
      </Button>
    </nav>
  )
}

export function BoardLoadError({
  error,
  subject,
  retry,
  back
}: {
  error: unknown
  subject: "boards" | "board" | "archived boards" | "archived board details"
  retry: () => void
  back?: () => void
}) {
  const status = readHttpStatus(error)
  const missing = status === 404 && subject === "board"
  const target = subject === "board" ? "this board" : subject
  let explanation = `Could not load ${target}.`
  if (status === 401) explanation = `Sign in to view ${target}.`
  if (status === 403) explanation = `Request access to view ${target}.`
  if (missing) explanation = "Board not found. It may have been deleted."
  return (
    <div className="mb-3 space-y-2">
      <p role="alert">{explanation}</p>
      <div className="flex gap-2">
        {!missing && <Button onClick={retry}>Retry loading {subject}</Button>}
        {back && <Button onClick={back}>Back to boards</Button>}
      </div>
    </div>
  )
}
