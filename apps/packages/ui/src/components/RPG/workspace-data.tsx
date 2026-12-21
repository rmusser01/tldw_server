import React from "react"
import {
  isCancelledError,
  useInfiniteQuery,
  useIsMutating,
  useMutation,
  useQuery,
  useQueryClient
} from "@tanstack/react-query"
import { Button } from "@/components/Common/Button"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { rpg, type RpgPage, type RpgSession } from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"

export const field =
  "mt-1 block min-h-10 w-full min-w-0 rounded-lg border border-border bg-surface px-3 py-2 text-sm text-text focus-visible:outline-2 focus-visible:outline-focus"
export const panel =
  "min-w-0 space-y-3 rounded-xl border border-border bg-surface p-4"
export const heading = "flex items-center gap-2 font-semibold text-text"

export function useRpgRead<T>(
  key: readonly unknown[],
  read: (signal: AbortSignal) => Promise<T>,
  enabled = true,
  keepPrevious = false,
  refetchInterval: number | false = false
) {
  // Appending events changes the session's head, never an existing window
  // or snapshot. Refresh failures, but let a new sequence/version load its own key.
  const fixedHistory = key[0] === "events" || key[0] === "snapshot"
  return useQuery<T>({
    queryKey: ["rpg", getAuthConnectionRevision(), ...key],
    staleTime: fixedHistory
      ? (query) => (query.state.status === "success" ? "static" : 0)
      : undefined,
    queryFn: ({ signal }) => read(signal),
    // A second observer (the briefing) must not retry a failed journal read.
    // Explicit retry and workspace refresh remain available.
    retryOnMount: key[0] !== "events",
    retry: false,
    gcTime: 0,
    refetchInterval,
    placeholderData: keepPrevious ? (previous) => previous : undefined,
    enabled
  })
}

/** Journal and briefing share the immutable 20-event page ending at this cursor. */
export function useEventWindow(sessionId: number, end: number, enabled = true) {
  const after = Math.max(0, end - 20)
  return useRpgRead(
    ["events", sessionId, end],
    (signal) => rpg.events(sessionId, after, end - after, signal),
    enabled && end > 0
  )
}

export function useRpgList<T>(
  key: readonly unknown[],
  read: (offset: number, signal: AbortSignal) => Promise<RpgPage<T>>
) {
  const query = useInfiniteQuery({
    queryKey: ["rpg", getAuthConnectionRevision(), ...key],
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) => read(pageParam, signal),
    getNextPageParam: (page, _pages, offset) => {
      const next = offset + page.items.length
      return page.items.length && next < page.total_count ? next : undefined
    },
    retry: false,
    gcTime: 0
  })
  return {
    ...query,
    items: query.data?.pages.flatMap((page) => page.items) ?? [],
    more: query.hasNextPage ? (
      <Button
        size="sm"
        variant="text"
        loading={query.isFetchingNextPage}
        onClick={() => void query.fetchNextPage()}
      >
        Load more
      </Button>
    ) : null
  }
}

type RefreshScope = "all" | "lists" | "review" | "reply" | "adventure"

export function useRpgRefresh() {
  const client = useQueryClient()
  const revision = getAuthConnectionRevision()
  return async (scope: RefreshScope = "all") => {
    const queryKey = ["rpg", revision]
    // Creation only changes the lists. Refreshing the departing form or
    // source session here starts reads that the next render will cancel.
    if (scope === "lists")
      return client.invalidateQueries({
        queryKey,
        predicate: ({ queryKey: [, , kind] }) =>
          kind === "campaigns" || kind === "sessions"
      })
    // A poll already in flight can return pre-write state. Let it settle, then
    // refresh that same active session without waiting for the next interval.
    const polls = client.getQueryCache().findAll({
      queryKey,
      type: "active",
      fetchStatus: "fetching",
      predicate: ({ queryKey: [, , kind] }) =>
        kind === "session" || kind === "shared"
    })
    await Promise.all([
      client.invalidateQueries({
        queryKey,
        predicate: (query) =>
          // A reply appends chat messages. Keep the owner head current for
          // concurrent changes without refetching unrelated navigation lists.
          (scope !== "reply" ||
            query.queryKey[2] === "session" ||
            query.queryKey[2] === "chat" ||
            query.queryKey[2] === "chat-messages") &&
          // Publishing changes the session, not its Media source. React may
          // still have a preview observer while the editor is closing.
          !(
            scope === "adventure" && query.queryKey[2] === "adventure-preview"
          ) &&
          !polls.includes(query) &&
          !(scope === "review" && query.queryKey[2] === "proposals")
      }),
      ...polls.map(async (poll) => {
        try {
          await poll.promise
        } catch (error) {
          // A network failure still needs a fresh read. Leaving the scope does not.
          if (isCancelledError(error)) return
        }
        // A null shared view means access was revoked.
        if (
          poll.state.data === null ||
          revision !== getAuthConnectionRevision()
        )
          return
        await client.refetchQueries(
          { type: "active", predicate: (query) => query === poll },
          // Concurrent writes during this poll share the same follow-up read.
          { cancelRefetch: false }
        )
      })
    ])
    // A review can close the panel. Use the refreshed count, since another
    // proposal may have arrived while the owner was deciding.
    if (scope === "review" && revision === getAuthConnectionRevision()) {
      await client.invalidateQueries({
        queryKey: [...queryKey, "proposals"],
        predicate: ({ queryKey: [, , , sessionId] }) =>
          client.getQueryData<RpgSession>([...queryKey, "session", sessionId])
            ?.pending_proposal_count !== 0
      })
    }
  }
}

function statusOf(error: unknown) {
  return error && typeof error === "object" && "status" in error
    ? Number(error.status)
    : undefined
}

export function ReadStatus({
  query,
  label
}: {
  query: { isPending: boolean; error: unknown; refetch: () => unknown }
  label: string
}) {
  if (query.error)
    return (
      <div role="alert" className="flex flex-wrap items-center gap-2 text-sm">
        {statusOf(query.error) === 403
          ? `You do not have permission to read ${label}.`
          : `Could not load ${label}.`}
        <Button
          size="sm"
          variant="outline"
          onClick={() => void query.refetch()}
        >
          Retry
        </Button>
      </div>
    )
  return query.isPending ? (
    <p role="status" className="text-text-muted">
      Loading {label}…
    </p>
  ) : null
}

// Owner panels write against the same event cursor. Keep sibling editors
// locked through the post-save refresh, scoped to this account and session.
export const OwnerSession = React.createContext<number | null>(null)

// Retain the original operation and idempotency key for an unconfirmed save.
// A fresh form submission after a rejected write gets a fresh key.
export function useRpgWrite({
  preserveRetryOnRefresh = false,
  refreshOnSuccess = "all"
}: {
  preserveRetryOnRefresh?: boolean
  refreshOnSuccess?: RefreshScope
} = {}) {
  const refresh = useRpgRefresh()
  const revision = getAuthConnectionRevision()
  const client = useQueryClient()
  const sessionId = React.useContext(OwnerSession)
  const mutationKey = ["rpg-write", revision, sessionId]
  const pending = useIsMutating({ mutationKey })
  const busy = sessionId !== null && pending > 0
  const mutation = useMutation({
    mutationKey,
    mutationFn: async (run: () => Promise<void>) => {
      if (revision !== getAuthConnectionRevision())
        throw new Error("Account changed")
      await run()
    },
    networkMode: "always",
    retry: false,
    gcTime: 0,
    onSuccess: () => refresh(refreshOnSuccess),
    onError: (error) => {
      if (statusOf(error) === 409) return refresh()
    }
  })
  const status = statusOf(mutation.error)
  const uncertain = mutation.isError && (!status || status >= 500)
  const save = <T,>(
    run: (key: string) => Promise<T>,
    onSaved?: (result: T) => void
  ) => {
    if (mutation.isPending || uncertain) return
    // A second handler can run before React has painted the disabled state.
    if (sessionId !== null && client.isMutating({ mutationKey })) return
    const key = newUuid()
    mutation.mutate(async () => {
      const result = await run(key)
      if (revision === getAuthConnectionRevision()) onSaved?.(result)
    })
  }
  const issue = mutation.isError ? (
    <div className="space-y-2 text-sm text-danger" role="alert">
      {uncertain ? (
        <>
          <p>
            Save unconfirmed. Retry the same request or refresh to check what
            was saved.
          </p>
          <Button
            disabled={busy}
            onClick={() => mutation.mutate(mutation.variables)}
          >
            Retry save
          </Button>
          <Button
            variant="ghost"
            onClick={() => {
              if (!preserveRetryOnRefresh) mutation.reset()
              void refresh()
            }}
          >
            Refresh
          </Button>
        </>
      ) : status === 409 ? (
        "The session or campaign changed. Review the refreshed details before trying again."
      ) : status === 403 ? (
        "You don’t have permission for this action."
      ) : (
        "The server rejected this change. Check your entries and try again."
      )}
    </div>
  ) : null
  return {
    save,
    issue,
    busy: busy || mutation.isPending || uncertain,
    clearError: mutation.reset
  }
}
