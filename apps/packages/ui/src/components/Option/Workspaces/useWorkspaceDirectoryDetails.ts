import { useEffect, useRef, useState } from "react"
import { useTldwApiClient } from "@/hooks/useTldwApiClient"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import type { WorkspaceApiResponse, WorkspaceContextResponse } from "@/services/tldw/domains/workspace-api"

type Detail = { directory: AbortSignal; version: number; context: WorkspaceContextResponse | null }
const MAX_REQUESTS = 4

/** Fetch selected details, or scan the filtered candidates for their actual attention state. */
export function useWorkspaceDirectoryDetails(
  wanted: WorkspaceApiResponse[],
  directory: AbortSignal | null,
  requestScope: ServicePromptRequestScope | undefined
) {
  const api = useTldwApiClient()
  const [details, setDetails] = useState(new Map<string, Detail>())
  const pending = useRef(new Map<string, { controller: AbortController; version: number }>())

  useEffect(() => {
    const requests = pending.current
    const cancel = () => {
      for (const { controller } of requests.values()) controller.abort()
      requests.clear()
    }
    setDetails(new Map())
    directory?.addEventListener("abort", cancel)
    return () => {
      directory?.removeEventListener("abort", cancel)
      cancel()
    }
  }, [directory])

  useEffect(() => {
    if (!directory || directory.aborted || !requestScope) return
    const requests = pending.current
    const versions = new Map(wanted.map(({ id, version }) => [id, version]))
    for (const [id, request] of requests) {
      if (versions.get(id) !== request.version) {
        request.controller.abort()
        requests.delete(id)
      }
    }
    for (const { id, version } of wanted) {
      if (requests.size >= MAX_REQUESTS) break
      const cached = details.get(id)
      if (requests.has(id) || (cached?.directory === directory && cached.version === version)) continue
      const controller = new AbortController()
      requests.set(id, { controller, version })
      const finish = (context: WorkspaceContextResponse | null) => {
        if (controller.signal.aborted || directory.aborted) return
        requests.delete(id)
        setDetails(previous => new Map(previous).set(id, { directory, version, context }))
      }
      void api.getWorkspaceContext(id, { signal: controller.signal, requestScope }).then(
        context => finish(context?.workspace_id === id ? context : null),
        () => finish(null)
      )
    }
  }, [api, details, directory, requestScope, wanted])

  const retry = (ids: string[]) => setDetails(previous => {
    const next = new Map(previous)
    for (const id of ids) next.delete(id)
    return next
  })

  return { details, retry }
}
