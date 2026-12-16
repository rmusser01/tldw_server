import { useEffect, useRef, useState } from "react"
import type { OwnedWorkspaceDirectoryDetails } from "@/services/owned-workspace-opening"
import type { WorkspaceApiResponse } from "@/services/tldw/domains/workspace-api"

type Detail = { directory: AbortSignal; version: number; context: OwnedWorkspaceDirectoryDetails | null; error?: unknown }
const MAX_REQUESTS = 4

/** Fetch selected details, or scan the filtered candidates for their actual attention state. */
export function useWorkspaceDirectoryDetails(
  wanted: WorkspaceApiResponse[],
  directory: AbortSignal | null,
  getContext?: (id: string, options: { signal: AbortSignal }) => Promise<OwnedWorkspaceDirectoryDetails>
) {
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
    if (!getContext || !directory || directory.aborted) return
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
      const finish = (context: OwnedWorkspaceDirectoryDetails | null, error?: unknown) => {
        if (controller.signal.aborted || directory.aborted) return
        requests.delete(id)
        setDetails(previous => new Map(previous).set(id, { directory, version, context, error }))
      }
      void getContext(id, { signal: controller.signal }).then(
        context => finish(context),
        error => finish(null, error)
      )
    }
  }, [getContext, details, directory, wanted])

  const retry = (ids: string[]) => setDetails(previous => {
    const next = new Map(previous)
    for (const id of ids) next.delete(id)
    return next
  })

  return { details, retry }
}
