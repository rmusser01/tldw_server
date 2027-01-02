import {
  NOTES_GRAPH_SEMANTIC_MAX_TOP_K,
  type NotesGraphEdge,
  type NotesGraphEdgeType,
  type NotesGraphNode,
  type NotesGraphResponse,
  NotesGraphSuggestionClientError,
  createSemanticManualLink,
  fetchNotesGraph
} from "@/services/note-graph-suggestions"
import {
  type InfiniteData,
  type QueryKey,
  isCancelledError,
  useInfiniteQuery,
  useIsFetching,
  useQueryClient
} from "@tanstack/react-query"
import * as React from "react"

import { NOTES_GRAPH_LIBRARY_REQUEST, type NotesGraphLayout } from "../notes-graph-view"
import { normalizeGraphNoteId } from "../notes-manager-utils"
import { useNotesSemanticIndex } from "./useNotesSemanticIndex"

const ORDINARY_EDGE_TYPES: NotesGraphEdgeType[] = [
  "manual",
  "wikilink",
  "backlink",
  "tag_membership",
  "source_membership"
]
const DEFAULT_SEMANTIC_THRESHOLD = 0.75
const DEFAULT_SEMANTIC_TOP_K = 10

const boundSemanticThreshold = (value: number): number =>
  Math.min(1, Math.max(0, value))

const boundSemanticTopK = (value: number, maxTopK: number): number =>
  Math.min(maxTopK, Math.max(1, Math.trunc(value)))

export const notesGraphWorkspaceQueryKey = ["notes-graph-workspace"] as const

export type { NotesGraphLayout } from "../notes-graph-view"

/** The Updated filter's windows, in days back from when one is picked (#3558). */
export const NOTES_GRAPH_RECENCY_DAYS = {
  week: 7,
  month: 30,
  quarter: 90,
  year: 365
} as const

export type NotesGraphRecency = keyof typeof NOTES_GRAPH_RECENCY_DAYS

const DAY_MS = 24 * 60 * 60 * 1000

/** Thrown for a windowed request that an older server answered unfiltered. */
class NotesGraphRecencyUnsupportedError extends Error {
  constructor() {
    super("This server does not filter the Notes graph by time.")
    this.name = "NotesGraphRecencyUnsupportedError"
  }
}

export type UseNotesGraphWorkspaceOptions = {
  authorityScope: string | null
  enabled: boolean
  isOnline: boolean
  initialFocusNoteId: string | null
  datasetId?: string
  radius?: 1 | 2
  maxNodes?: number
  maxEdges?: number
  semanticManagementEnabled?: boolean
}

type NavigationState = {
  inputIdentity: string
  focusNoteId: string | null
  scope: "focused" | "all"
  /** A tag that narrows the All-notes graph; null in the focused scope. */
  tag: string | null
  /**
   * An Updated window that narrows the All-notes graph (#3558); null in the
   * focused scope. Its start is fixed when it is picked, so the request and
   * its cache key stay stable until the reader picks again.
   */
  recency: { preset: NotesGraphRecency; start: string } | null
}

type GraphInfiniteData = InfiniteData<NotesGraphResponse, string | undefined>

const mergeById = <T extends { id: string }>(
  pages: T[][],
  limit: number
): T[] => {
  const merged = new Map<string, T>()
  pages.forEach((items) => {
    items.forEach((item) => merged.set(item.id, item))
  })
  return Array.from(merged.values()).slice(0, limit)
}

const aggregatePages = (
  data: GraphInfiniteData | undefined
): NotesGraphResponse | null => {
  const pages = data?.pages
  if (!pages?.length) return null
  const first = pages[0]
  const last = pages[pages.length - 1]
  const nodes = mergeById<NotesGraphNode>(
    pages.map((page) => page.nodes),
    first.limits.max_nodes
  )
  const nodeIds = new Set(nodes.map((node) => node.id))
  return {
    ...first,
    nodes,
    edges: mergeById<NotesGraphEdge>(
      pages.map((page) =>
        page.edges.filter(
          (edge) => nodeIds.has(edge.source) && nodeIds.has(edge.target)
        )
      ),
      first.limits.max_edges
    ),
    truncated: pages.some((page) => page.truncated),
    truncated_by: Array.from(
      new Set(pages.flatMap((page) => page.truncated_by))
    ),
    has_more: last.has_more,
    cursor: last.cursor
  }
}

const boundGraphData = (data: GraphInfiniteData): GraphInfiniteData => {
  const first = data.pages[0]
  if (!first) return data
  const nodeIds = new Set<string>()
  const edgeIds = new Set<string>()
  const responseCursors = new Set<string>()
  const pages: NotesGraphResponse[] = []
  const pageParams: Array<string | undefined> = []

  for (let index = 0; index < data.pages.length; index += 1) {
    const page = data.pages[index]
    const requestCursor = data.pageParams[index]
    const nodes = page.nodes.filter((node) => {
      if (nodeIds.has(node.id) || nodeIds.size >= first.limits.max_nodes)
        return false
      nodeIds.add(node.id)
      return true
    })
    const edges = page.edges.filter((edge) => {
      if (edgeIds.has(edge.id) || edgeIds.size >= first.limits.max_edges)
        return false
      if (!nodeIds.has(edge.source) || !nodeIds.has(edge.target)) return false
      edgeIds.add(edge.id)
      return true
    })
    const madeProgress = nodes.length > 0 || edges.length > 0
    const repeatedCursor = Boolean(
      page.cursor &&
        (page.cursor === requestCursor || responseCursors.has(page.cursor))
    )
    const reachedLimit =
      nodeIds.size >= first.limits.max_nodes ||
      edgeIds.size >= first.limits.max_edges
    const mustStop =
      page.has_more && (!madeProgress || repeatedCursor || reachedLimit)

    pages.push(
      mustStop
        ? { ...page, nodes, edges, has_more: false, cursor: null }
        : {
            ...page,
            nodes,
            edges
          }
    )
    pageParams.push(requestCursor)
    if (page.cursor) responseCursors.add(page.cursor)
    if (mustStop) break
  }

  return { pages, pageParams }
}

const authority = (value: string | null | undefined): string | null =>
  typeof value === "string" && value.length > 0 ? value : null

const isPermissionError = (error: unknown): boolean =>
  Number((error as { status?: number } | null)?.status) === 403

export function useNotesGraphWorkspace(options: UseNotesGraphWorkspaceOptions) {
  const queryClient = useQueryClient()
  const authorityScope = authority(options.authorityScope)
  const [deniedAuthority, setDeniedAuthority] = React.useState<string | null>(
    null
  )
  const activeAuthorityRef = React.useRef(authorityScope)
  activeAuthorityRef.current = authorityScope
  const deniedAuthorityRef = React.useRef(deniedAuthority)
  deniedAuthorityRef.current = deniedAuthority
  const isAuthorityDenied = Boolean(
    authorityScope && deniedAuthority === authorityScope
  )
  const semanticIndex = useNotesSemanticIndex({
    authorityScope,
    enabled: Boolean(options.enabled && options.semanticManagementEnabled),
    isOnline: options.isOnline,
    datasetId: options.datasetId
  })
  const inputIdentity = JSON.stringify([
    authorityScope,
    options.datasetId ?? null,
    options.initialFocusNoteId
  ])
  const initialNavigation = React.useMemo<NavigationState>(
    () => ({
      inputIdentity,
      focusNoteId: options.initialFocusNoteId,
      scope: "focused",
      tag: null,
      recency: null
    }),
    [inputIdentity, options.initialFocusNoteId]
  )
  const [navigation, setNavigation] =
    React.useState<NavigationState>(initialNavigation)
  const effectiveNavigation =
    navigation.inputIdentity === inputIdentity ? navigation : initialNavigation
  const [layout, setLayout] = React.useState<NotesGraphLayout>("dagre")
  const [search, setSearch] = React.useState("")
  const [visibleEdgeTypes, setVisibleEdgeTypes] = React.useState(
    () => new Set<NotesGraphEdgeType>(ORDINARY_EDGE_TYPES)
  )
  const [semanticThreshold, setSemanticThreshold] = React.useState(
    DEFAULT_SEMANTIC_THRESHOLD
  )
  const [semanticTopK, setSemanticTopK] = React.useState(DEFAULT_SEMANTIC_TOP_K)
  React.useEffect(() => {
    setNavigation((current) =>
      current.inputIdentity === inputIdentity ? current : initialNavigation
    )
  }, [initialNavigation, inputIdentity])

  const centerNoteId =
    effectiveNavigation.scope === "focused"
      ? effectiveNavigation.focusNoteId ?? undefined
      : undefined
  const libraryScope = effectiveNavigation.scope === "all"
  const tagFilter = libraryScope ? effectiveNavigation.tag : null
  const recency = libraryScope ? effectiveNavigation.recency : null
  const recencyStart = recency?.start ?? null
  // Per authority: a server that ignored a window, or one that has honored one.
  const [recencyUnsupportedAuthority, setRecencyUnsupportedAuthority] =
    React.useState<string | null>(null)
  const recencySupportedAuthorityRef = React.useRef<string | null>(null)
  const recencyUnsupported = Boolean(
    authorityScope && recencyUnsupportedAuthority === authorityScope
  )
  // Where clearing an unsupported window lands; set from the latest graph below.
  const recencyFallbackEligibleRef = React.useRef(false)
  // Every note is a seed in a library graph, so a second ring adds nothing and
  // the server's radius-2 caps would refuse a library over 200 notes.
  const radius = libraryScope ? 1 : options.radius ?? 1
  const maxNodes = libraryScope
    ? NOTES_GRAPH_LIBRARY_REQUEST.maxNodes
    : options.maxNodes ?? 120
  const maxEdges = libraryScope
    ? NOTES_GRAPH_LIBRARY_REQUEST.maxEdges
    : options.maxEdges ?? 480
  const semanticEnabled = visibleEdgeTypes.has("semantic")
  const semanticQueryEnabled = semanticEnabled && Boolean(centerNoteId)
  const requestedEdgeTypes = React.useMemo<NotesGraphEdgeType[]>(
    () =>
      semanticQueryEnabled
        ? [...ORDINARY_EDGE_TYPES, "semantic"]
        : [...ORDINARY_EDGE_TYPES],
    [semanticQueryEnabled]
  )
  const canRequest = Boolean(
    authorityScope &&
      options.enabled &&
      options.isOnline &&
      (libraryScope || centerNoteId)
  )
  const enabled = canRequest && !isAuthorityDenied

  const queryKey = React.useMemo(
    () =>
      [
        ...notesGraphWorkspaceQueryKey,
        authorityScope,
        options.datasetId ?? null,
        effectiveNavigation.scope,
        effectiveNavigation.focusNoteId,
        centerNoteId ?? null,
        radius,
        maxNodes,
        maxEdges,
        semanticQueryEnabled,
        requestedEdgeTypes,
        semanticQueryEnabled ? semanticThreshold : null,
        semanticQueryEnabled ? semanticTopK : null,
        tagFilter,
        recencyStart
      ] as const,
    [
      authorityScope,
      centerNoteId,
      effectiveNavigation.focusNoteId,
      effectiveNavigation.scope,
      maxEdges,
      maxNodes,
      options.datasetId,
      radius,
      recencyStart,
      requestedEdgeTypes,
      semanticQueryEnabled,
      semanticThreshold,
      semanticTopK,
      tagFilter
    ]
  )
  const queryIdentity = JSON.stringify(queryKey)
  const activeQueryIdentityRef = React.useRef(queryIdentity)
  React.useEffect(() => {
    activeQueryIdentityRef.current = queryIdentity
  }, [queryIdentity])
  /**
   * An older server ignores time_start (#3558): it answers unfiltered, or
   * refuses a library over the cap. Either way the window is dropped and the
   * filter reported unsupported, so the graph never looks filtered when it
   * is not.
   */
  const markRecencyUnsupported = React.useCallback(() => {
    if (!authorityScope || activeAuthorityRef.current !== authorityScope) return
    setRecencyUnsupportedAuthority(authorityScope)
    const eligible = recencyFallbackEligibleRef.current
    setNavigation((current) =>
      current.recency
        ? {
            ...current,
            recency: null,
            scope: current.tag || eligible ? "all" : "focused"
          }
        : current
    )
  }, [authorityScope])
  const fetchPage = React.useCallback(
    async (
      pageParam: string | undefined,
      requestKey: QueryKey,
      signal: AbortSignal
    ) => {
      const includeSemantic = semanticQueryEnabled && pageParam === undefined
      const timeStart = recencyStart ?? undefined
      try {
        const page = await fetchNotesGraph({
          centerNoteId,
          datasetId: options.datasetId,
          radius,
          tag: tagFilter ?? undefined,
          timeStart,
          // "Linked notes only" reads the server's link status (NL-11 review).
          includeLinkStatus: true,
          edgeTypes: includeSemantic ? requestedEdgeTypes : ORDINARY_EDGE_TYPES,
          maxNodes,
          maxEdges,
          cursor: pageParam,
          semanticThreshold: includeSemantic ? semanticThreshold : undefined,
          semanticTopK: includeSemantic ? semanticTopK : undefined,
          signal
        })
        if (timeStart) {
          if (!page.time_filter) {
            if (!signal.aborted) markRecencyUnsupported()
            throw new NotesGraphRecencyUnsupportedError()
          }
          recencySupportedAuthorityRef.current = authorityScope
        }
        return page
      } catch (error) {
        if (
          timeStart &&
          !signal.aborted &&
          Number((error as { status?: number } | null)?.status) === 400 &&
          recencySupportedAuthorityRef.current !== authorityScope
        ) {
          markRecencyUnsupported()
        }
        if (isPermissionError(error) && !signal.aborted) {
          const reportingQuery = queryClient.getQueryCache().find({
            queryKey: requestKey,
            exact: true
          })
          // Retire pending writers before clearing pages. Without this, an old
          // success can refill denied data; reverting can also return old pages
          // to a cursor command's success callback.
          await queryClient.cancelQueries(
            {
              queryKey: [...notesGraphWorkspaceQueryKey, authorityScope],
              predicate: (query) => query !== reportingQuery
            },
            { revert: false }
          )
          // A later explicit reopening must not briefly redisplay revoked data.
          // Cursor queries store a single response, not paginated workspace data.
          queryClient.setQueriesData<GraphInfiniteData>(
            { queryKey: [...notesGraphWorkspaceQueryKey, authorityScope] },
            (current) =>
              current?.pages ? { pages: [], pageParams: [] } : current
          )
          if (activeAuthorityRef.current === authorityScope)
            setDeniedAuthority(authorityScope)
        }
        throw error
      }
    },
    [
      authorityScope,
      centerNoteId,
      markRecencyUnsupported,
      maxEdges,
      maxNodes,
      options.datasetId,
      queryClient,
      radius,
      recencyStart,
      requestedEdgeTypes,
      semanticQueryEnabled,
      semanticThreshold,
      semanticTopK,
      tagFilter
    ]
  )
  const graphQuery = useInfiniteQuery<
    NotesGraphResponse,
    Error,
    GraphInfiniteData,
    typeof queryKey,
    string | undefined
  >({
    queryKey,
    initialPageParam: undefined as string | undefined,
    // Read current denial in the callback so a successful manual refetch does
    // not also trigger a second fetch through a false-to-true enabled option.
    enabled: () => canRequest && deniedAuthorityRef.current !== authorityScope,
    retry: false,
    refetchOnWindowFocus: false,
    structuralSharing: (_previous, next: GraphInfiniteData) =>
      boundGraphData(next),
    queryFn: async ({ pageParam, queryKey: requestKey, signal }) => {
      const page = await fetchPage(pageParam, requestKey, signal)
      return pageParam === undefined
        ? boundGraphData({ pages: [page], pageParams: [pageParam] }).pages[0]
        : page
    },
    getNextPageParam: (_lastPage, allPages, _lastPageParam, allPageParams) => {
      const bounded = boundGraphData({
        pages: allPages,
        pageParams: allPageParams
      })
      if (bounded.pages.length !== allPages.length) return undefined
      const last = bounded.pages.at(-1)
      return last?.has_more ? last.cursor ?? undefined : undefined
    }
  })

  const isPermissionDenied =
    isAuthorityDenied || isPermissionError(graphQuery.error)

  const currentGraph = React.useMemo(
    () => (isPermissionDenied ? null : aggregatePages(graphQuery.data)),
    [graphQuery.data, isPermissionDenied]
  )
  const fallbackIdentity = JSON.stringify([
    authorityScope,
    options.datasetId ?? null,
    effectiveNavigation.scope,
    effectiveNavigation.focusNoteId,
    centerNoteId ?? null,
    tagFilter,
    recencyStart,
    radius,
    maxNodes,
    maxEdges
  ])
  const lastGoodGraph = React.useRef<{
    identity: string
    graph: NotesGraphResponse
  } | null>(null)
  if (isPermissionDenied || graphQuery.data?.pages.length === 0) {
    lastGoodGraph.current = null
  }
  if (currentGraph) {
    lastGoodGraph.current = {
      identity: fallbackIdentity,
      graph: {
        ...currentGraph,
        edges: currentGraph.edges.filter((edge) => edge.type !== "semantic"),
        semantic_status: undefined
      }
    }
  }
  const semanticControlDefaults = React.useRef<{
    identity: string
    topK: number
    threshold: number
    maxTopK: number
  } | null>(null)
  const semanticControlValues = React.useRef({
    topK: semanticTopK,
    threshold: semanticThreshold
  })
  semanticControlValues.current = {
    topK: semanticTopK,
    threshold: semanticThreshold
  }
  const responseSemanticStatus = currentGraph?.semantic_status
  const responseMaxTopK = Math.max(
    1,
    Math.min(
      NOTES_GRAPH_SEMANTIC_MAX_TOP_K,
      responseSemanticStatus?.max_top_k ?? NOTES_GRAPH_SEMANTIC_MAX_TOP_K
    )
  )
  const semanticMaxTopK = responseSemanticStatus
    ? responseMaxTopK
    : semanticControlDefaults.current?.identity === fallbackIdentity
      ? semanticControlDefaults.current.maxTopK
      : NOTES_GRAPH_SEMANTIC_MAX_TOP_K
  React.useEffect(() => {
    if (!semanticQueryEnabled || !responseSemanticStatus) return
    const effectiveTopK =
      typeof responseSemanticStatus.effective_top_k === "number"
        ? boundSemanticTopK(
            responseSemanticStatus.effective_top_k,
            semanticMaxTopK
          )
        : boundSemanticTopK(semanticControlValues.current.topK, semanticMaxTopK)
    const effectiveThreshold =
      typeof responseSemanticStatus.effective_threshold === "number"
        ? boundSemanticThreshold(responseSemanticStatus.effective_threshold)
        : semanticControlValues.current.threshold
    if (semanticControlDefaults.current?.identity !== fallbackIdentity) {
      semanticControlDefaults.current = {
        identity: fallbackIdentity,
        topK: effectiveTopK,
        threshold: effectiveThreshold,
        maxTopK: semanticMaxTopK
      }
    } else {
      semanticControlDefaults.current.topK = boundSemanticTopK(
        semanticControlDefaults.current.topK,
        semanticMaxTopK
      )
      semanticControlDefaults.current.maxTopK = semanticMaxTopK
    }
    setSemanticTopK((current) =>
      current === effectiveTopK ? current : effectiveTopK
    )
    setSemanticThreshold((current) =>
      current === effectiveThreshold ? current : effectiveThreshold
    )
  }, [
    fallbackIdentity,
    responseSemanticStatus,
    semanticMaxTopK,
    semanticQueryEnabled
  ])
  const graph = isPermissionDenied ? null :
    currentGraph ??
    (lastGoodGraph.current?.identity === fallbackIdentity
      ? lastGoodGraph.current.graph
      : null)

  const allNotes = React.useMemo(() => {
    if (!graph) {
      return { activeNoteCount: 0, effectiveNoteCap: 0, eligible: false }
    }
    // An All-notes request has its own node budget, so the focused graph's
    // max_nodes does not bound it; the server's cap is the one limit (NL-11).
    const effectiveNoteCap = graph.all_notes_note_cap
    return {
      activeNoteCount: graph.active_note_count,
      effectiveNoteCap,
      eligible:
        graph.all_notes_eligible && graph.active_note_count <= effectiveNoteCap
    }
  }, [graph])

  // While a graph loads there is no response to read eligibility from, so
  // keep the last one for this authority (NL-11 review).
  const lastEligibilityRef = React.useRef({ authorityScope, eligible: false })
  if (graph) lastEligibilityRef.current = { authorityScope, eligible: allNotes.eligible }
  const eligibleNow = graph
    ? allNotes.eligible
    : lastEligibilityRef.current.authorityScope === authorityScope &&
      lastEligibilityRef.current.eligible
  recencyFallbackEligibleRef.current = eligibleNow

  const searchResults = React.useMemo(() => {
    const needle = search.trim().toLocaleLowerCase()
    if (!needle || !graph) return []
    return graph.nodes.filter((node) =>
      node.label.toLocaleLowerCase().includes(needle)
    )
  }, [graph, search])

  const expansionInFlight = React.useRef(
    new Map<string, Promise<NotesGraphResponse | null>>()
  )
  // Expansion uses fetchQuery, so the infinite query's next-page flag stays false.
  const isExpanding = useIsFetching({
    queryKey: [...queryKey, "cursor-page", graph?.cursor],
    exact: true
  }) > 0
  const [failedPage, setFailedPage] = React.useState<string | null>(null)
  const pageIdentity = JSON.stringify([queryIdentity, graph?.cursor, graphQuery.dataUpdatedAt])
  const expand = React.useCallback((): Promise<NotesGraphResponse | null> => {
    const pending = expansionInFlight.current.get(queryIdentity)
    if (pending) return pending
    if (
      !enabled ||
      graphQuery.isFetchingNextPage ||
      !graph?.has_more ||
      !graph.cursor
    )
      return Promise.resolve(graph)

    const requestCursor = graph.cursor
    setFailedPage(null)
    const expansionPageKey = [
      ...queryKey,
      "cursor-page",
      requestCursor
    ] as const
    const expansion = queryClient
      .fetchQuery({
        queryKey: expansionPageKey,
        queryFn: ({ queryKey: requestKey, signal }) =>
          fetchPage(requestCursor, requestKey, signal),
        retry: false,
        staleTime: Infinity,
        gcTime: 0
      })
      .then((page) => {
        queryClient.setQueryData<GraphInfiniteData>(queryKey, (current) => {
          const currentGraph = aggregatePages(current)
          if (
            !current ||
            !currentGraph?.has_more ||
            currentGraph.cursor !== requestCursor
          ) {
            return current
          }
          return boundGraphData({
            pages: [...current.pages, page],
            pageParams: [...current.pageParams, requestCursor]
          })
        })
        return aggregatePages(
          queryClient.getQueryData<GraphInfiniteData>(queryKey)
        )
      })
      .catch((error) => {
        if (isPermissionError(error) || isCancelledError(error)) return null
        if (
          activeAuthorityRef.current === authorityScope &&
          activeQueryIdentityRef.current === queryIdentity
        ) {
          setFailedPage(pageIdentity)
        }
        throw error
      })
    expansionInFlight.current.set(queryIdentity, expansion)
    const clear = () => {
      if (expansionInFlight.current.get(queryIdentity) === expansion) {
        expansionInFlight.current.delete(queryIdentity)
      }
      queryClient.removeQueries({ queryKey: expansionPageKey, exact: true })
    }
    void expansion.then(clear, clear)
    return expansion
  }, [
    authorityScope,
    enabled,
    fetchPage,
    graph,
    graphQuery,
    pageIdentity,
    queryClient,
    queryIdentity,
    queryKey
  ])

  const focus = React.useCallback(
    (noteId: string) => {
      setFailedPage(null)
      setNavigation({
        inputIdentity,
        focusNoteId: noteId,
        scope: "focused",
        tag: null,
        recency: null
      })
    },
    [inputIdentity]
  )

  const showAllNotes = React.useCallback(() => {
    if (!allNotes.eligible) return false
    setFailedPage(null)
    setNavigation((current) => ({
      inputIdentity,
      focusNoteId:
        current.inputIdentity === inputIdentity
          ? current.focusNoteId
          : options.initialFocusNoteId,
      scope: "all",
      tag: null,
      recency: null
    }))
    return true
  }, [allNotes.eligible, inputIdentity, options.initialFocusNoteId])

  /**
   * Narrows the library graph to one tag, which works however large the
   * library is. Clearing it returns to All notes when the library is under
   * the cap or an Updated window still narrows it, otherwise to the focus note.
   */
  const filterByTag = React.useCallback(
    (tag: string | null) => {
      const nextTag = tag?.trim() || null
      setFailedPage(null)
      setNavigation((current) => {
        const sameInput = current.inputIdentity === inputIdentity
        const focusNoteId = sameInput
          ? current.focusNoteId
          : options.initialFocusNoteId
        const currentRecency = sameInput ? current.recency : null
        return {
          inputIdentity,
          focusNoteId,
          scope: nextTag || currentRecency || eligibleNow ? "all" : "focused",
          tag: nextTag,
          recency: currentRecency
        }
      })
    },
    [eligibleNow, inputIdentity, options.initialFocusNoteId]
  )

  /**
   * Narrows the library graph to notes updated in a recent window (#3558),
   * however large the library is; it keeps any tag. Clearing it returns to
   * All notes when a tag still narrows it or the library is under the cap,
   * otherwise to the focus note. Returns false on a server that ignores it.
   */
  const filterByRecency = React.useCallback(
    (preset: NotesGraphRecency | null): boolean => {
      if (recencyUnsupported) return false
      setFailedPage(null)
      const start = preset
        ? new Date(
            Date.now() - NOTES_GRAPH_RECENCY_DAYS[preset] * DAY_MS
          ).toISOString()
        : null
      setNavigation((current) => {
        const sameInput = current.inputIdentity === inputIdentity
        const focusNoteId = sameInput
          ? current.focusNoteId
          : options.initialFocusNoteId
        const currentTag = sameInput ? current.tag : null
        if (!preset || !start) {
          if (!sameInput || !current.recency) return current
          return {
            inputIdentity,
            focusNoteId,
            scope: currentTag || eligibleNow ? "all" : "focused",
            tag: currentTag,
            recency: null
          }
        }
        return {
          inputIdentity,
          focusNoteId,
          scope: "all",
          tag: currentTag,
          recency: { preset, start }
        }
      })
      return true
    },
    [eligibleNow, inputIdentity, options.initialFocusNoteId, recencyUnsupported]
  )

  const toggleEdgeType = React.useCallback((edgeType: NotesGraphEdgeType) => {
    setVisibleEdgeTypes((current) => {
      const next = new Set(current)
      if (next.has(edgeType)) next.delete(edgeType)
      else next.add(edgeType)
      return next
    })
  }, [])

  const refresh = React.useCallback(async () => {
    if (!canRequest) return graph
    setFailedPage(null)
    const result = await graphQuery.refetch({ cancelRefetch: true })
    if (isPermissionError(result.error)) return null
    if (!result.error) {
      setDeniedAuthority((current) =>
        current === authorityScope ? null : current
      )
    }
    return aggregatePages(queryClient.getQueryData<GraphInfiniteData>(queryKey))
  }, [authorityScope, canRequest, graph, graphQuery, queryClient, queryKey])

  const manualLinkInFlight = React.useRef(new Map<string, Promise<boolean>>())
  const [manualLinkPendingEdgeIds, setManualLinkPendingEdgeIds] =
    React.useState<ReadonlySet<string>>(() => new Set())
  const createManualLink = React.useCallback(
    (edge: NotesGraphEdge): Promise<boolean> => {
      const pending = manualLinkInFlight.current.get(edge.id)
      if (pending) return pending
      const responseEdge = currentGraph?.edges.find(
        (candidate) => candidate.id === edge.id && candidate.type === "semantic"
      )
      const generationId = currentGraph?.semantic_status?.generation_id
      if (
        edge.type !== "semantic" ||
        !responseEdge ||
        !generationId ||
        currentGraph?.manual_link_authorized !== true ||
        (responseEdge.evidence
          ? responseEdge.evidence.generation_id !== generationId
          : responseEdge.evidence_omitted !== "response_byte_cap")
      ) {
        return Promise.resolve(false)
      }
      const idempotencyKey =
        globalThis.crypto?.randomUUID?.() ??
        `semantic-${Date.now()}-${Math.random().toString(16).slice(2)}`
      const conversion = (async () => {
        try {
          await createSemanticManualLink({
            sourceNoteId: normalizeGraphNoteId(responseEdge.source),
            targetNoteId: normalizeGraphNoteId(responseEdge.target),
            datasetId: options.datasetId,
            generationId,
            idempotencyKey
          })
        } catch (error) {
          if (
            !(
              error instanceof NotesGraphSuggestionClientError &&
              error.code === "notes_semantic_conversion_manual_link_exists"
            )
          ) {
            throw error
          }
        }
        await queryClient.invalidateQueries({
          queryKey: notesGraphWorkspaceQueryKey
        })
        return true
      })()
      manualLinkInFlight.current.set(edge.id, conversion)
      setManualLinkPendingEdgeIds((current) => {
        const next = new Set(current)
        next.add(edge.id)
        return next
      })
      const clearPending = () => {
        if (manualLinkInFlight.current.get(edge.id) === conversion) {
          manualLinkInFlight.current.delete(edge.id)
          setManualLinkPendingEdgeIds((current) => {
            const next = new Set(current)
            next.delete(edge.id)
            return next
          })
        }
      }
      void conversion.then(clearPending, clearPending)
      return conversion
    },
    [currentGraph, options.datasetId, queryClient]
  )

  return {
    graph,
    graphQuery,
    focusNoteId: effectiveNavigation.focusNoteId,
    scope: effectiveNavigation.scope,
    tagFilter,
    filterByTag,
    recencyFilter: recency?.preset ?? null,
    recencyUnsupported,
    filterByRecency,
    layout,
    setLayout,
    search,
    setSearch,
    searchResults,
    visibleEdgeTypes,
    toggleEdgeType,
    semantic: {
      enabled: semanticEnabled,
      setEnabled: (next: boolean) => {
        setVisibleEdgeTypes((current) => {
          const enabledNow = current.has("semantic")
          if (enabledNow === next) return current
          const updated = new Set(current)
          if (next) updated.add("semantic")
          else updated.delete("semantic")
          return updated
        })
      },
      threshold: semanticThreshold,
      setThreshold: (next: number) =>
        setSemanticThreshold(boundSemanticThreshold(next)),
      topK: boundSemanticTopK(semanticTopK, semanticMaxTopK),
      maxTopK: semanticMaxTopK,
      setTopK: (next: number) =>
        setSemanticTopK(boundSemanticTopK(next, semanticMaxTopK)),
      focusRequired: semanticEnabled && !centerNoteId,
      reset: () => {
        const defaults = semanticControlDefaults.current
        if (defaults?.identity === fallbackIdentity) {
          setSemanticTopK(boundSemanticTopK(defaults.topK, semanticMaxTopK))
          setSemanticThreshold(boundSemanticThreshold(defaults.threshold))
          return
        }
        setSemanticTopK(
          boundSemanticTopK(DEFAULT_SEMANTIC_TOP_K, semanticMaxTopK)
        )
        setSemanticThreshold(DEFAULT_SEMANTIC_THRESHOLD)
      }
    },
    semanticIndex,
    allNotes,
    isExpanding,
    expansionFailed: Boolean(
      enabled &&
        !graphQuery.isFetching &&
        !graphQuery.error &&
        failedPage === pageIdentity
    ),
    canExpand: Boolean(
      enabled &&
        !isExpanding &&
        !graphQuery.isFetchingNextPage &&
        graph?.has_more &&
        graph.cursor
    ),
    expand,
    focus,
    showAllNotes,
    refresh,
    isPermissionDenied,
    createManualLink,
    manualLinkPendingEdgeIds,
    queryIdentity,
    isOffline: !options.isOnline,
    isLoading: Boolean(authorityScope && graphQuery.isLoading && !graph),
    error: graphQuery.error
  }
}
