import { useEffect, useRef } from "react"
import { useQuery } from "@tanstack/react-query"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives/Alert"
import { useChatDraftOwner } from "@/hooks/useChatDraftOwner"
import { readHttpStatus } from "@/services/notification-lifecycle"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { ZoomIn, ZoomOut, Maximize2 } from "lucide-react"
import cytoscape, {
  type Core,
  type ElementDefinition,
  type LayoutOptions,
  type StylesheetJson,
} from "cytoscape"
import dagre from "cytoscape-dagre"
import { EmptyState } from "@/components/ui/feedback/EmptyState"
import { LoadingState } from "@/components/ui/feedback/LoadingState"
import { useWritingPlaygroundStore } from "@/store/writing-playground"
import {
  listManuscriptCharacters,
  listManuscriptRelationships,
  listManuscriptWorldInfo,
  type ManuscriptCharacterListResponse,
  type ManuscriptRelationshipListResponse,
  type ManuscriptWorldInfoListResponse,
} from "@/services/writing-playground"

cytoscape.use(dagre)

type ConnectionWebModalProps = {
  open: boolean
  onClose: () => void
}

const NODE_COLORS: Record<string, string> = {
  character: "#2563eb",
  location: "#ea580c",
  faction: "#16a34a",
  item: "#7c3aed",
}

export function ConnectionWebModal({ open, onClose }: ConnectionWebModalProps) {
  const { activeProjectId } = useWritingPlaygroundStore()
  const { t } = useTranslation(["option", "common"])
  return (
    <Modal
      title={t("option:writingPlayground.analysisConnectionWeb", "Connection Web")}
      open={open}
      onCancel={onClose}
      footer={null}
      width={900}
    >
      {open &&
        (activeProjectId ? (
          <OwnedConnectionWeb projectId={activeProjectId} />
        ) : (
          <EmptyState
            variant="inline"
            size="md"
            title={t(
              "option:writingPlayground.connectionWeb.selectProject",
              "Select a project first",
            )}
            className="py-10"
          />
        ))}
    </Modal>
  )
}

function GraphLoading({ inline = false }: { inline?: boolean }) {
  const { t } = useTranslation("common")
  return (
    <div role="status" className={inline ? "py-2" : "h-[520px] flex items-center justify-center"}>
      <LoadingState
        mode={inline ? "inline" : "spinner"}
        size="md"
        label={t("common:loading.content", "Loading content…")}
      />
    </div>
  )
}

function OwnedConnectionWeb({ projectId }: { projectId: string }) {
  const { ownerKey, requestScope, verificationState, retryVerification } = useChatDraftOwner(
    () => {},
  )
  const { t } = useTranslation(["option", "common"])
  if (verificationState === "error") {
    return (
      <Alert
        variant="error"
        role="alert"
        action={{ label: t("common:retry", "Retry"), onClick: retryVerification }}
      >
        {t(
          "option:writingPlayground.connectionWeb.accountError",
          "Could not verify the manuscript account. Check your connection and retry.",
        )}
      </Alert>
    )
  }
  if (!ownerKey || !requestScope) return <GraphLoading />
  return (
    <ProjectGraph
      key={JSON.stringify([ownerKey, projectId])}
      projectId={projectId}
      ownerKey={ownerKey}
      requestScope={requestScope}
    />
  )
}

function ProjectGraph({
  projectId,
  ownerKey,
  requestScope,
}: {
  projectId: string
  ownerKey: string
  requestScope: ServicePromptRequestScope
}) {
  const { t } = useTranslation(["option", "common"])
  const containerRef = useRef<HTMLDivElement | null>(null)
  const cyRef = useRef<Core | null>(null)

  const chars = useQuery<ManuscriptCharacterListResponse>({
    queryKey: ["manuscript-characters", projectId, ownerKey],
    queryFn: ({ signal }) =>
      listManuscriptCharacters(projectId, undefined, { signal, requestScope }),
    retry: false,
  })
  const rels = useQuery<ManuscriptRelationshipListResponse>({
    queryKey: ["manuscript-relationships", projectId, ownerKey],
    queryFn: ({ signal }) => listManuscriptRelationships(projectId, { signal, requestScope }),
    retry: false,
  })
  const world = useQuery<ManuscriptWorldInfoListResponse>({
    queryKey: ["manuscript-world-info", projectId, ownerKey],
    queryFn: ({ signal }) =>
      listManuscriptWorldInfo(projectId, undefined, { signal, requestScope }),
    retry: false,
  })

  const charsData = chars.isError ? undefined : chars.data
  const relsData = rels.isError ? undefined : rels.data
  const worldData = world.isError ? undefined : world.data
  const hasData = Boolean(charsData?.characters.length || worldData?.items.length)
  const isLoading = [chars, rels, world].some((query) => query.isFetching || query.isPaused)

  useEffect(() => {
    if (!containerRef.current || !hasData) return
    const characters = charsData?.characters || []
    const relationships = relsData?.relationships || []
    const worldItems = worldData?.items || []

    const nodes: ElementDefinition[] = []
    const edges: ElementDefinition[] = []

    for (const ch of characters) {
      nodes.push({
        data: {
          id: `char-${ch.id}`,
          label: ch.name || ch.id,
          type: "character",
        },
      })
    }

    for (const wi of worldItems) {
      nodes.push({
        data: {
          id: `world-${wi.id}`,
          label: wi.name || wi.id,
          type: wi.kind || "item",
        },
      })
    }

    const characterIds = new Set(characters.map((character) => character.id))
    for (const rel of relationships) {
      const sourceCharacterId = rel.from_character_id || rel.character_a_id
      const targetCharacterId = rel.to_character_id || rel.character_b_id
      if (!characterIds.has(sourceCharacterId) || !characterIds.has(targetCharacterId)) {
        continue
      }
      edges.push({
        data: {
          id: `rel-${rel.id}`,
          source: `char-${sourceCharacterId}`,
          target: `char-${targetCharacterId}`,
          type: rel.relationship_type || "related",
        },
      })
    }

    const styles: StylesheetJson = [
      {
        selector: "node",
        style: {
          label: "data(label)",
          "font-size": "10px",
          color: "#111827",
          "text-wrap": "ellipsis",
          "text-max-width": "120px",
          width: 34,
          height: 34,
          "background-color": "#6b7280",
        },
      },
      {
        selector: 'node[type="character"]',
        style: { "background-color": NODE_COLORS.character },
      },
      {
        selector: 'node[type="location"]',
        style: {
          "background-color": NODE_COLORS.location,
          shape: "round-rectangle",
        },
      },
      {
        selector: 'node[type="faction"]',
        style: {
          "background-color": NODE_COLORS.faction,
          shape: "diamond",
        },
      },
      {
        selector: 'node[type="item"]',
        style: {
          "background-color": NODE_COLORS.item,
          shape: "round-triangle",
        },
      },
      {
        selector: "edge",
        style: {
          width: 1.5,
          "line-color": "#94a3b8",
          "curve-style": "bezier",
          "target-arrow-shape": "triangle",
          "target-arrow-color": "#94a3b8",
          label: "data(type)",
          "font-size": "8px",
          color: "#64748b",
        },
      },
    ]

    const layout: LayoutOptions & {
      rankDir: "LR"
      nodeSep: number
      rankSep: number
      animate: false
    } = {
      name: "dagre",
      rankDir: "LR",
      nodeSep: 50,
      rankSep: 100,
      animate: false,
    }

    const cy = cytoscape({
      container: containerRef.current,
      elements: [...nodes, ...edges],
      style: styles,
      layout,
      minZoom: 0.2,
      maxZoom: 2,
      wheelSensitivity: 0.2,
      boxSelectionEnabled: false,
    })

    cy.fit(undefined, 40)
    cyRef.current = cy

    return () => {
      cy.destroy()
      cyRef.current = null
    }
  }, [hasData, charsData, relsData, worldData])

  const handleZoomIn = () => {
    const cy = cyRef.current
    if (!cy) return
    cy.zoom(Math.min(2, cy.zoom() * 1.2))
  }

  const handleZoomOut = () => {
    const cy = cyRef.current
    if (!cy) return
    cy.zoom(Math.max(0.2, cy.zoom() / 1.2))
  }

  const handleFit = () => {
    cyRef.current?.fit(undefined, 40)
  }

  const failed = [
    { label: t("option:writingPlayground.connectionWeb.characters", "Characters"), query: chars },
    {
      label: t("option:writingPlayground.connectionWeb.relationships", "Relationships"),
      query: rels,
    },
    { label: t("option:writingPlayground.connectionWeb.worldInfo", "World info"), query: world },
  ]
    .filter(({ query }) => query.isError)
    .map((source) => ({ ...source, status: readHttpStatus(source.query.error) }))
  const statuses = failed.map(({ status }) => status)
  const retryable = failed.filter(
    ({ status }) => status === null || status >= 500 || [408, 425, 429].includes(status),
  )

  return (
    <>
      {failed.length > 0 && (
        <Alert
          variant={hasData ? "warning" : "error"}
          role="alert"
          className="mb-2"
          title={
            hasData
              ? t(
                  "option:writingPlayground.connectionWeb.partial",
                  "Some manuscript connections are unavailable.",
                )
              : t(
                  "option:writingPlayground.connectionWeb.failed",
                  "Could not load the manuscript connections.",
                )
          }
          action={
            retryable.length
              ? {
                  label: t("common:retry", "Retry"),
                  disabled: retryable.every(({ query }) => query.isFetching),
                  onClick: () =>
                    retryable.forEach(({ query }) => void query.refetch({ cancelRefetch: false })),
                }
              : undefined
          }
        >
          <p>{failed.map(({ label }) => label).join(", ")}</p>
          {statuses.includes(401) && (
            <p>
              {t(
                "option:writingPlayground.connectionWeb.signedOut",
                "Sign in to view this manuscript data.",
              )}
            </p>
          )}
          {statuses.includes(403) && (
            <p>
              {t(
                "option:writingPlayground.connectionWeb.denied",
                "Request access to view this manuscript data.",
              )}
            </p>
          )}
          {statuses.includes(404) && (
            <p>
              {t(
                "option:writingPlayground.connectionWeb.missing",
                "This manuscript data is no longer available.",
              )}
            </p>
          )}
        </Alert>
      )}
      {isLoading && <GraphLoading inline={hasData || failed.length > 0} />}
      {!isLoading && !hasData && failed.length === 0 && (
        <EmptyState
          variant="inline"
          size="md"
          title={t(
            "option:writingPlayground.connectionWeb.empty",
            "Add characters or world info to visualize connections",
          )}
          className="py-10"
        />
      )}
      {hasData && (
        <>
          <div className="flex items-center gap-2 mb-2">
            <Button
              size="small"
              icon={<ZoomIn className="w-4 h-4" />}
              onClick={handleZoomIn}
              aria-label="Zoom in"
            />
            <Button
              size="small"
              icon={<ZoomOut className="w-4 h-4" />}
              onClick={handleZoomOut}
              aria-label="Zoom out"
            />
            <Button
              size="small"
              icon={<Maximize2 className="w-4 h-4" />}
              onClick={handleFit}
              aria-label="Fit to view"
            />
            <span className="text-xs text-text-muted ml-2">Drag to pan. Scroll to zoom.</span>
          </div>
          <div
            role="img"
            aria-label={t("option:writingPlayground.connectionWeb.graph", "Manuscript connections")}
            className="h-[520px] rounded border border-border bg-surface2"
            ref={containerRef}
          />
        </>
      )}
    </>
  )
}

export default ConnectionWebModal
