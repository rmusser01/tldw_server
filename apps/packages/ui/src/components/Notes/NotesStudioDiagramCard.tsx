import React from "react"
import { Button, Select } from "antd"
import DOMPurify from "dompurify"
import { useTranslation } from "react-i18next"
import type { NoteStudioDiagramManifest, NotesStudioDiagramType } from "./notes-studio-types"

interface NotesStudioDiagramCardProps {
  manifest?: NoteStudioDiagramManifest | null
  lightPaper?: boolean
  sectionIds?: string[]
  onGenerateDiagram?: (diagramType: NotesStudioDiagramType, sourceSectionIds: string[]) => void
  generating?: boolean
}

const DIAGRAM_TYPES: Array<{ value: NotesStudioDiagramType; label: string }> = [
  { value: "flowchart", label: "Flowchart" },
  { value: "sequence", label: "Sequence" },
  { value: "state", label: "State" },
  { value: "class", label: "Class" },
  { value: "er", label: "Entity Relationship" },
  { value: "gantt", label: "Gantt" },
  { value: "pie", label: "Pie" }
]

const sanitizeSvg = (rawSvg: string): string =>
  DOMPurify.sanitize(rawSvg, {
    USE_PROFILES: {
      svg: true,
      svgFilters: true
    }
  })

const NotesStudioDiagramCard: React.FC<NotesStudioDiagramCardProps> = ({
  manifest,
  lightPaper = false,
  sectionIds = [],
  onGenerateDiagram,
  generating = false
}) => {
  const { t } = useTranslation(["option"])
  const cachedSvg = typeof manifest?.cached_svg === "string" ? manifest.cached_svg : ""
  const status = String(manifest?.generation_status || "").trim().toLowerCase()
  const [selectedType, setSelectedType] = React.useState<NotesStudioDiagramType>(
    (manifest?.diagram_type as NotesStudioDiagramType) || "flowchart"
  )

  React.useEffect(() => {
    if (manifest?.diagram_type) {
      setSelectedType(manifest.diagram_type)
    }
  }, [manifest?.diagram_type])

  const hasSvg = cachedSvg.trim().length > 0
  const hasStatus = Boolean(status && status !== "ready")
  if (!hasSvg && !hasStatus && !onGenerateDiagram) return null

  const borderClass = lightPaper ? "border-[#e2ddd3]" : "border-border"
  const cardClass = lightPaper
    ? "bg-[#fbfaf7] text-[#1f2328]"
    : "bg-surface2 text-text"
  const innerClass = lightPaper
    ? "bg-[#ffffff]"
    : "bg-surface"
  const mutedClass = lightPaper ? "text-[#5b6472]" : "text-text-muted"

  return (
    <section
      className={`notes-studio-diagram-card rounded-lg border p-3 ${borderClass} ${cardClass}`}
      data-testid="notes-studio-diagram-card"
    >
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-sm font-semibold">
            {t("option:notesSearch.notesStudioDiagramHeading", {
              defaultValue: "Diagram"
            })}
          </h3>
          {manifest?.diagram_type ? (
            <span className={`rounded-full border px-2 py-0.5 text-caption uppercase ${mutedClass} ${borderClass}`}>
              {manifest.diagram_type}
            </span>
          ) : null}
        </div>
        {onGenerateDiagram ? (
          <div className="flex flex-wrap items-center gap-2">
            <Select
              size="small"
              className="min-w-[130px]"
              value={selectedType}
              options={DIAGRAM_TYPES}
              onChange={(value) => setSelectedType(value as NotesStudioDiagramType)}
              disabled={generating}
              aria-label={t("option:notesSearch.notesStudioDiagramTypeLabel", {
                defaultValue: "Diagram type"
              })}
              data-testid="notes-studio-diagram-type-select"
            />
            <Button
              size="small"
              loading={generating}
              onClick={() => onGenerateDiagram(selectedType, sectionIds)}
              data-testid="notes-studio-diagram-generate"
            >
              {hasSvg
                ? t("option:notesSearch.notesStudioDiagramRegenerate", {
                    defaultValue: "Update diagram"
                  })
                : t("option:notesSearch.notesStudioDiagramGenerate", {
                    defaultValue: "Generate diagram"
                  })}
            </Button>
          </div>
        ) : null}
      </div>

      {hasSvg ? (
        <div
          className={`notes-studio-diagram-svg overflow-x-auto rounded border p-2 ${borderClass} ${innerClass}`}
          data-testid="notes-studio-diagram-svg"
          dangerouslySetInnerHTML={{ __html: sanitizeSvg(cachedSvg) }}
        />
      ) : hasStatus ? (
        <p
          className={`text-caption ${status === "failed" || status === "error" ? "text-danger" : mutedClass}`}
          role="status"
          data-testid="notes-studio-diagram-status"
        >
          {status === "failed" || status === "error"
            ? t("option:notesSearch.notesStudioDiagramFailed", {
                defaultValue: "Diagram generation failed. Try updating the diagram."
              })
            : t("option:notesSearch.notesStudioDiagramPending", {
                defaultValue: "Diagram is currently generating..."
              })}
        </p>
      ) : (
        <p className={`text-caption ${mutedClass}`} data-testid="notes-studio-diagram-empty">
          {t("option:notesSearch.notesStudioDiagramEmpty", {
            defaultValue: "Generate a study diagram from this sheet's sections."
          })}
        </p>
      )}
    </section>
  )
}

export default NotesStudioDiagramCard
