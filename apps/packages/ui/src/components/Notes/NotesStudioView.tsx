import React from "react"
import { Button } from "antd"
import { Printer as PrinterIcon, Sun as SunIcon, Moon as MoonIcon } from "lucide-react"
import { useTranslation } from "react-i18next"
import NotesStudioDiagramCard from "./NotesStudioDiagramCard"
import type {
  NoteStudioDocument,
  NoteStudioPayload,
  NoteStudioSectionPayload,
  NoteStudioNote,
  NotesStudioDiagramType,
  NotesStudioHandwritingMode,
  NotesStudioPaperSize,
  NotesStudioTemplateType
} from "./notes-studio-types"

interface NotesStudioViewProps {
  note: NoteStudioNote
  studioDocument: NoteStudioDocument
  isStale: boolean
  staleReason?: string | null
  paperSize: NotesStudioPaperSize
  onPaperSizeChange: (paperSize: NotesStudioPaperSize) => void
  onRegenerate: () => void
  regenerating?: boolean
  onContinueEditingPlainNote?: () => void
  onPrint?: () => void
  onGenerateDiagram?: (diagramType: NotesStudioDiagramType, sourceSectionIds: string[]) => void
  diagramGenerating?: boolean
}

const PAPER_SIZE_OPTIONS: NotesStudioPaperSize[] = ["US Letter", "A4", "A5"]

const asStudioPayload = (value: unknown): NoteStudioPayload => {
  if (!value || typeof value !== "object") {
    return { layout: null, sections: [] }
  }
  return value as NoteStudioPayload
}

const normalizeSections = (value: unknown): NoteStudioSectionPayload[] => {
  if (!Array.isArray(value)) return []
  return value
    .map((entry) => (entry && typeof entry === "object" ? (entry as NoteStudioSectionPayload) : null))
    .filter((entry): entry is NoteStudioSectionPayload => Boolean(entry?.id))
}

const sectionBodyClassName = (kind: string): string => {
  if (kind === "cue") return "studio-cue-section"
  if (kind === "summary") return "studio-summary-section"
  if (kind === "notes") return "studio-notes-section"
  if (kind === "prompt") return "studio-prompt-section"
  return "studio-generic-section"
}

const notesBodyText = (section: NoteStudioSectionPayload): string => {
  if (typeof section.content === "string") return section.content
  return ""
}

const humanizeStaleReason = (
  reason: string | null | undefined,
  t: (key: string, opts?: Record<string, unknown>) => string
): string | null => {
  const normalized = String(reason || "").trim()
  if (!normalized) return null
  switch (normalized) {
    case "companion_content_hash_mismatch":
    case "content_hash_mismatch":
      return t("option:notesSearch.notesStudioStaleReasonContentMismatch", {
        defaultValue: "The note's Markdown changed after this Studio sheet was generated."
      })
    case "excerpt_hash_mismatch":
      return t("option:notesSearch.notesStudioStaleReasonExcerptMismatch", {
        defaultValue: "The source excerpt changed after this Studio sheet was generated."
      })
    case "render_version_outdated":
      return t("option:notesSearch.notesStudioStaleReasonVersionOutdated", {
        defaultValue: "A newer Studio layout version is available."
      })
    default:
      return normalized.includes("_")
        ? normalized
            .replace(/_/g, " ")
            .replace(/^\w/, (char) => char.toUpperCase())
        : normalized
  }
}

const NotesStudioView: React.FC<NotesStudioViewProps> = ({
  note,
  studioDocument,
  isStale,
  staleReason = null,
  paperSize,
  onPaperSizeChange,
  onRegenerate,
  regenerating = false,
  onContinueEditingPlainNote,
  onPrint,
  onGenerateDiagram,
  diagramGenerating = false
}) => {
  const { t } = useTranslation(["option", "common"])
  const [printPreviewLight, setPrintPreviewLight] = React.useState(false)
  const payload = asStudioPayload(studioDocument.payload_json)
  const layout = payload.layout ?? {}
  const sections = normalizeSections(payload.sections)
  const templateType: NotesStudioTemplateType = layout.template_type ?? studioDocument.template_type
  const handwritingMode: NotesStudioHandwritingMode =
    layout.handwriting_mode ?? studioDocument.handwriting_mode
  const hasAccent = handwritingMode === "accented"
  const handwritingAccentStyle = hasAccent
    ? {
        fontFamily: `"Patrick Hand", "Bradley Hand", "Segoe Print", "Apple Chancery", cursive`,
        letterSpacing: "0.01em"
      }
    : undefined

  // ADR-142 Decision #3: Theme-aware Dark-Paper palette by default (using DESIGN.md tokens:
  // #171a1f surface / #2b313b lines / #e7e9ee ink in dark mode; warm surface in light mode),
  // with an explicit "Print preview (Light paper)" toggle using scoped #1f2328 ink on #fffdf8.
  const sheetStyle: React.CSSProperties = printPreviewLight
    ? templateType === "grid"
      ? {
          backgroundColor: "#fffdf8",
          color: "#1f2328",
          borderColor: "#e2ddd3",
          backgroundImage:
            "linear-gradient(rgba(148, 163, 184, 0.24) 1px, transparent 1px), linear-gradient(90deg, rgba(148, 163, 184, 0.24) 1px, transparent 1px)",
          backgroundSize: "24px 24px"
        }
      : templateType === "cornell"
        ? {
            backgroundColor: "#fffdf8",
            color: "#1f2328",
            borderColor: "#e2ddd3",
            backgroundImage:
              "linear-gradient(to right, rgba(148, 163, 184, 0.14) 0, rgba(148, 163, 184, 0.14) 28%, transparent 28%)"
          }
        : {
            backgroundColor: "#fffdf8",
            color: "#1f2328",
            borderColor: "#e2ddd3",
            backgroundImage:
              "linear-gradient(to bottom, rgba(47, 111, 237, 0.16) 1px, transparent 1px)",
            backgroundSize: "100% 30px"
          }
    : templateType === "grid"
      ? {
          backgroundColor: "rgb(var(--color-surface))",
          backgroundImage:
            "linear-gradient(rgb(var(--color-border) / 0.55) 1px, transparent 1px), linear-gradient(90deg, rgb(var(--color-border) / 0.55) 1px, transparent 1px)",
          backgroundSize: "24px 24px"
        }
      : templateType === "cornell"
        ? {
            backgroundColor: "rgb(var(--color-surface))",
            backgroundImage:
              "linear-gradient(to right, rgb(var(--color-surface-2) / 0.72) 0, rgb(var(--color-surface-2) / 0.72) 28%, transparent 28%)"
          }
        : {
            backgroundColor: "rgb(var(--color-surface))",
            backgroundImage:
              "linear-gradient(to bottom, rgb(var(--color-border) / 0.65) 1px, transparent 1px)",
            backgroundSize: "100% 30px"
          }

  const sectionsStyle: React.CSSProperties =
    templateType === "cornell"
      ? {
          display: "grid",
          gridTemplateColumns: "minmax(160px, 0.9fr) minmax(0, 2fr)",
          gap: "12px"
        }
      : {}

  const lightPaperTextClass = printPreviewLight ? "text-[#1f2328]" : "text-text"
  const lightPaperMutedClass = printPreviewLight ? "text-[#5b6472]" : "text-text-muted"
  const lightPaperCardClass = printPreviewLight
    ? "border-[#e2ddd3] bg-[#fbfaf7] text-[#1f2328]"
    : "border-border bg-surface2 text-text"
  const lightPaperSelectClass = printPreviewLight
    ? "border-[#cfc8ba] bg-[#ffffff] text-[#1f2328]"
    : "border-border bg-surface text-text"
  const readableStaleReason = humanizeStaleReason(staleReason, t)
  const sectionIds = React.useMemo(() => sections.map((section) => section.id), [sections])

  return (
    <section
      className={`notes-studio-view studio-sheet studio-template-${templateType} ${
        printPreviewLight ? "studio-paper-light" : "studio-paper-themed"
      } rounded-lg border border-border bg-surface p-4`}
      data-testid="notes-studio-view"
      data-paper-theme={printPreviewLight ? "light-print-preview" : "theme-adaptive"}
      style={sheetStyle}
    >
      <div
        className={`sr-only studio-template-marker studio-template-${templateType}`}
        data-testid={`notes-studio-template-${templateType}`}
      >
        {templateType}
      </div>

      {isStale ? (
        <div
          className={`notes-studio-stale-banner mb-4 rounded border p-3 text-sm ${
            printPreviewLight
              ? "border-[#d97706]/50 bg-[#fff3d8] text-[#8a4b04]"
              : "border-warn/40 bg-warn/10 text-warn"
          }`}
          data-testid="notes-studio-stale-banner"
        >
          <div className="font-medium">
            {t("option:notesSearch.notesStudioStaleWarning", {
              defaultValue:
                "This Studio view is stale because the markdown companion changed."
            })}
          </div>
          {readableStaleReason ? (
            <div className="mt-1 text-xs opacity-90">{readableStaleReason}</div>
          ) : null}
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Button
              size="small"
              type="primary"
              loading={regenerating}
              onClick={onRegenerate}
            >
              {t("option:notesSearch.notesStudioRegenerateAction", {
                defaultValue: "Regenerate Studio view from current Markdown"
              })}
            </Button>
            <Button
              size="small"
              type="default"
              onClick={onContinueEditingPlainNote}
            >
              {t("option:notesSearch.notesStudioContinuePlainAction", {
                defaultValue: "Continue editing plain note"
              })}
            </Button>
          </div>
        </div>
      ) : null}

      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2
          className={`studio-heading text-lg font-semibold ${lightPaperTextClass} ${
            hasAccent ? "studio-handwriting-accent" : ""
          }`}
          data-testid="notes-studio-heading"
          style={handwritingAccentStyle}
        >
          {note.title || t("option:notesSearch.untitledNote", { defaultValue: "Untitled note" })}
        </h2>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="small"
            type="default"
            onClick={onContinueEditingPlainNote}
          >
            {t("option:notesSearch.notesStudioContinuePlainAction", {
              defaultValue: "Continue editing plain note"
            })}
          </Button>
          <Button
            size="small"
            type={printPreviewLight ? "primary" : "default"}
            icon={printPreviewLight ? <MoonIcon className="w-3.5 h-3.5" /> : <SunIcon className="w-3.5 h-3.5" />}
            aria-pressed={printPreviewLight}
            onClick={() => setPrintPreviewLight((current) => !current)}
            data-testid="notes-studio-print-preview-toggle"
          >
            {printPreviewLight
              ? t("option:notesSearch.notesStudioDarkPaperAction", {
                  defaultValue: "Match app theme"
                })
              : t("option:notesSearch.notesStudioLightPaperAction", {
                  defaultValue: "Print preview (Light paper)"
                })}
          </Button>
          <label
            className={`text-xs ${lightPaperMutedClass}`}
            htmlFor="notes-studio-paper-size-select"
          >
            {t("option:notesSearch.notesStudioPaperSizeLabel", {
              defaultValue: "Paper size"
            })}
          </label>
          <select
            id="notes-studio-paper-size-select"
            className={`min-w-[110px] rounded border px-2 py-1 text-sm ${lightPaperSelectClass}`}
            value={paperSize}
            onChange={(event) => onPaperSizeChange(event.target.value as NotesStudioPaperSize)}
            data-testid="notes-studio-paper-size-select"
          >
            {PAPER_SIZE_OPTIONS.map((size) => (
              <option key={size} value={size}>
                {size}
              </option>
            ))}
          </select>
          {onPrint ? (
            <Button
              size="small"
              icon={<PrinterIcon className="w-3.5 h-3.5" />}
              onClick={onPrint}
              data-testid="notes-studio-print-button"
            >
              {t("option:notesSearch.exportSinglePrint", {
                defaultValue: "Print / Save as PDF"
              })}
            </Button>
          ) : null}
        </div>
      </div>

      <div
        className={`studio-sections ${templateType === "cornell" ? "studio-cornell-layout" : ""} space-y-3`}
        data-testid="notes-studio-sections"
        style={sectionsStyle}
      >
        {sections.map((section) => {
          const sectionTitle = String(section.title || "")
          const cueItems = Array.isArray(section.items)
            ? section.items.map((item) => String(item || "")).filter((item) => item.length > 0)
            : []
          const bodyText = notesBodyText(section)
          const headingAccentClass = hasAccent ? "studio-handwriting-accent" : ""
          const cueAccentClass = hasAccent && section.kind === "cue" ? "studio-handwriting-accent" : ""
          const promptAccentClass =
            hasAccent && section.kind === "prompt" ? "studio-handwriting-accent" : ""
          const sectionStyle: React.CSSProperties =
            templateType === "cornell"
              ? section.kind === "cue"
                ? { gridColumn: "1" }
                : section.kind === "notes"
                  ? { gridColumn: "2" }
                  : { gridColumn: "1 / span 2" }
              : {}

          return (
            <article
              key={section.id}
              className={`studio-section ${sectionBodyClassName(section.kind)} rounded border p-3 ${lightPaperCardClass}`}
              data-testid={`notes-studio-section-${section.id}`}
              style={sectionStyle}
            >
              {sectionTitle ? (
                <h3
                  className={`studio-section-title mb-2 text-sm font-semibold ${lightPaperTextClass} ${headingAccentClass}`}
                  data-testid={`notes-studio-section-title-${section.id}`}
                  style={handwritingAccentStyle}
                >
                  {sectionTitle}
                </h3>
              ) : null}
              {cueItems.length > 0 ? (
                <ul className="space-y-1">
                  {cueItems.map((item, index) => (
                    <li
                      key={`${section.id}-${index}`}
                      className={`studio-cue-item text-sm ${lightPaperTextClass} ${cueAccentClass}`}
                      data-testid={`notes-studio-cue-item-${section.id}-${index}`}
                      style={cueAccentClass ? handwritingAccentStyle : undefined}
                    >
                      {item}
                    </li>
                  ))}
                </ul>
              ) : null}
              {bodyText ? (
                <p
                  className={`studio-section-content whitespace-pre-wrap text-sm leading-6 ${lightPaperTextClass} ${promptAccentClass}`}
                  data-testid={`notes-studio-section-content-${section.id}`}
                  style={promptAccentClass ? handwritingAccentStyle : undefined}
                >
                  {bodyText}
                </p>
              ) : null}
            </article>
          )
        })}
      </div>

      <div className="mt-4">
        <NotesStudioDiagramCard
          manifest={studioDocument.diagram_manifest_json}
          lightPaper={printPreviewLight}
          sectionIds={sectionIds}
          onGenerateDiagram={onGenerateDiagram}
          generating={diagramGenerating}
        />
      </div>
    </section>
  )
}

export default NotesStudioView
