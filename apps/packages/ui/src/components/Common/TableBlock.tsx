import { Tooltip, ConfigProvider } from "antd"
import {
  CopyCheckIcon,
  CopyIcon,
  DownloadIcon,
  TableIcon,
  ExpandIcon
} from "lucide-react"
import { FC, useEffect, useLayoutEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { CopyStatus } from "./CopyStatus"
import { useCopyFeedback } from "./useCopyFeedback"
import { IconButton } from "./IconButton"
import { useArtifactsStore, type ArtifactTableData } from "@/store/artifacts"
import { useUiModeStore } from "@/store/ui-mode"
import { useChatDeveloperTools } from "@/hooks/useChatDeveloperTools"
import { useHorizontalOverflow } from "./useHorizontalOverflow"

const TABLE_CLASS = "markdown-table my-0 table-auto text-sm w-full border-collapse [&_thead]:bg-surface2 [&_th]:px-6 [&_th]:py-4 [&_th]:text-left [&_th]:font-semibold [&_th]:text-text [&_th]:text-xs [&_th]:uppercase [&_th]:tracking-wider [&_th]:whitespace-nowrap [&_th]:border-b [&_th]:border-border [&_td]:px-6 [&_td]:py-4 [&_td]:text-text-muted [&_td]:text-sm [&_td]:text-left [&_td]:whitespace-normal [&_td]:border-b [&_td]:border-border [&_tr:last-child_td]:border-b-0"

type TableProps = { enableArtifactAction?: boolean } & (
  | { children: React.ReactNode; sourceTable?: never }
  | { children?: never; sourceTable: HTMLTableElement }
)

interface TableData {
  headers: string[]
  rows: string[][]
}

/** Header cells named in a table region's label; more are left out. */
const LABEL_COLUMN_LIMIT = 4

/** The table's first column headers, joined for its region label. */
function columnSummary(table: HTMLTableElement | null): string {
  if (!table) return ""
  const headers = Array.from(table.querySelectorAll("thead th"))
    .map((cell) => cell.textContent?.trim() || cell.getAttribute("aria-label")?.trim())
    .filter(Boolean)
  const shown = headers.slice(0, LABEL_COLUMN_LIMIT).join(", ")
  return headers.length > LABEL_COLUMN_LIMIT ? `${shown}, …` : shown
}

/** The table's caption when it has one, otherwise its columns. */
function tableRegionName(table: HTMLTableElement | null): string {
  const caption = table?.querySelector("caption")?.textContent?.replace(/\s+/g, " ").trim()
  return caption || columnSummary(table)
}

function syncStackedTable(table: HTMLTableElement, columnName: (number: number) => string) {
  const head = table.tHead
  const headerRow = head?.rows[0]
  const headers = Array.from(headerRow?.cells ?? [])
  const groups = Array.from(table.tBodies)
  const rows = groups.flatMap((group) => Array.from(group.rows))
  const labels = headers.map((cell) =>
    cell.textContent?.replace(/\s+/g, " ").trim() || cell.getAttribute("aria-label")?.trim()
  )
  const isUnmerged = (cell: HTMLTableCellElement) => cell.colSpan === 1 && cell.rowSpan === 1

  // Only ordinary text headings can become labels. Rich or interactive headers
  // keep their original display and scope in the scroll layout.
  const canStack = head?.rows.length === 1 &&
    headerRow !== undefined &&
    !table.tFoot &&
    !head.querySelector("th :not(code, del, em, mark, strong), [tabindex], [contenteditable]") &&
    headers.length > 0 &&
    headers.every((cell) =>
      cell.localName === "th" && isUnmerged(cell) && (!cell.scope || cell.scope === "col")) &&
    headers.every((cell, index) => labels[index] || !cell.hasAttribute("aria-labelledby")) &&
    rows.length > 0 &&
    rows.every((row) => row.cells.length === headers.length &&
      Array.from(row.cells).every((cell) => cell.localName === "td" && isUnmerged(cell)))

  table.toggleAttribute("data-stackable", canStack)
  if (!canStack) {
    table.querySelectorAll("td[data-column-label]").forEach(cell => cell.removeAttribute("data-column-label"))
    return
  }

  // Explicit roles retain the native structure when the narrow CSS changes display.
  head.setAttribute("role", "rowgroup")
  headerRow.setAttribute("role", "row")
  const generated = new Map<HTMLTableCellElement, string>()
  headers.forEach((cell, index) => {
    if (!labels[index]) {
      // Name blank columns without inserting text into CSV or artifact exports.
      const label = columnName(index + 1)
      labels[index] = label
      cell.setAttribute("aria-label", label)
      generated.set(cell, label)
    }
    cell.setAttribute("role", "columnheader")
    cell.scope ||= "col"
  })
  groups.forEach((group) => group.setAttribute("role", "rowgroup"))
  rows.forEach((row) => {
    row.setAttribute("role", "row")
    Array.from(row.cells).forEach((cell, column) => {
      cell.setAttribute("role", "cell")
      cell.dataset.columnLabel = labels[column]
    })
  })
  return () => {
    generated.forEach((label, cell) => {
      if (cell.getAttribute("aria-label") === label) cell.removeAttribute("aria-label")
    })
  }
}

export const TableBlock: FC<TableProps> = ({ children, sourceTable, enableArtifactAction = true }) => {
  const content = sourceTable ?? children
  const { status, attempt, copied, failed, copy } = useCopyFeedback(3000, content)
  const [artifactOriginId, setArtifactOriginId] = useState<string | null>(null)
  const { t } = useTranslation("common")
  const copyLabel = t("table.copyCsv", "Copy as CSV")
  const failureHint = t("table.copyCsvFailedHint", "Use Download CSV to save the table.")
  const ref = useRef<HTMLTableElement | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (!sourceTable || !containerRef.current) return
    // Preserve the sanitized table's attributes and descendants without
    // serializing its contents back to HTML.
    const table = sourceTable.cloneNode(true) as HTMLTableElement
    table.classList.add(...TABLE_CLASS.split(" "))
    table.setAttribute("role", "table")
    containerRef.current.append(table)
    ref.current = table
    return () => {
      table.remove()
      ref.current = null
    }
  }, [sourceTable])
  const scrollRegionRef = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (ref.current) {
      return syncStackedTable(ref.current, number =>
        t("table.unnamedColumn", { defaultValue: "Column {{number}}", number })
      )
    }
  }, [content, t])
  const { hasMoreRight } = useHorizontalOverflow(scrollRegionRef)
  // Several tables in one answer need distinct region names (AX-10, XS-14),
  // so the label uses the caption, or else the columns once they render.
  const [tableLabel, setTableLabel] = useState("")
  useEffect(() => {
    const next = tableRegionName(ref.current)
    setTableLabel((current) => (current === next ? current : next))
  })
  const { openArtifact, isPinned } = useArtifactsStore()
  const uiMode = useUiModeStore((state) => state.mode)
  const [developerToolsEnabled] = useChatDeveloperTools()
  const isProMode = uiMode === "pro" || developerToolsEnabled

  const autoOpenMapRef = useRef<Map<string, boolean> | null>(null)
  if (!autoOpenMapRef.current) {
    if (typeof window !== "undefined") {
      const win = window as any
      if (!win.__tableArtifactAutoOpenState) {
        win.__tableArtifactAutoOpenState = new Map<string, boolean>()
      }
      autoOpenMapRef.current =
        win.__tableArtifactAutoOpenState as Map<string, boolean>
    } else {
      autoOpenMapRef.current = new Map()
    }
  }
  const autoOpenStateMap = autoOpenMapRef.current!

  const parseData = () => {
    // get table from ref
    const table = ref.current
    if (!table) return

    const headers: string[] = []
    const rows: string[][] = []

    const headerCells = table.querySelectorAll("thead th")
    headerCells.forEach((cell) => {
      headers.push(cell.textContent || "")
    })

    const bodyRows = table.querySelectorAll("tbody tr")
    bodyRows.forEach((row) => {
      const rowData: string[] = []
      const cells = row.querySelectorAll("td")
      cells.forEach((cell) => {
        rowData.push(cell.textContent || "")
      })
      rows.push(rowData)
    })

    return { headers, rows }
  }

  const convertToCSV = (tableData?: TableData) => {
    const data = tableData ?? parseData()
    if (!data) return

    const escapeCSV = (value: string): string => {
      if (value.includes(",") || value.includes('"') || value.includes("\n")) {
        return `"${value.replace(/"/g, '""')}"`
      }
      return value
    }

    const csvRows = []

    // Add headers
    if (data.headers.length > 0) {
      csvRows.push(data.headers.map(escapeCSV).join(","))
    }

    // Add data rows
    data.rows.forEach((row) => {
      csvRows.push(row.map(escapeCSV).join(","))
    })

    return csvRows.join("\n")
  }

  const handleDownloadCSV = () => {
    const csvContent = convertToCSV()
    // eslint-disable-next-line react-hooks/purity -- TASK-12116: this click handler timestamps the download when requested, never during render.
    downloadFile(csvContent, `table-${Date.now()}.csv`, "text/csv")
  }

  const buildArtifactId = (tableData: ArtifactTableData) => {
    const previewRow = tableData.rows[0]?.join("|") || ""
    const base = `${tableData.headers.join("|")}::${tableData.rows.length}::${previewRow}`
    let hash = 0
    for (let i = 0; i < base.length; i++) {
      hash = (hash * 31 + base.charCodeAt(i)) >>> 0
    }
    return `table-${hash.toString(36)}`
  }

  useEffect(() => {
    if (!enableArtifactAction) return
    const tableData = parseData()
    if (!tableData) return
    const nextOriginId = `artifact-origin-${buildArtifactId(tableData)}`
    setArtifactOriginId((prev) => (prev === nextOriginId ? prev : nextOriginId))
  }, [content, enableArtifactAction])

  const handleOpenArtifact = () => {
    const tableData = parseData()
    if (!tableData) return
    const csvContent = convertToCSV(tableData) || ""
    openArtifact({
      id: buildArtifactId(tableData),
      title: tableData.headers[0] || t("artifactsTitle", "Artifact"),
      content: csvContent,
      language: "csv",
      kind: "table",
      table: tableData
    })
  }

  useEffect(() => {
    if (!enableArtifactAction || !isProMode || isPinned) {
      return
    }
    const tableData = parseData()
    if (!tableData) {
      return
    }
    const artifactId = buildArtifactId(tableData)
    if (autoOpenStateMap.get(artifactId)) {
      return
    }
    const csvContent = convertToCSV(tableData) || ""
    openArtifact(
      {
        id: artifactId,
        title: tableData.headers[0] || t("artifactsTitle", "Artifact"),
        content: csvContent,
        language: "csv",
        kind: "table",
        table: tableData
      },
      { auto: true }
    )
    autoOpenStateMap.set(artifactId, true)
    // `content` re-runs this as rows stream in; the id guard above stops
    // repeat opens of the same table state.
  }, [autoOpenStateMap, content, enableArtifactAction, isPinned, isProMode, openArtifact, t])

  const downloadFile = (
    content: string,
    filename: string,
    mimeType: string
  ) => {
    const blob = new Blob([content], { type: mimeType })
    const url = window.URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = filename
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    window.URL.revokeObjectURL(url)
  }

  return (
    <div
      id={enableArtifactAction ? artifactOriginId ?? undefined : undefined}
      data-artifact-origin={
        enableArtifactAction && artifactOriginId ? artifactOriginId.replace("artifact-origin-", "") : undefined
      }
      className="not-prose"
    >
      <div className="my-4 bg-surface rounded-xl border border-border overflow-hidden">
        <div className="flex flex-wrap items-center gap-2 px-4 py-2 rounded-t-xl bg-surface2 border-b border-border">
          <div className="flex min-w-0 flex-1 basis-28 flex-wrap items-center gap-2">
            <TableIcon className="size-4 text-text-muted" />
            <span className="font-mono text-xs text-text-muted">
              Table
            </span>
            {hasMoreRight && (
              <span className="text-caption [overflow-wrap:anywhere] text-text-muted">
                {t("table.scrollForMore", "Scroll for more columns →")}
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1">
            {enableArtifactAction && (
              <Tooltip title={t("view", "View")}>
                <button
                  type="button"
                  onClick={handleOpenArtifact}
                  className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border bg-surface px-2 py-1 text-control [@media(pointer:coarse)]:min-h-11 font-medium text-text-muted hover:text-text"
                  aria-label={t("view", "View")}>
                  <ExpandIcon className="size-3" />
                  <span>{t("view", "View")}</span>
                </button>
              </Tooltip>
            )}
            <Tooltip title={failed ? failureHint : copyLabel}>
              <IconButton
                ariaLabel={copyLabel}
                onClick={() => void copy(convertToCSV())}
                className="flex gap-1.5 items-center rounded-lg bg-none p-1 text-xs text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus transition-colors h-11 w-11 sm:h-7 sm:w-7 sm:min-w-0 sm:min-h-0 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11">
                {copied ? (
                  <CopyCheckIcon className="size-4 text-success" />
                ) : (
                  <CopyIcon className="size-4" />
                )}
              </IconButton>
            </Tooltip>

            <ConfigProvider
              theme={{
                components: {
                  Dropdown: {
                    colorBgElevated: "rgb(var(--color-elevated))",
                    colorText: "rgb(var(--color-text))",
                    colorBgTextHover: "rgb(var(--color-surface-2))",
                    borderRadiusOuter: 8,
                    boxShadowSecondary:
                      "0 6px 16px 0 rgba(0, 0, 0, 0.08), 0 3px 6px -4px rgba(0, 0, 0, 0.12), 0 9px 28px 8px rgba(0, 0, 0, 0.05)"
                  }
                }
              }}>
              <Tooltip title={t('table.downloadCsv', 'Download CSV')}>
                <IconButton
                  ariaLabel={t('table.downloadCsv', 'Download CSV') as string}
                  onClick={handleDownloadCSV}
                  className="flex gap-1.5 items-center rounded-lg bg-none p-1 text-xs text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus transition-colors h-11 w-11 sm:h-7 sm:w-7 sm:min-w-0 sm:min-h-0 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11">
                  <DownloadIcon className="size-4" />
                </IconButton>
              </Tooltip>
            </ConfigProvider>
          </div>
          <CopyStatus
            status={status}
            attempt={attempt}
            failureHint={failureHint}
            className={failed ? "basis-full [overflow-wrap:anywhere]" : "sr-only"}
          />
        </div>

        <div className="relative">
          {/* A real <table> keeps row/column semantics for screen readers (AX-10);
              the focusable region lets keyboard users scroll wide tables. */}
          <div
            ref={scrollRegionRef}
            data-testid="table-scroll-region"
            role="region"
            aria-label={
              tableLabel
                ? t("table.labelWithColumns", {
                    defaultValue: "Table: {{columns}}",
                    columns: tableLabel
                  })
                : t("table.label", "Table")
            }
            tabIndex={0}
            className="markdown-table-scroll-region overflow-x-auto rounded-b-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus">
            <div ref={containerRef} className="prose dark:prose-invert max-w-none">
              {!sourceTable && (
                <table ref={ref} role="table" className={TABLE_CLASS}>
                  {children}
                </table>
              )}
            </div>
          </div>
          {hasMoreRight && (
            <div
              aria-hidden="true"
              data-testid="table-scroll-fade"
              className="pointer-events-none absolute inset-y-0 right-0 w-8 bg-gradient-to-l from-surface to-transparent"
            />
          )}
        </div>
      </div>
    </div>
  )
}
