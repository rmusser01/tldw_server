import { type RefObject, useEffect, useLayoutEffect, useState } from "react"
import { useTranslation } from "react-i18next"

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

export function useTableReflow(ref: RefObject<HTMLTableElement | null>, content: unknown) {
  const { t } = useTranslation("common")
  useLayoutEffect(() => {
    if (ref.current) {
      return syncStackedTable(ref.current, number =>
        t("table.unnamedColumn", { defaultValue: "Column {{number}}", number })
      )
    }
  }, [ref, content, t])
  // Several tables in one answer need distinct region names (AX-10, XS-14),
  // so the label uses the caption, or else the columns once they render.
  const [tableLabel, setTableLabel] = useState("")
  useEffect(() => {
    const next = tableRegionName(ref.current)
    setTableLabel((current) => (current === next ? current : next))
  })

  return tableLabel
    ? t("table.labelWithColumns", { defaultValue: "Table: {{columns}}", columns: tableLabel })
    : t("table.label", "Table")
}
