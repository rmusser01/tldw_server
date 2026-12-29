import { toolbar } from "@/styles/tokens/toolbar"
import { Settings2 } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"

import type { NotesGraphLayout } from "./hooks/useNotesGraphWorkspace"
import NotesGraphToolbarPopover from "./NotesGraphToolbarPopover"

const SETTINGS_PANEL_ID = "notes-graph-settings-panel"

const LAYOUT_OPTIONS: Array<{ value: NotesGraphLayout; defaultLabel: string }> = [
  { value: "dagre", defaultLabel: "Tree" },
  { value: "circle", defaultLabel: "Circle" },
  { value: "grid", defaultLabel: "Grid" },
  { value: "concentric", defaultLabel: "Rings" },
  { value: "tags", defaultLabel: "By tag" }
]

const fieldClassName = "flex flex-col gap-1 text-xs text-text-muted"
const controlClassName =
  `${toolbar.field} w-full border border-border bg-bg pl-2 text-text focus:ring-2 focus:ring-focus`

type NotesGraphSettingsPopoverProps = {
  radius: 1 | 2
  maxNodes: number
  maxNodeCap: number
  layout: NotesGraphLayout
  /** All notes or a tag filter: distance and item limit do not apply (NL-11 review). */
  libraryScope?: boolean
  onRadiusChange: (radius: 1 | 2) => void
  onMaxNodesChange: (maxNodes: number) => void
  onLayoutChange: (layout: NotesGraphLayout) => void
}

/**
 * The graph's tuning controls, out of the toolbar and in plain words (NL-14):
 * how far from the focus note to reach, how many items to show at most, and
 * the layout (Tree, Circle, Grid or Rings). Escape, a click outside, or focus
 * moving to a control outside closes it.
 */
const NotesGraphSettingsPopover: React.FC<NotesGraphSettingsPopoverProps> = ({
  radius,
  maxNodes,
  maxNodeCap,
  layout,
  libraryScope = false,
  onRadiusChange,
  onMaxNodesChange,
  onLayoutChange
}) => {
  const { t } = useTranslation(["option", "common"])
  const title = t("option:notesSearch.graphSettings", {
    defaultValue: "Graph settings"
  })

  return (
    <NotesGraphToolbarPopover
      title={title}
      icon={<Settings2 size={16} aria-hidden="true" />}
      panelId={SETTINGS_PANEL_ID}
      panelClassName="absolute left-0 top-full z-20 mt-1 flex w-[240px] flex-col gap-3 border border-border bg-elevated p-3 shadow-lg">
          {libraryScope ? (
            <p
              className="text-xs text-text-muted"
              data-testid="notes-graph-settings-library-hint">
              {t("option:notesSearch.graphSettingsLibraryHint", {
                defaultValue:
                  "All notes and tag filters show every matching note, so distance and item limit apply only to a focused graph."
              })}
            </p>
          ) : null}
          <label className={fieldClassName}>
            {t("option:notesSearch.graphRadiusLabel", {
              defaultValue: "Distance from focus"
            })}
            <select
              className={controlClassName}
              aria-label={t("option:notesSearch.graphRadiusAria", {
                defaultValue: "Distance from focus note"
              })}
              value={radius}
              disabled={libraryScope}
              onChange={(event) => onRadiusChange(Number(event.target.value) as 1 | 2)}>
              <option value={1}>
                {t("option:notesSearch.graphRadiusOption.one", {
                  defaultValue: "1 link away"
                })}
              </option>
              <option value={2}>
                {t("option:notesSearch.graphRadiusOption.two", {
                  defaultValue: "2 links away"
                })}
              </option>
            </select>
          </label>
          <label className={fieldClassName}>
            {t("option:notesSearch.graphMaxNodesLabel", {
              defaultValue: "Most items shown"
            })}
            <input
              type="number"
              className={controlClassName}
              aria-label={t("option:notesSearch.graphMaxNodesAria", {
                defaultValue: "Most items shown in the graph"
              })}
              min={20}
              max={maxNodeCap}
              value={maxNodes}
              disabled={libraryScope}
              onChange={(event) => onMaxNodesChange(Number(event.target.value))}
            />
          </label>
          <label className={fieldClassName}>
            {t("option:notesSearch.graphLayoutLabel", { defaultValue: "Layout" })}
            <select
              className={controlClassName}
              aria-label={t("option:notesSearch.graphLayoutAria", {
                defaultValue: "Graph layout"
              })}
              value={layout}
              onChange={(event) => onLayoutChange(event.target.value as NotesGraphLayout)}>
              {LAYOUT_OPTIONS.map(({ value, defaultLabel }) => (
                <option key={value} value={value}>
                  {t(`option:notesSearch.graphLayoutOption.${value}`, { defaultValue: defaultLabel })}
                </option>
              ))}
            </select>
          </label>
    </NotesGraphToolbarPopover>
  )
}

export default NotesGraphSettingsPopover
