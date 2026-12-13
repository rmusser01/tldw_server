import { ChevronDown } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import type { ToolChoice } from "@/store/option/types"

type Props = {
  choice: ToolChoice
  onChoiceChange: (choice: ToolChoice) => void
  toolCount: number
  loading: boolean
  /** Whether the MCP tool list has been fetched at least once. */
  checked: boolean
  /** Set only when there is no MCP or it is offline; the trigger is disabled then. */
  unavailableReason: string | null
  /** Character chats refuse model tools at Send. */
  characterChat: boolean
  open: boolean
  onOpenChange: (open: boolean) => void
  onConfigure: () => void
}

const CHOICES: ToolChoice[] = ["none", "auto", "required"]

/** The Model tools row: Off, Auto or Always, with how many MCP tools are available. */
export const ToolsModelToolsRow: React.FC<Props> = ({
  choice,
  onChoiceChange,
  toolCount,
  loading,
  checked,
  unavailableReason,
  characterChat,
  open,
  onOpenChange,
  onConfigure
}) => {
  const { t } = useTranslation(["playground"])
  const menuId = React.useId()
  const name = t("playground:composer.tools.modelTools", "Model tools")
  const labels: Record<ToolChoice, string> = {
    none: t("playground:composer.toolChoiceNone", "Off"),
    auto: t("playground:composer.toolChoiceAuto", "Auto"),
    required: t("playground:composer.toolChoiceRequired", "Always")
  }
  const value =
    unavailableReason ??
    (checked
      ? t("playground:composer.tools.modelToolsCount", "{{count}} MCP tools available", { count: toolCount })
      : t("playground:composer.tools.modelToolsUnchecked", "Open the menu to check for MCP tools"))
  const characterReason = t("playground:composer.tools.modelToolsCharacter", "Character chats can't use model tools")
  // Off always works, so an option that is on can always be turned off.
  const canTurnOn = !loading && toolCount > 0 && !characterChat
  return (
    <div className="space-y-1">
      <div className="text-sm font-medium text-text">{name}</div>
      <div className="text-xs text-text-muted">{value}</div>
      <button
        type="button"
        data-testid="mcp-tools-toggle"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        aria-label={`${name}: ${labels[choice]}`}
        disabled={Boolean(unavailableReason)}
        onClick={() => onOpenChange(!open)}
        className="inline-flex min-h-8 items-center gap-1 rounded-md border border-border px-2 text-xs text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50">
        {labels[choice]}
        <ChevronDown className="h-3 w-3" aria-hidden="true" />
      </button>
      {open ? (
        <div
          id={menuId}
          className="space-y-1 rounded-md border border-border bg-surface p-2"
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              event.stopPropagation()
              onOpenChange(false)
            }
          }}>
          <div role="group" aria-label={name} className="flex flex-wrap gap-1">
            {CHOICES.map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={choice === option}
                disabled={option !== "none" && !canTurnOn}
                onClick={() => onChoiceChange(option)}
                className={`min-h-8 rounded-md border px-2 text-xs ${
                  choice === option ? "border-primary bg-primary/10 text-text" : "border-border text-text-muted hover:bg-surface2"
                } disabled:cursor-not-allowed disabled:opacity-50`}>
                {labels[option]}
              </button>
            ))}
          </div>
          {characterChat ? <p className="text-xs text-warn">{characterReason}</p> : null}
          <button type="button" onClick={onConfigure} className="text-xs text-primary underline underline-offset-2">
            {t("playground:composer.tools.configureTools", "Configure tools")}
          </button>
        </div>
      ) : null}
    </div>
  )
}
