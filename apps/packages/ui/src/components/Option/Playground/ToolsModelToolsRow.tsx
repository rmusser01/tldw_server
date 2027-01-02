import { ChevronDown, Wrench } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import type { ToolChoice } from "@/store/option/types"
import { ToolsRow } from "./ToolsRow"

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
  /** The current tool run: idle, pending approval, running, done or failed. */
  toolRunStatus?: string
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
  onConfigure,
  toolRunStatus
}) => {
  const { t } = useTranslation(["playground"])
  const menuId = React.useId()
  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const name = t("playground:composer.tools.modelTools", "Model tools")
  const labels: Record<ToolChoice, string> = {
    none: t("playground:composer.toolChoiceNone", "Off"),
    auto: t("playground:composer.toolChoiceAuto", "Auto"),
    required: t("playground:composer.toolChoiceRequired", "Always")
  }
  const value =
    unavailableReason ??
    (loading
      ? t("playground:composer.tools.modelToolsChecking", "Checking for tools…")
      : checked
      ? t("playground:composer.tools.modelToolsCount", "{{count}} tools available", { count: toolCount })
      : t("playground:composer.tools.modelToolsUnchecked", "Open the menu to check for tools"))
  const characterReason = t("playground:composer.tools.modelToolsCharacter", "Character chats can't use model tools")
  // Off always works, so an option that is on can always be turned off.
  const canTurnOn = !loading && toolCount > 0 && !characterChat
  const menu = open ? (
    <div
      id={menuId}
      className="mt-2 space-y-1 rounded-md border border-border bg-surface p-2"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.stopPropagation()
          // The focused choice unmounts with the menu; keep the keyboard user on the row's button.
          triggerRef.current?.focus()
          onOpenChange(false)
        }
      }}>
      <p id={`${menuId}-help`} className="text-caption text-text-muted">
        {t("playground:composer.mcpToolsHelp", "Uses MCP tools configured on your server")}
      </p>
      <div role="group" aria-label={t("playground:composer.toolChoiceLabel", "When to use tools")} aria-describedby={`${menuId}-help`} className="flex flex-wrap gap-1">
        {CHOICES.map((option) => (
          <button
            key={option}
            type="button"
            aria-pressed={choice === option}
            disabled={option !== "none" && !canTurnOn}
            onClick={() => onChoiceChange(option)}
            className={`min-h-8 rounded-lg border px-2 text-control [@media(pointer:coarse)]:min-h-11 ${
              choice === option ? "border-primary bg-primary/10 text-text" : "border-border text-text-muted hover:bg-surface2"
            } disabled:cursor-not-allowed disabled:opacity-50`}>
            {labels[option]}
          </button>
        ))}
      </div>
      {characterChat && choice === "none" ? <p className="text-xs text-warn">{characterReason}</p> : null}
      {toolRunStatus ? (
        <p className="text-caption text-text-muted">{`${t("playground:composer.toolRunStatus", "Tool run")}: ${toolRunStatus}`}</p>
      ) : null}
      <button type="button" onClick={onConfigure} className="min-h-7 rounded-lg text-control text-primary [@media(pointer:coarse)]:min-h-11 underline underline-offset-2">
        {t("playground:composer.tools.configureTools", "Configure tools")}
      </button>
    </div>
  ) : null
  return (
    <ToolsRow
      id="modelTools"
      icon={Wrench}
      name={name}
      value={value}
      // A choice carried into a character chat can't be sent; the row says so, as Web search does.
      reason={characterChat && choice !== "none" ? characterReason : null}
      control={
        <button
          ref={triggerRef}
          type="button"
          data-testid="mcp-tools-toggle"
          aria-expanded={open}
          aria-controls={open ? menuId : undefined}
          aria-label={`${name}: ${labels[choice]}`}
          disabled={Boolean(unavailableReason)}
          onClick={() => onOpenChange(!open)}
          onKeyDown={(event) => {
            if (event.key === "Escape" && open) {
              event.preventDefault()
              event.stopPropagation()
              onOpenChange(false)
            }
          }}
          className="inline-flex min-h-8 items-center gap-1 rounded-lg border border-border px-2 text-control [@media(pointer:coarse)]:min-h-11 text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50">
          {labels[choice]}
          <ChevronDown className="h-3 w-3" aria-hidden="true" />
        </button>
      }>
      {menu}
    </ToolsRow>
  )
}
