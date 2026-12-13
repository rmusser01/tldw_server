import { Palette } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import type { ChatStyle } from "@/hooks/playground/useChatStyle"
import { STYLE_PRESET_KEYS } from "@/utils/style-presets"
import { ToolsRow } from "./ToolsRow"

const PRESET_LABELS = { creative: "Creative", balanced: "Balanced", precise: "Precise" } as const

/** The Style row: three presets, none pressed for the model default, and what the chat sends. */
export const ToolsStyleRow: React.FC<{ style: ChatStyle }> = ({ style }) => {
  const { t } = useTranslation(["playground"])
  const name = t("playground:composer.tools.style", "Style")
  return (
    <ToolsRow
      id="style"
      icon={Palette}
      name={name}
      value={style.valueLine}
      control={
        <div role="group" aria-label={name} className="flex flex-wrap gap-1">
          {STYLE_PRESET_KEYS.map((key) => (
            <button
              key={key}
              type="button"
              aria-pressed={style.preset === key}
              disabled={!style.ready}
              onClick={() => style.choose(key)}
              className={`min-h-8 rounded-md border px-2 text-xs ${
                style.preset === key ? "border-primary bg-primary/10 text-text" : "border-border bg-surface text-text-muted hover:bg-surface2"
              } disabled:cursor-not-allowed disabled:opacity-50`}>
              {t(`playground:presets.${key}.label`, PRESET_LABELS[key])}
            </button>
          ))}
        </div>
      }
    />
  )
}
