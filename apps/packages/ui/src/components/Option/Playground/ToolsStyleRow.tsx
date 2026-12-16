import { Palette } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import type { ChatStyle } from "@/hooks/playground/useChatStyle"
import { STYLE_PRESET_KEYS } from "@/utils/style-presets"
import { ToolsRow } from "./ToolsRow"

const PRESET_LABELS = { creative: "Creative", balanced: "Balanced", precise: "Precise" } as const

/** The three preset buttons; ToolsRow's value line describes each (the row group already names them). */
const StylePresets: React.FC<{ style: ChatStyle; "aria-describedby"?: string }> = ({ style, "aria-describedby": describedBy }) => {
  const { t } = useTranslation(["playground"])
  return (
    <div className="flex flex-wrap gap-1">
      {STYLE_PRESET_KEYS.map((key) => (
        <button
          key={key}
          type="button"
          aria-describedby={describedBy}
          aria-pressed={style.preset === key}
          disabled={!style.ready}
          onClick={() => style.choose(key)}
          className={`min-h-8 rounded-lg border px-2 text-xs ${
            style.preset === key ? "border-primary bg-primary/10 text-text" : "border-border bg-surface text-text-muted hover:bg-surface2"
          } disabled:cursor-not-allowed disabled:opacity-50`}>
          {t(`playground:presets.${key}.label`, PRESET_LABELS[key])}
        </button>
      ))}
    </div>
  )
}

/** The Style row: three presets, none pressed for the model default, and what the chat sends. */
export const ToolsStyleRow: React.FC<{ style: ChatStyle }> = ({ style }) => {
  const { t } = useTranslation(["playground"])
  return (
    <ToolsRow
      id="style"
      icon={Palette}
      name={t("playground:composer.tools.style", "Style")}
      value={style.valueLine}
      control={<StylePresets style={style} />}
    />
  )
}
