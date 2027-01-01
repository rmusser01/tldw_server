import React from "react"
import { useTranslation } from "react-i18next"

interface SavedVersionPickerProps {
  versions: { number: number; title: string; firstSlide?: string }[]
  value: number
  disabled: boolean
  onSelect: (version: number) => void
}

/** Most recent first, with the original one-based saved positions. */
export function SavedVersionPicker({
  versions,
  value,
  disabled,
  onSelect
}: SavedVersionPickerProps) {
  const { t } = useTranslation("playground")
  return (
    <label className="block space-y-1 text-sm text-text">
      <span>{t("playground:studio.savedVersion", "Saved version")}</span>
      <select
        autoFocus
        className="w-full rounded border border-border bg-surface p-2 text-text"
        disabled={disabled}
        value={value}
        onChange={(event) => onSelect(Number(event.currentTarget.value))}
      >
        {versions.map((item) => (
          <option key={item.number} value={item.number}>
            {item.number === versions[0].number
              ? t("playground:studio.currentVersion", "Version {{number}} (current)", {
                  number: item.number
                })
              : t("playground:studio.previousVersion", "Version {{number}}", {
                  number: item.number
                })}
            {" · "}
            {item.title}
            {item.firstSlide && " · " + item.firstSlide}
          </option>
        ))}
      </select>
    </label>
  )
}
