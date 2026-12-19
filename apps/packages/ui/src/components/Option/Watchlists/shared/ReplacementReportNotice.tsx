import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"

export function ReplacementReportNotice({
  title,
  onCancel
}: {
  title: string
  onCancel: () => void
}) {
  const { t } = useTranslation(["watchlists"])
  return (
    <div className="flex flex-wrap items-center gap-2">
      <p role="status" className="min-w-0 break-words text-sm text-text">
        {t(
          "watchlists:outputs.replacementHelp",
          "Original inputs for “{{title}}” are unavailable. Choose updates for a new report.",
          { title }
        )}
      </p>
      <Button size="small" onClick={onCancel}>
        {t("watchlists:outputs.cancelReplacement", "Cancel replacement")}
      </Button>
    </div>
  )
}
