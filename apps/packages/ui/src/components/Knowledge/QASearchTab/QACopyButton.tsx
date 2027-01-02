import React from "react"
import { Button, Tooltip } from "antd"
import { Check, Copy } from "lucide-react"
import { useTranslation } from "react-i18next"
import { CopyStatus, useCopyFailedHint } from "@/components/Common/CopyStatus"
import { useCopyFeedback } from "@/components/Common/useCopyFeedback"
import type { QADocument } from "../hooks/useQASearch"

type Props = {
  source: string | QADocument
  label: string
  onCopy: () => Promise<void>
}

export const QACopyButton = ({ source, label, onCopy }: Props) => {
  const { t } = useTranslation("sidepanel")
  const { status, copied, failed, attempt, run } = useCopyFeedback(2000, source)
  const failedHint = useCopyFailedHint()

  return (
    <span className="inline-flex max-w-full flex-wrap items-center gap-1">
      <Tooltip title={failed ? failedHint : label}>
        <Button
          type="text"
          size="small"
          aria-label={label}
          onClick={() => void run(onCopy)}
          icon={copied
            ? <Check aria-hidden className="size-3.5 text-success" />
            : <Copy aria-hidden className="size-3.5" />}
          className="text-text-muted hover:text-accent"
        >
          {t("sidepanel:qaSearch.copy", "Copy")}
        </Button>
      </Tooltip>
      <CopyStatus
        status={status}
        attempt={attempt}
        copiedLabel={t("sidepanel:qaSearch.copied", "Copied")}
      />
    </span>
  )
}
