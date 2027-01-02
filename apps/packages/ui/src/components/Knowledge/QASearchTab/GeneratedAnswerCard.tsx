import React from "react"
import { QACopyButton } from "./QACopyButton"
import { Button, Tooltip } from "antd"
import { Clock, Plus, Zap } from "lucide-react"
import { useTranslation } from "react-i18next"
import { MarkdownPreview } from "@/components/Common/MarkdownPreview"

type GeneratedAnswerCardProps = {
  answer: string
  totalTime?: number
  cacheHit?: boolean
  onCopy: () => Promise<void>
  onInsert: () => void
  /** Focus lands here when a requested answer arrives (CC-10 review). */
  headingRef?: React.Ref<HTMLHeadingElement>
}

/**
 * Card displaying the generated RAG answer with copy/insert actions.
 */
export const GeneratedAnswerCard: React.FC<GeneratedAnswerCardProps> =
  React.memo(({ answer, totalTime, cacheHit, onCopy, onInsert, headingRef }) => {
    const { t } = useTranslation(["sidepanel"])

    return (
      <div className="min-w-0 rounded-lg border border-accent/30 bg-accent/5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <h4
            ref={headingRef}
            tabIndex={-1}
            className="min-w-0 [overflow-wrap:anywhere] text-sm font-semibold text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {t("sidepanel:qaSearch.generatedAnswer", "Generated Answer")}
          </h4>
          <div className="flex flex-wrap items-center gap-2 text-caption text-text-muted">
            {cacheHit && (
              <span className="flex items-center gap-1">
                <Zap className="h-3 w-3 text-warn" />
                {t("sidepanel:qaSearch.cached", "Cached")}
              </span>
            )}
            {typeof totalTime === "number" && totalTime > 0 && (
              <span className="flex items-center gap-1">
                <Clock className="h-3 w-3" />
                {totalTime.toFixed(1)}s
              </span>
            )}
          </div>
        </div>

        <div className="mb-3 rounded-md bg-surface/30 px-2 py-2">
          <MarkdownPreview
            content={answer}
            variant="document"
            headingOffset={4}
            allowExternalImages={false}
            className="text-text prose-p:my-2 [overflow-wrap:anywhere]"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1 pt-2 border-t border-accent/20">
          <QACopyButton
            source={answer}
            label={t("sidepanel:qaSearch.copyAnswer", "Copy answer")}
            onCopy={onCopy}
          />

          <Tooltip
            title={t(
              "sidepanel:qaSearch.insertAnswer",
              "Insert answer into chat"
            )}
          >
            <Button
              type="text"
              size="small"
              onClick={onInsert}
              icon={<Plus className="h-3.5 w-3.5" />}
              className="text-text-muted hover:text-accent"
            >
              {t("sidepanel:rag.actions.insert", "Insert")}
            </Button>
          </Tooltip>
        </div>
      </div>
    )
  })

GeneratedAnswerCard.displayName = "GeneratedAnswerCard"
