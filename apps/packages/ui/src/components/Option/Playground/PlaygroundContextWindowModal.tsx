import React from "react"
import { InputNumber, Modal } from "antd"
import { ModalFooter } from "@/components/ui/layout"
import { ContextFootprintPanel } from "./ContextFootprintPanel"
import { SessionInsightsPanel } from "./SessionInsightsPanel"
import { CONTEXT_FOOTPRINT_THRESHOLD_PERCENT } from "./hooks"

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface PlaygroundContextWindowModalProps {
  // Context window
  contextWindowModalOpen: boolean
  onCloseContextWindow: () => void
  onSaveContextWindow: () => void
  onResetContextWindow: () => void
  contextWindowDraftValue: number | undefined
  onContextWindowDraftChange: (value: number | undefined) => void
  resolvedMaxContext: number
  requestedContextWindowOverride: number | undefined
  modelContextLength: number | undefined
  isContextWindowOverrideActive: boolean
  isContextWindowOverrideClamped: boolean
  nonMessageContextPercent: number | null
  showNonMessageContextWarning: boolean
  tokenBudgetRiskLabel: string
  tokenBudgetRisk: { overflowTokens: number }
  contextFootprintRows: any[]
  formatContextWindowValue: (value: number | undefined) => string

  // Footprint actions
  onClearPromptContext: () => void
  onClearPinnedSourceContext: () => void
  onClearHistoryContext: () => void
  onCreateSummaryCheckpoint: () => void
  onReviewCharacterContext: () => void
  onTrimLargestContextContributor: () => void

  /** Opens Chat insights from the context window. */
  onOpenSessionInsights?: () => void
  sessionInsightsOpen: boolean
  onCloseSessionInsights: () => void
  sessionInsights: any

  t: (key: string, defaultValue?: string, options?: any) => any
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export const PlaygroundContextWindowModal: React.FC<PlaygroundContextWindowModalProps> =
  React.memo(function PlaygroundContextWindowModal(props) {
    const {
      contextWindowModalOpen,
      onCloseContextWindow,
      onSaveContextWindow,
      onResetContextWindow,
      contextWindowDraftValue,
      onContextWindowDraftChange,
      resolvedMaxContext,
      requestedContextWindowOverride,
      modelContextLength,
      isContextWindowOverrideActive,
      isContextWindowOverrideClamped,
      nonMessageContextPercent,
      showNonMessageContextWarning,
      tokenBudgetRiskLabel,
      tokenBudgetRisk,
      contextFootprintRows,
      formatContextWindowValue,
      onClearPromptContext,
      onClearPinnedSourceContext,
      onClearHistoryContext,
      onCreateSummaryCheckpoint,
      onReviewCharacterContext,
      onTrimLargestContextContributor,
      onOpenSessionInsights,
      sessionInsightsOpen,
      onCloseSessionInsights,
      sessionInsights,
      t
    } = props

    const descriptionId = React.useId()
    const contextLabel = t("common:modelSettings.form.numCtx.label", "Context window size")
    const insightsLabel = t("playground:insights.modalTitle", "Chat insights")

    return (
      <>
        <Modal
          title={contextLabel}
          open={contextWindowModalOpen}
          onCancel={onCloseContextWindow}
          onOk={onSaveContextWindow}
          okText={t("common:save", "Save")}
          destroyOnHidden
          footer={
            <ModalFooter
              data-testid="context-window-modal-footer"
              onCancel={onCloseContextWindow}
              cancelLabel={t("common:cancel", "Cancel")}
              secondaryAction={{
                label: t(
                  "playground:tokens.useModelDefault",
                  "Use model default"
                ),
                onClick: onResetContextWindow
              }}
              primaryAction={{
                label: t("common:save", "Save"),
                onClick: onSaveContextWindow
              }}
            />
          }
        >
          <div className="space-y-3">
            {onOpenSessionInsights ? (
              <button
                type="button"
                onClick={onOpenSessionInsights}
                className="text-sm text-primary underline underline-offset-2">
                {insightsLabel}
              </button>
            ) : null}
            <p id={descriptionId} className="text-body text-text-muted">
              {t(
                "playground:tokens.contextWindowOverrideDescription",
                "Set the token limit for this chat. Leave it blank to use the model default."
              )}
            </p>
            <InputNumber
              aria-label={contextLabel}
              aria-describedby={descriptionId}
              style={{ width: "100%" }}
              min={1}
              step={256}
              value={contextWindowDraftValue}
              placeholder={t(
                "common:modelSettings.form.numCtx.placeholder",
                "e.g. 4096"
              )}
              onChange={(value) => {
                onContextWindowDraftChange(
                  typeof value === "number" && Number.isFinite(value)
                    ? value
                    : undefined
                )
              }}
            />
            <div className="space-y-1 text-caption text-text-muted">
              <p>
                {t(
                  "playground:tokens.effectiveContextWindow",
                  "Effective context window"
                )}
                : {formatContextWindowValue(resolvedMaxContext)}{" "}
                {t("playground:tokens.tokenUnit", "tokens")}
              </p>
              <p>
                {t(
                  "playground:tokens.requestedContextWindow",
                  "Requested context window"
                )}
                : {formatContextWindowValue(requestedContextWindowOverride)}{" "}
                {t("playground:tokens.tokenUnit", "tokens")}
              </p>
              <p>
                {t(
                  "playground:tokens.modelDefaultContextWindow",
                  "Model default context window"
                )}
                : {formatContextWindowValue(modelContextLength)}{" "}
                {t("playground:tokens.tokenUnit", "tokens")}
              </p>
              <p>
                {t(
                  "playground:tokens.chatOverrideStatus",
                  "Chat override"
                )}
                :{" "}
                {isContextWindowOverrideActive
                  ? t("common:enabled", "Enabled")
                  : t("common:disabled", "Disabled")}
              </p>
              {nonMessageContextPercent != null && (
                <p>
                  {t(
                    "playground:tokens.nonMessageShare",
                    "Non-message context share"
                  )}
                  : {Math.round(nonMessageContextPercent)}%
                </p>
              )}
              <p>
                {t(
                  "playground:tokens.truncationRisk",
                  "Projected truncation risk"
                )}
                : {tokenBudgetRiskLabel}
                {tokenBudgetRisk.overflowTokens > 0
                  ? ` (${t(
                      "playground:tokens.overflowTokens",
                      "{{count}} tokens over",
                      {
                        count: tokenBudgetRisk.overflowTokens
                      } as any
                    )})`
                  : ""}
              </p>
              {isContextWindowOverrideClamped && (
                <p className="text-warn">
                  {t(
                    "playground:tokens.contextWindowClamped",
                    "The requested size is too large. This chat uses the model’s maximum instead."
                  )}
                </p>
              )}
            </div>
            <ContextFootprintPanel
              t={t}
              rows={contextFootprintRows}
              nonMessageContextPercent={nonMessageContextPercent}
              showNonMessageContextWarning={showNonMessageContextWarning}
              thresholdPercent={CONTEXT_FOOTPRINT_THRESHOLD_PERCENT}
              onClearPromptContext={onClearPromptContext}
              onClearPinnedSourceContext={onClearPinnedSourceContext}
              onClearHistoryContext={onClearHistoryContext}
              onCreateSummaryCheckpoint={onCreateSummaryCheckpoint}
              onReviewCharacterContext={onReviewCharacterContext}
              onTrimLargestContextContributor={
                onTrimLargestContextContributor
              }
            />
          </div>
        </Modal>
        <Modal
          title={insightsLabel}
          open={sessionInsightsOpen}
          onCancel={onCloseSessionInsights}
          destroyOnHidden
          width={760}
          footer={
            <ModalFooter
              hideCancel
              data-testid="session-insights-modal-footer"
              actions={[
                {
                  label: t("common:close", "Close"),
                  onClick: onCloseSessionInsights
                }
              ]}
            />
          }
        >
          <SessionInsightsPanel t={t} insights={sessionInsights} />
        </Modal>
      </>
    )
  })
