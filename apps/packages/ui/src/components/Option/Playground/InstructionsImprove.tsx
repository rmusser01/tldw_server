import { Button } from "antd"
import React from "react"
import { createPortal } from "react-dom"
import { useTranslation } from "react-i18next"

import { PromptAssistMenu } from "@/components/Common/PromptAssist/PromptAssistMenu"
import { PromptAssistPanel } from "@/components/Common/PromptAssist/PromptAssistPanel"
import {
  useAuthorizedRecipeCapabilities,
  usePromptImproveCapability
} from "@/components/Common/PromptAssist/usePromptAssistCapabilities"
import {
  usePromptAssist,
  type PromptTargetAdapter
} from "@/components/Common/PromptAssist/usePromptAssist"
import type { PromptImproveModelSelection } from "@/services/prompt-improvement"

const PromptRecipeBuilder = React.lazy(() =>
  import("@/components/Common/PromptAssist/recipes/PromptRecipeBuilder").then(
    ({ PromptRecipeBuilder }) => ({ default: PromptRecipeBuilder })
  )
)

export type InstructionsImproveProps = {
  text: string
  setText: (next: string) => void
  /** Where the review and recipe panels render, inside the sheet. */
  bodyTarget: HTMLElement | null
  selectedModel?: string | null
  currentProvider?: string | null
  promptAssistContextKey?: string
  promptAssistBackendKey?: string | null
  promptAssistAuthorizationRevision?: string | null
}

/**
 * Improve and system recipes for the Instructions sheet. Every change lands
 * in the sheet's draft; only the sheet's Save writes the chat.
 */
export const InstructionsImprove: React.FC<InstructionsImproveProps> = ({
  text,
  setText,
  bodyTarget,
  selectedModel,
  currentProvider,
  promptAssistContextKey = "system-prompt",
  promptAssistBackendKey = null,
  promptAssistAuthorizationRevision = null
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [recipeMode, setRecipeMode] = React.useState(false)
  const [recipeUndo, setRecipeUndo] = React.useState<string | null>(null)
  const textRef = React.useRef(text)
  const ownTextRef = React.useRef(text)
  const assistEntryRef = React.useRef(text)
  textRef.current = text

  const modelSelection = React.useMemo<PromptImproveModelSelection | null>(() => {
    const model = selectedModel?.trim()
    if (!model) return null
    const provider = currentProvider?.trim()
    return { selected_model: model, ...(provider ? { provider_hint: provider } : {}) }
  }, [currentProvider, selectedModel])
  const modelSelectionRef = React.useRef(modelSelection)
  modelSelectionRef.current = modelSelection

  const { capability, limits } = usePromptImproveCapability(
    promptAssistBackendKey?.trim() || null,
    promptAssistAuthorizationRevision?.trim() || null
  )
  const { recipeOwner, recipeCapabilities } = useAuthorizedRecipeCapabilities(recipeMode)

  const applyText = React.useCallback(
    (next: string) => {
      ownTextRef.current = next
      textRef.current = next
      setText(next)
    },
    [setText]
  )

  const adapter = React.useMemo<PromptTargetAdapter>(
    () => ({
      target: "system",
      read: () => textRef.current,
      readRevision: () => textRef.current,
      apply: applyText,
      captureUndo: () => textRef.current,
      restoreUndo: (snapshot) => applyText(String(snapshot))
    }),
    [applyText]
  )
  const promptAssist = usePromptAssist({
    adapter,
    readActiveRoute: () => modelSelectionRef.current ?? { selected_model: "" },
    limits,
    contextKey: `${promptAssistContextKey}:instructions`,
    surfaceOpen: true
  })

  // Typing in the sheet's box is an edit of the target the assist is working on.
  const { notifyTargetEdited } = promptAssist
  React.useEffect(() => {
    if (text === ownTextRef.current) return
    ownTextRef.current = text
    setRecipeUndo(null)
    notifyTargetEdited()
  }, [text, notifyTargetEdited])

  const enterPromptAssist = (action: () => void) => {
    setRecipeUndo(null)
    assistEntryRef.current = textRef.current
    action()
  }

  const status = promptAssist.state.status
  const panels =
    recipeMode ? (
      <React.Suspense
        fallback={<p role="status">{t("common:promptAssist.recipeLoading", "Loading recipe builder…")}</p>}>
        <PromptRecipeBuilder
          target="system"
          capabilities={recipeCapabilities}
          persistenceScope={recipeOwner?.ownerId ?? null}
          onApply={(compiled) => {
            setRecipeUndo(textRef.current)
            applyText(compiled)
            setRecipeMode(false)
          }}
          onBack={() => setRecipeMode(false)}
        />
      </React.Suspense>
    ) : status !== "idle" || promptAssist.state.notice === "no_change" ? (
      <PromptAssistPanel
        state={promptAssist.state}
        onCancel={() => {
          applyText(assistEntryRef.current)
          promptAssist.dismiss()
        }}
        onRetry={promptAssist.retry}
        onCandidateChange={promptAssist.editCandidate}
        onApply={promptAssist.applyCandidate}
        onConfirmReplace={promptAssist.confirmReplaceCurrent}
        onUndo={promptAssist.undo}
      />
    ) : null

  return (
    <div className="flex items-center gap-2">
      {status === "idle" && !recipeMode ? (
        <PromptAssistMenu
          draft={text}
          capability={capability}
          modelSelection={modelSelection}
          label={t("playground:instructions.improve", "Improve instructions")}
          placement="top"
          onImproveNow={() => enterPromptAssist(promptAssist.improveNow)}
          onReviewChanges={() => enterPromptAssist(promptAssist.reviewChanges)}
          onBuildFromRecipe={() => {
            promptAssist.dismiss()
            setRecipeMode(true)
          }}
        />
      ) : null}
      {recipeUndo !== null ? (
        <Button
          onClick={() => {
            applyText(recipeUndo)
            setRecipeUndo(null)
          }}>
          {t("common:promptAssist.undoRecipe", "Undo recipe")}
        </Button>
      ) : null}
      {panels && bodyTarget ? createPortal(panels, bodyTarget) : null}
    </div>
  )
}
