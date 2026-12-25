import React from "react"
import { useTranslation } from "react-i18next"
import { PageShell } from "@/components/Common/PageShell"
import { PromptBody } from "."
import { PromptPageErrorBoundary } from "./PromptPageErrorBoundary"
import { useLayoutUiStore } from "@/store/layout-ui"

export const PromptsWorkspace: React.FC = () => {
  const { t } = useTranslation(["settings", "common"])
  const chatSidebarCollapsed = useLayoutUiStore(
    (state) => state.chatSidebarCollapsed
  )
  const pageShellMaxWidthClassName = chatSidebarCollapsed
    ? "max-w-none"
    : "max-w-[1440px]"

  return (
    <PageShell
      className=""
      maxWidthClassName={pageShellMaxWidthClassName}
    >
      <div className="space-y-1 mb-4">
        <h1 className="text-lg font-semibold text-text">
          {t("option:header.modePromptsPlayground", "Prompts")}
        </h1>
        <p className="text-xs text-text-muted">
          {t("settings:managePrompts.emptyDescription", {
            defaultValue:
              "Create reusable prompts for recurring tasks, workflows, and team conventions."
          })}
        </p>
      </div>
      <PromptPageErrorBoundary>
        <PromptBody />
      </PromptPageErrorBoundary>
    </PageShell>
  )
}
