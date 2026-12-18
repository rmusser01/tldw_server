import React from "react"
import { Link } from "react-router-dom"
import { Tooltip } from "antd"
import { ArrowLeft, ShieldCheck } from "lucide-react"
import { useTranslation } from "react-i18next"
import type {
  SharedAllowedActions,
  SharedWorkspaceBootstrap
} from "@/types/shared-workspace"
import { formatSharedActionReason } from "./shared-action-reason"

type SharedWorkspaceHeaderProps = {
  bootstrap: SharedWorkspaceBootstrap
  allowedActions: SharedAllowedActions
  headingRef: React.RefObject<HTMLHeadingElement>
}

export const SharedWorkspaceHeader: React.FC<SharedWorkspaceHeaderProps> = ({
  bootstrap,
  allowedActions,
  headingRef
}) => {
  const { t } = useTranslation("playground")
  const capabilityLabel = allowedActions.ask_grounded_questions.allowed
    ? t("sharedWorkspace.canAsk", "Can ask questions")
    : allowedActions.inspect_sources.allowed
      ? t("sharedWorkspace.viewOnly", "View only")
      : t("sharedWorkspace.accessRestricted", "Access restricted")
  const capabilityReason = allowedActions.ask_grounded_questions.allowed
    ? null
    : formatSharedActionReason(
        t,
        allowedActions.inspect_sources.allowed
          ? allowedActions.ask_grounded_questions.reason_code
          : allowedActions.inspect_sources.reason_code ??
              allowedActions.ask_grounded_questions.reason_code
      )
  const capabilityCopy = capabilityReason
    ? `${capabilityLabel}: ${capabilityReason}`
    : capabilityLabel
  const accessTier = bootstrap.share.access_level

  return (
    <header className="flex min-h-[3.75rem] min-w-0 shrink-0 items-center gap-3 border-b border-border bg-surface px-3 py-2 sm:px-4">
      <Tooltip title={t("sharedWorkspace.back", "Back to Shared with me")}>
        <Link
          to="/shared"
          aria-label={t("sharedWorkspace.back", "Back to Shared with me")}
          className="inline-flex h-10 w-10 [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 shrink-0 items-center justify-center rounded-lg text-text-muted outline-none transition-colors hover:bg-surface2 hover:text-text focus-visible:ring-2 focus-visible:ring-focus"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
        </Link>
      </Tooltip>
      <div className="min-w-0 flex-1">
        <h1
          ref={headingRef}
          tabIndex={-1}
          className="truncate text-base font-semibold leading-5 outline-none focus-visible:ring-2 focus-visible:ring-focus sm:text-xl"
        >
          {bootstrap.workspace.name}
        </h1>
        <p className="truncate text-caption text-text-muted">
          <span>
            {t("sharedWorkspace.sharedBy", "Shared by {{owner}}", {
              owner: bootstrap.share.owner_display_name
            })}
          </span>
          <span aria-hidden="true"> · </span>
          <span
            aria-label={t(
              "sharedWorkspace.capabilitiesLabel",
              "Shared workspace capabilities"
            )}
          >
            {capabilityCopy}
          </span>
        </p>
      </div>
      <Tooltip
        title={t(
          "sharedWorkspace.accessTooltip",
          "This access level is the owner's policy ceiling. Editing shared content is not available here yet."
        )}
      >
        <span
          tabIndex={0}
          aria-label={t(
            "sharedWorkspace.accessTierLabel",
            "Access tier: {{tier}}",
            { tier: accessTier }
          )}
          className="inline-flex h-8 max-w-32 shrink-0 items-center gap-1.5 rounded-full border border-border bg-surface2 px-2.5 text-caption font-medium text-text-muted outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
          <span className="truncate">{accessTier}</span>
        </span>
      </Tooltip>
    </header>
  )
}
