import type { TFunction } from "i18next"

export const formatSharedActionReason = (
  t: TFunction<"playground">,
  reasonCode: string | null | undefined
): string | null => {
  switch (reasonCode) {
    case "share_read_only":
      return t("sharedWorkspace.requestChat", "Ask the owner for permission to chat.")
    case "workspace_inspection_disabled":
      return t(
        "sharedWorkspace.inspectionDisabled",
        "You can’t open sources in this workspace."
      )
    case "no_provider_configured":
      return t(
        "sharedWorkspace.noProvider",
        "Choose a configured model before asking a question."
      )
    case "not_loaded":
      return null
    default:
      return reasonCode
        ? t("sharedWorkspace.actionUnavailable", "This action is unavailable in this workspace.")
        : null
  }
}
