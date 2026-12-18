import React from "react"
import { useTranslation } from "react-i18next"
import { getRequestRecovery, translateRequestRecovery } from "@/utils/server-error-message"

const summaries = {
  avatarsLoadFailed: "Could not load avatars.",
  displayModeFailed: "Could not confirm the display change.",
  detachFailed: "Could not confirm whether the avatar was detached.",
  targetFailed: "Could not find the selected chat.",
  choicesFailed: "Could not load avatar settings.",
  chatsFailed: "Could not load chats.",
  workspaceFailed: "Could not load the workspace settings.",
  reviewFailed: "Could not review the avatar pack.",
  attachmentSaved: "Avatar attached. Could not refresh the list.",
  defaultSaved: "Workspace default saved. Could not confirm whether the avatar was attached.",
  artworkSavedRetry: "Avatar saved to Your avatars.",
  saveFailed: "Could not confirm the changes. Your selection is still here."
}

type Action = keyof typeof summaries

/** Keep diagnostics out of the panel and translate at render time, without restarting polls. */
export function useAvatarError() {
  const { t } = useTranslation("sidepanel")
  const [failure, setFailure] = React.useState<{
    action: Action
    recovery: ReturnType<typeof getRequestRecovery>
  } | null>(null)
  const report = React.useCallback((action: Action | null, error?: unknown) => {
    setFailure(action ? { action, recovery: getRequestRecovery(error) } : null)
  }, [])

  if (!failure) return [null, report] as const
  const { action, recovery } = failure
  const summary = t(`buddyManagement.${action}`, { defaultValue: summaries[action] })
  let advice = translateRequestRecovery(recovery, t)
  if (recovery === "retry") {
    if (action === "artworkSavedRetry") {
      advice = t("buddyManagement.artworkRecovery", { defaultValue: "Refresh and try attaching it again." })
    } else if (["saveFailed", "defaultSaved", "displayModeFailed", "detachFailed"].includes(action)) {
      advice = t("buddyManagement.settingsRecovery", { defaultValue: "Check the avatar settings before trying again." })
    }
  }
  return [`${summary} ${advice}`, report] as const
}
