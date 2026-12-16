import type { TFunction } from "i18next"
import { SavedChatFileError } from "@/services/saved-chat-files"
import { scopeChangedCode } from "@/utils/request-scope-copy"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"

const localFeedback = {
  fileLimit: "Choose up to 16 files totaling 32 MiB or less.",
  invalidFile: "Check each file’s name, type and size. Images must be nonempty and 5 MiB or less.",
  fileMismatch: "The download did not match the saved file. Reopen the chat and try again."
}

const requestFeedback = {
  prepare: ["originalsPrepareFailed", "Could not prepare the original files.", "reattach"],
  save: ["originalsUnconfirmed", "Could not confirm the files were saved.", "reviewChatSave"],
  download: ["originalDownloadFailed", "Could not download the original file.", "retry"]
} as const

export function describeSavedChatFileError(
  error: unknown,
  stage: keyof typeof requestFeedback,
  t: TFunction
): string {
  if (error instanceof SavedChatFileError && error.reason !== "accountChanged") {
    return t(`common:requestError.${error.reason}`, { defaultValue: localFeedback[error.reason] })
  }
  const [key, defaultValue, recovery] = requestFeedback[stage]
  return formatServerRequestErrorToast(
    error instanceof SavedChatFileError ? scopeChangedCode : error,
    t(`common:requestError.${key}`, { defaultValue }),
    t,
    recovery,
    stage === "save" ? { connectionRecovery: recovery } : undefined
  )
}
