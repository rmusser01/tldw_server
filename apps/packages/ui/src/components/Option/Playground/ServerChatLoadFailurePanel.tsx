import React from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/Common/Button"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"

/**
 * Ask the server chat loader to load the selected chat again. A new selection
 * intent for the same id is a deliberate reload, so the loader retries even
 * though it already tried (and failed) to load this chat.
 */
export const retryServerChatLoad = (serverChatId: string) => {
  const state = useStoreMessageOption.getState()
  if (state.serverChatId !== serverChatId) return false
  state.setServerChatLoadError(null)
  state.setServerChatLoadState("loading")
  usePlaygroundSessionStore.getState().requestServerChatSelection(serverChatId)
  return true
}

type ServerChatLoadFailurePanelProps = {
  serverChatId: string
  /** The raw loader error (often a request line); shown only as a detail. */
  technicalDetail: string | null | undefined
}

/**
 * Shown in place of the transcript when a saved chat fails to load (CS-06).
 * The raw request error is kept behind "Technical details" so it can't
 * overflow the panel, and the user gets Retry and a way to pick another chat.
 */
export const ServerChatLoadFailurePanel: React.FC<ServerChatLoadFailurePanelProps> = ({
  serverChatId,
  technicalDetail
}) => {
  const { t } = useTranslation(["playground"])
  const detail = technicalDetail?.trim() || null

  return (
    <div className="mt-32 w-full px-3 sm:px-6">
      <div
        role="alert"
        data-testid="server-chat-load-failure"
        className="mx-auto max-w-xl rounded-xl border border-danger/30 bg-danger/5 px-3 py-4 text-center text-body text-text [overflow-wrap:anywhere] sm:px-5"
      >
        <p className="font-medium">
          {t(
            "playground:serverChatLoadFailure.title",
            "Couldn't load this conversation."
          )}
        </p>
        <p className="mt-1 text-text-muted">
          {t(
            "playground:serverChatLoadFailure.body",
            "Your messages are safe on the server."
          )}
        </p>
        <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
          <Button
            type="button"
            variant="primary"
            size="sm"
            className="max-w-full"
            onClick={() => {
              retryServerChatLoad(serverChatId)
            }}
          >
            <span className="min-w-0 text-body">
              {t("playground:serverChatLoadFailure.retry", "Retry")}
            </span>
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="max-w-full"
            onClick={() => {
              window.dispatchEvent(new Event("tldw:open-chat-sidebar"))
            }}
          >
            <span className="min-w-0 text-body">
              {t("playground:serverChatLoadFailure.openAnother", "Open another chat")}
            </span>
          </Button>
        </div>
        {detail ? (
          <details className="mt-3 text-start text-caption text-text-muted">
            <summary className="cursor-pointer select-none">
              {t("playground:serverChatLoadFailure.details", "Technical details")}
            </summary>
            <p className="mt-1 font-mono">{detail}</p>
          </details>
        ) : null}
      </div>
    </div>
  )
}
